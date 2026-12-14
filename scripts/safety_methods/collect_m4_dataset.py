"""SimDist-scale dataset of the M4 safety policy (SimDist, arXiv 2603.15759; decisions in simdist.md).

    python scripts/safety_methods/collect_m4_dataset.py dataset_dir=<expert dataset> out_dir=<dir>

The M4 SAC-HJ safety policy (train_sac.py method=m4) acts in the safety_training env. Every episode starts from an
exact state of the expert dataset (collect_dataset.py), through SafetyResetEnv (reset_env.py), which is how M4 was
trained: the reset states are the expert's own states in this env. Episodes end 1 s after ground contact (the env's
termination) or after `max_episode_steps`.

SimDist-style data diversity: Gaussian action noise in bursts of U[burst] steps, separated by clean stretches of
U[clean] steps (per env, the timers run across resets); every burst draws sigma ~ U[noise.sigma] action units.

    a_env = (q_now - q_default) / action_scaling + y + eps,    y = M4's deterministic action, eps ~ N(0, sigma^2)

Output: out_dir/shard_XX/ (time-major [shard_steps, N, ...] .npy, meta.json). A shard with meta.json "complete" is
skipped, so a requeued job restarts at the first unfinished shard (from a fresh reset of every env: that shard's
meta has fresh_start = true). Consecutive shards of one process continue the same episodes.

Per frame t of env n (the state before the action of step t -> t + 1):
    root_pos [3] (env frame), root_quat [4] (wxyz), root_lin_vel / root_ang_vel [3] (world, COM), joint_pos /
    joint_vel [J]   the dynamics-model state (train_dynamics.STATE_PARTS)
    action [A]      the applied env action (absolute, the expert's action units)
    y_clean [A]     M4's noise-free output y (float16; BC target on clean frames)
    noisy           eps != 0 at this frame;  sigma: the burst's sigma (0 when clean)
    margin          ground_contact_margin of the frame (+1 = failure)
    reward [G]      reward groups of the step (damage = the standard damage penalty)
    push_in_step, terminated, truncated, ep_t (steps since the episode's reset; 0 = the reset frame, real obs),
    episode (per-env counter within the process), src_t / src_n (the episode's reset frame in the expert dataset:
    its ladder context and the expert's pre-reset history come from there, model_data.py)
"""
import json
import os
import sys
import time

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.safety_methods.common import abspath, add_damage_group, add_margin_obs, expert_task_cfg, init_wandb  # noqa: E402

ACTOR_GROUPS = ["command", "policy", "object", "priv"]


class NoiseSchedule:
    """Per-env SimDist noise bursts: noisy for U[burst] steps, clean for U[clean] steps, sigma ~ U[sigma] per burst."""

    def __init__(self, N, cfg, device, seed):
        self.N, self.dev = N, device
        self.burst, self.clean, self.sig = tuple(cfg.burst), tuple(cfg.clean), tuple(cfg.sigma)
        self.g = torch.Generator(device=device)
        self.g.manual_seed(int(seed))
        # random phase: noisy with the long-run noisy fraction, remaining time uniform within a draw
        mb, mc = sum(self.burst) / 2, sum(self.clean) / 2
        self.noisy = torch.rand(N, device=device, generator=self.g) < mb / (mb + mc)
        full = torch.where(self.noisy, self._dur(self.burst), self._dur(self.clean))
        self.left = (torch.rand(N, device=device, generator=self.g) * full).long().clamp_min(1)
        self.sigma = torch.where(self.noisy, self._sigma(), torch.zeros(N, device=device))

    def _dur(self, r):
        return torch.randint(int(r[0]), int(r[1]) + 1, (self.N,), device=self.dev, generator=self.g)

    def _sigma(self):
        lo, hi = self.sig
        return lo + (hi - lo) * torch.rand(self.N, device=self.dev, generator=self.g)

    def eps(self, A):
        e = torch.randn(self.N, A, device=self.dev, generator=self.g) * self.sigma[:, None]
        return torch.where(self.noisy[:, None], e, torch.zeros_like(e))

    def advance(self):
        self.left -= 1
        flip = self.left <= 0
        if flip.any():
            self.noisy = torch.where(flip, ~self.noisy, self.noisy)
            self.left = torch.where(flip, torch.where(self.noisy, self._dur(self.burst), self._dur(self.clean)), self.left)
            self.sigma = torch.where(flip, torch.where(self.noisy, self._sigma(), torch.zeros_like(self.sigma)), self.sigma)


def shard_complete(d):
    p = os.path.join(d, "meta.json")
    return os.path.exists(p) and json.load(open(p)).get("complete", False)


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_collect_m4", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dataset_dir = abspath(cfg.dataset_dir)
    m4_path = abspath(cfg.m4_checkpoint)
    n_shards, T = int(cfg.shards), int(cfg.shard_steps)
    todo = [k for k in range(n_shards) if not shard_complete(os.path.join(out_dir, f"shard_{k:02d}"))]
    if not todo:
        print(f"[collect_m4] {out_dir}: all {n_shards} shards complete", flush=True)
        os._exit(0)
    cfg = expert_task_cfg(cfg)
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    if "ladder_geometry_randomization" in cfg.task.randomization:   # the ladder comes from the dataset state
        cfg.task.randomization.ladder_geometry_randomization.enabled = False
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed) + todo[0])
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from active_adaptation.safety_methods.data import SafetyDataset
    from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker
    from active_adaptation.safety_methods.reset_env import SafetyResetEnv, reset_candidates
    from active_adaptation.safety_methods.sac import ExpertInitActor, NorefToGroups
    from scripts.helpers import make_env_policy

    env, policy, _ = make_env_policy(cfg)
    del policy
    base = env.base_env
    base.train()
    robot, am = base.robot, base.action_manager
    N, dev = base.num_envs, base.device
    origins = base.scene.env_origins
    push = base.randomizations["lambda_reach_push"]
    every = int(push.every)
    reward_groups = list(base.reward_groups.keys())

    ds = SafetyDataset(dataset_dir)
    index = reset_candidates(ds, int(cfg.min_history), int(cfg.min_remaining))
    renv = SafetyResetEnv(env, ds, index, int(cfg.max_episode_steps), terminate="env", seed=int(cfg.seed) + todo[0])
    print(f"[collect_m4] {len(index)} reset states from {dataset_dir}; shards to do: {todo}", flush=True)

    # M4 actor (as eval_methods.py loads it)
    sd = torch.load(m4_path, map_location="cpu", weights_only=False)
    layout = ObsLayout.from_env(base, ACTOR_GROUPS)
    assert ObsLayout.from_dict(sd["obs_layout"]).to_dict() == layout.to_dict(), "m4 obs layout differs from this env"
    masker = RefMasker(layout, sd["noref_groups"], dev)
    dims = {g: layout.dim(g) for g in ACTOR_GROUPS}
    m4 = ExpertInitActor(dims, am.action_dim, clip=float(sd["cfg"]["sac"]["action_clip"])).to(dev)
    m4.load_state_dict(sd["algo"]["actor"])
    m4.eval()
    to_groups = NorefToGroups(masker, dims, dev)
    q_def, scale = am.default_joint_pos[:, am.joint_ids], am.action_scaling
    J, A = robot.num_joints, am.action_dim
    print(f"[collect_m4] m4: {m4_path} ({sd['env_steps'] / 1e6:.0f}M env steps)", flush=True)

    noise = NoiseSchedule(N, cfg.noise, dev, int(cfg.seed) * 1000 + todo[0])
    run = init_wandb(cfg, out_dir, cfg.wandb.name or "dataset_m4_simdist", OmegaConf.to_container(cfg))
    td = renv.reset_envs()
    fresh = True
    episode = torch.zeros(N, dtype=torch.long, device=dev)
    keys = [("root_pos", (3,), np.float32), ("root_quat", (4,), np.float32), ("root_lin_vel", (3,), np.float32),
            ("root_ang_vel", (3,), np.float32), ("joint_pos", (J,), np.float32), ("joint_vel", (J,), np.float32),
            ("action", (A,), np.float32), ("y_clean", (A,), np.float16), ("noisy", (), np.bool_),
            ("sigma", (), np.float16), ("margin", (), np.float32), ("reward", (len(reward_groups),), np.float32),
            ("push_in_step", (), np.bool_), ("terminated", (), np.bool_), ("truncated", (), np.bool_),
            ("ep_t", (), np.int32), ("episode", (), np.int32), ("src_t", (), np.int32), ("src_n", (), np.int32)]
    t_all = time.time()
    total_steps = 0
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        for k in todo:
            sdir = os.path.join(out_dir, f"shard_{k:02d}")
            os.makedirs(sdir, exist_ok=True)
            if os.path.exists(os.path.join(sdir, "meta.json")):
                os.remove(os.path.join(sdir, "meta.json"))
            files = {name: np.lib.format.open_memmap(os.path.join(sdir, f"{name}.npy"), mode="w+", dtype=dt,
                                                     shape=(T, N) + shape) for name, shape, dt in keys}
            t0 = time.time()
            stats = {"frames": 0, "noisy": 0, "episodes_ended": 0, "terminations": 0, "on_ground": 0}
            for t in range(T):
                ep_len = base.episode_length_buf.clone()
                frame = renv.frame.to(dev)
                y, _ = m4.sample(to_groups(masker.noref_vector(renv.td.get)), deterministic=True)
                hold = (robot.data.joint_pos[:, am.joint_ids] - q_def) / scale
                action = hold + y + noise.eps(A)
                rec = {
                    "root_pos": robot.data.root_link_pos_w - origins, "root_quat": robot.data.root_link_quat_w,
                    "root_lin_vel": robot.data.root_com_lin_vel_w, "root_ang_vel": robot.data.root_com_ang_vel_w,
                    "joint_pos": robot.data.joint_pos, "joint_vel": robot.data.joint_vel,
                    "action": action, "y_clean": y, "noisy": noise.noisy, "sigma": noise.sigma,
                    "ep_t": renv.ep_t, "episode": episode, "src_t": frame[:, 0], "src_n": frame[:, 1],
                    # lambda_reach_push: applied at substep 0 of the step whose episode time is a multiple of `every`
                    "push_in_step": (ep_len > 0) & (ep_len % every == 0) & (ep_len // every <= push.push_dv_w.shape[1]),
                }
                rec = {kk: v.clone() for kk, v in rec.items()}
                out = renv.step(action)
                rec["margin"] = out["l"]
                rec["reward"] = out["reward"]
                rec["terminated"], rec["truncated"] = out["terminated"], out["truncated"]
                episode += out["done"].long()
                noise.advance()
                for kk, v in rec.items():
                    files[kk][t] = v.detach().cpu().numpy().astype(files[kk].dtype)
                stats["frames"] += N
                stats["noisy"] += int(rec["noisy"].sum())
                stats["episodes_ended"] += int(out["done"].sum())
                stats["terminations"] += int(out["terminated"].sum())
                stats["on_ground"] += int((rec["margin"] > 0).sum())
                total_steps += 1
                if t % 100 == 0 or t == T - 1:
                    fps = (t + 1) * N / (time.time() - t0)
                    info = {"collect/shard": k, "collect/fps": fps, "collect/noisy_frac": stats["noisy"] / stats["frames"],
                            "collect/on_ground_frac": stats["on_ground"] / stats["frames"],
                            "collect/episodes_done": stats["episodes_ended"],
                            "collect/terminated_frac": stats["terminations"] / max(stats["episodes_ended"], 1)}
                    run.log(info, step=k * T + t)
                    print(f"[collect_m4] shard {k} step {t}/{T} fps {fps:.0f} noisy {info['collect/noisy_frac']:.3f} "
                          f"on_ground {info['collect/on_ground_frac']:.3f} episodes {stats['episodes_ended']} "
                          f"terminated {info['collect/terminated_frac']:.3f}", flush=True)
            for f in files.values():
                f.flush()
            del files
            meta = {"complete": True, "shard": k, "num_envs": N, "steps": T, "time_major": True, "fresh_start": fresh,
                    "dataset_dir": dataset_dir, "m4_checkpoint": m4_path, "expert_dir": cfg.expert_dir,
                    "push_every": every, "step_dt": float(base.step_dt), "reward_groups": reward_groups,
                    "joint_names": list(robot.joint_names), "action_joint_ids": [int(i) for i in am.joint_ids],
                    "action_scaling": am.action_scaling.cpu().tolist(),
                    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
                    "max_episode_steps": int(cfg.max_episode_steps), "noise": OmegaConf.to_container(cfg.noise),
                    "summary": {**stats, "noisy_frac": stats["noisy"] / stats["frames"],
                                "minutes": (time.time() - t0) / 60}}
            with open(os.path.join(sdir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            print(f"[collect_m4] shard {k} done " + json.dumps(meta["summary"]), flush=True)
            fresh = False
    run.summary.update({"dataset/minutes": (time.time() - t_all) / 60, "dataset/shards_written": len(todo)})
    run.finish()
    os._exit(0)


if __name__ == "__main__":
    main()

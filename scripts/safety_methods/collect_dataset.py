"""Pre-collected expert dataset for safety methods M3 / M4: the expert (deterministic) in the safety_training env.

    python scripts/safety_methods/collect_dataset.py out_dir=<dir>           # 2048 envs x 1000 steps

Training-mode env: episodes start at a random phase of the reference clip and reset normally (ground contact + 1 s,
clip end). Every array is TIME-MAJOR [T, N, ...] (frame t of env n), one .npy per key in out_dir, plus meta.json:

  state for exact resets (reset_env.py)
    root_pos [3] (env frame), root_quat [4] (wxyz), root_lin_vel / root_ang_vel [3] (world, COM), joint_pos /
    joint_vel [J], ladder_pos [B, 3] (env frame), ladder_quat [B, 4], action_buf [A, H], applied_action [A],
    clip_t (command time at the frame: the refs of the frame were computed at clip_t - 1), motion_id
  bookkeeping
    ep_t (policy steps since the episode's reset; ep_t == 0 is a reset frame whose observations are all zero),
    episode (per-env episode counter), push_in_step (a push is applied during the step from frame t to t + 1)
  learning signals
    obs_<group> (float16, VecNorm-normalized as the expert sees them; safety_ unnormalized), action [A] (the expert's
    action at frame t), margin (ground_contact_margin of frame t, +1 = failure), reward [G] (groups of the step
    t -> t + 1, damage = the standard damage penalty), damage_terms [3] (contact, joint reaction, joint torque,
    weighted, before the dt factor), terminated / truncated (the step t -> t + 1 ended the episode)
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

OBS_GROUPS = ["command", "policy", "object", "priv", "ref_joint_pos_", "safety_"]


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_collect", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "meta.json")) and json.load(open(os.path.join(out_dir, "meta.json"))).get("complete"):
        print(f"[collect] {out_dir} is complete, nothing to do", flush=True)
        os._exit(0)
    cfg = expert_task_cfg(cfg)
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from active_adaptation.safety_methods.obs_layout import ObsLayout
    from scripts.helpers import make_env_policy
    from scripts.record_rollout import ladder_pose_physx

    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.train()
    robot, ladder, cmd, am = base.robot, base.ladder, base.command_manager, base.action_manager
    N, T, dev = base.num_envs, int(cfg.steps), base.device
    origins = base.scene.env_origins
    expert = policy.get_rollout_policy("eval")
    push = base.randomizations["lambda_reach_push"]
    every = int(push.every)
    groups = [g for g in OBS_GROUPS if g in base.observation_funcs]
    layout = ObsLayout.from_env(base, groups)
    print(layout.describe(), flush=True)
    dmg_group = base.reward_groups["damage"]
    reward_groups = list(base.reward_groups.keys())

    td = env.reset()
    files = {}

    def alloc(name, shape, dtype):
        files[name] = np.lib.format.open_memmap(os.path.join(out_dir, f"{name}.npy"), mode="w+", dtype=dtype,
                                                shape=(T, N) + tuple(shape))

    J, A, H, B = robot.num_joints, am.action_dim, am.action_buf.shape[-1], ladder.num_objects
    for name, shape, dt in [
        ("root_pos", (3,), np.float32), ("root_quat", (4,), np.float32), ("root_lin_vel", (3,), np.float32),
        ("root_ang_vel", (3,), np.float32), ("joint_pos", (J,), np.float32), ("joint_vel", (J,), np.float32),
        ("ladder_pos", (B, 3), np.float32), ("ladder_quat", (B, 4), np.float32), ("action_buf", (A, H), np.float32),
        ("applied_action", (A,), np.float32), ("clip_t", (), np.int32), ("motion_id", (), np.int16),
        ("ep_t", (), np.int32), ("episode", (), np.int32), ("push_in_step", (), np.bool_),
        ("action", (A,), np.float32), ("margin", (), np.float32), ("reward", (len(reward_groups),), np.float32),
        ("damage_terms", (3,), np.float32), ("terminated", (), np.bool_), ("truncated", (), np.bool_),
    ]:
        alloc(name, shape, dt)
    for g in groups:
        alloc(f"obs_{g}", (layout.dim(g),), np.float16)

    episode = torch.zeros(N, dtype=torch.long, device=dev)
    t0 = time.time()
    run = init_wandb(cfg, out_dir, cfg.wandb.name or "dataset_" + os.path.basename(cfg.expert_dir.rstrip("/")),
                     OmegaConf.to_container(cfg))
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        for t in range(T):
            lp, lq = ladder_pose_physx(ladder, N)
            ep_t = base.episode_length_buf.clone()
            rec = {
                "root_pos": robot.data.root_link_pos_w - origins, "root_quat": robot.data.root_link_quat_w,
                "root_lin_vel": robot.data.root_com_lin_vel_w, "root_ang_vel": robot.data.root_com_ang_vel_w,
                "joint_pos": robot.data.joint_pos, "joint_vel": robot.data.joint_vel,
                "ladder_pos": lp - origins[:, None], "ladder_quat": lq, "action_buf": am.action_buf,
                "applied_action": am.applied_action, "clip_t": cmd.t, "motion_id": cmd.motion_ids, "ep_t": ep_t,
                "episode": episode, "margin": td["safety_"][:, 0],
                # the push of lambda_reach_push.step: at substep 0 of the step whose episode time is a multiple of `every`
                "push_in_step": (ep_t > 0) & (ep_t % every == 0) & (ep_t // every <= push.push_dv_w.shape[1]),
            }
            for g in groups:
                rec[f"obs_{g}"] = td[g]
            td = expert(td)
            rec["action"] = td["action"]
            out, td = env.step_and_maybe_reset(td)
            nxt = out["next"]
            rec["reward"] = nxt["reward"]
            rec["damage_terms"] = dmg_group.rew_buf
            rec["terminated"] = nxt["terminated"][:, 0]
            rec["truncated"] = nxt["truncated"][:, 0]
            episode += nxt["done"][:, 0].long()
            for k, v in rec.items():
                files[k][t] = v.detach().to(torch.float32 if files[k].dtype == np.float16 else v.dtype).cpu().numpy().astype(files[k].dtype)
            if t % 50 == 0 or t == T - 1:
                fps = (t + 1) * N / (time.time() - t0)
                info = {"collect/step": t, "collect/fps": fps,
                        "collect/on_ground_frac": float((rec["margin"] > 0).float().mean()),
                        "collect/episodes_done": int(episode.sum())}
                run.log(info, step=t)
                print(f"[collect] step {t}/{T} fps {fps:.0f} on_ground {info['collect/on_ground_frac']:.3f} "
                      f"episodes {info['collect/episodes_done']}", flush=True)

    for f in files.values():
        f.flush()
    term = np.asarray(files["terminated"])
    meta = {
        "complete": True, "num_envs": N, "steps": T, "time_major": True, "expert_dir": cfg.expert_dir,
        "checkpoint_path": cfg.checkpoint_path, "push_every": every, "step_dt": float(base.step_dt),
        "obs_groups": groups, "obs_layout": layout.to_dict(), "reward_groups": reward_groups,
        "damage_terms": list(dmg_group.funcs.keys()), "joint_names": list(robot.joint_names),
        "action_joint_names": list(am.joint_names), "action_joint_ids": [int(i) for i in am.joint_ids],
        "action_scaling": am.action_scaling.cpu().tolist(),
        "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
        "clip_len": [int(x) for x in cmd.dataset.lengths.cpu().tolist()],
        "summary": {"episodes_ended": int(episode.sum()), "terminations": int(term.sum()),
                    "on_ground_frac": float((np.asarray(files["margin"]) > 0).mean()),
                    "push_steps": int(np.asarray(files["push_in_step"]).sum()),
                    "minutes": (time.time() - t0) / 60},
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    run.summary.update({f"dataset/{k}": v for k, v in meta["summary"].items()})
    print("[collect] done " + json.dumps(meta["summary"]), flush=True)
    run.finish()
    os._exit(0)


if __name__ == "__main__":
    main()

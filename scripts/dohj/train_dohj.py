"""Safety policy + safety value function on the ladder with DOHJ-PPO (Avoid), reset from perturbed-expert states.

    python scripts/dohj/train_dohj.py                                   # train (cfg/dohj_safety.yaml)
    python scripts/dohj/train_dohj.py mode=eval policy=expert          # expert baseline from the same reset states
    python scripts/dohj/train_dohj.py mode=eval eval_checkpoint=<out_dir>/policy_final.pt

Objective: maximize V_A(s) = min_t q(s_t), q = -l with l the safety margin (safety_margin observation: tilt vs the
reference, non-foot link near the ground, pelvis clearance, pelvis drop below the reference; l > 0 = failure).
Every episode starts from a uniformly sampled frame of the datasets (DOHJ-PPO's coupled resets, reset_env.py) and
ends on failure (absorbing), after max_episode_steps, or at the end of the reference clip.
The critic is the safety value function: V(s) > 0 predicts that the policy keeps the robot safe from s.

Metrics per reset-state category (dataset.CATEGORIES): nominal (before the perturbation), perturbed_expert_ok
(after it, the recorded expert recovered), perturbed_expert_fell (after it, before the recorded expert's fall):
fail rate, and the accuracy of sign(V(s_0)) at predicting the episode outcome.
Outputs: out_dir/{latest_a,latest_b}.pt (resume), policy_<k>M.pt, policy_final.pt, metrics.jsonl; eval: eval_*.json/npz.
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
from scripts.record_rollout import build_cfg  # noqa: E402


class EpisodeStats:
    """Outcome of finished episodes, by reset-state category, plus the value-sign accuracy at the reset state."""

    def __init__(self, categories, modes):
        self.categories, self.modes = categories, modes
        self.rows = []  # (category, mode, failed, length, v0)

    def add(self, cat, mode, failed, length, v0):
        self.rows.append(torch.stack([cat.float(), mode.float(), failed.float(), length.float(), v0.float()], -1).cpu())

    def pop(self):
        if not self.rows:
            return {}
        a = torch.cat(self.rows).numpy()
        self.rows = []
        return a

    def metrics(self, a, prefix=""):
        m = {}
        if len(a) == 0:
            return m
        cat, mode, failed, length, v0 = a.T
        m[f"{prefix}episodes"] = int(len(a))
        m[f"{prefix}fail_rate"] = float(failed.mean())
        m[f"{prefix}ep_len"] = float(length.mean())
        m[f"{prefix}value_sign_acc"] = float(((v0 > 0) == (failed < 0.5)).mean())
        for i, c in enumerate(self.categories):
            s = cat == i
            if s.any():
                m[f"{prefix}{c}/episodes"] = int(s.sum())
                m[f"{prefix}{c}/fail_rate"] = float(failed[s].mean())
                m[f"{prefix}{c}/value_sign_acc"] = float(((v0[s] > 0) == (failed[s] < 0.5)).mean())
        for i, md in enumerate(self.modes):
            s = (mode == i) & (cat > 0)
            if s.any():
                m[f"{prefix}perturbed_{md}/fail_rate"] = float(failed[s].mean())
        return m


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="dohj_safety", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    cfg.headless = True
    cfg.app.headless = True
    cfg = build_cfg(cfg)
    from hydra.utils import to_absolute_path
    expert = os.path.basename(cfg.expert_dir.rstrip("/"))
    out_dir = to_absolute_path(cfg.out_dir) if cfg.out_dir else os.path.join(REPO_ROOT, "outputs/dohj_safety", expert, cfg.run_name)
    os.makedirs(out_dir, exist_ok=True)
    datasets = [to_absolute_path(p) if not os.path.isabs(p) else p for p in cfg.datasets]
    # env: the margin as an extra observation group, no training terminations, the ladder comes from the dataset
    cfg.task.observation["safety_"] = {"safety_margin": OmegaConf.to_container(cfg.margin)}
    cfg.task.termination = {}
    if "ladder_geometry_randomization" in cfg.task.randomization:
        cfg.task.randomization.ladder_geometry_randomization.enabled = False
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))

    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    from active_adaptation.dohj.dataset import CATEGORIES, load_reset_dataset
    from active_adaptation.dohj.ppo import AvoidPPO
    from active_adaptation.dohj.reset_env import DatasetResetEnv
    from scripts.helpers import make_env_policy

    env, policy, _ = make_env_policy(cfg)
    expert_policy = policy.get_rollout_policy("eval")
    base = env.base_env
    base.train()
    dev, N = base.device, base.num_envs
    clip_len = int(base.command_manager.dataset.lengths[0].item())
    ds = load_reset_dataset(datasets, dev, min_remaining=int(cfg.min_remaining), clip_len=clip_len)
    print(f"[dohj] {ds.describe()}")
    renv = DatasetResetEnv(env, ds, cfg.max_episode_steps, cfg.slip_friction,
                           int(round(float(cfg.slip_friction_s) / base.step_dt)), seed=int(cfg.seed))

    actor_keys = list(cfg.actor_keys)
    critic_keys = actor_keys + list(cfg.critic_extra_keys)

    def obs_of(td, keys):
        return torch.cat([td.get(k).reshape(N, -1).float() for k in keys], -1)

    td = renv.reset_envs()
    A = base.action_manager.action_dim
    Da, Dc = obs_of(td, actor_keys).shape[-1], obs_of(td, critic_keys).shape[-1]
    T = int(cfg.rollout_steps)
    total_updates = int(float(cfg.total_env_steps)) // (N * T)
    algo = AvoidPPO(cfg.dohj, Da, Dc, A, dev, total_updates)
    residual = bool(cfg.dohj.residual)
    learn = cfg.mode == "train" and cfg.policy == "dohj"
    print(f"[dohj] {N} envs, actor obs {Da}, critic obs {Dc}, actions {A}, {total_updates} updates of {T} steps, "
          f"mode {cfg.mode}, policy {cfg.policy}, out {out_dir}")

    # ------------------------------------------------------------------ resume / load
    slots = [os.path.join(out_dir, f) for f in ("latest_a.pt", "latest_b.pt")]
    upd0, wall0 = 0, 0.0
    if cfg.mode == "eval" and cfg.eval_checkpoint:
        sd = torch.load(to_absolute_path(cfg.eval_checkpoint), map_location=dev, weights_only=False)
        algo.load_state_dict(sd["algo"])
        print(f"[dohj] eval checkpoint {cfg.eval_checkpoint} (update {sd['update']})")
    elif learn:
        best = None
        for p in slots:
            if os.path.exists(p):
                try:
                    sd = torch.load(p, map_location=dev, weights_only=False)
                except Exception as e:
                    print(f"[dohj] cannot read {p}: {e}")
                    continue
                if best is None or sd["update"] > best["update"]:
                    best = sd
        if best is not None:
            algo.load_state_dict(best["algo"])
            upd0, wall0 = best["update"], best.get("wall", 0.0)
            print(f"[dohj] resumed at update {upd0}")
    save_count = [0]

    def save(update, wall, tag=None):
        sd = {"algo": algo.state_dict(), "update": update, "wall": wall, "cfg": OmegaConf.to_container(cfg),
              "actor_keys": actor_keys, "critic_keys": critic_keys, "actor_dim": Da, "critic_dim": Dc, "action_dim": A,
              "residual": residual, "expert_checkpoint": cfg.checkpoint_path}
        path = slots[save_count[0] % 2]
        save_count[0] += 1
        try:
            torch.save(sd, path)
            if tag is not None:
                torch.save(sd, os.path.join(out_dir, f"policy_{tag}.pt"))
        except Exception as e:
            print(f"[dohj] WARNING: save failed: {e}")

    wandb_run = None
    if learn and cfg.wandb_mode != "disabled":
        try:
            import wandb
            rid = os.environ.get("WANDB_RUN_ID") or f"dohj-{expert}-{cfg.run_name}".replace(".", "p")
            kw = dict(project=cfg.wandb.get("project", "ladderman"), id=rid, resume="allow", name=f"dohj-{cfg.run_name}-{expert}",
                      dir=out_dir, config=OmegaConf.to_container(cfg), tags=["dohj", "safety"])
            try:
                wandb_run = wandb.init(mode=cfg.wandb_mode, **kw)
            except Exception as e:
                print(f"[dohj] wandb {cfg.wandb_mode} failed ({e}); falling back to offline")
                wandb_run = wandb.init(mode="offline", **kw)
        except Exception as e:
            print(f"[dohj] wandb disabled: {e}")

    stats = EpisodeStats(CATEGORIES, ds.modes)
    v0 = torch.zeros(N, device=dev)
    log_f = open(os.path.join(out_dir, "metrics.jsonl" if learn else f"eval_{cfg.policy}_metrics.jsonl"), "a")
    t_start = last_log = last_save = time.time()
    upd_info, all_eps = {}, []
    deterministic = cfg.mode == "eval"
    n_eval_eps = 0

    def act(td):
        with torch.inference_mode():
            a_exp = expert_policy(td.clone())["action"].clone()
        obs, cobs = obs_of(td, actor_keys).clone(), obs_of(td, critic_keys).clone()
        if cfg.policy == "expert":
            u, logp = torch.zeros(N, A, device=dev), torch.zeros(N, device=dev)
        else:
            u, logp = algo.act(obs, deterministic=deterministic)
        a = (a_exp + u) if residual else u
        return a, obs, cobs, u, logp

    upd = upd0
    with set_exploration_type(ExplorationType.MODE):
        while True:
            buf = {k: [] for k in ["obs", "critic_obs", "u", "logp", "value", "q", "v_next", "done"]}
            for _ in range(T):
                td = renv.td
                a, obs, cobs, u, logp = act(td)
                v = algo.value(cobs)
                start = renv.ep_t == 0
                v0 = torch.where(start, v, v0)
                out = renv.step(a)
                l, l_next = out["l"].clone(), out["l_next"].clone()
                term, done = out["terminated"].clone(), out["done"].clone()
                v_next = torch.where(term, -l_next, algo.value(obs_of(out["td_next"], critic_keys).clone()))
                for k, x in zip(buf, [obs, cobs, u, logp, v, -l, v_next, done]):
                    buf[k].append(x)
                if done.any():
                    ids = done.nonzero().squeeze(-1)
                    sid = out["sample_id"][ids]
                    stats.add(ds.category[sid], ds.mode[sid], term[ids], out["ep_t"][ids], v0[ids])
                    n_eval_eps += len(ids)
            b = {k: torch.stack(v_) for k, v_ in buf.items()}
            if learn:
                upd_info = algo.update(b)
                upd += 1
            now = time.time()
            wall = wall0 + now - t_start
            if now - last_log > cfg.log_every_s:
                eps = stats.pop()
                if len(eps):
                    all_eps.append(eps)
                m = stats.metrics(eps, "ep/") if len(eps) else {}
                m.update({"update": upd, "env_steps": upd * N * T if learn else n_eval_eps, "wall_h": wall / 3600})
                m.update({f"train/{k}": v_ for k, v_ in upd_info.items()})
                print("[dohj] " + " ".join(f"{k}={v_:.4g}" if isinstance(v_, float) else f"{k}={v_}" for k, v_ in m.items()))
                sys.stdout.flush()
                log_f.write(json.dumps(m) + "\n")
                log_f.flush()
                if wandb_run is not None:
                    wandb_run.log(m, step=upd * N * T)
                last_log = now
            if learn and now - last_save > cfg.save_every_s:
                save(upd, wall, tag=f"{upd * N * T // 1_000_000:05d}M")
                last_save = now
            if learn and (upd >= total_updates or wall / 3600 > cfg.max_hours):
                break
            if not learn and n_eval_eps >= int(cfg.eval_episodes):
                break

    if learn:
        save(upd, wall0 + time.time() - t_start, tag="final")
    else:
        eps = stats.pop()
        if len(eps):
            all_eps.append(eps)
        a = np.concatenate(all_eps) if all_eps else np.zeros((0, 5))
        name = "expert" if cfg.policy == "expert" else os.path.splitext(os.path.basename(str(cfg.eval_checkpoint)))[0]
        m = stats.metrics(a)
        m.update({"policy": cfg.policy, "checkpoint": cfg.eval_checkpoint, "datasets": datasets})
        with open(os.path.join(out_dir, f"eval_{name}.json"), "w") as f:
            json.dump(m, f, indent=2)
        np.savez(os.path.join(out_dir, f"eval_{name}.npz"), episodes=a, columns=np.array(["category", "mode", "failed", "length", "v0"]),
                 categories=np.array(CATEGORIES), modes=np.array(ds.modes))
        print(f"[dohj] eval {name}: " + json.dumps(m))
    log_f.close()
    if wandb_run is not None:
        wandb_run.finish()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

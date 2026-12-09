"""Train the SafeFall safety policy on the ladder with PPO or FlashSAC. The only reward is the damage-aware one.

The ladder expert climbs and is perturbed (push / slip / push_slip). When the GRU fall predictor fires, the
safety policy takes over for 40 steps (active_adaptation/safefall/safety_env.py). Both learners consume the same
complete 40-step safety episodes.

    python scripts/safefall/train_safety.py algo_name=ppo predictor_path=<predictor.pt>
    python scripts/safefall/train_safety.py algo_name=flashsac predictor_path=<predictor.pt>
    python scripts/safefall/train_safety.py algo_name=expert predictor_path=<predictor.pt> total_env_steps=2e6
        # baseline: the expert keeps control after the detection (what happens without SafeFall)

Outputs (out_dir): latest_a.pt / latest_b.pt (resumable: the run resumes from the newer readable one; older runs
wrote latest.pt, which is also considered), policy_<k>.pt snapshots every snapshot_every_steps, metrics.jsonl.
Checkpoints are overwritten in place, alternating between the two files, so a run creates almost no new files
(the group /gscratch file quota can be full, and creating a file then fails). A failed save is logged, not fatal.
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

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.record_rollout import build_cfg  # noqa: E402

TERMS = ["r_contact", "r_joint", "r_torque", "max_contact_excess", "head_contact", "hand_contact_excess",
         "max_joint_force", "max_tau_ratio"]


class EpisodeBuffer:
    """Per-env storage of the running safety episode; emits complete [E, L, ...] episodes."""

    def __init__(self, N, L, actor_dim, critic_dim, A, dev):
        self.L = L
        self.obs = torch.zeros(N, L, actor_dim, device=dev)
        self.cobs = torch.zeros(N, L, critic_dim, device=dev)
        self.act = torch.zeros(N, L, A, device=dev)
        self.logp = torch.zeros(N, L, device=dev)
        self.val = torch.zeros(N, L, device=dev)
        self.rew = torch.zeros(N, L, device=dev)
        self.terms = {k: torch.zeros(N, L, device=dev) for k in TERMS}

    def put_pre(self, ids, k, obs, cobs, act, logp=None, val=None):
        self.obs[ids, k], self.cobs[ids, k], self.act[ids, k] = obs, cobs, act
        if logp is not None:
            self.logp[ids, k], self.val[ids, k] = logp, val

    def put_post(self, ids, k, rew, terms):
        self.rew[ids, k] = rew
        for t in TERMS:
            self.terms[t][ids, k] = terms[t]

    def take(self, ids):
        return {"obs": self.obs[ids].clone(), "critic_obs": self.cobs[ids].clone(), "action": self.act[ids].clone(),
                "logp": self.logp[ids].clone(), "value": self.val[ids].clone(), "reward": self.rew[ids].clone(),
                **{f"term/{t}": self.terms[t][ids].clone() for t in TERMS}}


def episode_metrics(eps):
    r = eps["reward"]
    m = {"episode/return": r.sum(1).mean().item(), "episode/return_p10": r.sum(1).quantile(0.1).item(),
         "episode/count": r.shape[0]}
    for t in ["r_contact", "r_joint", "r_torque"]:
        m[f"episode/{t}_sum"] = eps[f"term/{t}"].sum(1).mean().item()
    m["episode/peak_contact_excess"] = eps["term/max_contact_excess"].max(1).values.mean().item()
    m["episode/head_contact_frac"] = (eps["term/head_contact"].max(1).values > 0).float().mean().item()
    m["episode/hand_contact_excess_peak"] = eps["term/hand_contact_excess"].max(1).values.mean().item()
    m["episode/peak_joint_force"] = eps["term/max_joint_force"].max(1).values.mean().item()
    m["episode/peak_tau_ratio"] = eps["term/max_tau_ratio"].max(1).values.mean().item()
    return m


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safefall_safety", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    cfg.headless = True
    cfg.app.headless = True
    cfg = build_cfg(cfg)
    cfg.task.contact_sensor_bodies = cfg.contact_sensor_bodies
    from hydra.utils import to_absolute_path
    expert = os.path.basename(cfg.expert_dir.rstrip("/"))
    out_dir = to_absolute_path(cfg.out_dir) if cfg.out_dir else os.path.join(REPO_ROOT, "outputs/safefall_safety", expert, cfg.algo_name)
    os.makedirs(out_dir, exist_ok=True)
    predictor_path = to_absolute_path(cfg.predictor_path)
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))

    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    from active_adaptation.safefall.flashsac import EpisodeReplay, FlashSAC
    from active_adaptation.safefall.perturb import OnlinePerturber
    from active_adaptation.safefall.ppo import PPO
    from active_adaptation.safefall.predictor import FallPredictor
    from active_adaptation.safefall.safety_env import SafetyEnv
    from scripts.helpers import make_env_policy

    env, policy, _ = make_env_policy(cfg)
    expert_policy = policy.get_rollout_policy("eval")
    dev = env.base_env.device
    predictor = FallPredictor.load(predictor_path, dev)
    senv = SafetyEnv(cfg, env, expert_policy, predictor, OnlinePerturber)
    N, L, A = senv.N, senv.L, senv.A
    Da, Dc = senv.actor_dim, senv.critic_dim
    scale = senv.act_scale
    print(f"[safefall] {N} envs, actor obs {Da}, critic obs {Dc}, actions {A}, threshold {senv.threshold:.3f}, "
          f"start window {senv.cmd.reset_range}, out {out_dir}")

    algo_name = cfg.algo_name
    total_steps = int(float(cfg.total_env_steps)) // N
    if algo_name == "ppo":
        algo = PPO(cfg.ppo, Da, Dc, A, dev)
    elif algo_name == "flashsac":
        algo = FlashSAC(cfg.flashsac, Da, Dc, A, dev, total_updates=total_steps * cfg.flashsac.updates_per_step)
        replay = EpisodeReplay(cfg.flashsac.buffer_episodes, L, Da, Dc, A, dev)
    elif algo_name in ("expert", "default_pose"):
        algo = None
    else:
        raise ValueError(algo_name)

    step0, wall0 = 0, 0.0
    slots = [os.path.join(out_dir, f) for f in ("latest_a.pt", "latest_b.pt")]
    best = None
    for path in slots + [os.path.join(out_dir, "latest.pt")]:
        if algo is None or not os.path.exists(path):
            continue
        try:
            sd = torch.load(path, map_location=dev, weights_only=False)
        except Exception as e:  # e.g. a save interrupted by preemption
            print(f"[safefall] cannot read {path}: {e}")
            continue
        if best is None or sd["step"] > best[1]["step"]:
            best = (path, sd)
    if best is not None:
        latest, sd = best
        algo.load_state_dict(sd["algo"])
        step0, wall0 = sd["step"], sd.get("wall", 0.0)
        print(f"[safefall] resumed from {latest} at loop step {step0} ({step0 * N / 1e6:.0f}M env steps)")
        del sd, best
    save_count = [0]
    last_snapshot = [step0 * N]

    wandb_run = None
    if cfg.wandb_mode != "disabled":
        try:
            import wandb
            rid = os.environ.get("WANDB_RUN_ID") or f"safefall-{expert}-{algo_name}".replace(".", "p")
            kw = dict(project=cfg.wandb.get("project", "ladderman"), id=rid, resume="allow",
                      name=f"safefall-{algo_name}-{expert}", dir=out_dir,
                      config=OmegaConf.to_container(cfg), tags=["safefall", algo_name])
            try:
                wandb_run = wandb.init(mode=cfg.wandb_mode, **kw)
            except Exception as e:  # e.g. no network / key: keep the logs locally instead of losing them
                print(f"[safefall] wandb {cfg.wandb_mode} failed ({e}); falling back to offline")
                wandb_run = wandb.init(mode="offline", **kw)
            print(f"[safefall] wandb {wandb_run.settings.mode}: {getattr(wandb_run, 'url', None)}")
        except Exception as e:  # logging must not kill training
            print(f"[safefall] wandb disabled: {e}")

    def save(step, wall, tag=None):
        if algo is None:
            return
        sd = {"algo": algo.state_dict(), "step": step, "wall": wall, "algo_name": algo_name,
              "cfg": OmegaConf.to_container(cfg), "act_scale": scale, "act_lo": senv.act_lo, "act_hi": senv.act_hi,
              "actor_dim": Da, "critic_dim": Dc, "action_dim": A, "predictor_path": predictor_path}
        path = slots[save_count[0] % 2]  # alternate, so one readable checkpoint survives a failed / cut write
        save_count[0] += 1
        try:
            torch.save(sd, path)
        except Exception as e:
            print(f"[safefall] WARNING: checkpoint save to {path} failed: {e}")
            return
        if tag is not None and (tag == "final" or step * N - last_snapshot[0] >= float(cfg.snapshot_every_steps)):
            try:
                torch.save(sd, os.path.join(out_dir, f"policy_{tag}.pt"))
                last_snapshot[0] = step * N
            except Exception as e:
                print(f"[safefall] WARNING: snapshot policy_{tag}.pt failed: {e}")

    buf = EpisodeBuffer(N, L, Da, Dc, A, dev)
    pending = []         # complete episodes not consumed yet (PPO)
    recent = []          # complete episodes since the last log
    log_f = open(os.path.join(out_dir, "metrics.jsonl"), "a")
    t_start = time.time()
    last_log = last_save = t_start
    upd_info = {}
    n_updates = 0
    obs, cobs = (x.clone() for x in senv.reset())
    zero_u = torch.zeros(N, A, device=dev)

    with set_exploration_type(ExplorationType.MODE):
        for step in range(step0, total_steps):
            acted = senv.safe_mask()
            ids = acted.nonzero().squeeze(-1)
            k = senv.safe_t[ids]
            logp = val = None
            if algo_name == "ppo":
                u, logp, val = algo.act(obs, cobs)
            elif algo_name == "flashsac":
                if replay.transitions < cfg.flashsac.buffer_min_transitions and step0 == 0:
                    u = torch.rand(N, A, device=dev) * 2 - 1  # random warm-up actions, as the reference runner
                else:
                    u = algo.act(obs)
            else:
                u = zero_u
            a_env = u.clamp(-1, 1) * scale
            if algo_name == "expert":
                a_env = None
            if len(ids):
                buf.put_pre(ids, k, obs[ids], cobs[ids], u[ids], None if logp is None else logp[ids],
                            None if val is None else val[ids])
            if a_env is None:  # baseline: hand the expert's own action back
                with torch.inference_mode():
                    a_env = expert_policy(senv.td.clone())["action"].clone()
            out = senv.step(a_env)
            if len(ids):
                buf.put_post(ids, k, out["reward"][ids], {t: out["terms"][t][ids] for t in TERMS})
            done_ids = out["done"].nonzero().squeeze(-1)
            if len(done_ids):
                eps = buf.take(done_ids)
                recent.append(eps)
                if algo_name == "ppo":
                    pending.append(eps)
                elif algo_name == "flashsac":
                    replay.add(eps["obs"], eps["critic_obs"], eps["action"], eps["reward"])
                    algo.observe_episodes(eps["reward"])
            obs, cobs = out["actor_obs"].clone(), out["critic_obs"].clone()

            # updates
            if algo_name == "ppo" and sum(e["reward"].shape[0] for e in pending) >= cfg.ppo.episodes_per_update:
                batch = {kk: torch.cat([e[kk] for e in pending]) for kk in pending[0]}
                pending = []
                upd_info = algo.update(batch)
                n_updates += 1
            elif algo_name == "flashsac" and replay.transitions >= cfg.flashsac.buffer_min_transitions:
                for _ in range(cfg.flashsac.updates_per_step):
                    info = algo.update(replay)
                    upd_info.update(info)
                    n_updates += 1

            now = time.time()
            wall = wall0 + now - t_start
            if now - last_log > cfg.log_every_s and recent:
                eps = {kk: torch.cat([e[kk] for e in recent]) for kk in recent[0]}
                recent = []
                m = episode_metrics(eps)
                st = senv.stats
                tot = max(st["triggered"] + st["timeouts"] + st["missed_falls"], 1)
                m.update({"env_steps": (step + 1) * N, "safe_steps": int(eps["reward"].numel()), "updates": n_updates,
                          "wall_h": wall / 3600, "fps": (step + 1 - step0) * N / (now - t_start),
                          "trigger/triggered_frac": st["triggered"] / tot, "trigger/timeout_frac": st["timeouts"] / tot,
                          "trigger/missed_fall_frac": st["missed_falls"] / tot,
                          "trigger/before_perturb_frac": st["triggered_before_perturb"] / max(st["triggered"], 1)})
                m.update({f"train/{kk}": v for kk, v in upd_info.items()})
                if algo_name == "flashsac":
                    m["train/replay_transitions"] = replay.transitions
                print(f"[safefall {algo_name}] " + " ".join(f"{kk}={v:.4g}" if isinstance(v, float) else f"{kk}={v}" for kk, v in m.items()))
                sys.stdout.flush()
                log_f.write(json.dumps(m) + "\n")
                log_f.flush()
                if wandb_run is not None:
                    wandb_run.log(m, step=(step + 1) * N)
                last_log = now
            if now - last_save > cfg.save_every_s:
                save(step + 1, wall, tag=f"{(step + 1) * N // 1_000_000:05d}M")
                last_save = now
            if wall / 3600 > cfg.max_hours:
                print(f"[safefall] max_hours reached at env step {(step + 1) * N}")
                break
    save(step + 1, wall0 + time.time() - t_start, tag="final")
    log_f.close()
    if wandb_run is not None:
        wandb_run.finish()
    print(f"[safefall] done, saved {slots}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

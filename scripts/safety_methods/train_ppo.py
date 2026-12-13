"""Safety methods M1 / M2: continue training the ladder expert with PPO in the safety_training env.

    M1  expert rewards + the standard damage penalty (own reward group / critic head / advantage)
        python scripts/safety_methods/train_ppo.py method=m1 out_dir=<dir>
    M2  expert rewards + DOHJ-PPO Avoid advantage from a safety critic on ground_contact_margin
        python scripts/safety_methods/train_ppo.py method=m2 out_dir=<dir>
    mixing check (no learning): are damage / falling and normal-climbing transitions mixed in every batch?
        python scripts/safety_methods/train_ppo.py mode=check_mixing out_dir=<dir>

Both start from the expert checkpoint (expert_dir) and its task config (cfg.yaml) with cfg/task/eval/safety_training.yaml
on top; the advantages are mixed by active_adaptation/learning/ppo/ppo_mixed.py. Same rollout loop as
scripts/train.py (4096 envs x 32 steps per iteration). Resumes from the newest out_dir/checkpoints/checkpoint_<k>.pt
(k = fine-tuning iterations done) after a preemption; W&B resumes the same run.
"""
import json
import os
import sys
import time
from collections import OrderedDict

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.safety_methods.common import (  # noqa: E402
    abspath, add_damage_group, add_margin_obs, atomic_save, expert_task_cfg, init_wandb, latest_checkpoint,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

PRINT_KEYS = ["train/stats/episode_len", "train/stats/termination/ground_contact_timeout", "train/stats/damage/return",
              "mix/aux_share", "mix/adv_aux_std_raw", "safety/explained_var", "actor/kl", "actor/lr", "rollout_fps"]


def configure(cfg):
    cfg = expert_task_cfg(cfg)
    method = cfg.method if cfg.mode == "train" else "m1"
    if method == "m1":
        add_damage_group(cfg.task)
    elif method == "m2":
        add_margin_obs(cfg.task)
    else:
        raise ValueError(f"method must be m1 or m2, got {method}")
    if cfg.mode == "check_mixing":
        add_margin_obs(cfg.task)
    # algo: the expert's PPO settings + PPOMixed's (ppo_mixed.MixedConfig) + per-method overrides
    from active_adaptation.learning.ppo.ppo_mixed import MixedConfig
    algo = OmegaConf.merge(OmegaConf.structured(MixedConfig), {k: v for k, v in cfg.algo.items() if k not in ("_target_", "name")})
    algo = OmegaConf.merge(algo, cfg.algo_common, cfg.algo_m1 if method == "m1" else cfg.algo_m2)
    cfg.algo = algo
    return cfg, method


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_ppo", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    cfg, method = configure(cfg)
    resume = latest_checkpoint(ckpt_dir) if cfg.mode == "train" else None
    if resume is not None:
        cfg.checkpoint_path = resume
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from tensordict import TensorDict
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from scripts.helpers import EpisodeStats, make_env_policy

    env, policy, vecnorm = make_env_policy(cfg)
    base = env.base_env
    base.train()
    if resume is None and cfg.mode == "train":
        # fine-tuning starts here: ft_updates counts from 0 (the critic warmup) whatever the expert's iteration
        policy.ft_updates = 0
    start_it = policy.ft_updates if cfg.mode == "train" else 0
    total = int(cfg.max_iters) if cfg.mode == "train" else int(cfg.check_iters)
    run_name = cfg.wandb.name or (f"{method}_{cfg.run_name}" if cfg.mode == "train" else f"check_mixing_{cfg.run_name}")
    OmegaConf.save(cfg, os.path.join(out_dir, "cfg.yaml"))
    run = init_wandb(cfg, out_dir, run_name, OmegaConf.to_container(cfg))
    print(f"[safety_ppo] method={method} mode={cfg.mode} resume={resume} start_it={start_it}/{total} out={out_dir}", flush=True)

    push = base.randomizations.get("lambda_reach_push", None)
    every = push.every if push is not None else 200

    carry = env.reset()
    if cfg.random_episode_offset and start_it == 0:
        # desynchronize the push timers (they run on episode time and every env starts together); first episode only
        base.episode_length_buf[:] = torch.randint(0, every, (base.num_envs,), device=base.device)
    rollout_policy = policy.get_rollout_policy("train")
    keep_next = ("done", "terminated", "discount", "reward", "stats", "is_init") + tuple(getattr(policy, "extra_next_keys", ()))
    with torch.inference_mode():
        tmp_carry = rollout_policy(carry.clone(False))
        tmp_td, _ = env.step_and_maybe_reset(tmp_carry.clone(False))
        tmp_td["next"] = tmp_td["next"].select(*keep_next, strict=False)
    N, T, device = env.num_envs, cfg.algo.train_every, env.device
    data_buf = TensorDict({}, batch_size=[N, T], device=device)
    for key, value in tmp_td.items(include_nested=True, leaves_only=True):
        data_buf.set(key, torch.empty((N, T, *value.shape[1:]), dtype=value.dtype, device=device))
    stats_keys = [k for k in env.reward_spec.keys(True, True) if isinstance(k, tuple) and k[0] == "stats"]
    episode_stats = EpisodeStats(stats_keys, device=device)
    log_interval = (env.max_episode_length // T) + 1

    def save(it, final=False):
        sd = OrderedDict(policy=policy.state_dict(), env=env.state_dict(), vecnorm=vecnorm.state_dict(),
                         cfg=OmegaConf.to_container(cfg), ft_iter=it, wandb={"name": run.name, "id": run.id})
        path = os.path.join(ckpt_dir, "checkpoint_final.pt" if final else f"checkpoint_{it}.pt")
        atomic_save(sd, path)
        print(f"[safety_ppo] saved {path}", flush=True)

    # mixing-check buffers: per-step [N, T] episode time, pushes, clip phase
    mix_rows = []
    gc_idx = None
    if cfg.mode == "check_mixing":
        dmg_idx = policy.reward_groups.index("damage")
    env_frames, t_start = 0, time.time()
    for i in range(start_it, total):
        t0 = time.perf_counter()
        env.set_progress(i)
        ep_t = torch.empty(N, T, dtype=torch.long, device=device)
        n_push = torch.empty(N, T, dtype=torch.long, device=device)
        phase = torch.empty(N, T, device=device)
        with torch.inference_mode(), set_exploration_type(ExplorationType.RANDOM):
            for step in range(T):
                if cfg.mode == "check_mixing":
                    ep_t[:, step] = base.episode_length_buf
                    n_push[:, step] = push.num_pushes if push is not None else 0
                    cm = base.command_manager
                    phase[:, step] = cm.t.float() / cm.motion_len.float().clamp_min(1)
                carry = rollout_policy(carry)
                td, carry = env.step_and_maybe_reset(carry)
                td["next"] = td["next"].select(*keep_next, strict=False)
                data_buf[:, step] = td
            policy.critic(data_buf)
            values = data_buf["state_value"]
            data_buf["next", "state_value"] = torch.where(
                data_buf["next", "done"], values,
                torch.cat([values[:, 1:], policy.critic(carry.copy())["state_value"].unsqueeze(1)], dim=1))
            if hasattr(policy, "post_rollout"):
                policy.post_rollout(data_buf, carry)
        rollout_time = time.perf_counter() - t0
        episode_stats.add(data_buf)
        env_frames += data_buf.numel()
        info = {}
        if i % log_interval == 0 and len(episode_stats):
            for k, v in sorted(episode_stats.pop().items(True, True)):
                info["train/" + ("/".join(k) if isinstance(k, tuple) else k)] = torch.mean(v.float()).item()

        if cfg.mode == "check_mixing":
            row = mixing_row(data_buf, dmg_idx, ep_t, n_push, phase, every, cfg.algo.gamma, cfg.algo.lmbda)
            mix_rows.append(row)
            info.update({f"check/{k}": v for k, v in row.items() if np.isscalar(v)})
        else:
            t1 = time.perf_counter()
            info.update(policy.train_op(data_buf))
            info["training_time"] = time.perf_counter() - t1
        info.update(env.extra)
        info["env_frames"] = env_frames
        info["ft_iter"] = i
        info["rollout_fps"] = data_buf.numel() / rollout_time
        run.log(info, step=i)
        if i % cfg.print_interval == 0:
            s = " | ".join(f"{k}: {info[k]:.4g}" for k in PRINT_KEYS if k in info)
            el = (time.time() - t_start) / 3600
            print(f"[{method} it {i}/{total} {el:.2f}h] {s}", flush=True)
        if cfg.mode == "train" and i > start_it and (i + 1) % cfg.save_interval == 0:
            save(i + 1)
        if cfg.mode == "train" and cfg.max_hours and (time.time() - t_start) / 3600 > cfg.max_hours:
            save(i + 1)
            print(f"[safety_ppo] max_hours reached at it {i + 1}; exiting for a requeue", flush=True)
            run.finish()
            os._exit(3)

    if cfg.mode == "train":
        if total % cfg.save_interval != 0:
            save(total)
        save(total, final=True)
    else:
        summarize_mixing(mix_rows, out_dir, run)
    run.finish()
    sys.stdout.flush()
    os._exit(0)


def _reward_to_go(r, done, gamma, lam):
    """GAE with V = 0 inside the batch: the discounted, done-cut reward-to-go [N, T] (advantage proxy without a critic)."""
    N, T = r.shape
    out = torch.zeros_like(r)
    acc = torch.zeros(N, device=r.device)
    for t in reversed(range(T)):
        acc = r[:, t] + gamma * lam * acc * (~done[:, t]).float()
        out[:, t] = acc
    return out


@torch.no_grad()
def mixing_row(data, dmg_idx, ep_t, n_push, phase, every, gamma, lam):
    rew = data["next", "reward"]                     # [N, T, G]
    done = data["next", "done"][..., 0]
    dmg = rew[..., dmg_idx]
    exp = torch.cat([rew[..., :dmg_idx], rew[..., dmg_idx + 1:]], -1).sum(-1)
    dmg_pos = dmg < 0
    since_push = torch.where(n_push > 0, ep_t - n_push * every, torch.full_like(ep_t, 10 ** 6))
    post_push = since_push < 50
    on_ground = data["safety_"][..., 0] > 0
    a_dmg = _reward_to_go(dmg, done, gamma, lam)
    a_exp = _reward_to_go(exp, done, gamma, lam)
    ph_bins = torch.linspace(0, 1, 11, device=phase.device)
    hist = lambda x: torch.histc(x, bins=10, min=0, max=1).cpu().numpy().tolist()  # noqa: E731
    return {
        "damage_frac": dmg_pos.float().mean().item(),
        "post_push_frac": post_push.float().mean().item(),
        "on_ground_frac": on_ground.float().mean().item(),
        "envs_with_damage_frac": dmg_pos.any(1).float().mean().item(),
        "adv_dmg_std": a_dmg.std().item(),
        "adv_exp_std": a_exp.std().item(),
        "phase_hist_damage": hist(phase[dmg_pos]) if dmg_pos.any() else [0] * 10,
        "phase_hist_clean": hist(phase[~dmg_pos]),
        "since_push_hist_damage": torch.histc(since_push[dmg_pos & (n_push > 0)].float(), bins=8, min=0, max=every).cpu().numpy().tolist() if dmg_pos.any() else [0] * 8,
        "_unused": ph_bins.numel(),
    }


def summarize_mixing(rows, out_dir, run, warm=10):
    """Pass if, after `warm` iterations, every batch holds both populations (falling / on-the-ground transitions in
    [1%, 50%]; the damage penalty itself is non-zero on almost every transition, also while climbing normally, so it
    does not separate them) and the per-batch std of the damage reward-to-go is stable (coefficient of variation < 0.5)."""
    r = rows[warm:] if len(rows) > warm else rows
    frac = np.array([x["on_ground_frac"] for x in r])
    sd = np.array([x["adv_dmg_std"] for x in r])
    cv = float(sd.std() / (sd.mean() + 1e-12))
    ok_frac = bool((frac >= 0.01).all() and (frac <= 0.5).all())
    summary = {
        "iters": len(rows), "warm": warm,
        "on_ground_frac": {"min": float(frac.min()), "median": float(np.median(frac)), "max": float(frac.max())},
        "damage_frac_median": float(np.median([x["damage_frac"] for x in r])),
        "post_push_frac_median": float(np.median([x["post_push_frac"] for x in r])),
        "on_ground_frac_median": float(np.median([x["on_ground_frac"] for x in r])),
        "adv_dmg_std": {"min": float(sd.min()), "median": float(np.median(sd)), "max": float(sd.max()), "cv": cv},
        "adv_exp_std_cv": float(np.std([x["adv_exp_std"] for x in r]) / (np.mean([x["adv_exp_std"] for x in r]) + 1e-12)),
        "phase_hist_damage": np.sum([x["phase_hist_damage"] for x in r], 0).tolist(),
        "phase_hist_clean": np.sum([x["phase_hist_clean"] for x in r], 0).tolist(),
        "since_push_hist_damage": np.sum([x["since_push_hist_damage"] for x in r], 0).tolist(),
        "pass_frac": ok_frac, "pass_cv": cv < 0.5,
    }
    summary["pass"] = summary["pass_frac"] and summary["pass_cv"]
    with open(os.path.join(out_dir, "mixing_summary.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print("[check_mixing] " + json.dumps(summary, indent=1), flush=True)
    run.summary.update({f"check/{k}": v for k, v in summary.items() if not isinstance(v, (list, dict))})


if __name__ == "__main__":
    main()

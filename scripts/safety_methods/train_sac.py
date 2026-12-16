"""Safety methods M3 / M4: SAC safety policy + safety Q (distilled into V) in the safety_training env, every episode
reset from a state of the pre-collected expert dataset (collect_dataset.py).

    M3  reward = the standard damage penalty only
        python scripts/safety_methods/train_sac.py method=m3 dataset_dir=<dir> out_dir=<dir>
    M4  HJ avoid backup on l = -ground_contact_margin (first ground contact is terminal and absorbing)
        python scripts/safety_methods/train_sac.py method=m4 dataset_dir=<dir> out_dir=<dir>

Algorithm: active_adaptation/safety_methods/sac.py. Reset states: active_adaptation/safety_methods/reset_env.py.
Checkpoints: out_dir/latest_{a,b}.pt (alternating, resume after preemption; the replay buffer is refilled),
snapshot_<k>M.pt every `snapshot_every_steps` env steps (millions of transitions), final.pt.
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
from scripts.safety_methods.common import abspath, add_damage_group, add_margin_obs, atomic_save, expert_task_cfg, init_wandb  # noqa: E402

ACTOR_GROUPS = ["command", "policy", "object", "priv"]
NOREF_GROUPS = ["policy", "object", "priv"]


def load_latest(out_dir):
    c = [os.path.join(out_dir, f) for f in ("latest_a.pt", "latest_b.pt") if os.path.exists(os.path.join(out_dir, f))]
    best = None
    for p in c:
        try:
            sd = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:  # a torn write: use the other one
            print(f"[sac] cannot read {p}: {e}", flush=True)
            continue
        if best is None or sd["env_steps"] > best["env_steps"]:
            best = sd
    return best


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_sac", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dataset_dir = abspath(cfg.dataset_dir)
    cfg = expert_task_cfg(cfg)
    add_damage_group(cfg.task)
    if float(cfg.get("alive_weight", 0.0)) > 0:   # alive reward in the damage group: weight * step_dt every step
        cfg.task.reward.damage["survival"] = {"weight": float(cfg.alive_weight)}
    add_margin_obs(cfg.task)
    if "ladder_geometry_randomization" in cfg.task.randomization:   # the ladder comes from the dataset state
        cfg.task.randomization.ladder_geometry_randomization.enabled = False
    m = cfg.method
    assert m in ("m3", "m4"), m
    sac_cfg = OmegaConf.merge(cfg.sac, cfg.sac_m3 if m == "m3" else cfg.sac_m4)
    cfg.sac = sac_cfg
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from active_adaptation.safety_methods.data import SafetyDataset
    from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker
    from active_adaptation.safety_methods.reset_env import SafetyResetEnv, reset_candidates
    from active_adaptation.safety_methods.sac import ExpertInitActor, NorefToGroups, SafetySAC, TransitionReplay
    from scripts.helpers import make_env_policy

    env, expert_policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.train()
    dev, N = base.device, base.num_envs
    am, robot = base.action_manager, base.robot
    layout = ObsLayout.from_env(base, ACTOR_GROUPS)
    masker = RefMasker(layout, NOREF_GROUPS, dev)
    dims = {g: layout.dim(g) for g in ACTOR_GROUPS}
    obs_dim, A = masker.noref_dim, am.action_dim
    print(layout.describe(), flush=True)

    ds = SafetyDataset(dataset_dir)
    index = reset_candidates(ds, int(cfg.min_history), int(cfg.min_remaining))
    renv = SafetyResetEnv(env, ds, index, int(cfg.max_episode_steps), terminate=sac_cfg.terminate, seed=int(cfg.seed))
    print(f"[sac] {m}: {len(index)} reset states from {dataset_dir}; obs_dim {obs_dim}, action_dim {A}", flush=True)

    actor = ExpertInitActor(dims, A, init_std=0.3, clip=float(sac_cfg.action_clip))
    psd = expert_policy.state_dict()
    actor.load_expert(psd["actor"], psd["encoder_priv"])
    del expert_policy
    to_groups = NorefToGroups(masker, dims, dev)
    algo = SafetySAC(sac_cfg, actor, to_groups, obs_dim, A, dev)
    replay = TransitionReplay(int(sac_cfg.buffer_size), obs_dim, A, dev)
    dmg_idx = list(base.reward_groups.keys()).index("damage")
    alive_per_step = float(cfg.get("alive_weight", 0.0)) * (base.step_dt if base.mult_dt else 1.0)
    q_def = am.default_joint_pos[:, am.joint_ids]
    scale = am.action_scaling

    env_steps, t_prev, snap_next = 0, 0.0, float(cfg.snapshot_every_steps)
    sd = load_latest(out_dir)
    if sd is not None:
        algo.load_state_dict(sd["algo"])
        env_steps = int(sd["env_steps"])
        t_prev = float(sd.get("train_hours", 0.0))
        snap_next = float(sd.get("snap_next", snap_next))
        print(f"[sac] resumed at {env_steps} env steps ({algo.update_step} updates)", flush=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "cfg.yaml"))
    run = init_wandb(cfg, out_dir, cfg.wandb.name or f"{m}_{cfg.run_name}", OmegaConf.to_container(cfg))

    def save(path_or_slot):
        nonlocal slot
        payload = {"algo": algo.state_dict(), "env_steps": env_steps, "cfg": OmegaConf.to_container(cfg),
                   "train_hours": t_prev + (time.time() - t_start) / 3600, "snap_next": snap_next,
                   "obs_layout": layout.to_dict(), "noref_groups": NOREF_GROUPS, "actor_dims": dims,
                   "action": "hold-pose offset: a_env = (q_now - q_default) / action_scaling + y"}
        if path_or_slot is None:
            path = os.path.join(out_dir, f"latest_{slot}.pt")
            slot = "b" if slot == "a" else "a"
        else:
            path = os.path.join(out_dir, path_or_slot)
        try:
            atomic_save(payload, path)
        except Exception as e:  # never crash a long run on a transient file-system error
            print(f"[sac] save {path} failed: {e}", flush=True)

    # per-episode bookkeeping
    ep_ret = torch.zeros(N, device=dev)       # damage (reward units) summed over the episode
    v0 = torch.zeros(N, device=dev)           # V(s_0) of the episode's reset state
    ep_rows = []
    td = renv.reset_envs()
    obs = masker.noref_vector(td.get)
    v0[:] = algo.value_of(obs)
    t_start = time.time()
    slot, last_save, last_log = "a", time.time(), time.time()
    total = int(cfg.total_env_steps)
    upd_info = {}
    prof, prof_steps = {"act": 0.0, "step": 0.0, "store": 0.0, "update": 0.0}, 0
    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()
    while env_steps < total:
        t_a = tick()
        with torch.no_grad():
            y = algo.act(obs)
            hold = (robot.data.joint_pos[:, am.joint_ids] - q_def) / scale
            t_b = tick()
            out = renv.step(hold + y)
        t_c = tick()
        next_obs = masker.noref_vector(out["td_next"].get)
        rew = out["reward"][:, dmg_idx]
        l, l_next = -out["l"], -out["l_next"]
        term = out["terminated"]
        replay.add(obs, y, rew, l, l_next, term, next_obs)
        if algo.reward_norm is not None:
            algo.reward_norm.update_reward_stats(rew, term.float(), out["truncated"].float())
        env_steps += N
        ep_ret += rew
        done = out["done"]
        if done.any():
            ep_rows.append(torch.stack([term[done].float(), out["ep_t"][done].float(), ep_ret[done], v0[done],
                                        (l_next[done] < 0).float()], -1).cpu())
            ep_ret[done] = 0
        obs = masker.noref_vector(renv.td.get)
        if done.any():
            v0[done] = algo.value_of(obs[done])
        t_d = tick()
        # updates
        if replay.size >= int(sac_cfg.learning_starts):
            warm = algo.update_step < int(sac_cfg.critic_warmup_updates)
            for _ in range(int(sac_cfg.updates_per_step)):
                upd_info = algo.update(replay, train_actor=not warm)
            upd_info["critic_warmup"] = float(warm)
        t_e = tick()
        for k, dt in zip(("act", "step", "store", "update"), (t_b - t_a, t_c - t_b, t_d - t_c, t_e - t_d)):
            prof[k] += dt
        prof_steps += 1
        now = time.time()
        if now - last_log > float(cfg.log_every_s):
            last_log = now
            info = {f"sac/{k}": v for k, v in upd_info.items()}
            info.update({"env_steps": env_steps, "updates": algo.update_step, "replay_size": replay.size,
                         "fps": env_steps / max(now - t_start, 1e-6) if sd is None else None,
                         "reward_scale": algo.scale()})
            if ep_rows:
                a = torch.cat(ep_rows).numpy()
                ep_rows = []
                fell, length, ret, vv, contact = a.T
                dmg = ret - alive_per_step * length   # the damage penalty alone (the alive reward taken out)
                info.update({"episode/count": len(a), "episode/terminated_rate": float(fell.mean()),
                             "episode/ground_contact_rate": float(contact.mean()), "episode/len": float(length.mean()),
                             "episode/damage_return": float(dmg.mean()), "episode/reward_return": float(ret.mean()),
                             "episode/V0_mean": float(vv.mean())})
                if 0 < fell.sum() < len(a):
                    info["episode/V0_failed"] = float(vv[fell > 0].mean())
                    info["episode/V0_survived"] = float(vv[fell == 0].mean())
            tot = sum(prof.values()) + 1e-9
            info.update({f"time/{k}_frac": v / tot for k, v in prof.items()})
            info["time/s_per_vec_step"] = tot / max(1, prof_steps)
            info = {k: v for k, v in info.items() if v is not None}
            print("[sac] time fractions " + " ".join(f"{k}={v / tot:.2f}" for k, v in prof.items()) + f" total={tot:.1f}s", flush=True)
            prof, prof_steps = {k: 0.0 for k in prof}, 0
            run.log(info, step=env_steps)
            s = " ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in info.items()
                         if k in ("episode/terminated_rate", "episode/damage_return", "episode/V0_mean", "sac/q_mean",
                                  "sac/v_explained_var", "sac/temperature", "updates"))
            print(f"[{m} {env_steps / 1e6:.1f}M {(now - t_start) / 3600:.2f}h] {s}", flush=True)
        if now - last_save > float(cfg.save_every_s):
            last_save = now
            save(None)
        if env_steps >= snap_next:
            save(f"snapshot_{int(snap_next // 1e6)}M.pt")
            snap_next += float(cfg.snapshot_every_steps)
        if cfg.max_hours and (now - t_start) / 3600 > float(cfg.max_hours):
            save(None)
            print(f"[sac] max_hours reached at {env_steps} env steps; exiting for a requeue", flush=True)
            run.finish()
            os._exit(3)
    save(None)
    save("final.pt")
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"env_steps": env_steps, "updates": algo.update_step}, f)
    run.finish()
    os._exit(0)


if __name__ == "__main__":
    main()

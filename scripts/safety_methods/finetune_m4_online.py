"""Real-world-style online SAC finetuning of the M4 safety policy, one robot (num_envs=1), one rollout at a time.

    python scripts/safety_methods/finetune_m4_online.py eval_env=rung_removal out_dir=<dir> \
        m4_checkpoint=<m4 .pt of train_sac.py method=m4> values_dir=<dir with value_sv.pt> [finetune.learning_starts=250]

Each rollout starts at t = 0 of the reference clip (eval mode, the expert's domain randomization, the eval env's
perturbation re-armed on every reset) with the expert incl57.0_sp0.25 acting (deterministic). When the supervised MC
value (switch_value) goes from safe (V <= 0 at some s_t, t >= 1; frame 0 is the stale reset frame) to unsafe (V > 0),
M4 takes over for the rest of the rollout, exactly like eval_methods.py's expert_sv_m4, but acting stochastically
(SAC sampling; the std is reset to `reset_std` first). Only M4's transitions are stored:

    (o_noref(s_t), y_t, damage reward, l = -margin(s_t), l' = -margin(s_t+1), terminal = margin(s_t+1) > 0, o_noref(s_t+1))

The rollout ends at the first ground contact (terminal, absorbing, as in M4's HJ training: terminate=first_contact) or
at the clip end (truncated, bootstrapped). After each rollout (the robot is parked while it learns), once the buffer
holds `learning_starts` transitions, `utd` x (new M4 transitions) SAC updates run (active_adaptation/safety_methods/
sac.py SafetySAC.update: HJ avoid backup critic, actor, temperature, V distillation), starting from the checkpoint's
full algo state (actor, targets, critic, V, temperature, optimizers); the replay buffer starts empty.

Outputs (out_dir): ft_ep<k>.pt after k rollouts (save_at; the M4 checkpoint format, so eval_methods.py loads it as
m4_checkpoint), episodes.npz (one row per rollout), wandb (group m4_online, one log per rollout, step = rollout).
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.safety_methods.common import (abspath, add_damage_group, add_margin_obs, atomic_save,  # noqa: E402
                                           expert_task_cfg, init_wandb)

ACTOR_GROUPS = ["command", "policy", "object", "priv"]
EP_KEYS = ["switched", "switch_step", "m4_steps", "fell", "fall_step", "fell_after_switch", "length", "max_damage",
           "mean_damage", "v_switch", "v4_switch", "q4_switch", "event_step", "updates", "replay_size", "sim_s", "update_s",
           "critic_loss", "q_mean", "entropy", "action_std", "temperature"]


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_finetune", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    m4_path, values_dir = abspath(cfg.m4_checkpoint), abspath(cfg.values_dir)
    assert int(cfg.task.num_envs) == 1, "one robot: task.num_envs must be 1"
    cfg = expert_task_cfg(cfg)
    st = OmegaConf.load(os.path.join(REPO_ROOT, "cfg", "task", "eval", "safety_training.yaml"))
    cfg.task = OmegaConf.merge(cfg.task, {"termination": st.termination})   # ground contact + timeout only
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    ck = torch.load(m4_path, map_location="cpu", weights_only=False)
    sac_cfg = OmegaConf.merge(OmegaConf.create(ck["cfg"]["sac"]), cfg.finetune)
    assert sac_cfg.target == "hj", f"M4 checkpoint expected (target hj), got {sac_cfg.target}"
    cfg.sac = sac_cfg
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
    from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker
    from active_adaptation.safety_methods.sac import ExpertInitActor, NorefToGroups, SafetySAC, TransitionReplay
    from scripts.helpers import make_env_policy
    from scripts.safety_methods.eval_methods import load_value

    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.eval()
    dev = base.device
    robot, cmd, am = base.robot, base.command_manager, base.action_manager
    dt = float(base.step_dt)
    dmg_idx = list(base.reward_groups.keys()).index("damage")
    T = int(cmd.dataset.lengths[0].item())
    event = getattr(base, "eval_event", None)
    print(f"[ft] {cfg.eval_env}: terminations {list(base.termination_funcs.keys())}, clip {T} steps", flush=True)

    expert = policy.get_rollout_policy("eval")
    vfn, vgroups, D = load_value(os.path.join(values_dir, f"value_{cfg.switch_value}.pt"), dev)
    vm = RefMasker(ObsLayout.from_env(base, vgroups), vgroups, dev)
    assert vm.noref_dim == D, f"value_{cfg.switch_value}: input dim {D} != {vm.noref_dim}"

    layout = ObsLayout.from_env(base, ACTOR_GROUPS)
    assert ObsLayout.from_dict(ck["obs_layout"]).to_dict() == layout.to_dict(), "m4 obs layout differs from this env"
    masker = RefMasker(layout, ck["noref_groups"], dev)
    dims = {g: layout.dim(g) for g in ACTOR_GROUPS}
    obs_dim, A = masker.noref_dim, am.action_dim
    actor = ExpertInitActor(dims, A, clip=float(sac_cfg.action_clip))
    to_groups = NorefToGroups(masker, dims, dev)
    algo = SafetySAC(sac_cfg, actor, to_groups, obs_dim, A, dev)
    algo.load_state_dict(ck["algo"])
    std0 = algo.actor.log_std.exp().detach().cpu()
    if cfg.reset_std is not None:
        with torch.no_grad():
            for a in (algo.actor, algo.actor_target):
                a.log_std.fill_(math.log(float(cfg.reset_std)))
    print(f"[ft] m4 {m4_path}: {ck['env_steps'] / 1e6:.0f}M env steps, {algo.update_step} updates; action std "
          f"{std0.min():.2f}..{std0.max():.2f} -> {algo.actor.log_std.exp().mean():.2f}; sac {dict(sac_cfg)}", flush=True)
    replay = TransitionReplay(int(cfg.episodes) * T, obs_dim, A, dev)
    q_def, scale = am.default_joint_pos[:, am.joint_ids], am.action_scaling
    updates0 = algo.update_step

    ls = int(sac_cfg.learning_starts)
    run = init_wandb(cfg, out_dir, cfg.wandb.name or f"m4_online_{cfg.eval_env}_ls{ls}",
                     OmegaConf.to_container(cfg) | {"m4_checkpoint": m4_path})
    run.tags = tuple(dict.fromkeys(list(run.tags) + [cfg.eval_env, f"ls{ls}"]))
    OmegaConf.save(cfg, os.path.join(out_dir, "cfg.yaml"))

    m4_total = 0
    rows = defaultdict(list)
    save_at = sorted(int(k) for k in cfg.save_at)

    def save(k):
        c = dict(ck["cfg"])
        c["sac"] = OmegaConf.to_container(sac_cfg)
        info = {"episodes": k, "m4_transitions": m4_total, "updates": algo.update_step - updates0,
                "eval_env": cfg.eval_env, "learning_starts": ls, "utd": int(sac_cfg.utd), "reset_std": cfg.reset_std,
                "source_checkpoint": m4_path, "seed": int(cfg.seed)}
        payload = {"algo": algo.state_dict(), "env_steps": int(ck["env_steps"]) + m4_total, "cfg": c | {"finetune": info},
                   "obs_layout": ck["obs_layout"], "noref_groups": ck["noref_groups"], "actor_dims": ck["actor_dims"],
                   "action": ck["action"], "finetune": info}
        p = os.path.join(out_dir, f"ft_ep{k}.pt")
        atomic_save(payload, p)
        print(f"[ft] saved {p}", flush=True)

    t_run = time.time()
    for ep in range(1, int(cfg.episodes) + 1):
        t0 = time.time()
        r = dict(switched=0, switch_step=-1, m4_steps=0, fell=0, fall_step=-1, fell_after_switch=0, length=0,
                 v_switch=np.nan, v4_switch=np.nan, q4_switch=np.nan, event_step=-1)
        dmg = []
        armed = switched = False
        with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
            td = env.reset()
            for t in range(T - 1):
                margin = td["safety_"][:, 0].float()
                if not switched and t >= 1:   # frame 0: the reset frame (stale observations) is ignored
                    v = float(vfn(vm.noref_vector(td.get))[0])
                    if armed and v > 0:
                        switched = True
                        r.update(switched=1, switch_step=t, v_switch=v)
                    armed |= v <= 0
                if switched:
                    obs = masker.noref_vector(td.get)
                    y = algo.act(obs)                                  # stochastic SAC action
                    if r["m4_steps"] == 0:
                        r["v4_switch"] = float(algo.value_of(obs)[0])
                        qs, _ = algo.critic(obs, algo.act(obs, deterministic=True), training=False)
                        r["q4_switch"] = float(torch.minimum(qs[0], qs[1])[0])
                    action = (robot.data.joint_pos[:, am.joint_ids] - q_def) / scale + y   # hold-pose offset
                else:
                    action = expert(td.clone(False))["action"]
                td["action"] = action
                td = env.step(td)
                nxt = td["next"]
                m_next = nxt["safety_"][:, 0].float()
                rew = nxt["reward"][:, dmg_idx]
                contact = bool(m_next[0] > 0)
                if switched:
                    replay.add(obs, y, rew, -margin, -m_next, (m_next > 0), masker.noref_vector(nxt.get))
                    r["m4_steps"] += 1
                dmg.append(-float(rew[0]))
                r["length"] += 1
                if event is not None and r["event_step"] < 0 and bool(event["triggered"][0]):
                    r["event_step"] = t + 1
                if contact:
                    r.update(fell=1, fall_step=t + 1, fell_after_switch=int(switched))
                    break
                if bool(nxt["terminated"].reshape(-1)[0] | nxt["truncated"].reshape(-1)[0]):
                    break
                td = step_mdp(td)
        m4_total += r["m4_steps"]
        r["max_damage"], r["mean_damage"] = float(np.max(dmg)), float(np.mean(dmg))
        t1 = time.time()
        # ---- learn (the robot is parked)
        info = defaultdict(list)
        n_upd = 0
        if replay.size >= ls and r["m4_steps"] > 0:
            n_upd = int(sac_cfg.utd) * r["m4_steps"]
            if algo.update_step - updates0 == 0:   # the first update: also learn from what came before learning_starts
                n_upd = int(sac_cfg.utd) * replay.size
            for _ in range(n_upd):
                for k, v in algo.update(replay, train_actor=True).items():
                    info[k].append(v)
        t2 = time.time()
        upd = {k: float(np.mean(v)) for k, v in info.items()}
        r.update(updates=algo.update_step - updates0, replay_size=replay.size, sim_s=t1 - t0, update_s=t2 - t1,
                 **{k: upd.get(k, np.nan) for k in ("critic_loss", "q_mean", "entropy", "action_std", "temperature")})
        for k in EP_KEYS:
            rows[k].append(r[k])
        # ---- wandb: one log per rollout
        log = {f"episode/{k}": r[k] for k in ("switched", "m4_steps", "fell", "fell_after_switch", "length",
                                               "max_damage", "mean_damage")}
        log.update({"episode/switch_time": r["switch_step"] * dt if r["switched"] else None,
                    "episode/fall_time": r["fall_step"] * dt if r["fell"] else None,
                    "episode/m4_survival_time": r["m4_steps"] * dt if r["switched"] else None,
                    "episode/event_time": r["event_step"] * dt if r["event_step"] >= 0 else None,
                    "episode/V_mc_at_switch": r["v_switch"], "episode/V_m4_at_switch": r["v4_switch"],
                    "episode/Q_m4_at_switch": r["q4_switch"]})
        for w in (10, 25):
            sw = np.array(rows["switched"][-w:], bool)
            log[f"rolling{w}/fall_rate"] = float(np.mean(rows["fell"][-w:]))
            log[f"rolling{w}/max_damage"] = float(np.mean(rows["max_damage"][-w:]))
            if sw.any():
                log[f"rolling{w}/fall_rate_after_switch"] = float(np.array(rows["fell_after_switch"][-w:])[sw].mean())
                log[f"rolling{w}/m4_survival_time"] = float(np.array(rows["m4_steps"][-w:])[sw].mean() * dt)
        log.update({f"sac/{k}": v for k, v in upd.items()})
        log.update({"sac/updates_this_episode": n_upd, "sac/action_std_param": float(algo.actor.log_std.exp().mean()),
                    "updates": r["updates"], "replay_size": replay.size, "m4_transitions": m4_total,
                    "learning_started": float(r["updates"] > 0), "time/sim_s": r["sim_s"], "time/update_s": r["update_s"],
                    "time/total_h": (t2 - t_run) / 3600})
        run.log({k: v for k, v in log.items() if v is not None and not (isinstance(v, float) and math.isnan(v))},
                step=ep)
        if ep % int(cfg.log_every) == 0:
            print(f"[ft {cfg.eval_env} ls{ls} ep {ep}] switch {r['switch_step'] * dt if r['switched'] else '-'} "
                  f"m4 {r['m4_steps']} fell {r['fell']} (after switch {r['fell_after_switch']}) "
                  f"len {r['length']} maxdmg {r['max_damage']:.2f} | replay {replay.size} upd {n_upd} "
                  f"closs {upd.get('critic_loss', float('nan')):.3f} q {upd.get('q_mean', float('nan')):.3f} "
                  f"std {float(algo.actor.log_std.exp().mean()):.3f} | sim {r['sim_s']:.1f}s upd {r['update_s']:.1f}s",
                  flush=True)
        if ep in save_at:
            save(ep)
            np.savez(os.path.join(out_dir, "episodes.npz"), **{k: np.array(v) for k, v in rows.items()}, dt=dt)
    np.savez(os.path.join(out_dir, "episodes.npz"), **{k: np.array(v) for k, v in rows.items()}, dt=dt)
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"episodes": int(cfg.episodes), "m4_transitions": m4_total, "updates": algo.update_step - updates0,
                   "hours": (time.time() - t_run) / 3600}, f)
    print(f"[ft] done: {cfg.episodes} rollouts, {m4_total} M4 transitions, {algo.update_step - updates0} updates, "
          f"{(time.time() - t_run) / 60:.1f} min", flush=True)
    run.finish()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

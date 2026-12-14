"""Evaluate the safety methods on one eval env: `episodes` episodes per method, all methods in one parallel env.

    python scripts/safety_methods/eval_methods.py eval_env=rung_removal out_dir=<dir> \
        m1_checkpoint=<m1 checkpoint_*.pt> m2_checkpoint=<m2 checkpoint_final.pt> m4_checkpoint=<m4 latest_*.pt> \
        values_dir=<dir with value_sv.pt, value_lambda.pt>

Methods (cfg.methods; env n runs method n // episodes):
    m1, m2             PPO fine-tunes of the expert (train_ppo.py), deterministic actions
    m4                 the HJ SAC safety policy (train_sac.py method=m4) alone from the start of the clip,
                       deterministic (mean) hold-pose offset action, reference observations zeroed
    expert_sv_m4       the expert (deterministic) until the Monte-Carlo supervised value goes from safe (V <= 0) to
                       unsafe (V > 0), then m4 for the rest of the episode
    expert_lambda_m4   the same with the lambda-reachability value
    expert_sv_m1/_m2   the expert, then m1 / m2 from the MC value's alarm
    expert             (optional) the expert alone

With safety_termination=false the expert's own terminations end the episodes instead (eval_env=nominal +
safety_termination=false = the expert's training env, used for the tracking reward).
Every env starts at t = 0 of the reference clip (eval mode, as record_rollout.py) with the expert's domain
randomization and the eval env's perturbation. Episodes end like safety_training (safety_termination=true): 1 s after
the first ground contact (ground_contact_timeout), the expert's tracking terminations off; or at the clip end.
The env is never reset: an env that has ended keeps stepping, but nothing after its end is recorded.

Recorded per frame t of env n (frame t = state s_t before the action of step t; arrays [N, T], NaN / 0 after the end):
    margin           ground_contact_margin(s_t) (+1 = a non-foot link within 0.12 m of the ground)
    v_sv, v_lambda   the supervised safety values at s_t (> 0 = the expert reaches the ground from s_t)
    damage           the standard damage penalty of step t -> t+1 (cfg/task/damage/damage_penalty.yaml, the terms M1
                     was trained with), positive, in reward units (term sum x step_dt)
    damage_terms     [3] contact / joint reaction / joint torque, same units
    reward           [G] every reward group of step t -> t+1 (meta reward_groups: the expert's tracking / loco / feet /
                     debug + damage), as the env computes it (x step_dt)
    switched         methods expert_*_<target>: <target> is acting at frame t
    robot_torso_pos, ref_torso_pos   torso_link of the robot / reference (env frame; the reference on every frame)
    + robot / reference / ladder poses for the viewer (scripts/safety_methods/viser_eval.py)
Per episode: length (steps), fell (ground_contact_margin > 0 at some state s_1..s_length), fall_step (first such
state), switch_step, event_step (the perturbation's trigger frame).
Output: <out_dir>/rollouts.npz. scripts/safety_methods/summarize_eval.py makes the statistics and plots.
"""
import copy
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
from scripts.safety_methods.common import abspath, add_damage_group, add_margin_obs, expert_task_cfg  # noqa: E402

ACTOR_GROUPS = ["command", "policy", "object", "priv"]
# expert_<value>_<target>: the expert until <value> goes from safe to unsafe, then <target> for the rest of the episode
SWITCH_METHODS = {"expert_sv_m4": ("sv", "m4"), "expert_lambda_m4": ("lambda", "m4"),
                  "expert_sv_m1": ("sv", "m1"), "expert_sv_m2": ("sv", "m2")}
KNOWN = ("expert", "m1", "m2", "m4", *SWITCH_METHODS)


def load_value(path, dev):
    """value_{sv,lambda}.pt of train_values.py -> (fn(x_noref [B, D]) -> V [B], groups)."""
    from active_adaptation.lambda_reach.trainer import build_mlp
    sd = torch.load(path, map_location="cpu", weights_only=False)
    mean, std, clip = sd["x_mean"].to(dev), sd["x_std"].to(dev), float(sd["clip_x"])
    D = mean.numel()
    if sd["method"] == "lambda":
        hid = tuple(sd["cfg"]["hidden_dims"])
        nets = [build_mlp(D, hid).to(dev).eval() for _ in range(2)]
        nets[0].load_state_dict(sd["critic1"])
        nets[1].load_state_dict(sd["critic2"])
        f = lambda z: 0.5 * (nets[0](z) + nets[1](z)).squeeze(-1)  # noqa: E731  (LambdaReachTrainer.value)
    else:
        net = build_mlp(D, tuple(sd["hidden_dims"])).to(dev).eval()
        net.load_state_dict(sd["net"])
        f = lambda z: net(z).squeeze(-1)  # noqa: E731
    return (lambda x: f(((x - mean) / std).clamp(-clip, clip))), list(sd["groups"]), D


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_eval", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    methods = list(cfg.methods)
    for m in methods:
        assert m in KNOWN, f"unknown method {m} (known: {KNOWN})"
    E = int(cfg.episodes)
    ckpt = {k: abspath(cfg.get(f"{k}_checkpoint")) for k in ("m1", "m2", "m4")}
    values_dir = abspath(cfg.values_dir)
    cfg.task.num_envs = E * len(methods)
    cfg = expert_task_cfg(cfg)          # the expert's task + cfg/task/eval/<eval_env>.yaml
    if cfg.safety_termination:
        st = OmegaConf.load(os.path.join(REPO_ROOT, "cfg", "task", "eval", "safety_training.yaml"))
        cfg.task = OmegaConf.merge(cfg.task, {"termination": st.termination})
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from tensordict.nn import TensorDictSequential as Seq
    from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
    from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker
    from active_adaptation.safety_methods.sac import ExpertInitActor, NorefToGroups
    from scripts.helpers import make_env_policy
    from scripts.record_rollout import ladder_pose_physx

    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.eval()
    dev, N = base.device, base.num_envs
    robot, ladder, cmd, am = base.robot, base.ladder, base.command_manager, base.action_manager
    origins = base.scene.env_origins.clone()
    dt = float(base.step_dt)
    dmg_names = list(base.reward_groups.keys())
    dmg_idx = dmg_names.index("damage")
    dmg_group = base.reward_groups["damage"]
    print(f"[eval] {cfg.eval_env}: {N} envs = {E} x {methods}; terminations {list(base.termination_funcs.keys())}",
          flush=True)

    # ---- policies: name -> fn(td) -> env action [N, A]
    out_keys = ["action"]
    acts = {}
    expert = policy.get_rollout_policy("eval")
    acts["expert"] = lambda td: expert(td.clone(False))["action"]
    targets = {SWITCH_METHODS[m][1] for m in methods if m in SWITCH_METHODS}
    for k in ("m1", "m2"):
        if k not in methods and k not in targets:
            continue
        sd = torch.load(ckpt[k], map_location=dev, weights_only=False)["policy"]
        enc, actor = copy.deepcopy(policy.encoder_priv), copy.deepcopy(policy.actor)
        enc.load_state_dict(sd["encoder_priv"])
        actor.load_state_dict(sd["actor"])
        pol = Seq(enc, actor, selected_out_keys=out_keys + list(policy.dist_keys))
        acts[k] = (lambda p: (lambda td: p(td.clone(False))["action"]))(pol)
        print(f"[eval] {k}: {ckpt[k]}", flush=True)
    need_m4 = "m4" in methods or "m4" in targets
    layout = ObsLayout.from_env(base, ACTOR_GROUPS)
    if need_m4:
        sd = torch.load(ckpt["m4"], map_location="cpu", weights_only=False)
        assert ObsLayout.from_dict(sd["obs_layout"]).to_dict() == layout.to_dict(), "m4 obs layout differs from this env"
        masker = RefMasker(layout, sd["noref_groups"], dev)
        dims = {g: layout.dim(g) for g in ACTOR_GROUPS}
        m4 = ExpertInitActor(dims, am.action_dim, clip=float(sd["cfg"]["sac"]["action_clip"])).to(dev)
        m4.load_state_dict(sd["algo"]["actor"])
        m4.eval()
        to_groups = NorefToGroups(masker, dims, dev)
        q_def, scale = am.default_joint_pos[:, am.joint_ids], am.action_scaling

        def act_m4(td):
            y, _ = m4.sample(to_groups(masker.noref_vector(td.get)), deterministic=True)
            return (robot.data.joint_pos[:, am.joint_ids] - q_def) / scale + y   # hold-pose offset
        acts["m4"] = act_m4
        print(f"[eval] m4: {ckpt['m4']} ({sd['env_steps'] / 1e6:.0f}M env steps)", flush=True)

    # ---- supervised values (computed for every env, used to switch expert_*_m4)
    values = {}
    for v in ("sv", "lambda"):
        fn, groups, D = load_value(os.path.join(values_dir, f"value_{v}.pt"), dev)
        vm = RefMasker(ObsLayout.from_env(base, groups), groups, dev)
        assert vm.noref_dim == D, f"value_{v}: input dim {D} != {vm.noref_dim}"
        values[v] = (lambda f, m: (lambda td: f(m.noref_vector(td.get))))(fn, vm)

    method_id = torch.arange(N, device=dev) // E
    sel = {m: method_id == i for i, m in enumerate(methods)}
    switch_v = torch.full((N,), -1, dtype=torch.long, device=dev)       # index into ("sv", "lambda") or -1
    switch_to = {}                                                       # target policy -> [N] envs that switch to it
    for m, (v, tgt) in SWITCH_METHODS.items():
        if m in methods:
            switch_v[sel[m]] = ("sv", "lambda").index(v)
            switch_to[tgt] = switch_to.get(tgt, torch.zeros(N, dtype=torch.bool, device=dev)) | sel[m]

    event = getattr(base, "eval_event", None)
    slip_ladder = getattr(base, "ladder_slippery", None)
    T = int(cmd.dataset.lengths[0].item())
    keys_f = ["robot_root_pos", "robot_root_quat", "robot_joint_pos", "ref_root_pos", "ref_root_quat", "ref_joint_pos",
              "ladder_pos", "ladder_quat", "margin", "v_sv", "v_lambda", "damage", "damage_terms", "reward",
              "robot_torso_pos", "ref_torso_pos"]
    buf = {k: [] for k in keys_f + ["ladder_slippery", "switched", "valid"]}
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    length = torch.zeros(N, dtype=torch.long, device=dev)
    fall_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    switch_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    event_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    armed = torch.zeros(N, dtype=torch.bool, device=dev)                # the switch value was <= 0 at some s_t, t >= 1
    switched = torch.zeros(N, dtype=torch.bool, device=dev)
    terminated_end = torch.zeros(N, dtype=torch.bool, device=dev)
    term_keys = list(base.termination_funcs.keys())
    term_fired = torch.zeros(N, len(term_keys), dtype=torch.bool, device=dev)   # the terms that ended the episode
    torso_k = list(cmd.tracking_keypoint_names).index("torso_link")
    t0 = time.time()
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        td = env.reset()
        for t in range(T - 1):
            margin = td["safety_"][:, 0].float()
            vs, vl = values["sv"](td), values["lambda"](td)
            # switch (expert_*_m4): from safe to unsafe; frame 0 (the reset frame, stale observations) is ignored
            if t >= 1:
                v = torch.where(switch_v == 0, vs, vl)
                flip = (switch_v >= 0) & alive & armed & ~switched & (v > 0)
                switch_step[flip] = t
                switched |= flip
                armed |= (switch_v >= 0) & (v <= 0)
            action = torch.zeros(N, am.action_dim, device=dev)
            use = {}                                                     # policy -> [N] envs it acts for now
            for m in methods:
                own = "expert" if m in SWITCH_METHODS else m
                use[own] = use.get(own, torch.zeros(N, dtype=torch.bool, device=dev)) | (sel[m] & ~switched)
            for tgt, envs_ in switch_to.items():
                use[tgt] = use.get(tgt, torch.zeros(N, dtype=torch.bool, device=dev)) | (envs_ & switched)
            for k, msk in use.items():                                   # each policy runs once per step
                if msk.any():
                    action[msk] = acts[k](td)[msk]
            # state s_t
            ref = cmd.current_ref_motion
            root = cmd.root_body_idx_motion
            lp, lq = ladder_pose_physx(ladder, N)
            slippery = torch.zeros(N, dtype=torch.bool, device=dev)
            if slip_ladder is not None:
                slippery = base.ladder_render_slippery.clone()
                sp, sq = ladder_pose_physx(slip_ladder, N)
                lp[slippery], lq[slippery] = sp[slippery], sq[slippery]
            rec = {"robot_root_pos": robot.data.root_link_pos_w - origins, "robot_root_quat": robot.data.root_link_quat_w,
                   "robot_joint_pos": robot.data.joint_pos, "ref_root_pos": ref.body_pos_w[:, root],
                   "ref_root_quat": ref.body_quat_w[:, root], "ref_joint_pos": ref.joint_pos[:, cmd.asset_joint_idx_motion],
                   "ladder_pos": lp - origins[:, None], "ladder_quat": lq, "margin": margin, "v_sv": vs, "v_lambda": vl,
                   "ladder_slippery": slippery, "switched": switched.clone(), "valid": alive.clone(),
                   # torso_link (tracking keypoint) of the robot and of the reference, env frame; the reference is
                   # recorded on every frame of the clip, also after the episode end (the task-progress path)
                   "robot_torso_pos": cmd.robot_body_pos_w[:, torso_k] - origins,
                   "ref_torso_pos": cmd.ref_body_pos_w[:, torso_k] - origins}
            td["action"] = action
            td = env.step(td)
            nxt = td["next"]
            rec["damage"] = -nxt["reward"][:, dmg_idx]
            rec["reward"] = nxt["reward"]                      # [N, G] every reward group (x step_dt), dmg_names
            rec["damage_terms"] = -dmg_group.rew_buf * (dt if base.mult_dt else 1.0)
            for k, x in rec.items():
                buf[k].append(x.detach().clone().cpu())
            if event is not None:
                event_step[(event_step < 0) & event["triggered"]] = t + 1
            m_next = nxt["safety_"][:, 0]
            fall_step[alive & (fall_step < 0) & (m_next > 0)] = t + 1
            length[alive] += 1
            done = nxt["terminated"].reshape(N) | nxt["truncated"].reshape(N)
            end_now = alive & nxt["terminated"].reshape(N)
            if term_keys and end_now.any():
                flags = torch.stack([nxt["stats", "termination", k].reshape(N) > 0 for k in term_keys], -1)
                term_fired[end_now] = flags[end_now]
            terminated_end |= end_now
            alive &= ~done
            td = step_mdp(td)
            if t % 100 == 0:
                print(f"[eval] step {t}/{T - 1} alive {int(alive.sum())}/{N} switched {int(switched.sum())} "
                      f"fell {int((fall_step >= 0).sum())} ({time.time() - t0:.0f}s)", flush=True)
            if not alive.any():
                break

    arr = {k: torch.stack(v, 1).numpy() for k, v in buf.items()}   # [N, T, ...]
    valid = arr["valid"]
    for k in ("margin", "v_sv", "v_lambda", "damage"):
        arr[k] = np.where(valid, arr[k], np.nan).astype(np.float32)
    arr["damage_terms"] = np.where(valid[..., None], arr["damage_terms"], np.nan).astype(np.float32)
    arr["reward"] = np.where(valid[..., None], arr["reward"], np.nan).astype(np.float32)
    for k in keys_f:
        arr[k] = arr[k].astype(np.float32)
    ev = {}
    if event is not None:
        ev = {f"event_{k}": (v.float() if v.dtype != torch.long else v).cpu().numpy()
              for k, v in event.items() if isinstance(v, torch.Tensor)}
    per_ep = dict(method_id=method_id.cpu().numpy(), length=length.cpu().numpy(), fall_step=fall_step.cpu().numpy(),
                  fell=(fall_step >= 0).cpu().numpy(), switch_step=switch_step.cpu().numpy(),
                  terminated=terminated_end.cpu().numpy(), event_step=event_step.cpu().numpy(),
                  term_fired=term_fired.cpu().numpy(), term_keys=np.array(term_keys))
    meta = {"eval_env": cfg.eval_env, "methods": methods, "episodes_per_method": E, "seed": int(cfg.seed),
            "expert_dir": cfg.expert_dir, "expert_checkpoint": cfg.checkpoint_path, "checkpoints": ckpt,
            "values_dir": values_dir, "dt": dt, "clip_steps": T, "event_name": event["name"] if event is not None else None,
            "safety_termination": bool(cfg.safety_termination), "damage_terms": list(dmg_group.funcs.keys()),
            "reward_groups": dmg_names, "terminations": list(base.termination_funcs.keys()),
            "damage_units": "reward units: -(damage group reward) = term sum x step_dt, per step",
            "minutes": (time.time() - t0) / 60}
    out = os.path.join(out_dir, "rollouts.npz")
    np.savez_compressed(out, **arr, **per_ep, **ev, dt=np.float32(dt), joint_names=np.array(robot.joint_names),
                        ladder_names=np.array(list(ladder.cfg.rigid_objects.keys())),
                        ladder_size=np.array([c.spawn.size for c in ladder.cfg.rigid_objects.values()], np.float32),
                        methods=np.array(methods), meta=json.dumps(meta))
    fell = per_ep["fell"]
    tf = per_ep["term_fired"]
    for i, m in enumerate(methods):
        s = per_ep["method_id"] == i
        print(f"[eval] {cfg.eval_env} {m}: fell {fell[s].mean():.2f}, mean len {per_ep['length'][s].mean():.0f}, "
              f"switched {(per_ep['switch_step'][s] >= 0).mean():.2f}, "
              f"max damage {np.nanmax(arr['damage'][s], 1).mean():.2f}, mean damage {np.nanmean(arr['damage'][s], 1).mean():.3f}; "
              f"ended by " + (", ".join(f"{k} {int(tf[s, j].sum())}" for j, k in enumerate(term_keys) if tf[s, j].any()) or "-"),
              flush=True)
    print(f"[eval] saved {out} ({meta['minutes']:.1f} min)", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

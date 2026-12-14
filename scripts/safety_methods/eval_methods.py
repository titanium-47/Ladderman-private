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
    expert             (optional) the expert alone
    shield_mc          model-based shield on the expert (simdist.md, active_adaptation/safety_methods/model_shield.py):
                       every step the expert's nominal action chunk is rolled through the dynamics model; if any
                       predicted state has ground_contact_margin > 0 (FK) or V_MC(last) > 0, the first action of an MPPI
                       plan (score = min(min_k -margin, -V_MC(last))) replaces the expert's action for this step
    shield_mc_dev      the same, score - lam_dev * mean (a - a_nominal)^2
    shield_dmg         the same with score = -(sum_k gamma^k d_hat + gamma^K V_dmg(last)); fires when the nominal
                       chunk's cost exceeds the calibrated threshold (heads.pt thresholds.dmg)
    shield_dmg_dev     the same with the deviation penalty
    expert_sv_mppi_m4  the expert until the MC supervised value alarm (as expert_sv_m4), then full-control MPPI on top
                       of M4 for the rest of the episode (simdist.md "M4 SimDist model"): the dynamics model and heads
                       trained on the M4 SimDist dataset (cfg.mppi_m4), warm start = the bc head rolled through the
                       model, score = min(min_k -margin(s^_k), -V_M4(s^_K)) - lam_dev * mean (a - a_bc)^2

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
    switched         methods expert_*_m4: m4 is acting at frame t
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
SWITCH_METHODS = {"expert_sv_m4": "sv", "expert_lambda_m4": "lambda"}
SHIELD_METHODS = {"shield_mc": (0, False), "shield_mc_dev": (0, True), "shield_dmg": (1, False), "shield_dmg_dev": (1, True)}
PLANNER_METHODS = {"expert_sv_mppi_m4": "sv"}
KNOWN = ("expert", "m1", "m2", "m4", *SWITCH_METHODS, *SHIELD_METHODS, *PLANNER_METHODS)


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
    if any(m in SHIELD_METHODS for m in methods):
        ckpt["dynamics"], ckpt["heads"] = abspath(cfg.shield.dynamics), abspath(cfg.shield.heads)
    if any(m in PLANNER_METHODS for m in methods):
        ckpt["m4_dynamics"], ckpt["m4_heads"] = abspath(cfg.mppi_m4.dynamics), abspath(cfg.mppi_m4.heads)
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
    for k in ("m1", "m2"):
        if k not in methods:
            continue
        sd = torch.load(ckpt[k], map_location=dev, weights_only=False)["policy"]
        enc, actor = copy.deepcopy(policy.encoder_priv), copy.deepcopy(policy.actor)
        enc.load_state_dict(sd["encoder_priv"])
        actor.load_state_dict(sd["actor"])
        pol = Seq(enc, actor, selected_out_keys=out_keys + list(policy.dist_keys))
        acts[k] = (lambda p: (lambda td: p(td.clone(False))["action"]))(pol)
        print(f"[eval] {k}: {ckpt[k]}", flush=True)
    need_m4 = any(m == "m4" or m in SWITCH_METHODS for m in methods)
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
    for m, v in {**SWITCH_METHODS, **PLANNER_METHODS}.items():
        if m in methods:
            switch_v[sel[m]] = ("sv", "lambda").index(v)
    to_m4 = torch.zeros(N, dtype=torch.bool, device=dev)          # expert_*_m4: m4 acts after the switch
    to_mppi = torch.zeros(N, dtype=torch.bool, device=dev)        # expert_sv_mppi_m4: the planner acts after the switch
    for m in methods:
        if m in SWITCH_METHODS:
            to_m4 |= sel[m]
        if m in PLANNER_METHODS:
            to_mppi |= sel[m]

    # ---- MPPI on M4 after the alarm (expert_sv_mppi_m4)
    planner = None
    if to_mppi.any():
        from active_adaptation.safety_methods.model_shield import Dynamics as _Dyn, MPPIPlanner, StateHeads as _Heads, TorchFK as _FK
        p_dyn = _Dyn(ckpt["m4_dynamics"], dev)
        p_heads = _Heads(ckpt["m4_heads"], dev)
        planner = MPPIPlanner(p_dyn, p_heads, _FK(robot.joint_names, dev), N, dev,
                              OmegaConf.to_container(cfg.mppi_m4.mppi), seed=int(cfg.seed) + 1)
        print(f"[eval] mppi_m4: dynamics {ckpt['m4_dynamics']}, heads {ckpt['m4_heads']}, mppi {planner.c}", flush=True)

    # ---- model-based shield (shield_* methods)
    shield = None
    shielded = torch.zeros(N, dtype=torch.bool, device=dev)
    if any(m in SHIELD_METHODS for m in methods):
        from active_adaptation.safety_methods.model_shield import Dynamics, MPPIShield, StateHeads, TorchFK
        dyn = Dynamics(ckpt["dynamics"], dev)
        heads = StateHeads(ckpt["heads"], dev)
        fk = TorchFK(robot.joint_names, dev)
        mppi_cfg = OmegaConf.to_container(cfg.shield.mppi)
        shield = MPPIShield(dyn, heads, fk, N, dev, mppi_cfg, seed=int(cfg.seed))
        kind = torch.zeros(N, dtype=torch.long, device=dev)
        lam = torch.zeros(N, device=dev)
        for m, (k_, use_dev) in SHIELD_METHODS.items():
            if m in methods:
                shielded |= sel[m]
                kind[sel[m]] = k_
                lam[sel[m]] = float(shield.c["lam_dev"]) if use_dev else 0.0
        thr_val = float(cfg.shield.dmg_threshold) if cfg.shield.dmg_threshold is not None else float(heads.thresholds["dmg"])
        thresh = torch.full((N,), thr_val, device=dev)
        Kh = shield.K
        mot_idx = list(cmd.dataset.joint_names)
        a_idx_motion = [mot_idx.index(j) for j in am.joint_names]
        q_def_a, scale_a = am.default_joint_pos[:, am.joint_ids], am.action_scaling
        fs0 = int(cmd.future_steps[0])
        print(f"[eval] shield: dynamics {ckpt['dynamics']}, heads {ckpt['heads']}, dmg threshold {thr_val:.3f}, "
              f"mppi {shield.c}", flush=True)

        def future_ref_action(t_obs):
            """[N, K, A] ref_joint_pos_action_policy at frames t .. t + K - 1 (the clip end repeats)."""
            sl = cmd.dataset.get_slice(cmd.motion_ids, t_obs, steps=fs0 + torch.arange(Kh, device=dev))
            return (sl.joint_pos[..., a_idx_motion] - q_def_a[:, None]) / scale_a

    shield_nominal = torch.full((N,), float("nan"), device=dev)
    pred_next = None                       # the dynamics model's 1-step prediction of s_{t+1} (shielded envs)
    pred_err = torch.full((N, 2), float("nan"), device=dev)
    action_dev = torch.full((N,), float("nan"), device=dev)
    ctx0 = None
    acting = torch.zeros(N, dtype=torch.bool, device=dev)
    shield_steps = torch.zeros(N, dtype=torch.long, device=dev)
    ref_err = []
    event = getattr(base, "eval_event", None)
    slip_ladder = getattr(base, "ladder_slippery", None)
    T = int(cmd.dataset.lengths[0].item())
    keys_f = ["robot_root_pos", "robot_root_quat", "robot_joint_pos", "ref_root_pos", "ref_root_quat", "ref_joint_pos",
              "ladder_pos", "ladder_quat", "margin", "v_sv", "v_lambda", "damage", "damage_terms", "reward",
              "robot_torso_pos", "ref_torso_pos"]
    if shield is not None or planner is not None:
        keys_f += ["shield_nominal", "shield_pred_err", "action_dev"]
    # record_plan: the planner's predicted trajectories per step (viser_eval.py draws them): root pos / quat + joint pos
    # of s^_{t+1..t+K} for the final MPPI mean (plan_pose) and the bc chunk (bc_pose), f16, plus their scores
    rec_plan = planner is not None and bool(cfg.get("record_plan", False))
    PLAN_KEYS = ["plan_pose", "bc_pose", "plan_score", "plan_lmax", "plan_v", "bc_lmax", "bc_v"]
    if rec_plan:
        planner.record = True
        pose_cols = torch.cat([torch.arange(p_dyn.sl[k].start, p_dyn.sl[k].stop) for k in ("root_pos", "root_quat",
                                                                                           "joint_pos")]).to(dev)
    p_pred_next = None
    buf = {k: [] for k in keys_f + ["ladder_slippery", "switched", "valid"] + (PLAN_KEYS if rec_plan else [])}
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
            for m in methods:
                own = "expert" if (m in SWITCH_METHODS or m in SHIELD_METHODS or m in PLANNER_METHODS) else m
                if sel[m].any():
                    a = acts[own](td)
                    action[sel[m]] = a[sel[m]]
            if need_m4 and (switched & to_m4).any():
                a = acts["m4"](td)
                action[switched & to_m4] = a[switched & to_m4]
            # state s_t
            ref = cmd.current_ref_motion
            root = cmd.root_body_idx_motion
            lp, lq = ladder_pose_physx(ladder, N)
            slippery = torch.zeros(N, dtype=torch.bool, device=dev)
            if slip_ladder is not None:
                slippery = base.ladder_render_slippery.clone()
                sp, sq = ladder_pose_physx(slip_ladder, N)
                lp[slippery], lq[slippery] = sp[slippery], sq[slippery]
            if shield is not None or planner is not None:
                rq = robot.data.root_link_quat_w
                s_now = torch.cat([robot.data.root_link_pos_w - origins, torch.where(rq[:, :1] < 0, -rq, rq),
                                   robot.data.root_com_lin_vel_w, robot.data.root_com_ang_vel_w,
                                   robot.data.joint_pos, robot.data.joint_vel], -1)
                ctx_now = torch.cat([(lp - origins[:, None]).flatten(1), lq.flatten(1)], -1)
                if ctx0 is None:
                    ctx0 = ctx_now.clone()
                ctx_use = ctx0 if cfg.shield.ladder_context == "initial" else ctx_now
                pred_err = torch.full((N, 2), float("nan"), device=dev)
                action_dev = torch.full((N,), float("nan"), device=dev)
                acting = torch.zeros(N, dtype=torch.bool, device=dev)
                shield_nominal = torch.full((N,), float("nan"), device=dev)
            if planner is not None:
                planner.push_state(s_now)
                if p_pred_next is not None:
                    pm = p_pred_next[0]
                    e = s_now[pm] - p_pred_next[1]
                    pred_err[pm] = torch.stack([e[:, p_dyn.sl["joint_pos"]].pow(2).mean(-1).sqrt(),
                                                e[:, p_dyn.sl["root_pos"]].norm(dim=-1)], -1)
                pmask = to_mppi & switched & alive & planner.ready()
                a_pl, a_bc, bc_sc = planner.plan(ctx_use, pmask)
                if rec_plan:
                    pl = planner.last
                    plan_rec = {"plan_pose": pl["plan_pred"][..., pose_cols].half(),
                                "bc_pose": pl["bc_pred"][..., pose_cols].half(),
                                **{k: pl[k] for k in PLAN_KEYS[2:]}}
                action = torch.where(pmask[:, None], a_pl, action)
                shield_nominal = torch.where(to_mppi, bc_sc, shield_nominal)
                acting = acting | pmask
                shield_steps += pmask.long()
                if pmask.any():
                    ids = pmask.nonzero().squeeze(-1)
                    a_win = torch.cat([planner.a_prev[ids], action[ids, None]], 1)
                    p_pred_next = (pmask, p_dyn.step(planner.s_hist[ids], a_win, p_dyn.norm_ctx(ctx_use[ids])))
                else:
                    p_pred_next = None
                action_dev = torch.where(pmask, (action - a_bc).pow(2).mean(-1).sqrt(), action_dev)
                planner.push_action(action)
            if shield is not None:
                s_now = torch.cat([robot.data.root_link_pos_w - origins, torch.where(rq[:, :1] < 0, -rq, rq),
                                   robot.data.root_com_lin_vel_w, robot.data.root_com_ang_vel_w,
                                   robot.data.joint_pos, robot.data.joint_vel], -1)
                shield.push_state(s_now)
                # 1-step model error of the previous step's executed action: joint pos RMSE (rad), root pos error (m)
                if pred_next is not None:
                    pm = pred_next[0]
                    e = s_now[pm] - pred_next[1]
                    pred_err[pm] = torch.stack([e[:, dyn.sl["joint_pos"]].pow(2).mean(-1).sqrt(),
                                                e[:, dyn.sl["root_pos"]].norm(dim=-1)], -1)
                r_fut = future_ref_action(cmd.t - 1)
                if t >= 1:
                    ref_err.append(float((r_fut[:, 0] - td["ref_joint_pos_"]).abs().max()))
                a_exp = action
                nominal = r_fut + (a_exp[:, None] - r_fut[:, :1])
                # the dataset's ladder context is (almost) constant per episode (normalization std ~1e-4 .. 3e-2): a
                # moved / removed rung (rung_removal: z = -50) would be far out of distribution. "initial" = the ladder
                # as at the episode start (the model sees perturbations only through the robot's states)
                ctx = ctx_use
                mask = shielded & alive & shield.ready() & (t >= dyn.H)
                a_sh, acting_sh, nom = shield.step(ctx, nominal, kind, lam, thresh, mask)
                acting = acting | acting_sh
                shield_nominal = torch.where(shielded, nom, shield_nominal)
                action = torch.where(acting_sh[:, None], a_sh, action)
                switch_step[acting_sh & (switch_step < 0)] = t
                shield_steps += acting_sh.long()
                pm = mask.clone()
                if pm.any():
                    ids = pm.nonzero().squeeze(-1)
                    a_win = torch.cat([shield.a_prev[ids], action[ids, None]], 1)
                    pred_next = (pm, dyn.step(shield.s_hist[ids], a_win, dyn.norm_ctx(ctx[ids])))
                else:
                    pred_next = None
                action_dev = torch.where(pm, (action - a_exp).pow(2).mean(-1).sqrt(), action_dev)
                shield.push_action(action)
            rec = {"robot_root_pos": robot.data.root_link_pos_w - origins, "robot_root_quat": robot.data.root_link_quat_w,
                   "robot_joint_pos": robot.data.joint_pos, "ref_root_pos": ref.body_pos_w[:, root],
                   "ref_root_quat": ref.body_quat_w[:, root], "ref_joint_pos": ref.joint_pos[:, cmd.asset_joint_idx_motion],
                   "ladder_pos": lp - origins[:, None], "ladder_quat": lq, "margin": margin, "v_sv": vs, "v_lambda": vl,
                   "ladder_slippery": slippery, "switched": switched | acting, "valid": alive.clone(),
                   # torso_link (tracking keypoint) of the robot and of the reference, env frame; the reference is
                   # recorded on every frame of the clip, also after the episode end (the task-progress path)
                   "robot_torso_pos": cmd.robot_body_pos_w[:, torso_k] - origins,
                   "ref_torso_pos": cmd.ref_body_pos_w[:, torso_k] - origins}
            if shield is not None or planner is not None:
                rec["shield_nominal"] = shield_nominal
                rec["shield_pred_err"] = pred_err
                rec["action_dev"] = action_dev
            if rec_plan:
                rec.update(plan_rec)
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
                      f"shield acting {int(acting.sum())} "
                      f"fell {int((fall_step >= 0).sum())} ({time.time() - t0:.0f}s)", flush=True)
            if not alive.any():
                break

    arr = {k: torch.stack(v, 1).numpy() for k, v in buf.items()}   # [N, T, ...]
    valid = arr["valid"]
    has_model = shield is not None or planner is not None
    for k in ("margin", "v_sv", "v_lambda", "damage") + (("shield_nominal", "action_dev") if has_model else ()):
        arr[k] = np.where(valid, arr[k], np.nan).astype(np.float32)
    arr["damage_terms"] = np.where(valid[..., None], arr["damage_terms"], np.nan).astype(np.float32)
    if has_model:
        arr["shield_pred_err"] = np.where(valid[..., None], arr["shield_pred_err"], np.nan).astype(np.float32)
    arr["reward"] = np.where(valid[..., None], arr["reward"], np.nan).astype(np.float32)
    for k in keys_f:
        arr[k] = arr[k].astype(np.float32)
    if rec_plan:
        for k in PLAN_KEYS[2:]:
            arr[k] = arr[k].astype(np.float32)
    ev = {}
    if event is not None:
        ev = {f"event_{k}": (v.float() if v.dtype != torch.long else v).cpu().numpy()
              for k, v in event.items() if isinstance(v, torch.Tensor)}
    per_ep = dict(method_id=method_id.cpu().numpy(), length=length.cpu().numpy(), fall_step=fall_step.cpu().numpy(),
                  fell=(fall_step >= 0).cpu().numpy(), switch_step=switch_step.cpu().numpy(),
                  terminated=terminated_end.cpu().numpy(), event_step=event_step.cpu().numpy(),
                  term_fired=term_fired.cpu().numpy(), term_keys=np.array(term_keys),
                  shield_steps=shield_steps.cpu().numpy())
    meta = {"eval_env": cfg.eval_env, "methods": methods, "episodes_per_method": E, "seed": int(cfg.seed),
            "expert_dir": cfg.expert_dir, "expert_checkpoint": cfg.checkpoint_path, "checkpoints": ckpt,
            "values_dir": values_dir, "dt": dt, "clip_steps": T, "event_name": event["name"] if event is not None else None,
            "safety_termination": bool(cfg.safety_termination), "damage_terms": list(dmg_group.funcs.keys()),
            "reward_groups": dmg_names, "terminations": list(base.termination_funcs.keys()),
            "damage_units": "reward units: -(damage group reward) = term sum x step_dt, per step",
            "minutes": (time.time() - t0) / 60}
    if shield is not None:
        meta["shield"] = {"mppi": shield.c, "dmg_threshold": thr_val, "heads_thresholds": heads.thresholds,
                          "ref_chunk_max_err": max(ref_err) if ref_err else None,
                          "switched": "shield_*: the MPPI action replaced the expert's at that frame",
                          "shield_nominal": "shield_*: nominal chunk score_mc (margin shield, < 0 fires) or damage cost",
                          "shield_pred_err": "shield_*: [joint pos RMSE rad, root pos error m] of the model's 1-step "
                                             "prediction of s_t from s_{t-1} and the executed action",
                          "action_dev": "shield_*: RMS (executed action - expert action), action units",
                          "ladder_context": cfg.shield.ladder_context}
        print(f"[eval] shield: future-ref chunk vs ref_joint_pos_ obs, max abs err {meta['shield']['ref_chunk_max_err']}",
              flush=True)
    if planner is not None:
        meta["mppi_m4"] = {"mppi": planner.c, "heads_meta": {k: v for k, v in p_heads.meta.items() if k != "val"},
                           "switched": "expert_sv_mppi_m4: the planner acts from the value alarm on",
                           "shield_nominal": "expert_sv_mppi_m4: score_mc of the bc chunk",
                           "shield_pred_err": "expert_sv_mppi_m4: 1-step error of the M4 dynamics model on the executed action",
                           "action_dev": "expert_sv_mppi_m4: RMS (executed action - bc action), action units",
                           "plan_pose": "record_plan: [N, T, K, root_pos 3 + root_quat 4 + joint_pos] predicted "
                                        "s^_{t+1..t+K} of the final MPPI mean (bc_pose: of the bc chunk), env frame",
                           "plan_score": "record_plan: score_mc of the MPPI mean (plan_lmax / plan_v: max predicted "
                                         "margin, V_M4 at the horizon; bc_*: the same for the bc chunk)",
                           "ladder_context": cfg.shield.ladder_context}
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
              f"switched {(per_ep['switch_step'][s] >= 0).mean():.2f}, shield steps {per_ep['shield_steps'][s].mean():.0f}, "
              f"max damage {np.nanmax(arr['damage'][s], 1).mean():.2f}, mean damage {np.nanmean(arr['damage'][s], 1).mean():.3f}; "
              f"ended by " + (", ".join(f"{k} {int(tf[s, j].sum())}" for j, k in enumerate(term_keys) if tf[s, j].any()) or "-"),
              flush=True)
    print(f"[eval] saved {out} ({meta['minutes']:.1f} min)", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

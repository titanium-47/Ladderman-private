"""Generate a dataset of falls by perturbing a trained teacher, the SafeFall way (arXiv 2511.18509).

SafeFall collects falls by running the nominal controller under fall-inducing factors. This script
implements two of them (Table I of the paper), adapted to ladder climbing:

    push       "external force": a velocity perturbation of the torso (pelvis root),
               dv_x ~ U(push_vx), dv_y ~ U(push_vy) in the robot heading frame (+x = toward the ladder).
               Like legged_gym's push_robots, the root velocity jumps by dv, so the whole body moves with it.
    slip       "foot slip": a 1 m/s horizontal velocity perturbation, in a random direction, of the stance
               foot. A stance foot is an ankle_roll link with contact force > stance_force (on a rung or the
               ground). The foot velocity is set through the leg joints: dq = J^+ [dv; 0], a damped
               least-squares solve on the 6 leg joints with the foot's 6-D world Jacobian, so the foot gets
               dv and keeps its angular velocity. The rest of the body is unchanged. The velocity is
               re-imposed for slip_hold_steps control steps.
               The teachers' foot friction DR reaches static mu 7.2 (SafeFall's sim: U(0.3, 1.0)), so a bare
               kick is cancelled within one control step (the foot slides ~3 mm, and 0/64 rollouts fall).
               To make the foot actually slip, its friction is set to slip_friction for slip_friction_s
               after the kick and then restored.
    push_slip  both. The slip follows the push by U[0, push_slip_max_gap_s] s, at push_slip_slip_speed
               (default 1.5 m/s, a bit stronger than the 1 m/s slip-only kick).
    torque_off (not a SafeFall factor) all motor torques go to zero: the PD stiffness and damping of every joint
               are set to 0 (the actuators are PhysX implicit PD drives), so only passive joint friction /
               armature remain. Motors stay off for the rest of the rollout (torque_off_s: null) or for
               torque_off_s seconds.

Every rollout gets one mode. The perturbation time is uniform over the on-ladder part of the clip (from
the first to the last reference hand-rung contact, shrunk by window_margin_s). If no foot is in contact at
the slip time, the slip waits for the next step that has a stance foot.

Rollouts run for the whole clip with no reset, as in record_rollout.py, and use the same fall rule
(the pelvis drops fall_z_thres below the reference, or gets below ground_z_thres). A rollout counts as a
perturbation-induced failure if it falls after its first perturbation, did not fall before it, and was
not spawn-ejected. Batches of task.num_envs rollouts are run until num_failures failures are collected.
num_recoveries perturbed rollouts that did NOT fall are kept too (spread over the modes, `fell` = False),
as contrast for the viewer and as negatives for a fall predictor.
keep_all=true instead runs one batch and saves every rollout unfiltered (fell or not, spawn-ejected or not),
with the per-rollout flags fell / perturbation_failure / fell_before_perturb / spawn_ejected.
Only failures are saved, plus the success/fall counts of every mode.

Usage:
    python scripts/record_failures.py expert_dir=outputs/teachers/paper12/incl57.0_sp0.25
    python scripts/record_failures.py ... num_failures=50 task.num_envs=128 perturb.modes=[slip]
    python scripts/viser_failures.py --root outputs/safefall        # view them

Large datasets (fall predictor training, scripts/safefall/train_predictor.py):
    python scripts/record_failures.py keep_all=true num_batches=16 lite=true task.num_envs=2048 \
        out_dir=outputs/safefall_big/incl57.0_sp0.25
keep_all with num_batches > 1 writes one file per batch (failures_b000.npz, ...) and skips batches whose file
already exists, so a preempted job resumes. Each batch is seeded with seed * 1000 + batch. lite=true saves only
the robot state the predictor needs (root pose / velocity, joint pos / vel, float16) and the per-rollout labels.

Output: <out_dir>/failures.npz. It has the record_rollout.py keys plus body_pos (every link), joint_vel,
root velocities, actions, the perturbation parameters, impact_step and the per-mode statistics.
"""
import json
import os
import sys

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.record_rollout import build_cfg, ladder_pose_physx, point_box_distance  # noqa: E402

MODES = ["push", "slip", "push_slip", "torque_off", "none"]  # none = unperturbed (perturb.none_frac)
LEG_JOINTS = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


def yaw_rotate(q, v):
    """Rotate horizontal vectors v [N, 3] by the yaw of wxyz quaternions q [N, 4]."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = yaw.cos(), yaw.sin()
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


LITE_SAVE = ["robot_root_pos", "robot_root_quat", "robot_joint_pos", "robot_joint_vel", "root_lin_vel", "root_ang_vel"]
LITE_SKIP = ["ladder_pos", "ladder_quat", "eef_pos", "eef_ladder_dist", "contact_force", "action", "ref_root_quat",
             "ref_joint_pos", "robot_keypoints", "ref_keypoints", "terminations"]


class _Drop(list):
    """A list that ignores appends (buffers that lite=true does not record)."""

    def append(self, x):
        pass


def sample_push_dv(p, n, gen, dev):
    """Push velocity changes [n, 3] in the robot heading frame (x forward, y left).

    p.push_speed = [lo, hi]: |dv| ~ U[lo, hi] in a uniformly random horizontal direction.
    p.push_speed = null: dv_x ~ U(push_vx), dv_y ~ U(push_vy) independently (|dv| can be ~0).
    """
    sp = p.get("push_speed", None)
    if sp is not None:
        mag = sp[0] + torch.rand(n, generator=gen, device=dev) * (sp[1] - sp[0])
        ang = torch.rand(n, generator=gen, device=dev) * 2 * torch.pi
        return torch.stack([mag * ang.cos(), mag * ang.sin(), torch.zeros(n, device=dev)], -1)
    u = torch.rand(n, 2, generator=gen, device=dev)
    return torch.stack([p.push_vx[0] + u[:, 0] * (p.push_vx[1] - p.push_vx[0]),
                        p.push_vy[0] + u[:, 1] * (p.push_vy[1] - p.push_vy[0]), torch.zeros(n, device=dev)], -1)


class Perturber:
    """Samples and applies the SafeFall push / foot-slip perturbations for one batch of rollouts."""

    def __init__(self, cfg, base, window, gen):
        p = cfg.perturb
        self.p, self.base, self.robot = p, base, base.robot
        N, dev = base.num_envs, base.device
        self.N, self.dev = N, dev
        dt = base.step_dt
        mode_ids = torch.tensor([MODES.index(m) for m in p.modes], device=dev)
        self.mode = mode_ids[torch.randint(len(mode_ids), (N,), generator=gen, device=dev)]
        if float(p.get("none_frac", 0.0) or 0.0) > 0:  # a fraction of the rollouts is left unperturbed
            none = torch.rand(N, generator=gen, device=dev) < float(p.none_frac)
            self.mode = torch.where(none, MODES.index("none"), self.mode)
        lo, hi = window
        first = torch.randint(lo, hi + 1, (N,), generator=gen, device=dev)
        gap = (torch.rand(N, generator=gen, device=dev) * p.push_slip_max_gap_s / dt).long()
        has_push = (self.mode == MODES.index("push")) | (self.mode == MODES.index("push_slip"))
        has_slip = (self.mode == MODES.index("slip")) | (self.mode == MODES.index("push_slip"))
        self.torque_off_step = torch.where(self.mode == MODES.index("torque_off"), first, -1)
        off_s = p.get("torque_off_s", None)
        self.torque_on_step = torch.where(self.torque_off_step >= 0, self.torque_off_step + int(round(off_s / dt)), -1) \
            if off_s is not None else torch.full_like(self.torque_off_step, -1)
        self.push_step = torch.where(has_push, first, -1)
        self.slip_due = torch.where(has_slip, torch.where(has_push, first + gap, first), -1)
        self.push_dv_b = sample_push_dv(p, N, gen, dev)
        ang = torch.rand(N, generator=gen, device=dev) * 2 * torch.pi
        speed = torch.full((N,), float(p.slip_speed), device=dev)
        if p.get("push_slip_slip_speed", None) is not None:  # push_slip rollouts can use a stronger slip
            speed = torch.where(self.mode == MODES.index("push_slip"), float(p.push_slip_slip_speed), speed)
        self.slip_dv = torch.stack([ang.cos(), ang.sin(), torch.zeros(N, device=dev)], -1) * speed[:, None]
        # filled in when applied
        self.push_dv_w = torch.zeros(N, 3, device=dev)
        self.slip_step = torch.full((N,), -1, device=dev, dtype=torch.long)
        self.slip_foot = torch.full((N,), -1, device=dev, dtype=torch.long)
        self.slip_hold = torch.zeros(N, device=dev, dtype=torch.long)
        self.slip_v0 = torch.zeros(N, 3, device=dev)  # foot velocity right before the slip

        r = self.robot
        self.foot_ids = [r.body_names.index(f) for f in FEET]
        self.leg_joint_ids = [[r.joint_names.index(f"{side}_{j}_joint") for j in LEG_JOINTS]
                              for side in ("left", "right")]
        cs = base.scene["contact_forces"]
        self.contact_foot_ids = [cs.body_names.index(f) for f in FEET]
        # foot collision shapes (same shape bookkeeping as perturb_body_materials), for the low-friction window
        n_shapes = [r._physics_sim_view.create_rigid_body_view(lp).max_shapes for lp in r.root_physx_view.link_paths[0]]
        cum = np.cumsum([0] + n_shapes)
        self.foot_shape_ids = [torch.arange(cum[b], cum[b + 1]) for b in self.foot_ids]
        self.materials = r.root_physx_view.get_material_properties().clone()  # [N, S, 3] cpu, the DR values
        self.slip_friction_steps = int(round(p.slip_friction_s / dt)) if p.slip_friction is not None else 0
        self.friction_restore = torch.full((N,), -1, dtype=torch.long)  # cpu, step at which to restore
        # motors on for every env at the start of a batch (a previous batch may have switched some off)
        self._set_motors(torch.arange(N, device=dev), on=True)

    def _set_motors(self, env_ids, on: bool):
        r = self.robot
        kp = r.data.default_joint_stiffness[env_ids] if on else torch.zeros_like(r.data.default_joint_stiffness[env_ids])
        kd = r.data.default_joint_damping[env_ids] if on else torch.zeros_like(r.data.default_joint_damping[env_ids])
        r.write_joint_stiffness_to_sim(kp, env_ids=env_ids)
        r.write_joint_damping_to_sim(kd, env_ids=env_ids)

    def first_step(self):
        """Step index of each rollout's first perturbation (push if any, else torque-off, else the scheduled slip)."""
        return torch.where(self.push_step >= 0, self.push_step,
                           torch.where(self.torque_off_step >= 0, self.torque_off_step, self.slip_due))

    def apply(self, t: int, foot_force: torch.Tensor):
        """Apply the perturbations due at control step t (before env.step). foot_force: [N, 2] N."""
        r, dev = self.robot, self.dev
        off_ids = (self.torque_off_step == t).nonzero().squeeze(-1)
        if len(off_ids):
            self._set_motors(off_ids, on=False)
        on_ids = (self.torque_on_step == t).nonzero().squeeze(-1)
        if len(on_ids):
            self._set_motors(on_ids, on=True)
        push_ids = (self.push_step == t).nonzero().squeeze(-1)
        if len(push_ids):
            vel = r.data.root_com_vel_w[push_ids].clone()
            dv = yaw_rotate(r.data.root_link_quat_w[push_ids], self.push_dv_b[push_ids])
            self.push_dv_w[push_ids] = dv
            vel[:, :3] += dv
            r.write_root_com_velocity_to_sim(vel, env_ids=push_ids)

        # start a slip on rollouts that are due and have a stance foot; pick the foot with the larger force
        stance = foot_force > self.p.stance_force  # [N, 2]
        start = (self.slip_due >= 0) & (self.slip_due <= t) & (self.slip_step < 0) & stance.any(-1)
        if start.any():
            f = torch.where(stance, foot_force, torch.zeros_like(foot_force))
            self.slip_foot = torch.where(start, f.argmax(-1), self.slip_foot)
            self.slip_step = torch.where(start, torch.full_like(self.slip_step, t), self.slip_step)
            self.slip_hold = torch.where(start, torch.full_like(self.slip_hold, self.p.slip_hold_steps), self.slip_hold)
            if self.slip_friction_steps > 0:
                self._set_foot_friction(start.nonzero().squeeze(-1), low=True)
                self.friction_restore[start.cpu()] = t + self.slip_friction_steps
        restore = (self.friction_restore == t).nonzero().squeeze(-1)
        if len(restore):
            self._set_foot_friction(restore.to(self.dev), low=False)
        active = (self.slip_hold > 0).nonzero().squeeze(-1)
        if len(active):
            self._slip(active, first=self.slip_step[active] == t)
            self.slip_hold[active] -= 1

    def _set_foot_friction(self, env_ids, low: bool):
        """Set the slipping foot's static/dynamic friction to slip_friction (low) or back to its DR value."""
        mats = self.robot.root_physx_view.get_material_properties().clone()
        ids_cpu = env_ids.cpu()
        feet = self.slip_foot[env_ids].cpu()
        for side in (0, 1):
            e = ids_cpu[feet == side]
            if len(e) == 0:
                continue
            sh = self.foot_shape_ids[side]
            src = torch.full_like(self.materials[e][:, sh, :2], float(self.p.slip_friction)) if low \
                else self.materials[e][:, sh, :2]
            mats[e[:, None], sh[None], :2] = src
        self.robot.root_physx_view.set_material_properties(mats, ids_cpu)

    def _slip(self, env_ids, first):
        """Give the stance foot of env_ids a horizontal velocity change of slip_dv through its leg joints.

        On the first step the foot velocity jumps by slip_dv; on held steps it is set back to v_start + slip_dv.
        """
        r = self.robot
        J_all = r.root_physx_view.get_jacobians()  # [N, B, 6, 6 + num_dofs], world frame, floating base
        qd = r.data.joint_vel[env_ids].clone()
        for side in (0, 1):
            m = self.slip_foot[env_ids] == side
            if not m.any():
                continue
            ids, jids = env_ids[m], self.leg_joint_ids[side]
            J = J_all[ids, self.foot_ids[side]][:, :, [6 + j for j in jids]]  # [n, 6, 6]
            v_foot = r.data.body_com_lin_vel_w[ids, self.foot_ids[side]]
            f = first[m]
            self.slip_v0[ids[f]] = v_foot[f]
            target = self.slip_v0[ids] + self.slip_dv[ids]
            twist = torch.zeros(len(ids), 6, device=self.dev)
            twist[:, :2] = (target - v_foot)[:, :2]  # horizontal change only; keep vz and angular velocity
            lam = 1e-3
            dq = J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + lam * torch.eye(6, device=self.dev),
                                                        twist.unsqueeze(-1))
            qd[m.nonzero().squeeze(-1)[:, None], torch.tensor(jids, device=self.dev)[None]] += dq.squeeze(-1)
        r.write_joint_velocity_to_sim(qd, env_ids=env_ids)


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="record_failures", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    cfg.headless = True
    cfg.app.headless = True
    cfg = build_cfg(cfg)
    from hydra.utils import to_absolute_path
    expert = os.path.basename(cfg.expert_dir.rstrip("/"))
    out_dir = to_absolute_path(cfg.out_dir) if cfg.out_dir else os.path.join(REPO_ROOT, "outputs/safefall", expert)
    OmegaConf.resolve(cfg)

    app_launcher = AppLauncher(OmegaConf.to_container(cfg.app))
    simulation_app = app_launcher.app  # noqa: F841

    from scripts.helpers import make_env_policy
    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    cmd, robot, ladder = base.command_manager, base.robot, base.ladder
    N, dev, dt = base.num_envs, base.device, base.step_dt
    rollout_policy = policy.get_rollout_policy("eval")
    base.eval()

    T = int(cmd.dataset.lengths[0].item())
    origins = base.scene.env_origins.clone()
    ladder_names = list(ladder.cfg.rigid_objects.keys())
    ladder_size = np.array([c.spawn.size for c in ladder.cfg.rigid_objects.values()], dtype=np.float32)
    term_keys = list(base.termination_funcs.keys())
    contact_sensor = base.scene["contact_forces"]
    eef_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    foot_ids = [robot.body_names.index(f) for f in FEET]
    non_foot = [i for i, n in enumerate(robot.body_names) if "ankle" not in n]

    # on-ladder window from the reference hand-rung contact labels (frame k of the npz = clip step k + 1)
    oc = cmd._object_contact[: T].cpu().numpy()
    on = np.nonzero((oc > 0).any(-1))[0]
    margin = int(round(cfg.perturb.window_margin_s / dt))
    window = (int(on[0]) + margin, int(on[-1]) - margin)
    if cfg.perturb.get("window", "ladder") == "full":  # anywhere along the clip
        window = (margin, T - 2 - margin)
    print(f"[record_failures] clip {T} steps, perturbation window ({cfg.perturb.get('window', 'ladder')}): steps {window} "
          f"({window[0] * dt:.2f}-{window[1] * dt:.2f} s)")

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(cfg.seed))
    keep = {}           # key -> list of [n_fail, ...] arrays
    stats = {m: {"rollouts": 0, "valid": 0, "fell_after_perturb": 0, "fell_before_perturb": 0} for m in MODES}
    n_fail = n_rec = 0
    all_slip_dv1, all_slip_slide = [], []

    lite = bool(cfg.get("lite", False))
    per_batch = bool(cfg.keep_all) and int(cfg.get("num_batches", 1)) > 1
    n_batches = int(cfg.get("num_batches", 1)) if cfg.keep_all else cfg.max_batches
    os.makedirs(out_dir, exist_ok=True)
    for batch in range(n_batches):
        batch_path = os.path.join(out_dir, f"failures_b{batch:03d}.npz")
        if per_batch:
            if os.path.exists(batch_path):
                print(f"[record_failures] batch {batch}: {batch_path} exists, skipping")
                continue
            gen.manual_seed(int(cfg.seed) * 1000 + batch)
        pert = Perturber(cfg, base, window, gen)
        buf = {k: [] for k in [
            "robot_root_pos", "robot_root_quat", "robot_joint_pos", "robot_joint_vel", "root_lin_vel", "root_ang_vel",
            "ref_root_pos", "ref_root_quat", "ref_joint_pos", "robot_keypoints", "ref_keypoints",
            "eef_pos", "eef_ladder_dist", "ladder_pos", "ladder_quat", "contact_force", "body_pos", "foot_vel",
            "action", "terminations"]}
        if lite:
            buf.update({k: _Drop() for k in LITE_SKIP})
        with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
            td = env.reset()
            for step in range(T - 1):
                # frame index `step` of the npz is the state after env.step number `step`; the perturbation of
                # step t is applied to the state of frame t-1 (i.e. right before the action of frame t).
                foot_force = contact_sensor.data.net_forces_w[:, pert.contact_foot_ids].norm(dim=-1)
                pert.apply(step, foot_force)
                td = rollout_policy(td)
                buf["action"].append(td["action"].clone())
                td = env.step(td)
                nxt = td["next"]
                flags = torch.stack([nxt["stats", "termination", k].reshape(N) > 0 for k in term_keys], -1)
                ref, root = cmd.current_ref_motion, cmd.root_body_idx_motion
                buf["robot_root_pos"].append(robot.data.root_link_pos_w - origins)
                buf["robot_root_quat"].append(robot.data.root_link_quat_w.clone())
                buf["robot_joint_pos"].append(robot.data.joint_pos.clone())
                buf["robot_joint_vel"].append(robot.data.joint_vel.clone())
                buf["root_lin_vel"].append(robot.data.root_com_lin_vel_w.clone())
                buf["root_ang_vel"].append(robot.data.root_com_ang_vel_w.clone())
                buf["ref_root_pos"].append(ref.body_pos_w[:, root].clone())
                buf["ref_root_quat"].append(ref.body_quat_w[:, root].clone())
                buf["ref_joint_pos"].append(ref.joint_pos[:, cmd.asset_joint_idx_motion].clone())
                buf["robot_keypoints"].append(cmd.robot_body_pos_w - origins[:, None])
                buf["ref_keypoints"].append(cmd.ref_body_pos_w - origins[:, None])
                buf["body_pos"].append(robot.data.body_link_pos_w - origins[:, None])
                buf["foot_vel"].append(robot.data.body_com_lin_vel_w[:, foot_ids].clone())
                eef = cmd.contact_eef_pos_w - origins[:, None]
                buf["eef_pos"].append(eef.clone())
                lp, lq = ladder_pose_physx(ladder, N)
                lp = lp - origins[:, None]
                buf["ladder_pos"].append(lp)
                buf["ladder_quat"].append(lq)
                ls = torch.as_tensor(ladder_size, device=lp.device)
                buf["eef_ladder_dist"].append(torch.stack(
                    [point_box_distance(eef[:, i], lp, lq, ls).min(-1).values for i in range(eef.shape[1])], -1))
                buf["contact_force"].append(contact_sensor.data.net_forces_w.norm(dim=-1))
                buf["terminations"].append(flags)
                td = step_mdp(td)

        arr = {k: torch.stack(v, 1).cpu().numpy() for k, v in buf.items() if not isinstance(v, _Drop)}
        for k in arr:
            if arr[k].dtype != bool:
                arr[k] = arr[k].astype(np.float32)
        # same physical fall rule as record_rollout.py
        fell_mask = ((arr["ref_root_pos"][..., 2] - arr["robot_root_pos"][..., 2]) > cfg.fall_z_thres) | \
                    (arr["robot_root_pos"][..., 2] < cfg.ground_z_thres)
        fell = fell_mask.any(1)
        fall_step = np.where(fell, fell_mask.argmax(1), -1)
        spawn_ejected = np.linalg.norm(arr["robot_root_pos"][:, 0] - arr["ref_root_pos"][:, 0], axis=-1) > cfg.spawn_thres
        first = pert.first_step().cpu().numpy()
        # applied before the action of frame `first`, so the effect first shows in frame `first`
        fell_before = fell & ((first < 0) | (fall_step < first))  # unperturbed rollouts that fall count here too
        failure = fell & ~fell_before & ~spawn_ejected
        # ground impact: first frame after the perturbation where a non-foot link origin is below impact_z
        low = (arr["body_pos"][..., non_foot, 2] < cfg.impact_z).any(-1)  # [N, T]
        low &= np.arange(low.shape[1])[None] >= first[:, None]
        impact_step = np.where(fell & low.any(1), low.argmax(1), -1)
        mode = pert.mode.cpu().numpy()
        # slip check: horizontal foot velocity change over the slip step (frame s vs s-1; friction already acts
        # during those 4 physics substeps) and how far the foot slid horizontally in the 0.2 s after the slip
        slip_dv1 = np.full(N, np.nan, np.float32)
        slip_slide = np.full(N, np.nan, np.float32)
        ss, sf = pert.slip_step.cpu().numpy(), pert.slip_foot.cpu().numpy()
        for i in np.nonzero(ss >= 1)[0]:
            s_, f_ = ss[i], sf[i]
            e_ = min(s_ + int(round(0.2 / dt)), arr["body_pos"].shape[1] - 1)
            slip_dv1[i] = np.linalg.norm((arr["foot_vel"][i, s_, f_] - arr["foot_vel"][i, s_ - 1, f_])[:2])
            slip_slide[i] = np.linalg.norm((arr["body_pos"][i, e_, foot_ids[f_]] - arr["body_pos"][i, s_ - 1, foot_ids[f_]])[:2])
        all_slip_dv1.append(slip_dv1[~spawn_ejected])
        all_slip_slide.append(slip_slide[~spawn_ejected])
        for m_i, m in enumerate(MODES):
            sel = mode == m_i
            stats[m]["rollouts"] += int(sel.sum())
            stats[m]["valid"] += int((sel & ~spawn_ejected).sum())
            stats[m]["fell_after_perturb"] += int((sel & failure).sum())
            stats[m]["fell_before_perturb"] += int((sel & fell_before & ~spawn_ejected).sum())

        fail_idx = np.nonzero(failure)[0][: cfg.num_failures - n_fail]
        # recoveries: perturbed (slip actually applied if scheduled), no fall, not spawn-ejected; round-robin over modes
        slip_ok = (pert.slip_due.cpu().numpy() < 0) | (pert.slip_step.cpu().numpy() >= 0)
        rec = ~fell & ~spawn_ejected & slip_ok
        per_mode = [list(np.nonzero(rec & (mode == k))[0]) for k in range(len(MODES))]
        rec_idx = []
        while len(rec_idx) < cfg.num_recoveries - n_rec and any(per_mode):
            for lst in per_mode:
                if lst and len(rec_idx) < cfg.num_recoveries - n_rec:
                    rec_idx.append(lst.pop(0))
        idx = np.concatenate([fail_idx, np.array(rec_idx, dtype=np.int64)])
        if cfg.keep_all:  # no filtering: every rollout of the (single) batch, whatever its outcome
            idx = np.arange(N)
        extra = {
            "fall_step": fall_step, "impact_step": impact_step, "perturb_mode": mode,
            "torque_off_step": pert.torque_off_step.cpu().numpy(), "torque_on_step": pert.torque_on_step.cpu().numpy(),
            "push_step": pert.push_step.cpu().numpy(), "push_dv_body": pert.push_dv_b.cpu().numpy(),
            "push_dv_world": pert.push_dv_w.cpu().numpy(),
            "slip_step": pert.slip_step.cpu().numpy(), "slip_foot": pert.slip_foot.cpu().numpy(),
            "slip_dv": pert.slip_dv.cpu().numpy(), "slip_dv_one_step": slip_dv1, "slip_slide_0p2s": slip_slide,
            "final_root_err": np.linalg.norm(arr["ref_root_pos"][:, -1] - arr["robot_root_pos"][:, -1], axis=-1),
            "keypoint_err": np.linalg.norm(arr["robot_keypoints"] - arr["ref_keypoints"], axis=-1).mean(-1)
            if "robot_keypoints" in arr else np.zeros(N, np.float32),
            "batch": np.full(N, batch), "env_id": np.arange(N),
            "spawn_ejected": spawn_ejected, "fell_before_perturb": fell_before, "perturbation_failure": failure,
        }
        if lite:
            arr = {k: arr[k].astype(np.float16) for k in LITE_SAVE}
        if per_batch:
            np.savez_compressed(
                batch_path, **arr, **extra, fell=fell, dt=np.float32(dt),
                joint_names=np.array(robot.joint_names), body_names=np.array(robot.body_names),
                default_joint_pos=robot.data.default_joint_pos[0].cpu().numpy(), modes=np.array(MODES),
                summary=json.dumps({"batch": batch, "perturb": OmegaConf.to_container(cfg.perturb),
                                    "per_mode": stats, "expert": expert}))
            print(f"[record_failures] batch {batch}: {int(failure.sum())} falls of {N}, saved {batch_path}; "
                  f"stats so far {json.dumps(stats)}")
            sys.stdout.flush()
            continue
        for k, v in {**arr, **extra}.items():
            keep.setdefault(k, []).append(v[idx])
        keep.setdefault("fell", []).append(fell[idx])
        n_fail += len(fail_idx)
        n_rec += len(rec_idx)
        print(f"[record_failures] batch {batch}: {int(failure.sum())} perturbation-induced falls "
              f"of {N} rollouts (kept {len(fail_idx)}, total {n_fail}/{cfg.num_failures}; recoveries {n_rec}/{cfg.num_recoveries}); "
              f"stats so far {json.dumps(stats)}")
        if cfg.keep_all or (n_fail >= cfg.num_failures and n_rec >= cfg.num_recoveries):
            break

    if per_batch:
        print(f"[record_failures] done, {n_batches} batches in {out_dir}")
        sys.stdout.flush()
        os._exit(0)
    out = {k: np.concatenate(v, 0) for k, v in keep.items()}
    if cfg.keep_all:
        n_fail, n_rec = int(out["perturbation_failure"].sum()), int((~out["fell"]).sum())
    summary = {
        "expert": expert, "checkpoint": os.path.basename(cfg.checkpoint_path),
        "inclination_deg": float(cfg.task.command.ladder_config.inclination_deg),
        "rung_spacing": float(cfg.task.command.ladder_config.rung_spacing),
        "num_failures": int(n_fail), "num_recoveries": int(n_rec), "num_rollouts": int(sum(s["rollouts"] for s in stats.values())),
        "num_steps": int(T - 1), "perturb": OmegaConf.to_container(cfg.perturb), "window_steps": list(window),
        "per_mode": {m: {**s, "failure_rate": s["fell_after_perturb"] / max(s["valid"], 1)} for m, s in stats.items()},
        # over all (not only failed) rollouts with a slip
        "slip_dv_after_one_step_median_mps": float(np.nanmedian(np.concatenate(all_slip_dv1))),
        "slip_slide_0.2s_median_m": float(np.nanmedian(np.concatenate(all_slip_slide))),
        "slip_slide_0.2s_p90_m": float(np.nanpercentile(np.concatenate(all_slip_slide), 90)),
        "impact_found_frac": float((out["impact_step"][out["fell"]] >= 0).mean()) if n_fail else None,
        "fall_rule": {"fall_z_thres": cfg.fall_z_thres, "ground_z_thres": cfg.ground_z_thres,
                      "impact_z": cfg.impact_z},
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, cfg.out_name)
    np.savez_compressed(
        path, **out, dt=np.float32(dt),
        joint_names=np.array(robot.joint_names), body_names=np.array(robot.body_names),
        keypoint_names=np.array(cmd.tracking_keypoint_names), eef_names=np.array(eef_names),
        term_keys=np.array(term_keys), contact_body_names=np.array(contact_sensor.body_names),
        ladder_names=np.array(ladder_names), ladder_size=ladder_size, modes=np.array(MODES),
        default_joint_pos=robot.data.default_joint_pos[0].cpu().numpy(),
        summary=json.dumps(summary))
    print(json.dumps(summary, indent=2))
    print(f"Saved {path}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

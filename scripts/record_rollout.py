"""Roll out one trained teacher (expert) in Isaac Sim and save trajectories for `scripts/viser_teachers.py`.

Runs `task.num_envs` episodes in parallel, one per env. Every env starts at t=0 of the reference clip.
The usual domain randomization (masses, friction, ladder geometry noise, ...) makes the episodes differ.
Each episode runs for the whole clip with no early reset, so falls stay visible.

The training termination terms are still evaluated every step and saved as diagnostics, but they
do not end the episode. Success is judged physically:
    fell    : at some step the pelvis is more than `fall_z_thres` m below the reference pelvis
              (i.e. the robot dropped off the ladder), or the pelvis is below `ground_z_thres`
    completed: at the last step the pelvis is within `reach_thres` m of the reference end pose
               (the clip climbs up the ladder and back down to the ground)
    success  : completed and not fell
    spawn_ejected: after the first step the pelvis is already more than `spawn_thres` m from the reference.
               The robot got kicked during the first sim step. Which envs this hits depends on the seeded
               per-env randomization. It also happens with the ladder noise off, and the reference start pose
               does not overlap the ladder. It is an env artifact, not a policy failure, so
               `policy_success_rate` leaves these episodes out.

Usage:
    python scripts/record_rollout.py expert_dir=outputs/teachers/paper12/incl61.0_sp0.25
    python scripts/record_rollout.py expert_dir=... task.num_envs=64 nominal_ladder=true
    python scripts/record_rollout.py expert_dir=... task.num_envs=1 render_check=true   # Isaac reference image

Eval perturbations (cfg/task/eval/<name>.yaml, see active_adaptation/envs/mdp/eval_perturbations.py):
    python scripts/record_rollout.py expert_dir=... eval_env=shaky_rungs out_dir=outputs/eval_envs/<expert>/shaky_rungs
    The npz then also holds event_* arrays (trigger time, trigger frame, per-term details), and the summary
    has post_event_success_rate: success among the rollouts that had not fallen before the perturbation.

Output: <out_dir or expert_dir>/rollout.npz  (+ rollout_render_<step>.png and camera params when render_check=true)
"""
import glob
import json
import os
import re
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


def latest_checkpoint(expert_dir: str) -> str:
    ckpts = glob.glob(os.path.join(expert_dir, "checkpoints", "checkpoint_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {expert_dir}/checkpoints")
    final = [c for c in ckpts if c.endswith("checkpoint_final.pt")]
    if final:
        return final[0]
    return max(ckpts, key=lambda c: int(re.search(r"checkpoint_(\d+)\.pt", c).group(1)))


def build_cfg(cfg):
    """Replace the play defaults with the expert's training task/algo config."""
    from hydra.utils import to_absolute_path
    expert_dir = to_absolute_path(cfg.expert_dir)
    cfg.expert_dir = expert_dir
    train_cfg = OmegaConf.load(os.path.join(expert_dir, "cfg.yaml"))
    num_envs = cfg.task.num_envs
    cfg.task = train_cfg.task
    cfg.algo = train_cfg.algo
    cfg.task.num_envs = num_envs
    if cfg.get("checkpoint_path", None) is None:
        cfg.checkpoint_path = latest_checkpoint(expert_dir)
    if cfg.get("vecnorm_path", None) is None:
        cfg.vecnorm_path = train_cfg.get("vecnorm_path", None)
    if cfg.vecnorm_path is not None and not os.path.isabs(cfg.vecnorm_path):
        cfg.vecnorm_path = os.path.join(REPO_ROOT, cfg.vecnorm_path)
    cfg.checkpoint_path = to_absolute_path(cfg.checkpoint_path)
    if cfg.nominal_ladder and "ladder_geometry_randomization" in cfg.task.randomization:
        cfg.task.randomization.ladder_geometry_randomization.enabled = False
    if cfg.render_check:
        cfg.app.enable_cameras = True
    if cfg.get("eval_env", None):
        # eval perturbation (cfg/task/eval/<name>.yaml, `# @package task`) on top of the expert's task
        eval_cfg = OmegaConf.load(os.path.join(REPO_ROOT, "cfg", "task", "eval", f"{cfg.eval_env}.yaml"))
        cfg.task = OmegaConf.merge(cfg.task, eval_cfg)
    if cfg.get("eval_overrides", None):
        # task.* overrides on the command line are lost (cfg.task is replaced above); use e.g.
        # +eval_overrides.randomization.shaky_rungs.amplitude_range=[0,0]
        cfg.task = OmegaConf.merge(cfg.task, cfg.eval_overrides)
    return cfg


def quat_rotate_inv(q, v):
    """Rotate v by the inverse of wxyz quaternion q. q: [..., 4], v: [..., 3]."""
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def point_box_distance(p, box_pos, box_quat, box_size):
    """Distance from points p [N, 3] to every box [N, B, ...]; returns [N, B]."""
    local = quat_rotate_inv(box_quat, p[:, None, :] - box_pos)
    d = (local.abs() - 0.5 * box_size[None]).clamp_min(0.0)
    return d.norm(dim=-1)


def ladder_pose_physx(ladder, num_envs):
    """Ladder poses straight from PhysX (the ground truth, also right after a reset).

    `ladder_geometry_randomization` moves the cuboids with `root_physx_view.set_transforms`; the Isaac Lab
    `ladder.data.object_link_*_w` buffers only catch up after the next sim step.
    Returns pos [N, B, 3] and quat [N, B, 4] (wxyz).
    """
    raw = ladder.root_physx_view.get_transforms().reshape(ladder.num_objects, num_envs, 7).transpose(0, 1)
    return raw[..., :3].clone(), raw[..., [6, 3, 4, 5]].clone()  # xyzw -> wxyz


def ladder_geometry_check(env, ladder_size, ladder_names):
    """Check the recorded poses against raw PhysX and the recorded sizes against the spawned USD prims."""
    from pxr import Usd, UsdGeom
    import omni.usd

    ladder = env.ladder
    report = {}
    # 1. poses: Isaac Lab buffers (wxyz) vs raw PhysX (xyzw)
    raw_pos, raw_quat = ladder_pose_physx(ladder, env.num_envs)
    data_pos = ladder.data.object_link_pos_w
    data_quat = ladder.data.object_link_quat_w
    report["pose_pos_max_err_m"] = (raw_pos - data_pos).abs().max().item()
    report["pose_quat_max_err"] = torch.minimum((raw_quat - data_quat).abs().amax(-1),
                                                (raw_quat + data_quat).abs().amax(-1)).max().item()

    # 2. sizes: the spawned collision cube of env 0 is `<prim>/geometry/mesh`, a UsdGeom.Cube of edge
    #    `size` with a scale op (Isaac Lab spawns min(size) and scales); its extents must equal ladder_size
    #    and it must sit at the body origin with no extra rotation.
    stage = omni.usd.get_context().get_stage()
    size_err, offset_err, usd_sizes = [], [], []
    for i, cfg in enumerate(ladder.cfg.rigid_objects.values()):
        prim_path = cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
        root = stage.GetPrimAtPath(prim_path)
        mesh = stage.GetPrimAtPath(prim_path + "/geometry/mesh")
        if not mesh.IsValid():
            report["size_check"] = f"prim {prim_path}/geometry/mesh not found"
            return report
        edge = UsdGeom.Cube(mesh).GetSizeAttr().Get()
        # transform of the cube relative to the rigid-body root prim
        rel = UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * \
            UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
        m = np.array(rel).T  # column-vector convention
        scale = np.linalg.norm(m[:3, :3], axis=0)
        usd_size = edge * scale
        usd_sizes.append(usd_size.round(4).tolist())
        size_err.append(float(np.abs(usd_size - ladder_size[i]).max()))
        rot = m[:3, :3] / scale
        offset_err.append(float(max(np.abs(m[:3, 3]).max(), np.abs(rot - np.eye(3)).max())))
    report["size_max_err_m"] = max(size_err)
    report["cube_offset_or_rotation_max_err"] = max(offset_err)
    report["usd_sizes"] = usd_sizes
    return report


def camera_params(env):
    """Pose + intrinsics of the /OmniverseKit_Persp camera, used for the Isaac-vs-viser render comparison."""
    from pxr import UsdGeom
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cam = UsdGeom.Camera(stage.GetPrimAtPath("/OmniverseKit_Persp"))
    focal = cam.GetFocalLengthAttr().Get()
    h_ap = cam.GetHorizontalApertureAttr().Get()
    w, h = env.cfg.viewer.resolution
    hfov = 2 * np.arctan(h_ap / (2 * focal))
    vfov = 2 * np.arctan(np.tan(hfov / 2) * h / w)
    origin = env.scene.env_origins[0].cpu().numpy()
    return {
        "eye": list(map(float, np.asarray(env.cfg.viewer.eye))),  # env-local, same frame as the npz
        "lookat": list(map(float, np.asarray(env.cfg.viewer.lookat))),
        "env_origin": origin.tolist(),
        "vfov_rad": float(vfov),
        "hfov_rad": float(hfov),
        "resolution": [int(w), int(h)],
    }


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="record", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    cfg.headless = True
    cfg.app.headless = True
    cfg = build_cfg(cfg)
    OmegaConf.resolve(cfg)

    app_launcher = AppLauncher(OmegaConf.to_container(cfg.app))
    simulation_app = app_launcher.app  # noqa: F841

    from scripts.helpers import make_env_policy
    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    cmd = base.command_manager
    robot = base.robot
    ladder = base.ladder
    N = base.num_envs
    rollout_policy = policy.get_rollout_policy("eval")
    base.eval()

    T = int(cmd.dataset.lengths[0].item())
    origins = base.scene.env_origins.clone()  # [N, 3]
    ladder_names = list(ladder.cfg.rigid_objects.keys())
    ladder_size = np.array([c.spawn.size for c in ladder.cfg.rigid_objects.values()], dtype=np.float32)
    term_keys = list(base.termination_funcs.keys())
    eef_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    contact_sensor = base.scene["contact_forces"]  # ankle_roll + wrist links

    event = getattr(base, "eval_event", None)  # set by the eval perturbations (eval_perturbations.py)
    event_step = torch.full((N,), -1, dtype=torch.long, device=base.device)

    buf = {k: [] for k in [
        "robot_root_pos", "robot_root_quat", "robot_joint_pos",
        "ref_root_pos", "ref_root_quat", "ref_joint_pos",
        "robot_keypoints", "ref_keypoints", "eef_pos", "eef_ladder_dist", "ladder_pos", "ladder_quat",
        "contact_force", "terminations", "ladder_slippery"]}
    slip_ladder = getattr(base, "ladder_slippery", None)  # ladder_friction_drop swaps this copy in

    def record(term_flags):
        # state BEFORE the action of this step; ref = the target the policy is tracking now
        ref = cmd.current_ref_motion
        root = cmd.root_body_idx_motion
        buf["robot_root_pos"].append(robot.data.root_link_pos_w - origins)
        buf["robot_root_quat"].append(robot.data.root_link_quat_w.clone())
        buf["robot_joint_pos"].append(robot.data.joint_pos.clone())
        buf["ref_root_pos"].append(ref.body_pos_w[:, root].clone())  # motion data is env-local already
        buf["ref_root_quat"].append(ref.body_quat_w[:, root].clone())
        buf["ref_joint_pos"].append(ref.joint_pos[:, cmd.asset_joint_idx_motion].clone())
        buf["robot_keypoints"].append(cmd.robot_body_pos_w - origins[:, None])
        buf["ref_keypoints"].append(cmd.ref_body_pos_w - origins[:, None])
        eef = cmd.contact_eef_pos_w - origins[:, None]
        buf["eef_pos"].append(eef.clone())
        lp, lq = ladder_pose_physx(ladder, N)
        slippery = torch.zeros(N, dtype=torch.bool, device=lp.device)
        if slip_ladder is not None:  # record the ladder that is physically in place
            slippery = base.ladder_render_slippery.clone()
            sp, sq = ladder_pose_physx(slip_ladder, N)
            lp[slippery], lq[slippery] = sp[slippery], sq[slippery]
        buf["ladder_slippery"].append(slippery)
        lp = lp - origins[:, None]
        buf["ladder_pos"].append(lp)
        buf["ladder_quat"].append(lq)
        ls = torch.as_tensor(ladder_size, device=lp.device)
        dist = torch.stack([point_box_distance(eef[:, i], lp, lq, ls).min(-1).values for i in range(eef.shape[1])], -1)
        buf["eef_ladder_dist"].append(dist)
        buf["contact_force"].append(contact_sensor.data.net_forces_w.norm(dim=-1))  # [N, B_sensor]
        buf["terminations"].append(term_flags)

    renders = {}
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        td = env.reset()
        cam = camera_params(base) if cfg.render_check else None
        geom_report = None
        # (no record at the reset frame: the command buffers and contact forces there are still pre-reset)
        for step in range(T - 1):
            td = rollout_policy(td)
            td = env.step(td)
            nxt = td["next"]
            flags = torch.stack([nxt["stats", "termination", k].reshape(N) > 0 for k in term_keys], -1) \
                if term_keys else torch.zeros(N, 0, dtype=torch.bool, device=base.device)
            record(flags)
            frame = len(buf["robot_root_pos"]) - 1  # npz frame index of the state just recorded
            if event is not None:
                event_step[(event_step < 0) & event["triggered"]] = frame
            if cfg.render_check and frame in cfg.render_steps:
                for _ in range(3):  # let the renderer settle
                    base.render("rgb_array")
                renders[frame] = base.render("rgb_array")
            if geom_report is None:  # after the first sim step the Isaac Lab buffers are in sync with PhysX
                geom_report = ladder_geometry_check(base, ladder_size, ladder_names)
            # terminations are diagnostics only (no reset); stop only when every clip has ended
            truncated = nxt["truncated"].reshape(N)
            td = step_mdp(td)
            if truncated.all():
                break

    arr = {k: torch.stack(v, 1).float().cpu().numpy() for k, v in buf.items() if k not in ("terminations", "ladder_slippery")}
    arr["ladder_slippery"] = torch.stack(buf["ladder_slippery"], 1).cpu().numpy()  # [N, T] friction-drop ladder in place
    arr["terminations"] = torch.stack(buf["terminations"], 1).cpu().numpy()  # [N, T, K]
    ladder_moved = float(np.abs(arr["ladder_pos"] - arr["ladder_pos"][:, :1]).max())
    pelvis_z_err = arr["ref_root_pos"][..., 2] - arr["robot_root_pos"][..., 2]  # [N, T]
    fell_mask = (pelvis_z_err > cfg.fall_z_thres) | (arr["robot_root_pos"][..., 2] < cfg.ground_z_thres)
    fell = fell_mask.any(1)
    fall_step = np.where(fell, fell_mask.argmax(1), -1)
    # the clip climbs up the ladder and back down; "completed" = ended next to the reference end pose
    final_err = np.linalg.norm(arr["ref_root_pos"][:, -1] - arr["robot_root_pos"][:, -1], axis=-1)
    completed = final_err < cfg.reach_thres
    success = completed & ~fell
    spawn_ejected = np.linalg.norm(arr["robot_root_pos"][:, 0] - arr["ref_root_pos"][:, 0], axis=-1) > cfg.spawn_thres
    valid = ~spawn_ejected
    peak_height = arr["robot_root_pos"][..., 2].max(1) - arr["robot_root_pos"][:, 0, 2]
    ref_peak_height = arr["ref_root_pos"][0, :, 2].max() - arr["ref_root_pos"][0, 0, 2]
    term_any = arr["terminations"].any(1)  # [N, K] would the training termination have fired
    kp_err = np.linalg.norm(arr["robot_keypoints"] - arr["ref_keypoints"], axis=-1).mean(-1)  # [N, T]

    ev = {}
    if event is not None:
        ev = {f"event_{k}": v.float().cpu().numpy() if v.dtype != torch.long else v.cpu().numpy()
              for k, v in event.items() if isinstance(v, torch.Tensor)}
        ev["event_step"] = event_step.cpu().numpy()
    # a fall before the perturbation is not caused by it
    fell_before_event = fell & (fall_step < ev["event_step"]) if event is not None else np.zeros_like(fell)
    if event is not None:
        fell_before_event |= fell & (ev["event_step"] < 0)
    valid_event = valid & ~fell_before_event

    incl = float(cfg.task.command.ladder_config.inclination_deg)
    sp = float(cfg.task.command.ladder_config.rung_spacing)
    summary = {
        "expert": os.path.basename(cfg.expert_dir.rstrip("/")),
        "checkpoint": os.path.basename(cfg.checkpoint_path),
        "inclination_deg": incl, "rung_spacing": sp, "num_rollouts": int(N),
        "num_steps": int(arr["robot_root_pos"].shape[1]),
        "success_rate": float(success.mean()),
        "spawn_ejected_rate": float(spawn_ejected.mean()),
        "policy_success_rate": float(success[valid].mean()) if valid.any() else float("nan"), "fall_rate": float(fell.mean()), "completion_rate": float(completed.mean()),
        "mean_peak_climb_m": float(peak_height.mean()), "ref_peak_climb_m": float(ref_peak_height),
        "mean_keypoint_err_m": float(kp_err.mean()),
        "training_termination_rate": {k: float(term_any[:, i].mean()) for i, k in enumerate(term_keys)},
        # distance of each hand contact point (wrist + offset) to the nearest drawn ladder box
        "eef_ladder_dist_pct_5_25_50_m": np.percentile(arr["eef_ladder_dist"], [5, 25, 50]).round(4).tolist(),
        "eef_within_2cm_frac": float((arr["eef_ladder_dist"] < 0.02).mean()),
        "ladder_geometry_check": geom_report,
        "ladder_max_motion_during_episode_m": ladder_moved,
        "nominal_ladder": bool(cfg.nominal_ladder),
        "eval_env": cfg.get("eval_env", None) or "none",
        "seed": int(cfg.seed),
    }
    if event is not None:
        trig = ev["event_step"] >= 0
        summary.update({
            "event_name": event["name"],
            "event_triggered_rate": float(trig.mean()),
            "event_time_s_mean": float(ev["event_time"][trig].mean()) if trig.any() else float("nan"),
            "fell_before_event_rate": float(fell_before_event.mean()),
            # success among rollouts that were still up when the perturbation hit
            "post_event_success_rate": float(success[valid_event].mean()) if valid_event.any() else float("nan"),
            "post_event_num_rollouts": int(valid_event.sum()),
        })
    n_save = int(cfg.get("save_rollouts", -1))
    n_save = N if n_save < 0 else min(n_save, N)
    summary["num_saved_rollouts"] = n_save
    per_rollout = dict(fell=fell, fall_step=fall_step, spawn_ejected=spawn_ejected, completed=completed,
                       success=success, final_root_err=final_err, peak_climb=peak_height, keypoint_err=kp_err,
                       fell_before_event=fell_before_event, **ev)
    arr = {k: v[:n_save] for k, v in arr.items()}
    per_rollout = {k: v[:n_save] for k, v in per_rollout.items()}

    out_dir = cfg.get("out_dir", None) or cfg.expert_dir
    if not os.path.isabs(out_dir):
        from hydra.utils import to_absolute_path
        out_dir = to_absolute_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, cfg.out_name)
    np.savez_compressed(
        out,
        **arr,
        dt=np.float32(base.step_dt),
        joint_names=np.array(robot.joint_names),
        keypoint_names=np.array(cmd.tracking_keypoint_names),
        eef_names=np.array(eef_names),
        term_keys=np.array(term_keys),
        contact_body_names=np.array(contact_sensor.body_names),
        ladder_names=np.array(ladder_names),
        ladder_size=ladder_size,                  # [8, 3] as spawned; ladder_pos/quat [N, T, 8, 3/4] env-local
        **per_rollout,
        summary=json.dumps(summary),
        camera=json.dumps(cam) if cam else "",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")

    if renders:
        import imageio
        for step, img in renders.items():
            p = os.path.join(out_dir, f"rollout_render_{step}.png")
            imageio.imwrite(p, img)
            print(f"Saved Isaac render {p}")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

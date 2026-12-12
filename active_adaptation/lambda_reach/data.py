"""Trajectory data for the offline lambda-reachability value: features x_t, margin l_t and segments.

Source: record_failures.py datasets (full, not lite). Frame k = state after env.step k (env frame).

Features (all from the recorded robot / reference / ladder state, so no simulator is needed):
    root height, reference root height, reference - robot root position (yaw frame of the robot)
    projected gravity of the robot and of the reference root, root linear / angular velocity (body frame)
    joint positions, velocities, reference joint positions - joint positions
    keypoint errors robot - reference (16 links, robot yaw frame)
    ladder cuboid positions relative to the root (robot yaw frame), hand-ladder distances, contact forces (8 links)
These are not the policy observations (those need the simulator); the value is a function of the recorded state.

Margin: l of active_adaptation/utils/safety_margin.py (dohj.dataset.frame_margin, same defaults as the
safety_margin observation). l > 0 = failure.

Segments: as lambda_reach (data_processing.segment_by_events), every rollout is split at its event, here the first
perturbation (push or slip): pre-perturbation states only look ahead until the perturbation, which they cannot
predict. seg_end[r, t] = last frame of the segment holding frame t.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from active_adaptation.dohj.dataset import _quat_rotate_inv, frame_margin

KEYS = ["robot_root_pos", "robot_root_quat", "robot_joint_pos", "robot_joint_vel", "root_lin_vel", "root_ang_vel",
        "ref_root_pos", "ref_root_quat", "ref_joint_pos", "robot_keypoints", "ref_keypoints", "eef_ladder_dist",
        "ladder_pos", "contact_force", "body_pos"]
META = ["fell", "spawn_ejected", "perturb_mode", "push_step", "slip_step", "fall_step"]
CATEGORIES = ("nominal", "perturbed_expert_ok", "perturbed_expert_fell")


def _yaw_quat(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], -1)


def features(d: Dict[str, torch.Tensor]) -> torch.Tensor:
    """x [R, T, D] from the recorded arrays (torch, any device)."""
    q, qr = d["robot_root_quat"], d["ref_root_quat"]
    qy = _yaw_quat(q)
    g = torch.tensor([0.0, 0.0, -1.0], device=q.device).expand_as(q[..., 1:])
    root = d["robot_root_pos"]

    def yaw_frame(v):  # [..., K, 3] world -> robot yaw frame
        return _quat_rotate_inv(qy[..., None, :].expand(*v.shape[:-1], 4), v)

    parts = [
        root[..., 2:3], d["ref_root_pos"][..., 2:3],
        yaw_frame((d["ref_root_pos"] - root)[..., None, :])[..., 0, :],
        _quat_rotate_inv(q, g), _quat_rotate_inv(qr, g),
        _quat_rotate_inv(q, d["root_lin_vel"]), _quat_rotate_inv(q, d["root_ang_vel"]),
        d["robot_joint_pos"], d["robot_joint_vel"], d["ref_joint_pos"] - d["robot_joint_pos"],
        yaw_frame(d["robot_keypoints"] - d["ref_keypoints"]).flatten(-2),
        yaw_frame(d["ladder_pos"] - root[..., None, :]).flatten(-2),
        d["eef_ladder_dist"], torch.log1p(d["contact_force"]),
    ]
    return torch.cat(parts, -1)


@dataclass
class TrajData:
    x: torch.Tensor          # [R, T, D] normalized features
    l: torch.Tensor          # [R, T]
    seg_end: torch.Tensor    # [R, T] long
    first: torch.Tensor      # [R] first perturbation frame (-1 none)
    fell: torch.Tensor       # [R] bool, the recorded expert fell
    fall_frame: torch.Tensor  # [R] first frame with l > 0 (-1 none)
    mode: torch.Tensor       # [R]
    valid: torch.Tensor      # [R] bool (not spawn-ejected)
    modes: List[str]
    x_mean: torch.Tensor
    x_std: torch.Tensor

    @property
    def category(self) -> torch.Tensor:
        """[R, T] index into CATEGORIES."""
        R, T = self.l.shape
        t = torch.arange(T, device=self.l.device)[None]
        pert = (self.first[:, None] >= 0) & (t >= self.first[:, None])
        return torch.where(~pert, 0, torch.where(self.fell[:, None], 2, 1))


def load(paths: Sequence[str], device, stats=None) -> TrajData:
    """paths: failures.npz files or directories holding one. stats: (mean, std) to reuse (else computed)."""
    xs, ls, metas, modes = [], [], [], None
    for p in paths:
        f = os.path.join(p, "failures.npz") if os.path.isdir(p) else p
        a = np.load(f)
        if modes is None:
            modes = [str(m) for m in a["modes"]]
            body_names = [str(b) for b in a["body_names"]]
        d = {k: a[k] for k in KEYS}
        ls.append(frame_margin(d, body_names).astype(np.float32))
        dt = {k: torch.from_numpy(v).float().to(device) for k, v in d.items() if k != "body_pos"}
        xs.append(features(dt))
        metas.append({k: a[k] for k in META})
        del d, dt
    x = torch.cat(xs)
    l = torch.from_numpy(np.concatenate(ls)).to(device)
    m = {k: np.concatenate([mm[k] for mm in metas]) for k in META}
    R, T = l.shape
    first = np.where(m["push_step"] >= 0, m["push_step"], m["slip_step"])
    t = np.arange(T)[None]
    seg_end = np.where((first[:, None] >= 0) & (t < first[:, None]), first[:, None] - 1, T - 1)
    lnp = l.cpu().numpy()
    fall_frame = np.where((lnp > 0).any(1), (lnp > 0).argmax(1), -1)
    if stats is None:
        flat = x.reshape(-1, x.shape[-1])
        stats = (flat.mean(0), flat.std(0).clamp_min(1e-3))
    x = (x - stats[0]) / stats[1]
    tt = lambda v, dt=torch.long: torch.from_numpy(np.asarray(v)).to(device=device, dtype=dt)  # noqa: E731
    return TrajData(x=x, l=l, seg_end=tt(seg_end), first=tt(first), fell=tt(m["fell"], torch.bool),
                    fall_frame=tt(fall_frame), mode=tt(m["perturb_mode"]), valid=tt(~m["spawn_ejected"], torch.bool),
                    modes=modes, x_mean=stats[0], x_std=stats[1])


def future_max(l: torch.Tensor, seg_end: torch.Tensor) -> torch.Tensor:
    """Monte-Carlo reachability value V_mc[r, t] = max_{t <= tau <= seg_end[r, t]} l[r, tau] (lambda_reach's
    sample_safety_value)."""
    R, T = l.shape
    out = torch.empty_like(l)
    run = torch.full((R,), -float("inf"), device=l.device)
    for t in reversed(range(T)):
        # a segment ends at t if seg_end[:, t] == t: restart the running max there
        run = torch.where(seg_end[:, t] == t, l[:, t], torch.maximum(run, l[:, t]))
        out[:, t] = run
    return out

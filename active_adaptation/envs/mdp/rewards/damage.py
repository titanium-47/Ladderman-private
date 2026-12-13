"""SafeFall-style damage penalties: weighted contact forces, joint reaction forces and joint torques.

Each term is calibrated on rollouts of a nominal policy (``scripts/calibrate_damage.py`` on branch ``worktree-damage-penalty``). The
calibration is a ``.npz`` of numpy arrays, one entry per body / joint:

    contact_names, contact_mean, contact_std, contact_norm      |F_contact| per contact part
    torque_names,  torque_mean,  torque_std,  torque_norm       |tau| per joint
    reaction_names, reaction_mean, reaction_std, reaction_norm  |F_joint reaction| per child body

Every signal is sampled at each physics substep. Per substep and per item i, the penalty is

    w_i * relu(x_i - (mean_i + k * std_i)) / norm_i

summed over items and averaged over the substeps of the policy step. ``norm`` is the calibration mean,
floored (see the calibration script) so that parts that never touch anything in nominal rollouts
(e.g. the head) do not divide by zero. All three terms use k = 2 by default (``threshold_std: null``
turns the threshold off).

The head is not a separate rigid body: ``merge_fixed_joints=True`` folds ``head_link`` into
``torso_link``. A ``torso_link`` contact force counts as a head contact when a point of the head
mesh is within ``head_margin`` of the ground plane or a ladder box; otherwise it counts as torso.
"""
import os
import re
from typing import Dict, List, Optional

import numpy as np
import torch

from active_adaptation.envs.mdp.base import Reward

ASSET_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "assets")
HEAD_MESH = os.path.join(ASSET_DIR, "g1", "meshes", "head_link.STL")
HEAD_OFFSET_IN_TORSO = (0.0039635, 0.0, -0.044)  # fixed joint torso_link -> head_link in the URDF
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

# contact weights per part (first match wins). feet = 0: landing on the feet is what we want.
DEFAULT_CONTACT_WEIGHTS = {
    "head": 10.0,
    ".*_wrist_yaw_link": 10.0,      # hand (rubber hand merged in)
    ".*_ankle_.*_link": 0.0,        # feet
    ".*_knee_link": 1.0,            # shanks
    ".*_shoulder_.*_link": 1.0,     # shoulders / upper arms
    "torso_link": 1.0,
    ".*_hip_.*_link": 1.0,          # thighs
    ".*_elbow_link": 1.0,
    "pelvis": 1.0,                  # not specified by the request; treated like torso
    ".*_wrist_(roll|pitch)_link": 1.0,  # wrist / forearm links, not specified; treated like elbows
    ".*": 1.0,
}


def _load_binary_stl(path: str) -> np.ndarray:
    b = open(path, "rb").read()
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(b[84:84 + 50 * n], dt)["v"].reshape(-1, 3)


def head_points_in_torso(num_points: int = 256, seed: int = 0) -> np.ndarray:
    """Points on the head mesh in the torso_link frame (farthest-point subsampled)."""
    v = np.unique(_load_binary_stl(HEAD_MESH).round(4), axis=0) + np.asarray(HEAD_OFFSET_IN_TORSO)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(v)))]
    d = np.linalg.norm(v - v[idx[0]], axis=1)
    for _ in range(num_points - 1):
        idx.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(v - v[idx[-1]], axis=1))
    return v[idx].astype(np.float32)


def _quat_apply(q, v):
    """Rotate v [..., 3] by wxyz quaternion q [..., 4]."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _ladder_boxes(collection, num_envs):
    """Ladder box poses straight from PhysX: pos [N, B, 3], quat wxyz [N, B, 4]."""
    raw = collection.root_physx_view.get_transforms().reshape(collection.num_objects, num_envs, 7).transpose(0, 1)
    return raw[..., :3], raw[..., [6, 3, 4, 5]]


class DamageSignals:
    """Per-substep damage signals, shared by the damage terms (one instance per env, see ``get``).

    Needs the ``body_contact_forces`` sensor (``task.body_contact_sensor: true``).
    """

    def __init__(self, env, head_margin: float = 0.02, num_head_points: int = 256):
        self.env = env
        self.robot = env.scene["robot"]
        self.sensor = env.scene["body_contact_forces"]
        device = env.device
        sensor_names = list(self.sensor.body_names)
        self.torso_sensor_idx = sensor_names.index("torso_link")
        self.torso_body_idx = self.robot.find_bodies("torso_link")[0][0]
        self.contact_names: List[str] = sensor_names + ["head"]
        self.torque_names: List[str] = list(self.robot.joint_names)
        # every non-root body has exactly one incoming joint; the root (pelvis) has none
        root = self.robot.body_names[0]
        self.reaction_body_ids = [i for i, n in enumerate(self.robot.body_names) if n != root]
        self.reaction_names: List[str] = [self.robot.body_names[i] for i in self.reaction_body_ids]
        self.head_points = torch.as_tensor(head_points_in_torso(num_head_points), device=device)
        self.head_margin = head_margin
        self.ladders = [c for c in (getattr(env, "ladder", None), getattr(env, "ladder_slippery", None)) if c is not None]
        self.ladder_sizes = [torch.tensor([c.spawn.size for c in col.cfg.rigid_objects.values()], device=device)
                             for col in self.ladders]
        self._stamp = None
        self.values: Dict[str, torch.Tensor] = {}

    @staticmethod
    def get(env, **kwargs) -> "DamageSignals":
        if getattr(env, "_damage_signals", None) is None:
            env._damage_signals = DamageSignals(env, **kwargs)
        return env._damage_signals

    def head_near_surface(self) -> torch.Tensor:
        """[N] bool: some head point is within head_margin of the ground or a ladder box."""
        N = self.env.num_envs
        pos = self.robot.data.body_link_pos_w[:, self.torso_body_idx]          # [N, 3]
        quat = self.robot.data.body_link_quat_w[:, self.torso_body_idx]        # [N, 4]
        pts = pos[:, None] + _quat_apply(quat[:, None].expand(-1, len(self.head_points), -1),
                                         self.head_points[None].expand(N, -1, -1))  # [N, P, 3] world
        near = (pts[..., 2] < self.head_margin).any(1)  # ground plane at z = 0
        for col, size in zip(self.ladders, self.ladder_sizes):
            bpos, bquat = _ladder_boxes(col, N)                                 # [N, B, 3/4]
            rel = pts[:, :, None] - bpos[:, None]                               # [N, P, B, 3]
            q_inv = torch.cat([bquat[..., :1], -bquat[..., 1:]], -1)[:, None].expand(-1, pts.shape[1], -1, -1)
            local = _quat_apply(q_inv, rel)
            d = (local.abs() - 0.5 * size).clamp_min(0.0).norm(dim=-1)          # [N, P, B]
            near |= (d < self.head_margin).flatten(1).any(1)
        return near

    def update(self):
        """Recompute the signals once per physics substep (the terms call this from post_step)."""
        stamp = self.robot.data._sim_timestamp
        if stamp == self._stamp:
            return
        self._stamp = stamp
        f = self.sensor.data.net_forces_w.norm(dim=-1)                          # [N, B_sensor]
        torso = f[:, self.torso_sensor_idx]
        head = torch.where(self.head_near_surface(), torso, torch.zeros_like(torso))
        f = f.clone()
        f[:, self.torso_sensor_idx] = torso - head
        self.values = {
            "contact": torch.cat([f, head[:, None]], 1),
            "torque": self.robot.data.applied_torque.abs(),
            "reaction": self.robot.data.body_incoming_joint_wrench_b[:, self.reaction_body_ids, :3].norm(dim=-1),
        }

    def names(self, kind: str) -> List[str]:
        return {"contact": self.contact_names, "torque": self.torque_names, "reaction": self.reaction_names}[kind]


def load_calibration(path: str) -> Dict[str, np.ndarray]:
    if not os.path.isabs(path):
        path = os.path.join(REPO_ROOT, path)
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


class _damage_term(Reward):
    kind: str = ""

    def __init__(
        self,
        env,
        weight: float,
        calibration_path: str,
        threshold_std: Optional[float] = 2.0,
        part_weights: Optional[Dict[str, float]] = None,
        head_margin: float = 0.02,
        enabled: bool = True,
    ):
        super().__init__(env, weight, enabled)
        self.signals = DamageSignals.get(env, head_margin=head_margin)
        cal = load_calibration(calibration_path)
        names = self.signals.names(self.kind)
        cal_names = [str(n) for n in cal[f"{self.kind}_names"]]
        missing = [n for n in names if n not in cal_names]
        if missing:
            raise ValueError(f"{self.kind}: no calibration for {missing} in {calibration_path}")
        order = [cal_names.index(n) for n in names]
        t = lambda k: torch.as_tensor(cal[f"{self.kind}_{k}"][order], dtype=torch.float32, device=self.device)  # noqa: E731
        mean, std, norm = t("mean"), t("std"), t("norm")
        self.threshold = mean + threshold_std * std if threshold_std is not None else torch.zeros_like(mean)
        self.inv_norm = 1.0 / norm
        weights = torch.ones(len(names))
        if part_weights is not None:
            for i, n in enumerate(names):
                weights[i] = next(float(w) for p, w in part_weights.items() if re.fullmatch(p, n))
        self.part_weights = weights.to(self.device)
        self.names = names
        self.acc = torch.zeros(self.num_envs, device=self.device)
        self.n_substeps = 0

    def per_item(self, x: torch.Tensor) -> torch.Tensor:
        return self.part_weights * (x - self.threshold).clamp_min(0.0) * self.inv_norm

    def post_step(self, substep: int):
        self.signals.update()
        self.acc += self.per_item(self.signals.values[self.kind]).sum(-1)
        self.n_substeps += 1

    def reset(self, env_ids: torch.Tensor):
        self.acc[env_ids] = 0.0

    def compute(self) -> torch.Tensor:
        out = -(self.acc / max(self.n_substeps, 1)).unsqueeze(1)
        self.acc.zero_()
        self.n_substeps = 0
        return out


class damage_contact(_damage_term):
    """sum_i w_i relu(|F_i| - (mean_i + 2 std_i)) / mean_i over contact parts (head, hands 10; other links 1; feet 0)."""
    kind = "contact"

    def __init__(self, env, weight: float, calibration_path: str, threshold_std: Optional[float] = 2.0,
                 part_weights: Optional[Dict[str, float]] = None, **kwargs):
        super().__init__(env, weight, calibration_path, threshold_std=threshold_std,
                         part_weights=dict(part_weights or DEFAULT_CONTACT_WEIGHTS), **kwargs)


class damage_joint_reaction(_damage_term):
    """sum_j relu(|F_j| - (mean_j + 2 std_j)) / mean_j over the incoming joint of every non-root body."""
    kind = "reaction"


class damage_joint_torque(_damage_term):
    """sum_j relu(|tau_j| - (mean_j + 2 std_j)) / mean_j over all joints."""
    kind = "torque"

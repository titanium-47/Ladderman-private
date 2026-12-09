"""SafeFall damage-aware reward (arXiv 2511.18509, Sec. IV-B), the only reward of the safety policy.

    r = -(w_c * r_contact + w_j * r_joint + w_e * r_torque)

r_contact: per-link excess contact force e_i = w_s,i * [|f_i| - m_i g]_+ over the links in contact,
    r_contact = (1 / N_c) * sum_i e_i + alpha * max_i e_i,  alpha = 0.3.
    Sensitivity w_s (paper: head, hands 1000; shanks, shoulders 1; torso, thighs, elbows 0.5). Feet are meant to
    touch the ground and get 0. Adjacent links never collide in PhysX, so their contacts are excluded already.
    The G1 head is merged into torso_link (fixed joint), so a torso_link contact counts as a head contact
    (weight `head_weight`) while the head centre is within `head_near_ground` m of the ground or `head_near_ladder` m
    of a ladder cuboid (about the head's own half-size, i.e. the head surface touches it)
r_joint: joint reaction (constraint) force above the load capacity, sum_j [|F_j| - F_thresh,j]_+, with F_j the
    force of the joint's incoming wrench (PhysX link incoming joint force).
r_torque: sum_j [tau_ext,j / tau_rated,j - 1]_+. tau_ext is the joint's incoming reaction torque without the
    motor's share, |tau_j - tau_motor,j * axis_j| (the wrench is in the child joint frame, whose URDF axis
    carries the motor torque), and tau_rated the URDF effort limit.

The paper does not give w_c, w_j, w_e, the joint load capacities, or how to read "[f - m g]_+" for a force
vector; the values here are ours (see cfg/safefall_safety.yaml).
"""
from __future__ import annotations

import os
import re

import torch

from active_adaptation.safefall.predictor import quat_rotate_inv


def quat_rotate(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def urdf_joints(urdf_path):
    """{joint name: (child link, axis xyz)} of the revolute joints of a URDF."""
    txt = open(urdf_path).read()
    out = {}
    for m in re.finditer(r'<joint name="([^"]+)" type="(revolute|continuous)">(.*?)</joint>', txt, re.S):
        child = re.search(r'<child link="([^"]+)"', m.group(3)).group(1)
        ax = re.search(r'<axis xyz="([^"]+)"', m.group(3))
        out[m.group(1)] = (child, [float(x) for x in ax.group(1).split()] if ax else [1.0, 0.0, 0.0])
    return out


class DamageReward:
    def __init__(self, base, cfg):
        self.base, self.cfg = base, cfg
        r = base.robot
        self.robot, self.cs, self.ladder = r, base.scene["contact_forces"], base.ladder
        dev = base.device
        self.dev = dev
        # contact sensor bodies -> robot bodies and sensitivity weights
        self.cs_names = list(self.cs.body_names)
        self.cs_to_robot = torch.tensor([r.body_names.index(n) for n in self.cs_names], device=dev)
        w = torch.zeros(len(self.cs_names), device=dev)
        for i, n in enumerate(self.cs_names):
            for pat, val in cfg.sensitivity:  # first match wins
                if re.fullmatch(pat, n):
                    w[i] = float(val)
                    break
        self.w_s = w
        self.torso = self.cs_names.index("torso_link") if "torso_link" in self.cs_names else -1
        self.refresh_masses()
        # joints: child link, axis, limits
        from active_adaptation.assets import ROBOTS  # noqa: F401
        urdf = cfg.get("urdf", None) or self._urdf_path(base)
        joints = urdf_joints(urdf)
        jn = list(r.joint_names)
        self.joint_ids = [j for j, n in enumerate(jn) if n in joints and joints[n][0] in r.body_names]
        self.child_ids = torch.tensor([r.body_names.index(joints[jn[j]][0]) for j in self.joint_ids], device=dev)
        self.axes = torch.tensor([joints[jn[j]][1] for j in self.joint_ids], device=dev)
        self.joint_ids_t = torch.tensor(self.joint_ids, device=dev)
        self.tau_rated = r.data.joint_effort_limits[0, self.joint_ids_t].clone().clamp_min(1e-3)
        self.f_thresh = torch.full((len(self.joint_ids),), float(cfg.joint_force_limit), device=dev)
        self.head_offset = torch.tensor(cfg.head_offset, device=dev)
        self.ladder_size = torch.tensor([c.spawn.size for c in self.ladder.cfg.rigid_objects.values()], device=dev)

    @staticmethod
    def _urdf_path(base):
        from active_adaptation import ASSET_PATH
        rt = base.cfg.robot.get("robot_type", base.cfg.robot.name)
        return os.path.join(ASSET_PATH, "g1", f"{rt}.urdf")

    def refresh_masses(self):
        m = self.robot.root_physx_view.get_masses().to(self.dev)  # [N, B] (mass DR applied at startup)
        self.weight = m[:, self.cs_to_robot] * 9.81

    def head_pos(self):
        r = self.robot
        t = r.body_names.index("torso_link")
        return r.data.body_link_pos_w[:, t] + quat_rotate(r.data.body_link_quat_w[:, t], self.head_offset.expand(r.num_instances, 3))

    def head_near(self):
        """Head centre close enough to the ground or a ladder cuboid for the head surface to touch it."""
        from scripts.record_rollout import ladder_pose_physx, point_box_distance
        hp = self.head_pos()
        near = hp[:, 2] < self.cfg.head_near_ground
        lp, lq = ladder_pose_physx(self.ladder, self.robot.num_instances)
        d = point_box_distance(hp, lp, lq, self.ladder_size).min(-1).values
        return near | (d < self.cfg.head_near_ladder)

    def __call__(self):
        """Returns the reward [N] and its terms (dict of [N])."""
        c = self.cfg
        f = self.cs.data.net_forces_w.norm(dim=-1)  # [N, Bc]
        w = self.w_s.expand_as(f).clone()
        head = torch.zeros(f.shape[0], dtype=torch.bool, device=self.dev)
        if self.torso >= 0:
            head = self.head_near() & (f[:, self.torso] > c.contact_eps)
            w[:, self.torso] = torch.where(head, float(c.head_weight), w[:, self.torso])
        active = (f > c.contact_eps) & (w > 0)
        excess = w * (f - self.weight).clamp_min(0.0) * active
        n = active.sum(-1).clamp_min(1)
        r_contact = excess.sum(-1) / n + c.alpha * excess.max(-1).values

        wr = self.robot.data.body_incoming_joint_wrench_b[:, self.child_ids]  # [N, J, 6] child joint frame
        r_joint = (wr[..., :3].norm(dim=-1) - self.f_thresh).clamp_min(0.0).sum(-1)
        tau_m = self.robot.data.applied_torque[:, self.joint_ids_t]
        tau_ext = (wr[..., 3:] - tau_m[..., None] * self.axes).norm(dim=-1)
        r_torque = (tau_ext / self.tau_rated - 1.0).clamp_min(0.0).sum(-1)

        reward = -(c.w_contact * r_contact + c.w_joint * r_joint + c.w_torque * r_torque)
        hand = [i for i, n in enumerate(self.cs_names) if "wrist" in n]
        terms = {"r_contact": r_contact, "r_joint": r_joint, "r_torque": r_torque,
                 "max_contact_excess": excess.max(-1).values, "head_contact": head.float(),
                 "hand_contact_excess": excess[:, hand].max(-1).values if hand else torch.zeros_like(r_contact),
                 "max_joint_force": wr[..., :3].norm(dim=-1).max(-1).values,
                 "max_tau_ratio": (tau_ext / self.tau_rated).max(-1).values}
        return reward, terms

"""Reset-state dataset for DOHJ-PPO: every frame of perturbed-expert rollouts (scripts/record_failures.py, full).

Frame convention of the npz (record_failures.py): frame k is the state after env.step number k, and the reference
quantities of frame k are those the command computed during that step (command time t = k). Positions are in the
env frame (world minus env origin), ladder poses included.

Each state gets the safety margin l of active_adaptation/utils/safety_margin.py, recomputed offline with the same
defaults as the `safety_margin` observation (flat ground at z = 0). Reset candidates are the frames with l <= 0
(already failed states end the episode on the first step), from rollouts that were not spawn-ejected, with at least
`min_remaining` steps left in the reference clip.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from active_adaptation.utils import safety_margin as sm

STATE_KEYS = ["robot_root_pos", "robot_root_quat", "robot_joint_pos", "robot_joint_vel", "root_lin_vel",
              "root_ang_vel", "ladder_pos", "ladder_quat", "action", "ref_root_pos"]
# category of a reset state, for the per-category metrics
CATEGORIES = ("nominal", "perturbed_expert_ok", "perturbed_expert_fell")


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def frame_margin(d: Dict[str, np.ndarray], body_names: Sequence[str], phi_max=math.pi / 4, contact_height=0.12,
                 contact_exclude=r".*ankle_.*_link", clearance_min=0.35, drop_max=0.3) -> np.ndarray:
    """l [R, T] of every recorded frame (same terms and defaults as the safety_margin observation)."""
    qr = torch.from_numpy(d["robot_root_quat"]).double()
    qf = torch.from_numpy(d["ref_root_quat"]).double()
    g = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64).expand_as(qr[..., 1:])
    tilt = sm.tilt_margin(sm.tilt_angle(_quat_rotate_inv(qr, g), _quat_rotate_inv(qf, g)), phi_max)
    keep = [i for i, n in enumerate(body_names) if not re.fullmatch(contact_exclude, n)]
    contact = sm.ground_contact_margin(torch.from_numpy(d["body_pos"][..., keep, 2]).double(), contact_height)
    z = torch.from_numpy(d["robot_root_pos"][..., 2]).double()
    clearance = sm.clearance_margin(z, clearance_min)
    drop = sm.drop_margin(torch.from_numpy(d["ref_root_pos"][..., 2]).double() - z, drop_max)
    return sm.combine_margins({"tilt": tilt, "ground_contact": contact, "clearance": clearance, "drop": drop}).numpy()


@dataclass
class ResetDataset:
    """All rollouts of the given files concatenated: state tensors [R, T, ...] on `device` + the reset index."""
    state: Dict[str, torch.Tensor]
    l: torch.Tensor              # [R, T] margin of every frame
    index: torch.Tensor          # [M, 2] (rollout, frame) reset candidates
    category: torch.Tensor       # [M] index into CATEGORIES
    mode: torch.Tensor           # [M] perturbation mode name index into `modes`
    modes: List[str]
    slip_step: torch.Tensor      # [R]
    slip_foot: torch.Tensor      # [R]
    files: List[str]
    summary: dict

    @property
    def num_rollouts(self):
        return self.l.shape[0]

    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """n indices into `index`, uniform over all reset candidates."""
        return torch.randint(len(self.index), (n,), device=self.index.device, generator=generator)

    def describe(self) -> str:
        cats = {c: int((self.category == i).sum()) for i, c in enumerate(CATEGORIES)}
        return (f"{len(self.files)} files, {self.num_rollouts} rollouts x {self.l.shape[1]} frames, "
                f"{len(self.index)} reset states {cats}")


def load_reset_dataset(paths: Sequence[str], device, min_remaining: int = 20, clip_len: int | None = None) -> ResetDataset:
    """paths: failures.npz files or directories holding one. clip_len: reference clip length (frames >= clip_len -
    min_remaining are dropped); default = the recorded rollout length + 1."""
    files = []
    for p in paths:
        files.append(os.path.join(p, "failures.npz") if os.path.isdir(p) else p)
    parts, summaries = [], []
    modes = None
    for f in files:
        a = np.load(f, allow_pickle=False)
        if modes is None:
            modes = [str(m) for m in a["modes"]]
            body_names = [str(b) for b in a["body_names"]]
        d = {k: a[k] for k in STATE_KEYS + ["ref_root_quat", "body_pos"]}
        d["l"] = frame_margin(d, body_names)
        for k in ["spawn_ejected", "fell", "perturbation_failure", "perturb_mode", "push_step", "slip_step",
                  "slip_foot", "fall_step"]:
            d[k] = a[k]
        del d["body_pos"], d["ref_root_quat"]
        parts.append(d)
        summaries.append(json.loads(str(a["summary"])))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    R, T = cat["l"].shape
    clip_len = clip_len or T + 1
    # first perturbation step of each rollout (push, else slip); -1 = none
    first = np.where(cat["push_step"] >= 0, cat["push_step"], cat["slip_step"])
    frames = np.arange(T)[None].repeat(R, 0)
    valid = (cat["l"] <= 0) & ~cat["spawn_ejected"][:, None] & (frames < clip_len - min_remaining)
    perturbed = (first[:, None] >= 0) & (frames >= first[:, None])
    category = np.where(~perturbed, 0, np.where(cat["fell"][:, None], 2, 1))
    r_idx, f_idx = np.nonzero(valid)
    state = {k: torch.from_numpy(np.ascontiguousarray(cat[k])).float().to(device) for k in STATE_KEYS}
    return ResetDataset(
        state=state,
        l=torch.from_numpy(cat["l"]).float().to(device),
        index=torch.from_numpy(np.stack([r_idx, f_idx], -1)).long().to(device),
        category=torch.from_numpy(category[r_idx, f_idx]).long().to(device),
        mode=torch.from_numpy(cat["perturb_mode"][r_idx]).long().to(device),
        modes=modes,
        slip_step=torch.from_numpy(cat["slip_step"]).long().to(device),
        slip_foot=torch.from_numpy(cat["slip_foot"]).long().to(device),
        files=files,
        summary={"files": files, "per_file": [s.get("per_mode") for s in summaries]},
    )

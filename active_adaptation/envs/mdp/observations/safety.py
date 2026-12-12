"""Safety margin l(x) of the ladder task as an observation term (see active_adaptation/utils/safety_margin.py).

It is not part of any policy input by default. Add it as its own observation group to get it in every step's
tensordict, e.g. for recording reachability training data. The group name must end with "_": make_env_policy
(scripts/helpers.py) drops groups the algorithm does not consume unless they end with "_", and VecNorm skips them.

    python scripts/play.py ... +task.observation.safety_.safety_margin={}
    python scripts/play.py ... +task.observation.safety_.safety_margin='{return_terms: true}'

and read td["safety_"][..., 0] (l > 0 = failure). With return_terms=true the columns are [l, *terms] in the
order of `terms`; the last computed terms are also in `safety_margin.term_values`.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch
from isaaclab.utils.math import quat_apply_inverse

import active_adaptation.utils.symmetry as sym_utils
from active_adaptation.envs.mdp.base import Observation
from active_adaptation.utils import safety_margin as sm

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

TERMS = ("tilt", "ground_contact", "clearance", "drop")


class safety_margin(Observation):
    """l(x) = max(tilt, ground_contact, clearance, drop); > 0 unsafe, <= 0 safe. Shape (N, 1) or (N, 1 + K).

    Args:
        terms: which terms enter the max (subset of TERMS).
        phi_max: tilt threshold [rad] (lambda_reach: pi/4).
        tilt_reference: measure the pelvis tilt relative to the reference pelvis instead of world up.
        contact_height: a monitored link origin below this height [m] above the ground counts as ground contact
            (as SafeFall's impact rule in this repo, 0.12 m).
        contact_body_names / contact_exclude_body_names: the monitored links (default: every link but the feet, ankle_pitch/ankle_roll).
        clearance_min: pelvis clearance above the ground [m] at which `clearance` crosses 0
            (scripts/record_rollout.py ground_z_thres: 0.35).
        drop_max: pelvis drop below the reference pelvis [m] at which `drop` crosses 0
            (scripts/record_rollout.py fall_z_thres: 0.3).
        return_terms: also output every term after l.
    """

    def __init__(
        self,
        env,
        terms: Sequence[str] = TERMS,
        phi_max: float = math.pi / 4,
        tilt_reference: bool = True,
        contact_height: float = 0.12,
        contact_body_names: str | Sequence[str] = ".*",
        contact_exclude_body_names: str | Sequence[str] = ".*ankle_.*_link",
        clearance_min: float = 0.35,
        drop_max: float = 0.3,
        return_terms: bool = False,
    ):
        super().__init__(env)
        unknown = set(terms) - set(TERMS)
        if unknown or not terms:
            raise ValueError(f"terms must be a non-empty subset of {TERMS}, got {list(terms)}")
        for name, value in (("phi_max", phi_max), ("clearance_min", clearance_min), ("drop_max", drop_max)):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        self.asset: Articulation = self.env.scene["robot"]
        self.terms = tuple(terms)
        self.phi_max = phi_max
        self.tilt_reference = tilt_reference
        self.contact_height = contact_height
        self.clearance_min = clearance_min
        self.drop_max = drop_max
        self.return_terms = return_terms

        ids, names = self.asset.find_bodies(contact_body_names)
        excluded = set(self.asset.find_bodies(contact_exclude_body_names)[1]) if contact_exclude_body_names else set()
        keep = [(i, n) for i, n in zip(ids, names) if n not in excluded]
        if not keep:
            raise ValueError("ground_contact monitors no link: check contact_body_names / contact_exclude_body_names")
        self.contact_body_ids = torch.tensor([i for i, _ in keep], device=self.device)
        self.contact_body_names = [n for _, n in keep]
        self.gravity_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        self.term_values: dict[str, torch.Tensor] = {}

    def _tilt(self) -> torch.Tensor:
        ref_g = None
        if self.tilt_reference:
            ref_g = quat_apply_inverse(self.command_manager.ref_root_quat_w, self.gravity_w)
        return sm.tilt_margin(sm.tilt_angle(self.asset.data.projected_gravity_b, ref_g), self.phi_max)

    def _ground_contact(self) -> torch.Tensor:
        pos = self.asset.data.body_pos_w[:, self.contact_body_ids]
        return sm.ground_contact_margin(pos[..., 2] - self.env.get_ground_height_at(pos), self.contact_height)

    def _clearance(self) -> torch.Tensor:
        root = self.asset.data.root_link_pos_w
        return sm.clearance_margin(root[:, 2] - self.env.get_ground_height_at(root), self.clearance_min)

    def _drop(self) -> torch.Tensor:
        drop = self.command_manager.ref_root_pos_w[:, 2] - self.asset.data.root_link_pos_w[:, 2]
        return sm.drop_margin(drop, self.drop_max)

    def compute(self) -> torch.Tensor:
        self.term_values = {name: getattr(self, f"_{name}")() for name in self.terms}
        l = sm.combine_margins(self.term_values).unsqueeze(-1)
        if not self.return_terms:
            return l
        return torch.cat([l, torch.stack(list(self.term_values.values()), dim=-1)], dim=-1)

    def symmetry_transforms(self):
        # every column is invariant under the left-right mirror
        n = 1 + len(self.terms) if self.return_terms else 1
        return sym_utils.SymmetryTransform(perm=torch.arange(n), signs=[1] * n)

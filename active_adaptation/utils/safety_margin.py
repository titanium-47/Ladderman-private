"""Safety margin l(x) for Hamilton-Jacobi / lambda-reachability safety analysis (torch only, no Isaac imports).

Ported from the safety-signal recorders of lambda_reach (hj_humanoid/.../mdp/recorders.py, SafetySig*Recorder):

    l(x) = max_k l_k(x),   l(x) > 0  <=>  x is in the failure set,   l(x) <= 0  <=>  x is safe.

Every term l_k is normalised so that its zero crossing is the failure threshold and its safe value is about -1.
The max is the union of the failure sets: the state is unsafe as soon as one term is. The reachability value
V(x_t) = max_{tau >= t} l(x_tau) (lambda_reach: data_processing.future_max / LambdaReachabilityTrainer) then
says whether the trajectory from x_t ever enters the failure set.

Terms (lambda_reach name -> here):
    _safety_signal_tilt    -> tilt_margin           (tilt - phi_max) / phi_max
    _safety_signal_contact -> ground_contact_margin {-1, +1}. lambda_reach reads a torso contact sensor; the
                                                    LadderMan scene only has contact sensors on the ankles and
                                                    wrists, so we flag a non-foot link origin near the ground.
    _safety_signal_support -> clearance_margin      (h_min - clearance) / h_min, clamped to [-1, 3]
    (new, ladder specific) -> drop_margin           (drop - drop_max) / drop_max, clamped to [-1, 3], with
                                                    drop = reference pelvis z - robot pelvis z (fell off the ladder)
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

# lambda_reach clamps its continuous height terms to this range so one huge term cannot dominate the scale of l.
CLAMP_MIN = -1.0
CLAMP_MAX = 3.0


def tilt_angle(projected_gravity_b: torch.Tensor, ref_projected_gravity_b: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Tilt angle [rad], shape (N,).

    Without a reference: angle between the body z axis and world up, atan2(|g_xy|, -g_z) (lambda_reach).
    With a reference: angle between the robot's and the reference's gravity directions in their body frames,
    i.e. the tilt *error* w.r.t. the reference pose. On a 57-69 deg ladder the reference pelvis itself leans,
    so the absolute tilt is not zero on a nominal climb.
    """
    g = projected_gravity_b
    if ref_projected_gravity_b is None:
        return torch.atan2(g[..., :2].norm(dim=-1), -g[..., 2])
    g_ref = ref_projected_gravity_b
    return torch.atan2(torch.linalg.cross(g, g_ref, dim=-1).norm(dim=-1), (g * g_ref).sum(-1))


def tilt_margin(tilt: torch.Tensor, phi_max: float) -> torch.Tensor:
    """(tilt - phi_max) / phi_max: -1 when upright, 0 at phi_max, > 0 beyond (unbounded, as in lambda_reach)."""
    return (tilt - phi_max) / phi_max


def ground_contact_margin(body_height: torch.Tensor, contact_height: float) -> torch.Tensor:
    """+1 if any of the (N, B) monitored links is below `contact_height` above the ground, else -1."""
    hit = (body_height < contact_height).any(dim=-1)
    return hit.to(body_height.dtype) * 2.0 - 1.0


def clearance_margin(clearance: torch.Tensor, clearance_min: float) -> torch.Tensor:
    """(h_min - clearance) / h_min, clamped: -1 at clearance >= 2 h_min, 0 at h_min, up to 3 below the ground."""
    return ((clearance_min - clearance) / clearance_min).clamp(CLAMP_MIN, CLAMP_MAX)


def drop_margin(drop: torch.Tensor, drop_max: float) -> torch.Tensor:
    """(drop - drop_max) / drop_max, clamped: -1 on the reference height, 0 when drop_max below it."""
    return ((drop - drop_max) / drop_max).clamp(CLAMP_MIN, CLAMP_MAX)


def combine_margins(terms: Dict[str, torch.Tensor]) -> torch.Tensor:
    """l = max over terms (union of the failure sets), shape (N,)."""
    if not terms:
        raise ValueError("at least one margin term is required")
    return torch.stack(list(terms.values()), dim=0).max(dim=0).values

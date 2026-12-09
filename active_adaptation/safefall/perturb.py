"""Per-env, resample-on-reset version of scripts/record_failures.py's Perturber (push / slip / push_slip)."""
from __future__ import annotations

import torch

from scripts.record_failures import MODES, Perturber


class OnlinePerturber(Perturber):
    """Same perturbations as the failure dataset, but each env draws a new one whenever it is reset.

    `resample(env_ids, t)` schedules the perturbation of env_ids at global step t + U(delay_s) / dt. All step
    fields (push_step, slip_due, slip_step, ...) are global control-step indices, as Perturber.apply expects.
    """

    def __init__(self, cfg, base):
        gen = torch.Generator(device=base.device)
        gen.manual_seed(int(cfg.get("seed", 0)))
        super().__init__(cfg, base, (0, 0), gen)
        self.gen = gen
        for name in ["push_step", "slip_due", "torque_off_step", "torque_on_step", "slip_step", "slip_foot"]:
            getattr(self, name).fill_(-1)
        self.slip_hold.zero_()
        self.mode_ids = torch.tensor([MODES.index(m) for m in self.p.modes], device=self.dev)
        assert "torque_off" not in self.p.modes, "torque_off cannot be recovered by a safety policy"

    def resample(self, env_ids: torch.Tensor, t: int):
        p, dev, n, g = self.p, self.dev, len(env_ids), self.gen
        if n == 0:
            return
        # an env reset while its slipping foot is on low friction: restore the friction first
        pend = env_ids[(self.friction_restore[env_ids.cpu()] >= 0).to(dev)]
        if len(pend):
            self._set_foot_friction(pend, low=False)
            self.friction_restore[pend.cpu()] = -1
        dt = self.base.step_dt
        mode = self.mode_ids[torch.randint(len(self.mode_ids), (n,), generator=g, device=dev)]
        lo, hi = p.delay_s
        first = t + ((lo + torch.rand(n, generator=g, device=dev) * (hi - lo)) / dt).long()
        gap = (torch.rand(n, generator=g, device=dev) * p.push_slip_max_gap_s / dt).long()
        has_push = (mode == MODES.index("push")) | (mode == MODES.index("push_slip"))
        has_slip = (mode == MODES.index("slip")) | (mode == MODES.index("push_slip"))
        self.mode[env_ids] = mode
        self.push_step[env_ids] = torch.where(has_push, first, -1)
        self.slip_due[env_ids] = torch.where(has_slip, torch.where(has_push, first + gap, first), -1)
        u = torch.rand(n, 2, generator=g, device=dev)
        self.push_dv_b[env_ids] = torch.stack([
            p.push_vx[0] + u[:, 0] * (p.push_vx[1] - p.push_vx[0]),
            p.push_vy[0] + u[:, 1] * (p.push_vy[1] - p.push_vy[0]),
            torch.zeros(n, device=dev)], -1)
        ang = torch.rand(n, generator=g, device=dev) * 2 * torch.pi
        speed = torch.full((n,), float(p.slip_speed), device=dev)
        if p.get("push_slip_slip_speed", None) is not None:
            speed = torch.where(mode == MODES.index("push_slip"), float(p.push_slip_slip_speed), speed)
        self.slip_dv[env_ids] = torch.stack([ang.cos(), ang.sin(), torch.zeros(n, device=dev)], -1) * speed[:, None]
        self.slip_step[env_ids] = -1
        self.slip_foot[env_ids] = -1
        self.slip_hold[env_ids] = 0

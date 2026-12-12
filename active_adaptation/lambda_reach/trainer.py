"""Lambda-reachability value trainer, a vectorized port of lambda_reach's LambdaReachabilityTrainer
(lambda_reach/safety_value/safety_analysis_algos/lambda_reachability/trainer.py). Same algorithm, same losses:

    1) sample states x_t (with at least one successor in their segment)
    2) horizon n ~ Geometric(1 - lambda) truncated to [1, min(remaining, max_horizon)] and renormalized
    3) max_l = max(l_t, ..., l_{t+n-1})
    4) bootstrap = min(V1^-(x_{t+n}), V2^-(x_{t+n})) (target critics), or l_{t+n} if t+n is the segment's last frame;
       with prob 1 - delta^n the sample is absorbed and the bootstrap is v_term
    5) y = max(max_l, bootstrap)
    loss = w_main 0.5 sum_i (V_i - y)^2 + w_lb sum_i relu(l_t - V_i) + w_mono sum_i relu(V_i(x_{t+1}) - V_i(x_t))
           + w_bce BCE(alpha V_i, 1[y > 0])
    6) Polyak update of the target critics every target_update_period steps.

The original loops over samples in Python with per-sample future lists; here trajectories are [R, T] tensors and
the whole batch is computed at once. Value convention: V(x) > 0 = the trajectory from x reaches the failure set.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(input_dim, hidden_dims=(256, 256)):
    """lambda_reach's model.build_mlp: ReLU MLP to a scalar."""
    dims = [input_dim] + list(hidden_dims)
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    layers.append(nn.Linear(dims[-1], 1))
    return nn.Sequential(*layers)


def init_value_head_negative(net, bias=-2.0):
    last = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.constant_(last.bias, bias)


@dataclass
class LambdaReachConfig:
    hidden_dims: tuple = (256, 256)
    lr: float = 1e-3
    batch_size: int = 256
    lambda_param: float = 0.99       # run_pipeline.py default
    max_horizon: int = 200
    delta: float = 0.99
    v_term: float = -1e6
    alpha_bce: float = 5.0
    weight_main: float = 1.0
    weight_hinge_lb: float = 1.0
    weight_hinge_mono: float = 1.0
    weight_bce: float = 1.0
    target_tau: float = 0.005
    target_update_period: int = 1
    head_bias: float = -2.0


def sample_truncated_geometric(lam: float, L: torch.Tensor, generator=None) -> torch.Tensor:
    """n in {1..L} with P(n) = (1-lam) lam^(n-1) / (1 - lam^L), elementwise L >= 1 (inverse CDF)."""
    u = torch.rand(L.shape, device=L.device, generator=generator)
    Lf = L.float()
    n = torch.ceil(torch.log1p(-u * (1 - lam ** Lf)) / torch.log(torch.tensor(lam, device=L.device)))
    return n.long().clamp(min=1).minimum(L)


def lambda_targets(l, seg_end, r, t, v_next_fn, cfg: LambdaReachConfig, x, generator=None):
    """Targets y [B] for samples (r, t). v_next_fn(x [B, D]) -> min of the target critics. Returns y, n."""
    avail = torch.minimum(seg_end[r, t] - t, torch.full_like(t, cfg.max_horizon))
    n = sample_truncated_geometric(cfg.lambda_param, avail, generator)
    H = int(n.max())
    k = torch.arange(H, device=l.device)[None]
    idx = (t[:, None] + k).clamp_max(l.shape[1] - 1)
    win = l[r[:, None], idx].masked_fill(k >= n[:, None], -float("inf"))
    max_l = win.max(1).values
    tn = t + n
    terminal = tn == seg_end[r, t]
    with torch.no_grad():
        boot = v_next_fn(x[r, tn])
    boot = torch.where(terminal, l[r, tn], boot)
    survive = torch.rand(n.shape, device=l.device, generator=generator) < cfg.delta ** n.float()
    boot = torch.where(survive, boot, torch.full_like(boot, cfg.v_term))
    return torch.maximum(max_l, boot), n


class LambdaReachTrainer:
    def __init__(self, input_dim, cfg: LambdaReachConfig, device):
        self.cfg, self.dev = cfg, device
        self.critic1 = build_mlp(input_dim, cfg.hidden_dims).to(device)
        self.critic2 = build_mlp(input_dim, cfg.hidden_dims).to(device)
        init_value_head_negative(self.critic1, cfg.head_bias)
        init_value_head_negative(self.critic2, cfg.head_bias)
        self.target1, self.target2 = copy.deepcopy(self.critic1).eval(), copy.deepcopy(self.critic2).eval()
        self.opt = torch.optim.Adam(list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=cfg.lr)
        self.step_count = 0

    def value(self, x):
        """V = mean of the two critics (lambda_reach's inference convention, LambdaValueEnsemble)."""
        return 0.5 * (self.critic1(x) + self.critic2(x)).squeeze(-1)

    def _target_min(self, x):
        return torch.minimum(self.target1(x), self.target2(x)).squeeze(-1)

    @torch.no_grad()
    def _soft_update(self):
        tau = self.cfg.target_tau
        for tgt, src in ((self.target1, self.critic1), (self.target2, self.critic2)):
            for pt, ps in zip(tgt.parameters(), src.parameters()):
                pt.mul_(1 - tau).add_(tau * ps)

    def train_step(self, data, r, t, generator=None):
        c = self.cfg
        y, n = lambda_targets(data.l, data.seg_end, r, t, self._target_min, c, data.x, generator)
        x0, x1, l0 = data.x[r, t], data.x[r, t + 1], data.l[r, t]
        v1, v2 = self.critic1(x0).squeeze(-1), self.critic2(x0).squeeze(-1)
        main = (0.5 * ((v1 - y) ** 2 + (v2 - y) ** 2)).mean()
        lb = (F.relu(l0 - v1) + F.relu(l0 - v2)).mean()
        v1n, v2n = self.critic1(x1).squeeze(-1), self.critic2(x1).squeeze(-1)
        mono = (F.relu(v1n - v1) + F.relu(v2n - v2)).mean()  # x_{t+1} is always in the segment (t < seg_end)
        yp = (y > 0).float()
        bce = F.binary_cross_entropy_with_logits(torch.cat([c.alpha_bce * v1, c.alpha_bce * v2]), torch.cat([yp, yp]))
        loss = c.weight_main * main + c.weight_hinge_lb * lb + c.weight_hinge_mono * mono + c.weight_bce * bce
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.step_count += 1
        if self.step_count % c.target_update_period == 0:
            self._soft_update()
        return {"loss": loss.item(), "main": main.item(), "lb": lb.item(), "mono": mono.item(), "bce": bce.item(),
                "y_mean": y.mean().item(), "n_mean": n.float().mean().item()}

    def state_dict(self):
        return {"critic1": self.critic1.state_dict(), "critic2": self.critic2.state_dict(),
                "target1": self.target1.state_dict(), "target2": self.target2.state_dict(),
                "opt": self.opt.state_dict(), "step": self.step_count, "cfg": self.cfg.__dict__}

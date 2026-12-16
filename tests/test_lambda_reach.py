"""Unit tests of the lambda-reachability port (no Isaac Sim): python -m pytest tests/test_lambda_reach.py"""
import importlib.util
import os
import sys

import torch

_PATH = os.path.join(os.path.dirname(__file__), "..", "active_adaptation", "lambda_reach", "trainer.py")
_spec = importlib.util.spec_from_file_location("lr_trainer", _PATH)
lr = importlib.util.module_from_spec(_spec)
sys.modules["lr_trainer"] = lr  # dataclasses need the module registered
_spec.loader.exec_module(lr)


def test_truncated_geometric_matches_lambda_reach():
    # lambda_reach: P(n) = (1-lam) lam^(n-1) / (1 - lam^L) on {1..L}
    lam, L = 0.7, 6
    n = lr.sample_truncated_geometric(lam, torch.full((400_000,), L), torch.Generator().manual_seed(0))
    emp = torch.bincount(n, minlength=L + 1)[1:].float() / len(n)
    k = torch.arange(1, L + 1).float()
    ref = (1 - lam) * lam ** (k - 1) / (1 - lam ** L)
    assert torch.allclose(emp, ref, atol=3e-3)
    assert int(n.min()) >= 1 and int(n.max()) <= L


def test_targets_match_per_sample_reference():
    """Same target as lambda_reach's _compute_targets loop, given the sampled n and survival."""
    g = torch.Generator().manual_seed(1)
    R, T, D = 3, 12, 4
    l = torch.randn(R, T, generator=g)
    x = torch.randn(R, T, D, generator=g)
    seg_end = torch.tensor([[5] * 6 + [11] * 6, [11] * 12, [11] * 12])
    r = torch.tensor([0, 0, 1, 2, 1])
    t = torch.tensor([2, 7, 0, 10, 4])
    v_fn = lambda xn: xn.sum(-1)  # noqa: E731  stand-in for min(target1, target2)
    cfg = lr.LambdaReachConfig(lambda_param=0.6, max_horizon=4, delta=1.0)
    y, n = lr.lambda_targets(l, seg_end, r, t, v_fn, cfg, x, torch.Generator().manual_seed(2))
    for i in range(len(r)):
        ri, ti, ni = int(r[i]), int(t[i]), int(n[i])
        fut_len = int(seg_end[ri, ti]) - ti            # len(fut_obs) in lambda_reach
        assert 1 <= ni <= min(fut_len, cfg.max_horizon)
        max_l = l[ri, ti:ti + ni].max()                 # l_anchor + fut_l[:n-1]
        terminal = ni - 1 == fut_len - 1
        boot = l[ri, ti + ni] if terminal else x[ri, ti + ni].sum()
        assert torch.allclose(y[i], torch.maximum(max_l, boot))
    # delta -> 0: always absorbed, y = max_l
    cfg0 = lr.LambdaReachConfig(lambda_param=0.6, max_horizon=4, delta=1e-12)
    y0, n0 = lr.lambda_targets(l, seg_end, r, t, v_fn, cfg0, x, torch.Generator().manual_seed(2))
    for i in range(len(r)):
        assert torch.allclose(y0[i], l[int(r[i]), int(t[i]):int(t[i]) + int(n0[i])].max())

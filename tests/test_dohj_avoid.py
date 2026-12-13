"""Unit tests of the DOHJ-PPO Avoid returns (no Isaac Sim): python -m pytest tests/test_dohj_avoid.py"""
import importlib.util
import os

import torch

_PATH = os.path.join(os.path.dirname(__file__), "..", "active_adaptation", "dohj", "avoid.py")
_spec = importlib.util.spec_from_file_location("avoid", _PATH)
av = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(av)


def _reference(q, v_next, done, gamma, lam):
    """Direct definition: k-step nested reductions, explicit lambda weights, per env and per t."""
    T, N = q.shape
    out = torch.zeros(T, N, dtype=torch.float64)
    for n in range(N):
        for t in range(T):
            # last available index: first done at or after t, or the end of the rollout
            end = t
            while end < T - 1 and not done[end, n]:
                end += 1
            K = end - t + 1
            Gs = []
            for k in range(1, K + 1):
                z = v_next[t + k - 1, n]
                for j in reversed(range(t, t + k)):
                    z = (1 - gamma) * q[j, n] + gamma * min(q[j, n], z)
                Gs.append(z)
            R = sum((1 - lam) * lam ** (k - 1) * Gs[k - 1] for k in range(1, K)) + lam ** (K - 1) * Gs[K - 1]
            out[t, n] = R
    return out


def test_lambda_returns_match_definition():
    g = torch.Generator().manual_seed(0)
    T, N = 9, 5
    q = torch.randn(T, N, generator=g, dtype=torch.float64)
    v = torch.randn(T, N, generator=g, dtype=torch.float64)
    done = torch.rand(T, N, generator=g) < 0.25
    for gamma, lam in [(0.99, 0.95), (0.5, 0.3), (0.999, 1.0)]:
        got = av.avoid_lambda_returns(q, v, done, gamma, lam)
        assert torch.allclose(got, _reference(q, v, done, gamma, lam), atol=1e-10)


def test_lam_zero_is_one_step_backup():
    q = torch.tensor([[1.0], [0.5], [-0.2]])
    v = torch.tensor([[0.8], [0.3], [-0.5]])
    done = torch.zeros(3, 1, dtype=torch.bool)
    got = av.avoid_lambda_returns(q, v, done, 0.9, 0.0)
    assert torch.allclose(got, av.avoid_backup(q, v, 0.9))


def test_gamma_one_lam_one_is_min_over_trajectory():
    # undiscounted, full Monte Carlo: R_t = min(q_t, ..., q_{T-1}, v_next_{T-1})
    q = torch.tensor([[0.9], [0.4], [0.7], [0.6]])
    v = torch.tensor([[0.0], [0.0], [0.0], [0.5]])
    done = torch.zeros(4, 1, dtype=torch.bool)
    got = av.avoid_lambda_returns(q, v, done, 1.0, 1.0).squeeze(-1)
    assert torch.allclose(got, torch.tensor([0.4, 0.4, 0.5, 0.5]))


def test_failure_termination_is_absorbing():
    # episode fails after step 1 (v_next = q of the failure state); later steps belong to the next episode
    q = torch.tensor([[0.5], [0.2], [0.9]])
    v = torch.tensor([[0.0], [-0.3], [0.9]])
    done = torch.tensor([[False], [True], [False]])
    got = av.avoid_lambda_returns(q, v, done, 1.0, 1.0).squeeze(-1)
    assert torch.allclose(got, torch.tensor([-0.3, -0.3, 0.9]))


def test_linear_schedule():
    assert av.linear_schedule(0.995, 0.999, 0.5) == 0.997
    assert av.linear_schedule(3e-4, 0.0, 2.0) == 0.0

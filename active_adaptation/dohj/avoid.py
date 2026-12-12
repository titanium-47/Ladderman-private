"""DOHJ-PPO, Avoid component (Sharpless, Hirsch et al., ICLR 2026, "Dual-Objective RL with Novel HJB Formulations").

Torch only (no Isaac imports), unit-tested in tests/test_dohj_avoid.py.

Problem. Avoid value of a policy, with q = -l the negated safety margin (q > 0 safe, q <= 0 failure):

    V_A^pi(s) = min_t q(s_t)           > 0  <=>  pi never enters the failure set from s.

Discounted Avoid Bellman update (paper eq. 43), contractive for gamma < 1, V^gamma -> V as gamma -> 1:

    B_A[V | q](s) = (1 - gamma) q(s) + gamma min{q(s), V(s')}

Avoid GAE (paper App. E.1: "the Avoid GAE is simply the flip of the Reach GAE" of So et al. 2024). With the reduction
phi(x, z) = (1 - gamma) x + gamma min(x, z), the k-step return is the nested reduction

    G^(k)_t = phi(q_t, phi(q_{t+1}, ... phi(q_{t+k-1}, V(s_{t+k})) ... ))

and the lambda-return is R_t = (1 - lam) sum_k lam^(k-1) G^(k)_t. phi is not linear in z, so unlike the usual GAE
this is not a one-pass recursion over TD errors: we build every G^(k) explicitly (k = 1..T), O(T^2 N) but
vectorized over envs. The PPO advantage is A_t = R_t - V(s_t), and R_t is also the critic target.

Episode boundaries (k-step returns stop at the first boundary, the tail weight goes to the last available return):
    terminated (s_{t+1} in the failure set): absorbing, V(s_{t+1}) := q(s_{t+1})
    truncated (time limit / end of the reference clip): bootstrap V(s_{t+1}) from the critic
"""
from __future__ import annotations

import torch


def avoid_backup(q: torch.Tensor, v_next: torch.Tensor, gamma: float) -> torch.Tensor:
    """One-step discounted Avoid Bellman target (1 - gamma) q + gamma min(q, v_next)."""
    return (1.0 - gamma) * q + gamma * torch.minimum(q, v_next)


@torch.no_grad()
def avoid_lambda_returns(
    q: torch.Tensor,
    v_next: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    lam: float,
) -> torch.Tensor:
    """Avoid lambda-returns R [T, N].

    Args:
        q: [T, N] q(s_t) = -l(s_t) of the state the action was taken in.
        v_next: [T, N] value of s_{t+1}: q(s_{t+1}) if the episode terminated (failure) at t, else the critic's
            V(s_{t+1}) (for truncated steps: of the true next state, before the reset).
        done: [T, N] bool, the episode ended after step t (terminated or truncated).
    """
    T = q.shape[0]
    # G^(1)
    g = avoid_backup(q, v_next, gamma)
    R = (1.0 - lam) * g
    w = lam
    for _ in range(2, T + 1):
        # G^(k)_t = phi(q_t, G^(k-1)_{t+1}) unless the episode ends at t (then it stays G^(1)_t); the last step has
        # no successor in the rollout, so it keeps its bootstrapped G^(1).
        nxt = torch.where(done[:-1], v_next[:-1], g[1:])
        g = torch.cat([avoid_backup(q[:-1], nxt, gamma), g[-1:]], 0)
        R = R + (1.0 - lam) * w * g
        w *= lam
    # sum_{k=1}^{T} (1-lam) lam^(k-1) leaves lam^T of the weight for G^(k > T) = G^(T)
    return R + w * g


def linear_schedule(start: float, end: float, frac: float) -> float:
    """Linear interpolation, frac in [0, 1] (clamped). Used for the lr / entropy decay and the gamma anneal."""
    frac = min(max(frac, 0.0), 1.0)
    return start + (end - start) * frac

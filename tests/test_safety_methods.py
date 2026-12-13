"""Unit tests of the safety-method pieces that run without Isaac Sim: python -m pytest tests/test_safety_methods.py"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker, is_ref_term  # noqa: E402
from active_adaptation.safety_methods.sac import (ExpertInitActor, NorefToGroups, hj_categorical_target,  # noqa: E402
                                                  project_categorical, sac_categorical_target)
from active_adaptation.dohj.avoid import avoid_backup  # noqa: E402


def test_ref_terms():
    assert is_ref_term("command", "ref_motion_phase")
    assert is_ref_term("priv", "diff_body_pos_future_local") and is_ref_term("priv", "ref_root_pos_future_b")
    assert is_ref_term("ref_joint_pos_", "ref_joint_pos_action_policy")
    assert not is_ref_term("priv", "joint_pos_history") and not is_ref_term("policy", "prev_actions")


def _layout():
    return ObsLayout({"priv": [("joint_pos_history", 0, 3, False), ("ref_root_pos_future_b", 3, 5, True),
                               ("root_linvel_b", 5, 6, False)],
                      "policy": [("prev_actions", 0, 2, False)]})


def test_masker_zero_and_noref():
    lay = _layout()
    m = RefMasker(lay, ["policy", "priv"], "cpu")
    priv = torch.arange(6.0)[None].repeat(2, 1)
    pol = torch.tensor([[7.0, 8.0], [7.0, 8.0]])
    x = m.noref_vector({"priv": priv, "policy": pol}.get)
    assert x.tolist()[0] == [7.0, 8.0, 0.0, 1.0, 2.0, 5.0]
    back = NorefToGroups(m, {"policy": 2, "priv": 6, "command": 4}, "cpu")(x)
    assert back["priv"][0].tolist() == [0, 1, 2, 0, 0, 5] and back["command"].abs().sum() == 0
    assert back["policy"][0].tolist() == [7.0, 8.0]


def test_project_point_masses():
    v = torch.tensor([[0.0, 0.5, 1.0]])
    p = torch.tensor([[0.2, 0.3, 0.5]])
    out = project_categorical(v, p, -1.0, 1.0)  # bins -1, 0, 1 (width 1) -> 0.5 splits between 0 and 1
    assert torch.allclose(out, torch.tensor([[0.0, 0.2 + 0.15, 0.15 + 0.5]]))
    assert torch.allclose(out.sum(-1), torch.ones(1))


@pytest.mark.parametrize("gamma", [0.9, 0.995])
def test_hj_target_matches_scalar_backup_on_point_mass(gamma):
    nb, lo, hi = 101, -1.05, 1.05
    bins = torch.linspace(lo, hi, nb)
    B = 64
    g = torch.Generator().manual_seed(0)
    j = torch.randint(0, nb, (B,), generator=g)
    logp = torch.full((B, nb), -1e9)
    logp[torch.arange(B), j] = 0.0
    l = torch.where(torch.rand(B, generator=g) < 0.5, -1.0, 1.0)
    l_next = torch.where(torch.rand(B, generator=g) < 0.5, -1.0, 1.0)
    term = (torch.rand(B, generator=g) < 0.3).float()
    tgt = hj_categorical_target(logp, l, l_next, term, gamma, lo, hi)
    mean = (tgt * bins).sum(-1)
    z = torch.where(term > 0, l_next, bins[j])
    ref = avoid_backup(l, z, gamma)
    assert torch.allclose(mean, ref, atol=1e-5)
    assert torch.allclose(tgt.sum(-1), torch.ones(B), atol=1e-6)


def test_sac_target_terminal_is_reward():
    nb = 11
    logp = torch.log_softmax(torch.randn(4, nb), -1)
    r = torch.tensor([-1.0, -0.5, 0.0, 0.3])
    tgt = sac_categorical_target(logp, r, torch.ones(4), torch.zeros(4), 0.99, -5.0, 5.0)
    assert torch.allclose((tgt * torch.linspace(-5, 5, nb)).sum(-1), r, atol=1e-5)


def test_actor_squash_logprob_and_hold_identity():
    dims = {"command": 5, "policy": 4, "object": 2, "priv": 6}
    a = ExpertInitActor(dims, 3, latent_dim=8, init_std=0.3, clip=3.0)
    u = torch.tensor([[0.1, -2.0, 5.0]])
    y = a.squash(u)
    assert (y.abs() < 3.0).all() and torch.allclose(y[0, 0], torch.tensor(0.1), atol=1e-3)
    # numerical density check of y = c tanh(u / c) in 1D
    mean, std = torch.zeros(1, 3), torch.full((1, 3), 0.3)
    lp = a.log_prob(u, mean, std)
    ref = torch.distributions.Normal(mean, std).log_prob(u).sum() - torch.log(1 - torch.tanh(u / 3.0) ** 2).sum()
    assert torch.allclose(lp, ref.reshape(1), atol=1e-4)


EXPERT = "/home/sidhraja/projects/LadderMan/outputs/teachers/paper12/incl57.0_sp0.25/checkpoints/checkpoint_final.pt"


@pytest.mark.skipif(not os.path.exists(EXPERT), reason="expert checkpoint not available")
def test_actor_loads_expert_mean():
    """ExpertInitActor reproduces the expert's pre-residual mean on the same (full) inputs."""
    sd = torch.load(EXPERT, map_location="cpu", weights_only=False)["policy"]
    dims = {"command": 356, "policy": 249, "object": 4, "priv": 1631}
    a = ExpertInitActor(dims, 23)
    a.load_expert(sd["actor"], sd["encoder_priv"])
    g = {k: torch.randn(3, d) for k, d in dims.items()}
    mean, std = a(g)
    # reference computation straight from the state dict
    def ln(x, w, b):
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b)
    e = sd["encoder_priv"]
    h = torch.cat([g["priv"], g["object"]], -1) @ e["module.1.module.0.0.weight"].T + e["module.1.module.0.0.bias"]
    h = torch.nn.functional.mish(ln(h, e["module.1.module.0.1.weight"], e["module.1.module.0.1.bias"]))
    feat = h @ e["module.1.module.1.weight"].T + e["module.1.module.1.bias"]
    x = torch.cat([g["command"], g["policy"], feat], -1)
    p = "module.0.module.1.module."
    s = sd["actor"]
    for i in (0, 3, 6):
        x = x @ s[f"{p}{i}.weight"].T + s[f"{p}{i}.bias"]
        x = torch.nn.functional.mish(ln(x, s[f"{p}{i + 1}.weight"], s[f"{p}{i + 1}.bias"]))
    ref = x @ s["module.0.module.2.module.actor_mean.weight"].T + s["module.0.module.2.module.actor_mean.bias"]
    assert torch.allclose(mean, ref, atol=1e-4)
    assert torch.allclose(std[0], s["module.0.module.2.module.actor_std"], atol=1e-5)


def test_future_max_and_segments(tmp_path):
    from scripts.safety_methods.train_values import future_max
    l = torch.tensor([[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0]])
    seg_end = torch.tensor([[1, 1, 3, 3, 5, 5]])  # segments [0,1] [2,3] [4,5]
    assert future_max(l, seg_end).tolist() == [[-1.0, -1.0, 1.0, -1.0, 1.0, 1.0]]
    # SafetyDataset.segment_end: push applied in step 2 -> 3, episode ends after frame 4 (time-major [T, N=1])
    import json
    from active_adaptation.safety_methods.data import SafetyDataset
    T = 7
    meta = {"complete": True, "steps": T, "num_envs": 1, "obs_layout": {}}
    json.dump(meta, open(tmp_path / "meta.json", "w"))
    np.save(tmp_path / "terminated.npy", np.array([0, 0, 0, 0, 1, 0, 0], bool)[:, None])
    np.save(tmp_path / "truncated.npy", np.zeros((T, 1), bool))
    np.save(tmp_path / "push_in_step.npy", np.array([0, 0, 1, 0, 0, 0, 0], bool)[:, None])
    ds = SafetyDataset(str(tmp_path))
    assert ds.episode_end()[:, 0].tolist() == [4, 4, 4, 4, 4, 6, 6]
    assert ds.segment_end(True)[:, 0].tolist() == [2, 2, 2, 4, 4, 6, 6]


def test_dynamics_window_mask():
    from scripts.safety_methods.train_dynamics import window_mask
    ep_t = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 1])[:, None]
    done = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=torch.bool)[:, None]
    push = torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=torch.bool)[:, None]
    ok = window_mask(ep_t, done, push, 5)[:, 0].tolist()
    # t=5: push in its step; t=6: ok (push in its history); t=7: episode ends
    assert ok == [False, False, False, False, False, False, True, False, False, False]

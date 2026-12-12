"""Unit tests of the safety margin math (no Isaac Sim needed): python -m pytest tests/test_safety_margin.py"""
import importlib.util
import math
import os

import torch

# load the module by path: importing the active_adaptation package pulls in the learning stack
_PATH = os.path.join(os.path.dirname(__file__), "..", "active_adaptation", "utils", "safety_margin.py")
_spec = importlib.util.spec_from_file_location("safety_margin", _PATH)
sm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm)


def _gravity_b(tilt):
    """projected gravity of a body pitched by `tilt` rad"""
    return torch.tensor([[math.sin(tilt), 0.0, -math.cos(tilt)]])


def test_tilt_absolute_matches_lambda_reach():
    phi = math.pi / 4
    for tilt, expected in [(0.0, -1.0), (phi, 0.0), (2 * phi, 1.0)]:
        angle = sm.tilt_angle(_gravity_b(tilt))
        assert torch.allclose(angle, torch.tensor([tilt]), atol=1e-6)
        assert torch.allclose(sm.tilt_margin(angle, phi), torch.tensor([expected]), atol=1e-6)


def test_tilt_reference_is_relative():
    # robot leaning 30 deg like the reference: no tilt error
    g = _gravity_b(math.radians(30))
    assert torch.allclose(sm.tilt_angle(g, g), torch.zeros(1), atol=1e-3)
    # 50 deg vs a 30 deg reference: 20 deg error
    err = sm.tilt_angle(_gravity_b(math.radians(50)), g)
    assert torch.allclose(err, torch.tensor([math.radians(20)]), atol=1e-5)
    # world-up reference gives the absolute tilt
    up = torch.tensor([[0.0, 0.0, -1.0]])
    assert torch.allclose(sm.tilt_angle(_gravity_b(0.4), up), sm.tilt_angle(_gravity_b(0.4)), atol=1e-6)


def test_ground_contact():
    h = torch.tensor([[0.5, 0.3], [0.5, 0.05]])
    assert sm.ground_contact_margin(h, 0.12).tolist() == [-1.0, 1.0]


def test_clearance_and_drop_zero_crossing_and_clamp():
    c = torch.tensor([10.0, 0.7, 0.35, 0.0, -5.0])
    assert torch.allclose(sm.clearance_margin(c, 0.35), torch.tensor([-1.0, -1.0, 0.0, 1.0, 3.0]))
    d = torch.tensor([-1.0, 0.0, 0.3, 0.6, 5.0])
    assert torch.allclose(sm.drop_margin(d, 0.3), torch.tensor([-1.0, -1.0, 0.0, 1.0, 3.0]))


def test_combine_is_max_and_future_max_gives_value():
    terms = {"a": torch.tensor([-1.0, -0.5, 0.2]), "b": torch.tensor([-0.8, -0.9, -1.0])}
    l = sm.combine_margins(terms)
    assert torch.allclose(l, torch.tensor([-0.8, -0.5, 0.2]))
    # lambda_reach: V(x_t) = max_{tau >= t} l(x_tau); invariant (safe forever) iff V <= 0
    V = torch.flip(torch.cummax(torch.flip(l, [0]), 0).values, [0])
    assert V.tolist() == [l[2].item()] * 3

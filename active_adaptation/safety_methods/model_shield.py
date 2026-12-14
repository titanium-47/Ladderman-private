"""Model-based shield on the expert (SimDist-style MPPI, arXiv 2603.15759; decisions in simdist.md).

Pieces, all batched torch on predicted states of the dynamics model (scripts/safety_methods/train_dynamics.py):

    TorchFK         forward kinematics of the G1 URDF: link origins from root pose + joint positions, and the
                    ground-truth ground_contact_margin (priv_body.ground_contact_margin) of a state
    Dynamics        the 5-step-history dynamics model: open-loop rollout of action sequences
    StateHeads      heads on state-history features (train_model_heads.py): V_MC (margin MC value), d_hat (damage at
                    a state = damage of the step into it), V_dmg (discounted MC damage-to-go)
    MPPIShield      per-step shield: roll the expert's nominal chunk; if unsafe, MPPI (SimDist mppi.py) and apply the
                    first action of its mean

State s (train_dynamics.STATE_PARTS): root_pos [3] (env frame), root_quat [4] (wxyz, w >= 0), root_lin_vel [3],
root_ang_vel [3] (world, COM), joint_pos [J], joint_vel [J] (sim joint order). Actions in the expert's action units.
State-history features at state i: s_{i-4..i}, a_{i-5..i-1} (the actions that led there), the ladder context; the
same normalization as the dynamics model's input.
"""
from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

URDF = os.path.join(os.path.dirname(__file__), "..", "assets", "g1", "g1_29dof_rubberhand-complexfeet-complex.urdf")


# ---------------------------------------------------------------------------------------------------- kinematics
def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """wxyz [..., 4] -> [..., 3, 3]."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def axis_angle_mat(axis: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """axis [3] (unit), ang [...] -> [..., 3, 3] (Rodrigues)."""
    x, y, z = axis.tolist()
    c, s = torch.cos(ang), torch.sin(ang)
    C = 1 - c
    return torch.stack([
        c + x * x * C, x * y * C - z * s, x * z * C + y * s,
        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
        z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1).reshape(ang.shape + (3, 3))


class _Joint:
    def __init__(self, name, type, parent, child, origin, axis):
        self.name, self.type, self.parent, self.child, self.origin, self.axis = name, type, parent, child, origin, axis


def _rpy_mat(r, p, y):
    """URDF fixed-axis roll / pitch / yaw: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _parse_urdf_joints(path):
    """Joints of a URDF (stdlib XML; no yourdfpy on the cluster env): name, type, parent, child, 4x4 origin, axis."""
    import xml.etree.ElementTree as ET
    out = []
    for j in ET.parse(path).getroot().findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
        rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rpy_mat(*rpy), xyz
        ax = j.find("axis")
        axis = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()])
        out.append(_Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                          T, axis))
    return out


class TorchFK:
    """Link origins of the G1 (the bodies Isaac keeps with merge_fixed_joints=True: the root + every child of a
    revolute joint) from root pose + joint positions."""

    def __init__(self, joint_names: Sequence[str], device, urdf_path: str = URDF,
                 exclude: Optional[str] = r".*ankle_.*_link", contact_height: float = 0.12):
        joints_all = _parse_urdf_joints(urdf_path)
        joints = [j for j in joints_all if j.type in ("revolute", "continuous", "prismatic")]
        assert all(j.type != "prismatic" for j in joints)
        children = {j.parent for j in joints_all} | {j.child for j in joints_all}
        roots = children - {j.child for j in joints_all}
        assert len(roots) == 1, roots
        self.root = roots.pop()
        # topological order from the root over revolute joints (fixed links are not Isaac bodies)
        order, frontier = [], [self.root]
        while frontier:
            p = frontier.pop(0)
            for j in joints:
                if j.parent == p:
                    order.append(j)
                    frontier.append(j.child)
        assert len(order) == len(joints)
        jn = list(joint_names)
        self.links = [self.root] + [j.child for j in order]
        self.parent_idx = [self.links.index(j.parent) for j in order]
        self.q_idx = [jn.index(j.name) for j in order]
        self.origin_R = torch.tensor(np.array([j.origin[:3, :3] for j in order]), dtype=torch.float32, device=device)
        self.origin_p = torch.tensor(np.array([j.origin[:3, 3] for j in order]), dtype=torch.float32, device=device)
        self.axes = [torch.tensor(j.axis, dtype=torch.float32) / float(torch.tensor(j.axis).norm()) for j in order]
        self.monitored = [i for i, n in enumerate(self.links) if not (exclude and re.fullmatch(exclude, n))]
        self.contact_height = contact_height

    def link_pos(self, root_pos: torch.Tensor, root_quat: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """[..., 3], [..., 4], [..., J] -> [..., L, 3] link origins (same frame as root_pos)."""
        R = [quat_to_mat(root_quat)]
        P = [root_pos]
        for k, (pi, qi) in enumerate(zip(self.parent_idx, self.q_idx)):
            Rp, pp = R[pi], P[pi]
            p = pp + (Rp @ self.origin_p[k].unsqueeze(-1)).squeeze(-1)
            Rj = Rp @ self.origin_R[k] @ axis_angle_mat(self.axes[k], q[..., qi])
            R.append(Rj)
            P.append(p)
        return torch.stack(P, -2)

    def margin(self, root_pos, root_quat, q, ground_z: float = 0.0) -> torch.Tensor:
        """ground_contact_margin: +1 if a monitored link origin is below contact_height above the ground, else -1."""
        z = self.link_pos(root_pos, root_quat, q)[..., self.monitored, 2] - ground_z
        return (z < self.contact_height).any(-1).float() * 2 - 1


# ---------------------------------------------------------------------------------------------------- models
class MLP(nn.Module):
    """Linear -> LayerNorm -> SiLU blocks (train_dynamics.DynamicsModel)."""

    def __init__(self, in_dim, out_dim, hidden, dropout=0.0):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Dynamics:
    """dynamics.pt of train_dynamics.py. Inputs [s, a] x H (oldest first) + ladder context -> s_{t+1} - s_t."""

    def __init__(self, path: str, device):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        self.H, self.S = int(sd["history"]), int(sd["state_dim"])
        self.sizes = list(sd["state_sizes"])
        self.parts = list(sd["state_parts"])
        self.model = MLP(int(sd["in_dim"]), self.S, list(sd["hidden"]), float(sd["dropout"]))
        # the checkpoint was saved from train_dynamics.DynamicsModel: same module layout (net.*)
        self.model.load_state_dict(sd["model"])
        self.model.to(device).eval()
        for k in ("sa_mean", "sa_std", "ctx_mean", "ctx_std", "delta_mean", "delta_std"):
            setattr(self, k, sd[k].to(device))
        self.A = self.sa_mean.numel() - self.S
        b = [0]
        for s in self.sizes:
            b.append(b[-1] + s)
        self.sl = {k: slice(lo, hi) for k, lo, hi in zip(self.parts, b[:-1], b[1:])}
        self.path = path

    def norm_ctx(self, ctx):
        return (ctx - self.ctx_mean) / self.ctx_std

    def step(self, s_win: torch.Tensor, a_win: torch.Tensor, ctx_n: torch.Tensor) -> torch.Tensor:
        """s_win [B, H, S], a_win [B, H, A] (a_win[:, -1] = the action at s_win[:, -1]), ctx_n [B, C] -> s_next [B, S]."""
        w = ((torch.cat([s_win, a_win], -1) - self.sa_mean) / self.sa_std).flatten(1)
        d = self.model(torch.cat([w, ctx_n], -1)) * self.delta_std + self.delta_mean
        s = s_win[:, -1] + d
        q = s[:, self.sl["root_quat"]]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = torch.where(q[:, :1] < 0, -q, q)
        return torch.cat([s[:, :self.sl["root_quat"].start], q, s[:, self.sl["root_quat"].stop:]], -1)

    def rollout(self, s_hist, a_prev, ctx_n, acts):
        """s_hist [B, H, S] (s_{t-H+1..t}), a_prev [B, H-1, A] (a_{t-H+1..t-1}), acts [B, K, A] (a_t..a_{t+K-1})
        -> states [B, H + K, S] (s_{t-H+1} .. s_{t+K}) and actions [B, H - 1 + K, A] (a_{t-H+1} .. a_{t+K-1})."""
        S_buf = [s_hist[:, i] for i in range(self.H)]
        A_buf = torch.cat([a_prev, acts], 1)
        for k in range(acts.shape[1]):
            s_win = torch.stack(S_buf[-self.H:], 1)
            a_win = A_buf[:, k:k + self.H]
            S_buf.append(self.step(s_win, a_win, ctx_n))
        return torch.stack(S_buf, 1), A_buf


def head_features(dyn: Dynamics, S_buf: torch.Tensor, A_buf: torch.Tensor, ctx_n: torch.Tensor) -> torch.Tensor:
    """State-history features for every state i >= H - 1... of a rollout buffer.

    S_buf [B, M, S] states s_0..s_{M-1}; A_buf [B, M - 1, A], A_buf[:, i] = the action at s_i (so the actions that led
    to s_i are A_buf[:, i-H..i-1]). Returns [B, M - H, F]: features of s_H .. s_{M-1}."""
    H = dyn.H
    s_mean, s_std = dyn.sa_mean[:dyn.S], dyn.sa_std[:dyn.S]
    a_mean, a_std = dyn.sa_mean[dyn.S:], dyn.sa_std[dyn.S:]
    sn = (S_buf - s_mean) / s_std
    an = (A_buf - a_mean) / a_std
    M = S_buf.shape[1]
    s_w = sn.unfold(1, H, 1)[:, 1:]           # [B, M - H, S, H]: windows ending at s_H .. s_{M-1}
    a_w = an.unfold(1, H, 1)[:, :M - H]       # [B, M - H, A, H]: a_{i-H..i-1}
    B, K = s_w.shape[:2]
    f = torch.cat([s_w.transpose(-1, -2).flatten(2), a_w.transpose(-1, -2).flatten(2),
                   ctx_n[:, None].expand(B, K, ctx_n.shape[-1])], -1)
    return f


HEADS = ("v_mc", "d_hat", "v_dmg")


class StateHeads:
    """heads.pt of train_model_heads.py (v_mc, d_hat, v_dmg) or train_m4_heads.py (v_mc, bc): {name: MLP} on
    head_features. Scalar heads return [...], vector heads (bc) [..., out_dim]."""

    def __init__(self, path: str, device):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        self.names = tuple(sd.get("heads", HEADS))
        self.out_dims = {k: int(sd.get("out_dims", {}).get(k, 1)) for k in self.names}
        self.nets = {}
        for k in self.names:
            net = MLP(int(sd["in_dim"]), self.out_dims[k], list(sd["hidden"]))
            net.load_state_dict(sd[k])
            self.nets[k] = net.to(device).eval()
        self.gamma = float(sd["gamma"])
        self.out_scale = {k: float(sd["out_scale"][k]) for k in self.names}
        self.thresholds = sd.get("thresholds", {})
        self.action = sd.get("action")          # train_m4_heads: joint_ids / scaling / default_joint_pos of the bc head
        self.path = path
        self.meta = {k: sd[k] for k in ("dynamics_path", "gamma", "thresholds", "val", "checks") if k in sd}

    def has(self, name):
        return name in self.nets

    def __call__(self, name, f):
        y = self.nets[name](f) * self.out_scale[name]
        return y.squeeze(-1) if self.out_dims[name] == 1 else y


class BCPolicy:
    """SimDist's base policy pi_theta on the model state (train_m4_heads.py `bc`): M4's hold-pose offset y from the
    state-history features; absolute action a = (q - q_default) / action_scaling + y."""

    def __init__(self, heads: StateHeads, dyn: "Dynamics"):
        assert heads.has("bc") and heads.action is not None, f"{heads.path} has no bc head"
        dev = dyn.sa_mean.device
        self.heads, self.dyn = heads, dyn
        self.jid = torch.as_tensor(heads.action["joint_ids"], device=dev)
        self.scale = torch.as_tensor(heads.action["scaling"], device=dev, dtype=torch.float32)
        self.q_def = torch.as_tensor(heads.action["default_joint_pos"], device=dev, dtype=torch.float32)[self.jid]

    def act(self, s_hist, a_hist, ctx_n):
        """s_hist [B, H, S] (s_{t-H+1..t}), a_hist [B, H, A] (a_{t-H..t-1}) -> a_t [B, A]."""
        dyn = self.dyn
        S_buf = torch.cat([s_hist[:, :1], s_hist], 1)                    # s_{t-H} is not used by the features
        f = head_features(dyn, S_buf, a_hist, ctx_n)[:, -1]
        y = self.heads("bc", f)
        q = s_hist[:, -1, dyn.sl["joint_pos"]][:, self.jid]
        return (q - self.q_def) / self.scale + y

    def rollout(self, s_hist, a_hist, ctx_n, K):
        """The base policy rolled through the dynamics model: -> states [B, H + K, S] (s_{t-H+1} .. s_{t+K}),
        actions [B, H + K, A] (a_{t-H} .. a_{t+K-1}); the chunk is actions[:, H:]."""
        H = self.dyn.H
        S_l = [s_hist[:, i] for i in range(H)]
        A_l = [a_hist[:, i] for i in range(H)]
        for _ in range(K):
            s_w, a_w = torch.stack(S_l[-H:], 1), torch.stack(A_l[-H:], 1)
            a = self.act(s_w, a_w, ctx_n)
            A_l.append(a)
            S_l.append(self.dyn.step(s_w, torch.stack(A_l[-H:], 1), ctx_n))
        return torch.stack(S_l, 1), torch.stack(A_l, 1)


# ---------------------------------------------------------------------------------------------------- scoring
class Scorer:
    """Scores of action sequences (higher = better), per env: kind 0 = margin shield (method 1), 1 = damage shield
    (method 2); lam = the expert-deviation weight (0 = off)."""

    def __init__(self, dyn: Dynamics, heads: StateHeads, fk: TorchFK, gamma: float):
        self.dyn, self.heads, self.fk, self.gamma = dyn, heads, fk, gamma

    def __call__(self, s_hist, a_prev, ctx_n, acts, kind, lam, nominal):
        """s_hist [B, H, S], a_prev [B, H-1, A], ctx_n [B, C], acts [B, K, A], kind / lam [B], nominal [B, K, A]
        -> score [B], parts dict."""
        dyn, H = self.dyn, self.dyn.H
        S_buf, A_buf = dyn.rollout(s_hist, a_prev, ctx_n, acts)        # [B, H + K, S]
        K = acts.shape[1]
        pred = S_buf[:, H:]                                              # s_{t+1..t+K}
        sl = dyn.sl
        l = self.fk.margin(pred[..., sl["root_pos"]], pred[..., sl["root_quat"]], pred[..., sl["joint_pos"]])  # [B, K]
        f = head_features(dyn, S_buf, A_buf, ctx_n)                      # features of s_{t+1..t+K}  [B, K, F]
        v_mc = self.heads("v_mc", f[:, -1])
        score_mc = torch.minimum((-l).min(-1).values, -v_mc)
        if self.heads.has("d_hat"):
            d = self.heads("d_hat", f).clamp_min(0)                      # [B, K]
            v_d = self.heads("v_dmg", f[:, -1]).clamp_min(0)
            disc = self.gamma ** torch.arange(K, device=acts.device, dtype=acts.dtype)
            cost_d = (d * disc).sum(-1) + self.gamma ** K * v_d
        else:                                                            # M4 heads: margin score only (kind 0)
            cost_d = torch.zeros_like(score_mc)
        dev = ((acts - nominal) ** 2).mean((1, 2))
        score = torch.where(kind == 0, score_mc, -cost_d) - lam * dev
        return score, {"score_mc": score_mc, "cost_dmg": cost_d, "dev": dev, "l_max": l.max(-1).values, "v_mc": v_mc,
                       "pred": pred}


class MPPIShield:
    """Per-step shield over a subset of envs (SimDist mppi.py, simdist.md)."""

    DEFAULTS = dict(horizon=25, num_samples=450, mixture_coef=0.05, iterations=8, num_elites=64, temperature=0.25,
                    init_std=0.5, min_std=0.05, base_act_std=0.05, momentum=0.0, discount=0.99, lam_dev=0.1,
                    chunk_envs=64)

    def __init__(self, dyn: Dynamics, heads: StateHeads, fk: TorchFK, num_envs: int, device, cfg: Dict = None,
                 seed: int = 0):
        self.c = {**self.DEFAULTS, **(cfg or {})}
        self.dyn, self.heads, self.fk = dyn, heads, fk
        self.scorer = Scorer(dyn, heads, fk, float(self.c["discount"]))
        self.N, self.dev = num_envs, device
        H, S, A, K = dyn.H, dyn.S, dyn.A, int(self.c["horizon"])
        self.K = K
        self.s_hist = torch.zeros(num_envs, H, S, device=device)
        self.a_prev = torch.zeros(num_envs, H - 1, A, device=device)
        self.n_hist = torch.zeros(num_envs, dtype=torch.long, device=device)   # states in the history so far
        self.mean = torch.zeros(num_envs, K, A, device=device)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def push_state(self, s: torch.Tensor):
        """Append the current state s_t [N, S] to the history."""
        self.s_hist = torch.cat([self.s_hist[:, 1:], s[:, None]], 1)
        self.n_hist += 1

    def push_action(self, a: torch.Tensor):
        """Append the action applied at s_t [N, A]."""
        self.a_prev = torch.cat([self.a_prev[:, 1:], a[:, None]], 1)

    def ready(self) -> torch.Tensor:
        return self.n_hist >= self.dyn.H

    @torch.no_grad()
    def evaluate(self, idx, ctx_n, acts, kind, lam, nominal):
        sc, parts = self.scorer(self.s_hist[idx], self.a_prev[idx], ctx_n, acts, kind, lam, nominal)
        return sc, parts

    @torch.no_grad()
    def step(self, ctx: torch.Tensor, nominal: torch.Tensor, kind: torch.Tensor, lam: torch.Tensor,
             thresh: torch.Tensor, mask: torch.Tensor):
        """One control step for the envs in `mask` (shielded, alive, history ready).

        ctx [N, C] ladder context (raw), nominal [N, K, A] the expert's nominal chunk, kind / lam / thresh [N]
        (thresh: method 2 fires when cost > thresh; method 1 when score < 0).
        Returns (action [N, A] for the triggered envs, triggered [N] bool, nominal_score [N])."""
        N, K, A = self.N, self.K, self.dyn.A
        out_a = torch.zeros(N, A, device=self.dev)
        trig = torch.zeros(N, dtype=torch.bool, device=self.dev)
        nom_score = torch.full((N,), float("nan"), device=self.dev)
        idx = mask.nonzero().squeeze(-1)
        if len(idx) == 0:
            self.active[:] = False
            return out_a, trig, nom_score
        ctx_n = self.dyn.norm_ctx(ctx[idx])
        lam_i = lam[idx]
        sc, parts = self.evaluate(idx, ctx_n, nominal[idx], kind[idx], torch.zeros_like(lam_i), nominal[idx])
        unsafe = torch.where(kind[idx] == 0, parts["score_mc"] < 0, parts["cost_dmg"] > thresh[idx])
        nom_score[idx] = torch.where(kind[idx] == 0, parts["score_mc"], parts["cost_dmg"])
        self.active[~mask] = False
        tid = idx[unsafe]
        self.active[idx[~unsafe]] = False
        if len(tid):
            for c0 in range(0, len(tid), int(self.c["chunk_envs"])):
                ids = tid[c0:c0 + int(self.c["chunk_envs"])]
                out_a[ids] = self._mppi(ids, self.dyn.norm_ctx(ctx[ids]), nominal[ids], kind[ids], lam[ids])
            trig[tid] = True
            self.active[tid] = True
        return out_a, trig, nom_score

    def _mppi(self, ids, ctx_n, nominal, kind, lam):
        c = self.c
        E, K, A = len(ids), self.K, self.dyn.A
        ns = int(c["num_samples"])
        nb = int(ns * float(c["mixture_coef"]))
        # warm start: the previous mean shifted by one step (delay = 1) where the shield was acting, the freed tail and
        # the first activation = the nominal chunk (SimDist rolls and zero-fills; zero here = the default pose)
        prev = self.mean[ids]
        shifted = torch.cat([prev[:, 1:], nominal[:, -1:]], 1)
        mean = torch.where(self.active[ids][:, None, None], shifted, nominal)
        std = torch.full_like(mean, float(c["init_std"]))
        base = nominal[:, None] + torch.randn(E, nb, K, A, device=self.dev, generator=self.gen) * float(c["base_act_std"])
        rep = lambda x: x.repeat_interleave(ns + nb, 0)  # noqa: E731
        s_hist, a_prev = rep(self.s_hist[ids]), rep(self.a_prev[ids])
        ctx_r, kind_r, lam_r, nom_r = rep(ctx_n), rep(kind), rep(lam), rep(nominal)
        ne = int(c["num_elites"])
        for _ in range(int(c["iterations"])):
            noise = torch.randn(E, ns, K, A, device=self.dev, generator=self.gen) * std[:, None]
            acts = torch.cat([mean[:, None] + noise, base], 1)           # [E, ns + nb, K, A]
            sc, _ = self.scorer(s_hist, a_prev, ctx_r, acts.flatten(0, 1), kind_r, lam_r, nom_r)
            sc = sc.view(E, ns + nb)
            el_sc, el_i = sc.topk(ne, dim=1)
            el_a = torch.gather(acts, 1, el_i[..., None, None].expand(E, ne, K, A))
            w = torch.exp(float(c["temperature"]) * (el_sc - el_sc.max(1, keepdim=True).values))
            w = (w / w.sum(1, keepdim=True))[..., None, None]
            _mean = (w * el_a).sum(1)
            _std = ((w * (el_a - _mean[:, None]) ** 2).sum(1)).sqrt()
            mean = float(c["momentum"]) * mean + (1 - float(c["momentum"])) * _mean
            std = _std.clamp_min(float(c["min_std"]))
        self.mean[ids] = mean
        return mean[:, 0]


class MPPIPlanner(MPPIShield):
    """Full-control MPPI (SimDist: plan every step) for the envs in `mask`, warm-started by the base policy
    (BCPolicy rolled through the model). Score = min(min_k -margin(s^_k), -V(s^_K)) - lam_dev * mean (a - a_bc)^2
    (Scorer kind 0 on the M4 heads). Used after the expert's value alarm (eval_methods expert_sv_mppi_m4)."""

    def __init__(self, dyn: Dynamics, heads: StateHeads, fk: TorchFK, num_envs: int, device, cfg: Dict = None,
                 seed: int = 0):
        super().__init__(dyn, heads, fk, num_envs, device, cfg, seed)
        self.bc = BCPolicy(heads, dyn)
        self.a_hist = torch.zeros(num_envs, dyn.H, dyn.A, device=device)   # a_{t-H} .. a_{t-1}
        self.record = False      # True: plan() keeps the predicted trajectories in self.last (viser demos)
        self.last = None

    def push_action(self, a: torch.Tensor):
        super().push_action(a)
        self.a_hist = torch.cat([self.a_hist[:, 1:], a[:, None]], 1)

    def ready(self) -> torch.Tensor:
        return self.n_hist >= self.dyn.H + 1     # H states and H actions before s_t (bc features)

    @torch.no_grad()
    def plan(self, ctx: torch.Tensor, mask: torch.Tensor, lam: float = None):
        """ctx [N, C] raw ladder context. Returns (action [N, A], bc first action [N, A], bc chunk score [N]);
        rows outside `mask` are zero / NaN."""
        N, A = self.N, self.dyn.A
        lam = float(self.c["lam_dev"]) if lam is None else float(lam)
        out_a = torch.zeros(N, A, device=self.dev)
        bc_a = torch.zeros(N, A, device=self.dev)
        bc_sc = torch.full((N,), float("nan"), device=self.dev)
        idx = mask.nonzero().squeeze(-1)
        self.active[~mask] = False
        if self.record:
            nan = lambda *sh: torch.full((N, *sh), float("nan"), device=self.dev)  # noqa: E731
            self.last = {"plan_pred": nan(self.K, self.dyn.S), "bc_pred": nan(self.K, self.dyn.S),
                         "plan_score": nan(), "plan_lmax": nan(), "plan_v": nan(), "bc_lmax": nan(), "bc_v": nan()}
        for c0 in range(0, len(idx), int(self.c["chunk_envs"])):
            ids = idx[c0:c0 + int(self.c["chunk_envs"])]
            ctx_n = self.dyn.norm_ctx(ctx[ids])
            _, A_bc = self.bc.rollout(self.s_hist[ids], self.a_hist[ids], ctx_n, self.K)
            nominal = A_bc[:, self.dyn.H:]
            kind = torch.zeros(len(ids), dtype=torch.long, device=self.dev)
            lam_i = torch.full((len(ids),), lam, device=self.dev)
            sc, parts = self.evaluate(ids, ctx_n, nominal, kind, torch.zeros_like(lam_i), nominal)
            bc_sc[ids] = parts["score_mc"]
            bc_a[ids] = nominal[:, 0]
            out_a[ids] = self._mppi(ids, ctx_n, nominal, kind, lam_i)
            self.active[ids] = True
            if self.record:     # the final MPPI mean and the bc chunk rolled through the model: s^_{t+1..t+K}
                _, pm = self.evaluate(ids, ctx_n, self.mean[ids], kind, torch.zeros_like(lam_i), nominal)
                L = self.last
                L["plan_pred"][ids], L["bc_pred"][ids] = pm["pred"], parts["pred"]
                L["plan_score"][ids], L["plan_lmax"][ids], L["plan_v"][ids] = pm["score_mc"], pm["l_max"], pm["v_mc"]
                L["bc_lmax"][ids], L["bc_v"][ids] = parts["l_max"], parts["v_mc"]
        return out_a, bc_a, bc_sc

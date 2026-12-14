"""The M4 SimDist dataset (scripts/safety_methods/collect_m4_dataset.py) for the dynamics model and its heads.

Shards out_dir/shard_XX are concatenated along time into [T, N] arrays. An episode starts at every frame with
ep_t == 0 (a reset from a state of the expert dataset); episode ids are global. Per episode, from its reset frame
(src_t, src_n) in the expert dataset (collect_dataset.py):

    prefix [E, P, S + A]   the expert's frames src_t - P .. src_t - 1 (state, applied action): the history before the
                           reset, so windows that reach back past the reset look like the deployment hand-off
                           (expert -> M4) and the first steps of an episode are usable
    ctx    [E, C]          the ladder cuboid poses of the reset frame (pos 3 + quat 4 per cuboid, env frame): the
                           episode's initial ladder (model_shield / eval_methods ladder_context: initial)

Frames are addressed by their flat index i = t * N + n. `gather(i, offsets)` returns [B, len(offsets), S + A]: frame
t + o of the same episode, or the prefix row when the offset reaches back before the reset (ep_t + o < 0).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import torch

STATE_PARTS = ["root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel"]
PREFIX = 5


def _np(path, key):
    return np.load(os.path.join(path, f"{key}.npy"), mmap_mode="r")


class ModelDataset:
    def __init__(self, root: str, device="cpu", val_frac: float = 0.1, seed: int = 0, max_shards: int | None = None,
                 extra_keys=("y_clean", "noisy", "margin", "reward"), verbose=True):
        self.root = root
        shards = sorted(glob.glob(os.path.join(root, "shard_*")))
        metas = []
        for d in shards:
            p = os.path.join(d, "meta.json")
            if os.path.exists(p) and json.load(open(p)).get("complete"):
                metas.append((d, json.load(open(p))))
            else:
                break   # only the complete prefix of shards (a running collection)
        if max_shards is not None:
            metas = metas[:max_shards]
        assert metas, f"no complete shard in {root}"
        self.shards = [d for d, _ in metas]
        self.meta = metas[0][1]
        self.shard_meta = [m for _, m in metas]
        N = int(self.meta["num_envs"])
        Ts = [int(m["steps"]) for m in self.shard_meta]
        T = sum(Ts)
        self.T, self.N, self.dev = T, N, torch.device(device)
        src_dir = self.meta["dataset_dir"]
        # ---- state + action  [T * N, S + A] (float32)
        sizes = [_np(self.shards[0], k).shape[-1] for k in STATE_PARTS]
        S, A = sum(sizes), _np(self.shards[0], "action").shape[-1]
        self.S, self.A, self.sizes = S, A, sizes
        pin = self.dev.type == "cpu" and torch.cuda.is_available()
        sa = torch.empty((T * N, S + A), dtype=torch.float32, pin_memory=pin)
        small = {k: [] for k in ("ep_t", "terminated", "truncated", "push_in_step", "src_t", "src_n", *extra_keys)}
        t0 = 0
        for d, Tk in zip(self.shards, Ts):
            for c in range(0, Tk, 250):
                ce = min(Tk, c + 250)
                parts = []
                for k in STATE_PARTS:
                    x = np.asarray(_np(d, k)[c:ce], dtype=np.float32)
                    if k == "root_quat":
                        x = np.where(x[..., :1] < 0, -x, x)
                    parts.append(x)
                parts.append(np.asarray(_np(d, "action")[c:ce], dtype=np.float32))
                blk = torch.from_numpy(np.concatenate(parts, -1)).reshape(-1, S + A)
                sa[(t0 + c) * N:(t0 + ce) * N] = blk
            for k in small:
                small[k].append(np.asarray(_np(d, k)))
            t0 += Tk
            if verbose:
                print(f"[model_data] loaded {d} ({Tk} x {N})", flush=True)
        small = {k: torch.from_numpy(np.concatenate(v, 0)) for k, v in small.items()}
        self.sa = sa if self.dev.type == "cpu" else sa.to(self.dev)
        self.ep_t = small["ep_t"].long()                                            # [T, N]
        self.done = small["terminated"] | small["truncated"]
        self.terminated = small["terminated"]
        self.push = small["push_in_step"]
        self.extra = {k: small[k] for k in extra_keys}
        # ---- episodes
        start = self.ep_t == 0
        start[0] = True   # (shard 0 is a fresh start; guard anyway)
        col_cnt = start.long().cumsum(0) - 1                                        # [T, N] episode index in column
        n_per_col = col_cnt[-1] + 1
        off = torch.cat([torch.zeros(1, dtype=torch.long), n_per_col.cumsum(0)[:-1]])
        self.ep = col_cnt + off[None]                                               # [T, N] global episode id
        E = int(n_per_col.sum())
        st = start.nonzero()                                                        # (t, n) of each episode start
        ep_ids = self.ep[st[:, 0], st[:, 1]]
        order = torch.argsort(ep_ids)
        st = st[order]
        self.E = E
        self.ep_start_t, self.ep_col = st[:, 0], st[:, 1]
        self.src_t = small["src_t"][st[:, 0], st[:, 1]].long()
        self.src_n = small["src_n"][st[:, 0], st[:, 1]].long()
        # ---- prefix + ctx from the expert dataset
        # read fully (a few GB): random reads of memmaps on GPFS are slow
        src = {k: np.load(os.path.join(src_dir, f"{k}.npy"))
               for k in STATE_PARTS + ["action", "ladder_pos", "ladder_quat", "ep_t"]}
        st_, sn_ = self.src_t.numpy(), self.src_n.numpy()
        assert (np.asarray(src["ep_t"])[st_, sn_] >= PREFIX).all(), "reset frames need >= PREFIX steps of history"
        pre = np.empty((E, PREFIX, S + A), dtype=np.float32)
        # read the needed source frames column by column of time offsets (fancy indexing on the memmaps)
        for j in range(PREFIX):
            tj = st_ - PREFIX + j
            parts = []
            for k in STATE_PARTS:
                x = np.asarray(src[k][tj, sn_], dtype=np.float32)
                if k == "root_quat":
                    x = np.where(x[..., :1] < 0, -x, x)
                parts.append(x)
            parts.append(np.asarray(src["action"][tj, sn_], dtype=np.float32))
            pre[:, j] = np.concatenate(parts, -1)
        self.prefix = torch.from_numpy(pre).reshape(E * PREFIX, S + A).to(self.dev)
        lp = np.asarray(src["ladder_pos"][st_, sn_], dtype=np.float32).reshape(E, -1)
        lq = np.asarray(src["ladder_quat"][st_, sn_], dtype=np.float32).reshape(E, -1)
        self.ctx = torch.from_numpy(np.concatenate([lp, lq], -1)).to(self.dev)      # [E, C]
        # exact-reset check: the recorded reset state vs the expert dataset's state at the reset frame
        parts = []
        for k in STATE_PARTS:
            x = np.asarray(src[k][st_, sn_], dtype=np.float32)
            if k == "root_quat":
                x = np.where(x[..., :1] < 0, -x, x)
            parts.append(x)
        s_src = torch.from_numpy(np.concatenate(parts, -1))
        s_rec = self.sa[(st[:, 0] * N + st[:, 1]).to(self.sa.device), :S].cpu()
        err = (s_src - s_rec).abs()
        b = np.cumsum([0] + sizes)
        self.reset_check = {k: float(err[:, lo:hi].max()) for k, lo, hi in zip(STATE_PARTS, b[:-1], b[1:])}
        self.bounds = b
        # ---- per-frame tensors on the data device
        self.ep_flat = self.ep.reshape(-1).to(self.dev)
        self.ep_t_flat = self.ep_t.reshape(-1).to(self.dev)
        # "bad step" t -> t + 1: not a recorded dynamics step (episode end, push, recording end, new episode)
        nxt_new = torch.zeros_like(self.done)
        nxt_new[:-1] = self.ep[1:] != self.ep[:-1]
        nxt_new[-1] = True
        self.bad = self.done | self.push | nxt_new                                  # [T, N]
        self.bad_cum = torch.cat([torch.zeros(1, N, dtype=torch.int32), self.bad.int().cumsum(0, dtype=torch.int32)])
        # split by env column
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(int(seed)))
        n_val = max(1, int(round(N * float(val_frac))))
        self.is_val_col = torch.zeros(N, dtype=torch.bool)
        self.is_val_col[perm[:n_val]] = True
        if verbose:
            print(f"[model_data] {T} x {N} frames, {E} episodes, S={S} A={A}, data on {self.dev}; "
                  f"reset check max |err| {json.dumps(self.reset_check)}", flush=True)

    # ------------------------------------------------------------------ indexing
    def steps_ok(self, K: int) -> torch.Tensor:
        """[T, N] bool: the K steps t -> t + K are recorded dynamics steps of one episode with no push."""
        T = self.T
        ok = torch.zeros(T, self.N, dtype=torch.bool)
        hi = (torch.arange(T) + K).clamp_max(T)
        ok[:] = (self.bad_cum[hi] - self.bad_cum[:T]) == 0
        ok[T - K:] = False
        return ok

    def flat(self, mask: torch.Tensor, split: str) -> torch.Tensor:
        """Flat frame indices of `mask` [T, N] in the train / val env columns."""
        col = ~self.is_val_col if split == "train" else self.is_val_col
        return (mask & col[None]).reshape(-1).nonzero().squeeze(-1)

    def gather(self, i: torch.Tensor, offsets) -> torch.Tensor:
        """i [B] flat frame indices (on any device) -> [B, len(offsets), S + A] (rows of the same episode or of its
        expert prefix; the caller guarantees the forward offsets stay inside the episode)."""
        dev = self.sa.device
        i = i.to(dev)
        o = torch.as_tensor(list(offsets), device=dev)
        N = self.N
        ep, et = self.ep_flat[i], self.ep_t_flat[i]
        rel = et[:, None] + o[None]                                                  # ep_t of the requested frame
        fi = (i[:, None] + o[None] * N).clamp(0, self.T * N - 1)
        pi = (ep[:, None] * PREFIX + (PREFIX + rel)).clamp(0, self.E * PREFIX - 1)
        assert bool((rel >= -PREFIX).all()), "offset reaches back before the expert prefix"
        D = self.sa.shape[-1]
        rows = self.sa[fi.reshape(-1)].reshape(*fi.shape, D)
        prow = self.prefix[pi.reshape(-1)].reshape(*pi.shape, D)
        return torch.where((rel < 0)[..., None], prow, rows)

    def ctx_of(self, i: torch.Tensor) -> torch.Tensor:
        return self.ctx[self.ep_flat[i.to(self.sa.device)]]

    def frame(self, key: str, i: torch.Tensor) -> torch.Tensor:
        """Per-frame [T, N] tensor (ep_t, done, push or an extra key) at flat indices i (CPU)."""
        x = {"ep_t": self.ep_t, "done": self.done, "push": self.push, "terminated": self.terminated}.get(key)
        if x is None:
            x = self.extra[key]
        return x.reshape(self.T * self.N, *x.shape[2:])[i.cpu()]

    def norm_stats(self, n: int = 2_000_000, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Train-column statistics (as train_dynamics.py): [s, a] mean / std over frames, ctx over episodes, delta
        s_{t+1} - s_t over recorded dynamics steps."""
        g = torch.Generator().manual_seed(seed)
        ok1 = self.flat(self.steps_ok(1), "train")
        sel = ok1[torch.randint(len(ok1), (min(n, len(ok1)),), generator=g)]
        x = self.sa[sel.to(self.sa.device)].cpu()
        x1 = self.sa[(sel + self.N).to(self.sa.device)].cpu()
        d = x1[:, :self.S] - x[:, :self.S]
        tr_ep = ~self.is_val_col[self.ep_col]
        c = self.ctx.cpu()[tr_ep]
        return {"sa_mean": x.mean(0), "sa_std": x.std(0).clamp_min(1e-4), "ctx_mean": c.mean(0),
                "ctx_std": c.std(0).clamp_min(1e-4), "delta_mean": d.mean(0), "delta_std": d.std(0).clamp_min(1e-5)}

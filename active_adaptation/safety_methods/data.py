"""The pre-collected expert dataset (scripts/safety_methods/collect_dataset.py): time-major [T, N, ...] .npy files.

Frame (t, n) = env n before its action at step t. Episodes are contiguous runs of frames of one env column with the
same `episode` counter; ep_t is the frame's step within its episode (ep_t == 0: a reset frame, all-zero observations).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Sequence

import numpy as np
import torch

from .obs_layout import ObsLayout

RESET_STATE_KEYS = ["root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel", "ladder_pos",
                    "ladder_quat", "action_buf", "applied_action", "clip_t", "motion_id", "ep_t", "episode", "margin"]


class SafetyDataset:
    def __init__(self, path: str):
        self.path = path
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        assert self.meta.get("complete"), f"{path}: dataset collection did not finish"
        self.T, self.N = int(self.meta["steps"]), int(self.meta["num_envs"])
        self.layout = ObsLayout.from_dict(self.meta["obs_layout"])
        self._cache: Dict[str, np.ndarray] = {}

    def arr(self, key: str) -> np.ndarray:
        """[T, N, ...] memory-mapped array."""
        if key not in self._cache:
            self._cache[key] = np.load(os.path.join(self.path, f"{key}.npy"), mmap_mode="r")
        return self._cache[key]

    def torch(self, key: str, device="cpu", dtype=None) -> torch.Tensor:
        """The whole array, read into memory (np.ascontiguousarray would keep the memmap: every later index of the
        tensor would then be a random read from the dataset files, very slow on GPFS)."""
        x = torch.from_numpy(np.array(self.arr(key), copy=True))
        return x.to(device=device, dtype=dtype) if dtype is not None else x.to(device)

    def noref_obs(self, groups: Sequence[str], dtype=np.float32, chunk: int = 100) -> np.ndarray:
        """[T, N, D] concatenation of the non-reference columns of `groups` (same order as RefMasker.noref_vector)."""
        idx = {g: np.nonzero(self.layout.keep_mask(g).numpy())[0] for g in groups}
        D = sum(len(i) for i in idx.values())
        out = np.empty((self.T, self.N, D), dtype=dtype)
        for s in range(0, self.T, chunk):
            parts = [np.asarray(self.arr(f"obs_{g}")[s:s + chunk][..., idx[g]], dtype=dtype) for g in groups]
            out[s:s + chunk] = np.concatenate(parts, -1)
        return out

    # ------------------------------------------------------------------ segmentation
    def episode_end(self) -> np.ndarray:
        """[T, N] int: the last frame index (t) of each frame's episode within the recording (inclusive)."""
        done = np.asarray(self.arr("terminated")) | np.asarray(self.arr("truncated"))   # step t -> t+1 ended it
        T, N = done.shape
        end = np.empty((T, N), dtype=np.int64)
        nxt = np.full(N, T - 1)
        for t in range(T - 1, -1, -1):
            nxt = np.where(done[t], t, nxt)
            end[t] = nxt
        return end

    def segment_end(self, split_at_push: bool = True) -> np.ndarray:
        """[T, N] int: last frame of each frame's segment. Segments end at the episode end and, if split_at_push, at
        the frame before every push is applied (lambda_reach splits its trajectories at every event)."""
        end = self.episode_end()
        if not split_at_push:
            return end
        push = np.asarray(self.arr("push_in_step"))  # the push is applied during the step t -> t+1
        T, N = push.shape
        seg = np.empty_like(end)
        nxt = end[T - 1].copy()
        for t in range(T - 1, -1, -1):
            nxt = np.where(push[t], t, np.minimum(nxt, end[t]))
            nxt = np.minimum(nxt, end[t])
            seg[t] = nxt
        return seg


def frame_valid(ds: SafetyDataset) -> np.ndarray:
    """[T, N] bool: frames with real observations (not a reset frame)."""
    return np.asarray(ds.arr("ep_t")) > 0

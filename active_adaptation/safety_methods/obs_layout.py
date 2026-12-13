"""Per-term layout of the observation groups, and which terms are derived from the reference trajectory.

The expert's observation groups concatenate their terms (base.ObsGroup._compute). ObsLayout records the slice of
every term so the reference-derived ones can be zeroed (zero_ref: same shapes, so the expert's weights still apply)
or dropped (noref_vector: the inputs of Q / V, the supervised values and the dynamics model).

Reference terms: the whole `command` group (future reference body poses / joint positions / motion phase), the
`ref_*` / `diff_*` terms of `priv` (reference root pose and body pose / velocity errors w.r.t. the reference), and the
`ref_joint_pos_` group (the reference joint pose the expert's residual action is added to).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import torch

REF_GROUPS = ("command", "ref_joint_pos_")
REF_TERM_PATTERN = r"(ref_.*|diff_.*)"


@dataclass
class ObsLayout:
    # group -> [(term, start, end, is_ref)]
    terms: Dict[str, List[Tuple[str, int, int, bool]]] = field(default_factory=dict)

    @classmethod
    def from_env(cls, base_env, groups: Sequence[str] | None = None) -> "ObsLayout":
        out = cls()
        for g, group in base_env.observation_funcs.items():
            if groups is not None and g not in groups:
                continue
            rows, i = [], 0
            for name, func in group.funcs.items():
                d = int(func().reshape(base_env.num_envs, -1).shape[-1])
                rows.append((name, i, i + d, is_ref_term(g, name)))
                i += d
            out.terms[g] = rows
        return out

    @classmethod
    def from_dict(cls, d) -> "ObsLayout":
        return cls({g: [tuple(r) for r in rows] for g, rows in d.items()})

    def to_dict(self):
        return {g: [list(r) for r in rows] for g, rows in self.terms.items()}

    def dim(self, group: str) -> int:
        return self.terms[group][-1][2] if self.terms[group] else 0

    def keep_mask(self, group: str, device=None) -> torch.Tensor:
        """[D] bool, True for the non-reference columns of `group`."""
        m = torch.ones(self.dim(group), dtype=torch.bool, device=device)
        for _, s, e, ref in self.terms[group]:
            if ref:
                m[s:e] = False
        return m

    def noref_dim(self, groups: Sequence[str]) -> int:
        return sum(int(self.keep_mask(g).sum()) for g in groups)

    def describe(self) -> str:
        lines = []
        for g, rows in self.terms.items():
            lines.append(f"{g} ({self.dim(g)}): " + ", ".join(f"{n}[{e - s}]{'*' if r else ''}" for n, s, e, r in rows))
        return "\n".join(lines) + "\n(* = reference term)"


def is_ref_term(group: str, name: str) -> bool:
    return group in REF_GROUPS or re.fullmatch(REF_TERM_PATTERN, name) is not None


class RefMasker:
    """zero_ref / noref_vector for a fixed set of groups, with the masks precomputed on `device`."""

    def __init__(self, layout: ObsLayout, groups: Sequence[str], device):
        self.layout, self.groups = layout, list(groups)
        self.keep = {g: layout.keep_mask(g, device) for g in self.groups}
        self.idx = {g: self.keep[g].nonzero().squeeze(-1) for g in self.groups}

    @property
    def noref_dim(self) -> int:
        return sum(len(i) for i in self.idx.values())

    def zero_ref(self, td, out=None):
        """Copy of td (or `out`) with the reference columns of every group set to 0."""
        out = td.clone(False) if out is None else out
        for g in self.groups:
            x = td.get(g)
            out.set(g, x * self.keep[g].to(x.dtype))
        return out

    def noref_vector(self, get) -> torch.Tensor:
        """get: group -> [..., D] (a tensordict's .get or a dict); returns the concatenated non-reference columns."""
        return torch.cat([get(g)[..., self.idx[g]].float() for g in self.groups], -1)

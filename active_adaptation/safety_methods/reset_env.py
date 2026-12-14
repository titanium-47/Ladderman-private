"""LadderEnv wrapper that starts every episode from a frame of the pre-collected expert dataset (SAC of M3 / M4).

Adapted from DOHJ-PPO's DatasetResetEnv (branch dohj-safety, active_adaptation/dohj/reset_env.py), for the
time-major dataset of scripts/safety_methods/collect_dataset.py. A reset writes, for the sampled frame (t, n):

    robot      root pose + COM velocity, joint positions / velocities (in command.sample_init, before the
               observation / action resets run), followed by a kinematics update so link poses are current
    ladder     the recorded cuboid poses of that episode (the geometry randomization is disabled)
    command    reference clip time: the frame's refs were computed at clip_t - 1 (command.update computes the refs
               at t, then t += 1); the reset replays the two updates of a real step into the frame
    actions    the recorded action-manager history (prev_actions obs) and filtered action
    histories  joint_pos / root_ang_vel / projected_gravity histories from the frames t - j of the same episode

The reset envs then get their real observations (not the all-zero reset observations). The env's own perturbations
continue: lambda_reach_push pushes every 4 s of episode time, counted from the reset.

Episode end: `terminate="env"` uses the env's terminations (safety_training: 1 s after ground contact);
`terminate="first_contact"` ends the episode (terminated, absorbing) as soon as ground_contact_margin > 0. Both
truncate after `max_episode_steps` or at the end of the reference clip.
"""
from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import step_mdp

from .data import RESET_STATE_KEYS, SafetyDataset

HISTORY_TERMS = ("joint_pos_history", "root_ang_vel_history", "projected_gravity_history")


def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _where_td(mask, a, b):
    out = b.clone()
    for k in a.keys(True, True):
        va, vb = a.get(k), b.get(k)
        if not isinstance(va, torch.Tensor) or va.shape[:1] != mask.shape:
            continue
        m = mask.reshape(-1, *([1] * (va.dim() - 1)))
        out.set(k, torch.where(m, va, vb))
    return out


def _invalidate(data):
    for v in vars(data).values():
        if hasattr(v, "timestamp") and hasattr(v, "data"):
            v.timestamp = -1.0


def reset_candidates(ds: SafetyDataset, min_history: int = 9, min_remaining: int = 40) -> np.ndarray:
    """[M, 2] (t, n) frames to reset into: not on the ground (margin <= 0), at least `min_history` steps into the
    episode (so the observation histories are real recorded frames), at least `min_remaining` steps of reference clip
    left, and not the last frame of the recording."""
    ep_t, margin, clip_t = np.asarray(ds.arr("ep_t")), np.asarray(ds.arr("margin")), np.asarray(ds.arr("clip_t"))
    clip_len = int(ds.meta["clip_len"][0])
    ok = (margin <= 0) & (ep_t >= min_history) & (clip_t < clip_len - min_remaining)
    ok[-1] = False
    t, n = np.nonzero(ok)
    return np.stack([t, n], -1)


class SafetyResetEnv:
    def __init__(self, env, ds: SafetyDataset, index: np.ndarray, max_episode_steps: int, terminate: str = "env",
                 seed: int = 0, margin_key: str = "safety_"):
        assert terminate in ("env", "first_contact"), terminate
        self.env, self.base = env, env.base_env
        base = self.base
        self.robot, self.cmd, self.ladder, self.am = base.robot, base.command_manager, base.ladder, base.action_manager
        self.N, self.dev = base.num_envs, base.device
        self.max_episode_steps, self.terminate, self.margin_key = int(max_episode_steps), terminate, margin_key
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed))
        # dataset state on the CPU (indexed per reset batch), [T, N_data, ...]
        self.state = {k: ds.torch(k) for k in RESET_STATE_KEYS}
        mid = torch.unique(self.state["motion_id"])
        assert len(mid) == 1, f"dataset has several motions {mid.tolist()}"
        self.index = torch.as_tensor(index, dtype=torch.long)
        assert len(self.index) > 0, "no reset candidates"
        self.frame = torch.zeros(self.N, 2, dtype=torch.long)       # (t, n) of each env's reset frame
        self.ep_t = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self._pending = None
        self.td = None
        self.n_objects = self.ladder.num_objects
        self._orig_sample_init = self.cmd.sample_init
        self.cmd.sample_init = self._sample_init
        self._orig_reset = base._reset
        base._reset = self._reset_patched

    def _s(self, key, t, n):
        return self.state[key][t, n].to(self.dev)

    # ------------------------------------------------------------------ reset internals
    def _sample_init(self, env_ids: torch.Tensor):
        out = self._orig_sample_init(env_ids)
        if self._pending is None:
            return out
        ids = self._pending
        assert torch.equal(ids.sort().values, env_ids.sort().values), "reset ids mismatch"
        tn = self.frame[env_ids.cpu()]
        t, n = tn[:, 0], tn[:, 1]
        origin = self.base.scene.env_origins[env_ids]
        pose = torch.cat([self._s("root_pos", t, n) + origin, self._s("root_quat", t, n)], -1)
        vel = torch.cat([self._s("root_lin_vel", t, n), self._s("root_ang_vel", t, n)], -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_com_velocity_to_sim(vel, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(self._s("joint_pos", t, n), self._s("joint_vel", t, n), env_ids=env_ids)
        lp = self._s("ladder_pos", t, n) + origin[:, None]
        lq = self._s("ladder_quat", t, n)[..., [1, 2, 3, 0]]  # PhysX wants xyzw
        obj = torch.arange(self.n_objects, device=self.dev)[:, None]
        indices = (obj * self.N + env_ids[None]).reshape(-1)
        pose_flat = self.ladder.root_physx_view.get_transforms()
        pose_flat[indices] = torch.cat([lp, lq], -1).transpose(0, 1).reshape(-1, 7)
        self.ladder.root_physx_view.set_transforms(pose_flat, indices)
        self.base.sim.physics_sim_view.update_articulations_kinematic()
        _invalidate(self.robot.data)
        _invalidate(self.ladder.data)
        self.cmd.t[env_ids] = self._s("clip_t", t, n).long() - 1
        return out

    def _reset_patched(self, tensordict=None, **kwargs):
        td = self._orig_reset(tensordict, **kwargs)
        if self._pending is None:
            return td
        ids = self._pending
        tn = self.frame[ids.cpu()]
        t, n = tn[:, 0], tn[:, 1]
        self.am.action_buf[ids] = self._s("action_buf", t, n)
        self.am.applied_action[ids] = self._s("applied_action", t, n)
        f = self._s("clip_t", t, n).long() - 1   # ref frame of the recorded observation
        others = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        others[ids] = False
        self.cmd.t[others] -= 2
        self.cmd.t[ids] = (f - 1).clamp_min(0)
        self.cmd.update()   # reset envs: refs at f - 1, t -> f
        self._update_observation_terms(others, ids, t, n)
        self.cmd.update()   # reset envs: refs at f, t -> f + 1; others: back to their refs and t
        self.cmd.t[ids] = f + 1
        full = TensorDict({}, [self.N], device=self.dev)
        self.base._compute_observation(full)
        for k in full.keys():
            td.get(k)[ids] = full.get(k)[ids]
        self.ep_t[ids] = 0
        return td

    def _update_observation_terms(self, keep, ids, t, n):
        N = self.N
        for group in self.base.observation_funcs.values():
            for func in group.funcs.values():
                snap = {k: v[keep].clone() for k, v in vars(func).items()
                        if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == N}
                for sub in range(self.base.decimation):
                    func.post_step(sub)
                func.update()
                for k, v in snap.items():
                    getattr(func, k)[keep] = v
                self._fill_histories(func, ids, t, n)

    def _fill_histories(self, func, ids, t, n):
        name = type(func).__name__
        if name not in HISTORY_TERMS:
            return
        from active_adaptation.envs.mdp.observations.common import random_noise
        H = func.buffer.shape[1]
        g = torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(len(ids), 3)
        for j in range(1, H):
            tj = (t - j).clamp_min(0)   # reset candidates are >= min_history steps into their episode
            q = self._s("root_quat", tj, n)
            if name == "joint_pos_history":
                x = self._s("joint_pos", tj, n)[:, func.joint_ids]
            elif name == "root_ang_vel_history":
                x = _quat_rotate_inv(q, self._s("root_ang_vel", tj, n))
            else:
                x = _quat_rotate_inv(q, g)
            if func.noise_std > 0:
                x = random_noise(x, func.noise_std)
                if name == "projected_gravity_history":
                    x = x / x.norm(dim=-1, keepdim=True)
            func.buffer[ids, j] = x

    # ------------------------------------------------------------------ public API
    @torch.inference_mode()
    def reset_envs(self, mask: torch.Tensor | None = None):
        if mask is None:
            mask = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        ids = mask.nonzero().squeeze(-1)
        if len(ids) == 0:
            return self.td
        pick = torch.randint(len(self.index), (len(ids),), generator=self.gen)
        self.frame[ids.cpu()] = self.index[pick]
        self._pending = ids
        try:
            if self.td is None or bool(mask.all()):
                td = self.env.reset()
            else:
                td = self.env.reset(TensorDict({"_reset": mask[:, None]}, [self.N], device=self.dev))
        finally:
            self._pending = None
        self.td = td.clone() if self.td is None or bool(mask.all()) else _where_td(mask, td, self.td)
        return self.td

    def margin(self, td) -> torch.Tensor:
        return td.get(self.margin_key)[:, 0]

    @torch.inference_mode()
    def step(self, action: torch.Tensor):
        """Step every env. Returns the transition (s_t -> s_{t+1}, before any reset) and resets finished envs;
        self.td is then the observation for the next action."""
        l = self.margin(self.td)
        td = self.td.clone()
        td.set("action", action)
        td = self.env.step(td)
        nxt = td["next"]
        self.ep_t += 1
        l_next = self.margin(nxt)
        if self.terminate == "first_contact":
            terminated = l_next > 0
        else:
            terminated = nxt["terminated"].reshape(-1)
        truncated = ~terminated & ((self.ep_t >= self.max_episode_steps) | nxt["truncated"].reshape(-1))
        done = terminated | truncated
        td_next = step_mdp(td).clone()
        out = {"td": td, "l": l, "l_next": l_next, "terminated": terminated, "truncated": truncated, "done": done,
               "td_next": td_next, "reward": nxt["reward"], "ep_t": self.ep_t.clone()}
        self.td = td_next.clone()
        self.reset_envs(done)
        return out

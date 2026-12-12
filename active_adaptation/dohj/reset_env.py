"""LadderEnv wrapper for DOHJ-PPO: every episode starts from a state of the perturbed-expert dataset.

DOHJ-PPO's "coupled resets" initialize the decomposed (here: Avoid) problem from states of another trajectory
distribution. We take that distribution to be the recorded perturbed-expert rollouts (dataset.py): each reset puts
the env exactly into a recorded (rollout, frame) state:

    robot      root pose + COM velocity, joint positions + velocities (written in command.sample_init, before
               the observation / action resets run, followed by a kinematics update so link poses are current)
    ladder     the recorded cuboid poses of that rollout (the geometry randomization is disabled)
    command    reference clip time t = frame (the refs of frame k are computed at t = k)
    actions    the action manager's history (prev_actions obs) and filtered action from the recorded actions
    friction   if the frame is inside a slip's low-friction window, the slipping foot gets slip_friction for the
               rest of the window (pushes and the slip kick itself are already in the recorded velocities)

The env normally returns all-zero observations on reset. Here the reset envs get their real observations
(computed after a command update at the recorded clip time), so the first action and q(s_0) are not garbage.

Episodes end when l(s) > 0 (failure: terminated, absorbing), at `max_episode_steps`, or when the reference clip
ends (both truncated). Nothing about the original training terminations is used.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict
from torchrl.envs.utils import step_mdp

from active_adaptation.dohj.dataset import ResetDataset


def _where_td(mask, a, b):
    """Leaf-wise where(mask, a, b) for two tensordicts with the same keys (mask: [N])."""
    out = b.clone()
    for k in a.keys(True, True):
        va, vb = a.get(k), b.get(k)
        if not isinstance(va, torch.Tensor) or va.shape[:1] != mask.shape:
            continue
        m = mask.reshape(-1, *([1] * (va.dim() - 1)))
        out.set(k, torch.where(m, va, vb))
    return out


def _invalidate(data):
    """Mark every lazily computed (TimestampedBuffer) field of an Isaac Lab asset data object as stale."""
    for v in vars(data).values():
        if hasattr(v, "timestamp") and hasattr(v, "data"):
            v.timestamp = -1.0


class DatasetResetEnv:
    def __init__(self, env, dataset: ResetDataset, max_episode_steps: int, slip_friction: float | None,
                 slip_friction_steps: int, seed: int = 0, margin_key: str = "safety_"):
        self.env, self.base = env, env.base_env
        base = self.base
        self.ds = dataset
        self.robot, self.cmd, self.ladder = base.robot, base.command_manager, base.ladder
        self.N, self.dev = base.num_envs, base.device
        self.max_episode_steps = int(max_episode_steps)
        self.margin_key = margin_key
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

        # per-env state
        N, dev = self.N, self.dev
        self.sample_id = torch.zeros(N, dtype=torch.long, device=dev)      # index into dataset.index
        self.ep_t = torch.zeros(N, dtype=torch.long, device=dev)
        self.friction_left = torch.zeros(N, dtype=torch.long, device=dev)   # steps of low friction left
        self._pending = None   # (env_ids, sample ids) consumed by the patched sample_init / _reset
        self.td = None

        # foot shapes for the slip low-friction window (same bookkeeping as record_failures.Perturber)
        import numpy as np
        r = self.robot
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = [r.body_names.index(f) for f in feet]
        n_shapes = [r._physics_sim_view.create_rigid_body_view(lp).max_shapes for lp in r.root_physx_view.link_paths[0]]
        cum = np.cumsum([0] + n_shapes)
        self.foot_shape_ids = [torch.arange(cum[b], cum[b + 1]) for b in self.foot_ids]
        self.materials = r.root_physx_view.get_material_properties().clone()  # cpu [N, S, 3], the DR values
        self.slip_friction = slip_friction
        self.slip_friction_steps = int(slip_friction_steps) if slip_friction is not None else 0

        self.n_objects = self.ladder.num_objects
        am = base.action_manager
        self.action_manager = am

        self._orig_sample_init = self.cmd.sample_init
        self.cmd.sample_init = self._sample_init
        self._orig_reset = base._reset
        base._reset = self._reset_patched

    # ------------------------------------------------------------------ reset internals
    def _sample_init(self, env_ids: torch.Tensor):
        out = self._orig_sample_init(env_ids)
        if self._pending is None:
            return out
        ids, sid = self._pending
        assert torch.equal(ids.sort().values, env_ids.sort().values), "reset ids mismatch"
        ids = env_ids
        sid = self.sample_id[ids]
        rf = self.ds.index[sid]
        r, f = rf[:, 0], rf[:, 1]
        s = self.ds.state
        origin = self.base.scene.env_origins[ids]
        pose = torch.cat([s["robot_root_pos"][r, f] + origin, s["robot_root_quat"][r, f]], -1)
        vel = torch.cat([s["root_lin_vel"][r, f], s["root_ang_vel"][r, f]], -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
        self.robot.write_root_com_velocity_to_sim(vel, env_ids=ids)
        self.robot.write_joint_state_to_sim(s["robot_joint_pos"][r, f], s["robot_joint_vel"][r, f], env_ids=ids)
        # ladder: recorded poses (env frame) -> world; PhysX wants xyzw
        lp = s["ladder_pos"][r, f] + origin[:, None]
        lq = s["ladder_quat"][r, f][..., [1, 2, 3, 0]]
        obj = torch.arange(self.n_objects, device=self.dev)[:, None]
        indices = (obj * self.N + ids[None]).reshape(-1)
        pose_flat = self.ladder.root_physx_view.get_transforms()
        pose_flat[indices] = torch.cat([lp, lq], -1).transpose(0, 1).reshape(-1, 7)
        self.ladder.root_physx_view.set_transforms(pose_flat, indices)
        # current link poses for every reader below (obs resets, command update)
        self.base.sim.physics_sim_view.update_articulations_kinematic()
        _invalidate(self.robot.data)
        _invalidate(self.ladder.data)
        self.cmd.t[ids] = f
        return out

    def _reset_patched(self, tensordict=None, **kwargs):
        td = self._orig_reset(tensordict, **kwargs)
        if self._pending is None:
            return td
        ids, _ = self._pending
        rf = self.ds.index[self.sample_id[ids]]
        r, f = rf[:, 0], rf[:, 1]
        # actions: history and filtered action as if the recorded actions had been applied
        am, act = self.action_manager, self.ds.state["action"]
        H = am.action_buf.shape[-1]
        for j in range(H):
            am.action_buf[ids, :, j] = act[r, (f - j).clamp_min(0)]
        am.applied_action[ids] = act[r, f]
        # slip low-friction window still active at frame f -> keep the foot slippery for the remaining steps
        self._apply_slip_friction(ids, r, f)
        # Observations as after a real step into frame f. A step runs: observation update() callbacks (with the
        # command refs of the previous step, t = f - 1), then command.update() (refs at f, t -> f + 1), then compute().
        # Many terms cache their value in update() (ref_*_future_b, diff_body_*, body_pos_b, ladder_pos_b, ...), so
        # the reset envs replay that order. The other envs replay the refs they already had (t - 2 -> t) and get their
        # observation-term buffers restored, so nothing changes for them.
        others = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        others[ids] = False
        self.cmd.t[others] -= 2
        self.cmd.t[ids] = (f - 1).clamp_min(0)
        self.cmd.update()   # reset envs: refs at f - 1, t -> f
        self._update_observation_terms(others, ids, r, f)
        self.cmd.update()   # reset envs: refs at f, t -> f + 1; others: back to their refs and t
        self.cmd.t[ids] = f + 1  # (f = 0: the first update was clamped to t = 0)
        full = TensorDict({}, [self.N], device=self.dev)
        self.base._compute_observation(full)
        for k in full.keys():
            td.get(k)[ids] = full.get(k)[ids]
        self.ep_t[ids] = 0
        return td

    def _update_observation_terms(self, keep: torch.Tensor, ids: torch.Tensor, r: torch.Tensor, f: torch.Tensor):
        """Run post_step() (per-substep caches, e.g. joint_pos_history's) and update() of every observation term as a
        step would; rows `keep` [N] of every per-env tensor attribute are restored afterwards. The reset envs then get
        their proprioceptive histories from the recorded frames f - j (see _fill_histories)."""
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
                self._fill_histories(func, ids, r, f)

    def _fill_histories(self, func, ids, r, f):
        """History buffers [N, H, D] (index j = j steps ago) of the proprioceptive terms, from frames f - j."""
        name = type(func).__name__
        if name not in ("joint_pos_history", "root_ang_vel_history", "projected_gravity_history"):
            return
        from active_adaptation.envs.mdp.observations.common import random_noise
        from active_adaptation.dohj.dataset import _quat_rotate_inv
        s = self.ds.state
        H = func.buffer.shape[1]
        for j in range(1, H):
            fj = (f - j).clamp_min(0)
            q = s["robot_root_quat"][r, fj]
            if name == "joint_pos_history":
                x = s["robot_joint_pos"][r, fj][:, func.joint_ids]
            elif name == "root_ang_vel_history":
                x = _quat_rotate_inv(q, s["root_ang_vel"][r, fj])
            else:
                x = _quat_rotate_inv(q, torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(len(ids), 3))
            if func.noise_std > 0:
                x = random_noise(x, func.noise_std)
                if name == "projected_gravity_history":
                    x = x / x.norm(dim=-1, keepdim=True)
            func.buffer[ids, j] = x

    def _apply_slip_friction(self, ids, r, f):
        if self.slip_friction_steps <= 0:
            return
        ss = self.ds.slip_step[r]
        # low friction during env steps [ss, ss + steps - 1]; the next step after frame f is f + 1
        left = torch.where(ss >= 0, ss + self.slip_friction_steps - 1 - f, torch.zeros_like(ss))
        left = left.clamp(min=0) * ((f + 1) >= ss)
        self._set_foot_friction(ids, self.ds.slip_foot[r], low=left > 0)
        self.friction_left[ids] = left

    def _set_foot_friction(self, ids, foot, low):
        """low [n] bool: slipping foot to slip_friction; everything else of these envs back to its DR value."""
        mats = self.robot.root_physx_view.get_material_properties().clone()
        ids_cpu, foot, low = ids.cpu(), foot.cpu(), low.cpu()
        for side in (0, 1):
            sh = self.foot_shape_ids[side]
            mats[ids_cpu[:, None], sh[None], :2] = self.materials[ids_cpu][:, sh, :2]
            e = ids_cpu[low & (foot == side)]
            if len(e):
                mats[e[:, None], sh[None], :2] = float(self.slip_friction)
        self.robot.root_physx_view.set_material_properties(mats, ids_cpu)

    # ------------------------------------------------------------------ public API
    @torch.inference_mode()
    def reset_envs(self, mask: torch.Tensor | None = None):
        """Reset the masked envs (all if None) to freshly sampled dataset states; returns the tensordict."""
        if mask is None:
            mask = torch.ones(self.N, dtype=torch.bool, device=self.dev)
        ids = mask.nonzero().squeeze(-1)
        if len(ids) == 0:
            return self.td
        self.sample_id[ids] = self.ds.sample(len(ids), self.gen)
        self._pending = (ids, self.sample_id[ids])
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
        """l of the state in td (the safety_ group's first column)."""
        return td.get(self.margin_key)[:, 0]

    @torch.inference_mode()
    def step(self, action: torch.Tensor):
        """Step every env with `action` [N, A]. Returns the transition and resets finished envs.

        out: l (margin of s_t), l_next (of s_{t+1}, before any reset), terminated, truncated, done,
             td_next (observations of s_{t+1}, before the reset, for bootstrapping), and self.td is the
             post-reset tensordict for the next action.
        """
        l = self.margin(self.td)
        td = self.td.clone()
        td.set("action", action)
        td = self.env.step(td)
        nxt = td["next"]
        self.ep_t += 1
        # slip friction window bookkeeping
        if self.slip_friction_steps > 0:
            ending = (self.friction_left == 1).nonzero().squeeze(-1)
            self.friction_left = (self.friction_left - 1).clamp_min(0)
            if len(ending):
                self._set_foot_friction(ending, torch.zeros_like(ending), torch.zeros_like(ending, dtype=torch.bool))
        l_next = self.margin(nxt)
        terminated = l_next > 0
        truncated = ~terminated & ((self.ep_t >= self.max_episode_steps) | nxt["truncated"].reshape(-1))
        done = terminated | truncated
        td_next = step_mdp(td).clone()
        self.td = td_next.clone()
        out = {"l": l, "l_next": l_next, "terminated": terminated, "truncated": truncated, "done": done,
               "td_next": td_next, "sample_id": self.sample_id.clone(), "ep_t": self.ep_t.clone()}
        self.reset_envs(done)
        return out

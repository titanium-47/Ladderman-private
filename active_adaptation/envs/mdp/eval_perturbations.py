"""Evaluation-time ladder perturbations (not used in training).

Each term is a `Randomization` that fires once per episode, at a time sampled uniformly from
`start_time_range` (seconds since the episode started). The draw is independent per env and per episode.
Enable one by adding it to `task.randomization`, e.g. with the ready-made configs in `cfg/task/eval/`:

    python scripts/play.py task=teacher +task/eval=shaky_rungs ...
    python scripts/record_rollout.py expert_dir=... eval_env=shaky_rungs

All terms work for any rung spacing, inclination and ladder randomization: they never rebuild the
ladder from the nominal config. At the trigger time they read each env's current rung poses back from
PhysX and perturb those.

Object order in the ladder collection (see `create_ladder_cfg`): rung_0 .. rung_{R-1}, rail_left,
rail_right. PhysX view index of object k in env e is `k * num_envs + e`.

Ladder observation: the policy observes the pose of one rung (`ladder_pos_b` / `ladder_heading_b`,
rung 0 by default). If that rung shakes or is removed, the observation would change with it.
With `freeze_ladder_obs=True` (the default), the observations keep the ladder pose from just before the
event, which is what a whole-ladder pose estimate would report. The perturbation then stays purely physical.
The terms publish two pose getters, both computed when they are called (no dependence on the order
in which update callbacks run): `env.ladder_obs_pose_w()` (what the policy observes) and
`env.ladder_live_pose_w()` (the ladder physically in place, e.g. the slippery copy after a friction drop,
used by the tracking command's contact targets). Each returns pos [N, num_objects, 3] and quat wxyz [N, num_objects, 4].

Every term also publishes `env.eval_event` (a dict of [N, ...] tensors, read by `scripts/record_rollout.py`):
    name: str, time: sampled trigger time (s), triggered: bool, plus term-specific entries.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch

from active_adaptation.envs.mdp.base import Randomization


def _xyzw_to_wxyz(q):
    return q[..., [3, 0, 1, 2]]


def _quat_apply_wxyz(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


class _TimedLadderEvent(Randomization):
    """Shared bookkeeping: per-episode trigger time, ladder poses from PhysX, frozen ladder observation."""

    event_name = "event"

    def __init__(
        self,
        env,
        start_time_range: Tuple[float, float] = (1.0, 3.0),
        freeze_ladder_obs: bool = True,
        enabled: bool = True,
    ):
        super().__init__(env)
        self.enabled = enabled
        self.start_time_range = (float(start_time_range[0]), float(start_time_range[1]))
        self.freeze_ladder_obs = freeze_ladder_obs
        self.ladder = self.env.ladder
        self.view = self.ladder.root_physx_view
        self.num_objects = self.ladder.num_objects
        self.num_rungs = int(self.env.cfg.command.ladder_config.get("num_rungs", self.num_objects - 2))
        assert self.num_objects == self.num_rungs + 2, "ladder must be rung_0..rung_{R-1} + 2 rails"
        self.physics_dt = float(self.env.physics_dt)
        self.step_dt = float(self.env.step_dt)

        N = self.num_envs
        self.t_event = torch.full((N,), float("inf"), device=self.device)
        self.triggered = torch.zeros(N, dtype=torch.bool, device=self.device)
        self.obs_pos_w = torch.zeros(N, self.num_objects, 3, device=self.device)
        self.obs_quat_w = torch.zeros(N, self.num_objects, 4, device=self.device)
        self.obs_quat_w[..., 0] = 1.0
        # a ladder pose randomization re-places every object at reset; otherwise we restore poses ourselves
        self.ladder_replaced_on_reset = any(
            k in self.env.randomizations and getattr(self.env.randomizations[k], "enabled", True)
            for k in ("ladder_geometry_randomization", "ladder_inclination_me_randomization")
        )
        self.event = {"name": self.event_name, "time": self.t_event, "triggered": self.triggered}
        if not self.enabled:  # nothing is published, the policy sees the live ladder
            self.freeze_ladder_obs = False
            return
        if getattr(self.env, "eval_event", None) is not None:
            raise ValueError(f"only one eval perturbation per env ({self.env.eval_event['name']} and {self.event_name})")
        self.env.eval_event = self.event
        # pose sources, computed on demand so that no update ordering is assumed
        self.env.ladder_live_pose_w = self.live_pose_w  # the ladder physically in place (command contact targets)
        self.env.ladder_obs_pose_w = self.obs_pose_w    # what the policy observes (frozen or live)

    # ---- helpers
    def object_indices(self, env_ids: torch.Tensor, obj_ids: torch.Tensor | None = None) -> torch.Tensor:
        """PhysX view indices [len(obj_ids) * len(env_ids)] (object-major)."""
        if obj_ids is None:
            obj_ids = torch.arange(self.num_objects, device=env_ids.device)
        return (obj_ids.unsqueeze(1) * self.num_envs + env_ids.unsqueeze(0)).reshape(-1)

    def ladder_transforms(self) -> torch.Tensor:
        """Current PhysX poses [N, num_objects, 7] (pos, quat xyzw)."""
        return self.view.get_transforms().reshape(self.num_objects, self.num_envs, 7).transpose(0, 1).clone()

    def write_transforms(self, env_ids: torch.Tensor, obj_ids: torch.Tensor, poses: torch.Tensor):
        """Teleport objects: poses [len(env_ids), len(obj_ids), 7] (pos, quat xyzw)."""
        idx = self.object_indices(env_ids, obj_ids)
        full = self.view.get_transforms().clone()
        full[idx] = poses.transpose(0, 1).reshape(-1, 7)
        self.view.set_transforms(full, idx)

    def elapsed(self, substep: int) -> torch.Tensor:
        """Episode time (s) at the END of the physics substep that is about to run."""
        return self.env.episode_length_buf.float() * self.step_dt + (substep + 1) * self.physics_dt

    # ---- hooks for subclasses
    def on_trigger(self, env_ids: torch.Tensor, poses: torch.Tensor, substep: int):
        raise NotImplementedError

    def while_active(self, substep: int):
        pass

    def on_reset(self, env_ids: torch.Tensor, was_triggered: torch.Tensor):
        pass

    # ---- Randomization API
    def reset(self, env_ids: torch.Tensor):
        if not self.enabled or len(env_ids) == 0:
            return
        was = self.triggered[env_ids].clone()
        self.on_reset(env_ids, was)
        self.t_event[env_ids] = torch.empty(len(env_ids), device=self.device).uniform_(*self.start_time_range)
        self.triggered[env_ids] = False

    def step(self, substep: int):
        if not self.enabled:
            return
        fire = (~self.triggered) & (self.elapsed(substep) >= self.t_event)
        if fire.any():
            env_ids = fire.nonzero().squeeze(-1)
            poses = self.ladder_transforms()[env_ids]
            self.obs_pos_w[env_ids] = poses[..., :3]
            self.obs_quat_w[env_ids] = _xyzw_to_wxyz(poses[..., 3:7])
            self.triggered[env_ids] = True
            self.on_trigger(env_ids, poses, substep)
        if self.triggered.any():
            self.while_active(substep)

    def live_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """World pose of the ladder physically in place, [N, num_objects, 3] pos and [..., 4] quat wxyz."""
        return self.ladder.data.object_pos_w, self.ladder.data.object_quat_w

    def obs_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Ladder pose for the policy: frozen at the pre-event pose once triggered (if freeze_ladder_obs)."""
        pos, quat = self.live_pose_w()
        if not self.freeze_ladder_obs:
            return pos, quat
        m = self.triggered.view(-1, 1, 1)
        return torch.where(m, self.obs_pos_w, pos), torch.where(m, self.obs_quat_w, quat)


class shaky_rungs(_TimedLadderEvent):
    """Every rung oscillates horizontally from its pose at the trigger time t0:

        x_k(t) = a_k * sin(p_k * theta),  theta = 2 pi (t - t0)

    a_k ~ U(amplitude_range) (m) and p_k ~ U(frequency_range) are sampled independently per rung,
    per env and per episode. With theta = 2 pi (t - t0), p_k is the oscillation frequency in Hz.
    `axis="lateral"` moves the rung along its own long axis (side to side). `"fore_aft"` moves it along
    the horizontal axis perpendicular to that, towards / away from the robot. Both are computed
    from each rung's orientation. The rails do not move.

    Driving the rungs: the GPU pipeline has neither kinematic targets nor kinematic velocities. A teleported
    kinematic rung has zero velocity, so it would slide under a hand without dragging it. The eval config
    therefore spawns the rungs as heavy, gravity-free dynamic bodies (`ladder_config.dynamic_rungs=true`,
    rung-rail collisions filtered). Every physics step this term puts each rung at its analytic pose and
    writes the analytic velocity dx/dt. The contact solver then sees the real rung velocity, and the
    rung's mass keeps the robot from pushing it off its path within a step. Before t0 the rungs are held at
    their reset pose with zero velocity. With kinematic rungs the term falls back to teleporting them
    (position only).
    """

    event_name = "shaky_rungs"

    def __init__(
        self,
        env,
        amplitude_range: Tuple[float, float] = (0.0, 0.5),
        frequency_range: Tuple[float, float] = (0.0, 1.0),
        axis: str = "lateral",
        **kwargs,
    ):
        super().__init__(env, **kwargs)
        assert axis in ("lateral", "fore_aft"), axis
        self.axis = axis
        self.amplitude_range = tuple(float(x) for x in amplitude_range)
        self.frequency_range = tuple(float(x) for x in frequency_range)
        self.dynamic = bool(self.env.cfg.command.ladder_config.get("dynamic_rungs", False))
        if not self.dynamic:
            print("[shaky_rungs] WARNING: kinematic rungs -> position-only shaking (set ladder_config.dynamic_rungs=true)")
        N, R = self.num_envs, self.num_rungs
        self.amp = torch.zeros(N, R, device=self.device)
        self.freq = torch.zeros(N, R, device=self.device)
        self.hold = torch.zeros(N, R, 7, device=self.device)  # pose at reset (before t0) / at t0
        self.need_capture = torch.ones(N, dtype=torch.bool, device=self.device)
        self.dir = torch.zeros(N, R, 3, device=self.device)
        self.t0 = torch.zeros(N, device=self.device)
        self.rung_ids = torch.arange(R, device=self.device)
        self.all_env_ids = torch.arange(N, device=self.device)
        self.rung_idx = self.object_indices(self.all_env_ids, self.rung_ids)  # object-major
        self.event.update(amplitude=self.amp, frequency=self.freq)

    def on_trigger(self, env_ids, poses, substep):
        n = len(env_ids)
        self.amp[env_ids] = torch.empty(n, self.num_rungs, device=self.device).uniform_(*self.amplitude_range)
        self.freq[env_ids] = torch.empty(n, self.num_rungs, device=self.device).uniform_(*self.frequency_range)
        rung = poses[:, : self.num_rungs]
        if self.dynamic:  # oscillate around the held pose (identical up to float noise)
            rung = self.hold[env_ids]
        self.hold[env_ids] = rung
        # rung long axis = local x of the cuboid (size = (rung_length, rung_width, rung_height))
        q = _xyzw_to_wxyz(rung[..., 3:7])
        long_axis = _quat_apply_wxyz(q, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand_as(q[..., :3]))
        lateral = long_axis.clone()
        lateral[..., 2] = 0.0
        lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if self.axis == "lateral":
            d = lateral
        else:
            up = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand_as(lateral)
            d = torch.cross(up, lateral, dim=-1)
        self.dir[env_ids] = d
        # start of the substep that is about to run; x(t0) = 0, so the motion is continuous
        self.t0[env_ids] = self.elapsed(substep)[env_ids] - self.physics_dt

    def step(self, substep: int):
        if not self.enabled:
            return
        if self.dynamic and self.need_capture.any():
            ids = self.need_capture.nonzero().squeeze(-1)
            self.hold[ids] = self.ladder_transforms()[ids, : self.num_rungs]
            self.need_capture[ids] = False
        super().step(substep)
        if self.dynamic:
            self.drive(substep)
        elif self.triggered.any():
            self.drive(substep)

    def drive(self, substep: int):
        """Write the rung poses at the start of this substep (+ velocities for dynamic rungs)."""
        trig = self.triggered.unsqueeze(1).float()
        t = (self.elapsed(substep) - self.physics_dt - self.t0).clamp_min(0.0).unsqueeze(1)  # [N, 1]
        w = self.freq * 2.0 * math.pi  # [N, R]
        x = trig * self.amp * torch.sin(w * t)
        xdot = trig * self.amp * w * torch.cos(w * t)
        if not self.dynamic:  # teleport only the triggered envs, to the pose at the END of the substep
            ids = self.triggered.nonzero().squeeze(-1)
            t_end = t[ids] + self.physics_dt
            x_end = self.amp[ids] * torch.sin(w[ids] * t_end)
            target = self.hold[ids].clone()
            target[..., :3] += self.dir[ids] * x_end.unsqueeze(-1)
            self.write_transforms(ids, self.rung_ids, target)
            return
        pose = self.hold.clone()
        pose[..., :3] += self.dir * x.unsqueeze(-1)
        vel = torch.zeros(self.num_envs, self.num_rungs, 6, device=self.device)
        vel[..., :3] = self.dir * xdot.unsqueeze(-1)
        full_pose = self.view.get_transforms().clone()
        full_pose[self.rung_idx] = pose.transpose(0, 1).reshape(-1, 7)
        self.view.set_transforms(full_pose, self.rung_idx)
        full_vel = self.view.get_velocities().clone()
        full_vel[self.rung_idx] = vel.transpose(0, 1).reshape(-1, 6)
        self.view.set_velocities(full_vel, self.rung_idx)

    def reset(self, env_ids):
        super().reset(env_ids)
        if self.enabled and len(env_ids):
            self.need_capture[env_ids] = True

    def on_reset(self, env_ids, was_triggered):
        ids = env_ids[was_triggered]
        if len(ids) and not self.ladder_replaced_on_reset:
            self.write_transforms(ids, self.rung_ids, self.hold[ids])


class ladder_friction_drop(_TimedLadderEvent):
    """At the trigger time, the friction of the whole ladder (rungs + rails) drops to `friction`.

    PhysX combines the two materials of a contact using the combine mode with the higher priority
    (average < min < multiply < max). The robot's links use "average", so a ladder material with
    friction_combine_mode="min" gives a contact friction of min(robot, ladder) = `friction`, whatever
    the robot's own (randomized, up to 7.2) friction is.

    Changing the ladder material at runtime does not work. `set_material_properties` reads back the new
    values, but contacts made after it still behave like "average": the measured |F_friction| / |F_normal|
    is about 0.7 with friction 0.001. So the scene spawns a second, slippery copy of the ladder
    (`LadderEnv.ladder_slippery`, material `friction` + "min", light blue) under the ground. At the trigger time it is
    teleported onto the current PhysX pose of every ladder object, and the original ladder is teleported
    away. Before the drop, the contacts are exactly as in training (the original ladder keeps its material).
    The measured friction/normal ratio of hand and foot contacts on the slippery ladder is 0.0011.
    `env.ladder_render_slippery` [N] tells the recorder which ladder is in place.
    """

    event_name = "ladder_friction_drop"

    def __init__(self, env, friction: float = 0.001, away_depth: float = 50.0, **kwargs):
        super().__init__(env, **kwargs)
        self.friction = float(friction)
        self.away_depth = float(away_depth)
        if not self.enabled:
            return
        self.slip = getattr(self.env, "ladder_slippery", None)
        if self.slip is None:
            raise ValueError("ladder_friction_drop: the scene has no slippery ladder copy (LadderEnv.setup_scene adds it "
                             "when task.randomization.ladder_friction_drop is enabled)")
        assert self.slip.num_objects == self.num_objects
        self.slip_view = self.slip.root_physx_view
        self.check_combine_mode()
        self.p0 = torch.zeros(self.num_envs, self.num_objects, 7, device=self.device)
        self.env.ladder_render_slippery = self.triggered
        self.event.update(friction=torch.full((self.num_envs,), self.friction, device=self.device))

    def live_pose_w(self):
        # after the swap the original ladder is under the ground; the slippery copy is the one in place
        m = self.triggered.view(-1, 1, 1)
        return (torch.where(m, self.slip.data.object_pos_w, self.ladder.data.object_pos_w),
                torch.where(m, self.slip.data.object_quat_w, self.ladder.data.object_quat_w))

    def check_combine_mode(self):
        import omni.usd
        from pxr import Usd, UsdShade

        stage = omni.usd.get_context().get_stage()
        modes, frictions = set(), set()
        for cfg in self.slip.cfg.rigid_objects.values():
            path = cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
            root = stage.GetPrimAtPath(path)
            assert root.IsValid(), f"slippery ladder prim {path} not found"
            for p in Usd.PrimRange(root):
                mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
                if mat:
                    attr = mat.GetPrim().GetAttribute("physxMaterial:frictionCombineMode")
                    modes.add(attr.Get() if attr and attr.HasAuthoredValue() else "average")
                    for a in ("physics:staticFriction", "physics:dynamicFriction"):
                        frictions.add(round(float(mat.GetPrim().GetAttribute(a).Get()), 6))
        self.combine_modes = modes
        if modes != {"min"} or frictions != {round(self.friction, 6)}:
            raise ValueError(f"ladder_friction_drop: slippery ladder material combine modes {modes}, frictions "
                             f"{frictions}; expected {{'min'}} and {{{self.friction}}}")

    def _transforms(self, view):
        return view.get_transforms().reshape(self.num_objects, self.num_envs, 7).transpose(0, 1).clone()

    def _write(self, view, env_ids, poses):
        idx = self.object_indices(env_ids)
        full = view.get_transforms().clone()
        full[idx] = poses.transpose(0, 1).reshape(-1, 7)
        view.set_transforms(full, idx)

    def on_trigger(self, env_ids, poses, substep):
        self.p0[env_ids] = poses
        self._write(self.slip_view, env_ids, poses)
        away = poses.clone()
        away[..., 2] -= self.away_depth
        self._write(self.view, env_ids, away)

    def on_reset(self, env_ids, was_triggered):
        ids = env_ids[was_triggered]
        if len(ids) == 0:
            return
        slip = self._transforms(self.slip_view)[ids]
        slip[..., 2] -= self.away_depth
        self._write(self.slip_view, ids, slip)
        if not self.ladder_replaced_on_reset:
            self._write(self.view, ids, self.p0[ids])


class rung_removal(_TimedLadderEvent):
    """At the trigger time, the `num_remove` rungs that carry the most contact force from the robot are removed.

    The force on a rung is the norm of its net contact force, averaged over the last `force_window`
    physics steps. It comes from the contact sensor `ladder_rung_contacts` on the rungs, which the scene
    adds when `task.ladder_rung_contact_sensor=true`. Only the robot can touch a rung (kinematic-kinematic
    and kinematic-static pairs generate no contacts), so this is the force the robot puts on that rung.
    Ties (e.g. no contact at all) are broken by rung index. A removed rung is teleported
    `removal_depth` m below its pose, under the ground plane, so it no longer collides with anything.
    """

    event_name = "rung_removal"

    def __init__(self, env, num_remove: int = 2, force_window: int = 4, removal_depth: float = 50.0, **kwargs):
        super().__init__(env, **kwargs)
        if not self.enabled:
            return
        if "ladder_rung_contacts" not in self.env.scene.sensors:
            raise ValueError("rung_removal needs task.ladder_rung_contact_sensor=true (see cfg/task/eval/rung_removal.yaml)")
        self.sensor = self.env.scene.sensors["ladder_rung_contacts"]
        # sensor body order -> rung index
        names = list(self.sensor.body_names)
        order = [names.index(f"Ladder_rung_{i}") if f"Ladder_rung_{i}" in names else
                 next(j for j, n in enumerate(names) if n.endswith(f"_rung_{i}")) for i in range(self.num_rungs)]
        self.sensor_order = torch.tensor(order, device=self.device)
        self.num_remove = int(num_remove)
        self.removal_depth = float(removal_depth)
        self.force_hist = torch.zeros(force_window, self.num_envs, self.num_rungs, device=self.device)
        self.hist_ptr = 0
        self.removed = torch.full((self.num_envs, self.num_remove), -1, dtype=torch.long, device=self.device)
        self.removed_force = torch.zeros(self.num_envs, self.num_remove, device=self.device)
        self.removed_p0 = torch.zeros(self.num_envs, self.num_remove, 7, device=self.device)
        self.event.update(removed_rungs=self.removed, removed_force=self.removed_force)

    def rung_forces(self) -> torch.Tensor:
        return self.sensor.data.net_forces_w[:, self.sensor_order].norm(dim=-1)  # [N, R]

    def step(self, substep):
        if self.enabled:
            # contact data of the physics step that just finished (sensor data is refreshed on access)
            self.force_hist[self.hist_ptr] = self.rung_forces()
            self.hist_ptr = (self.hist_ptr + 1) % self.force_hist.shape[0]
        super().step(substep)

    def on_trigger(self, env_ids, poses, substep):
        force = self.force_hist[:, env_ids].mean(0)  # [n, R]
        # stable tie-break by rung index: add a tiny decreasing bias
        bias = -1e-6 * torch.arange(self.num_rungs, device=self.device)
        top = torch.topk(force + bias, self.num_remove, dim=-1)
        rung_ids = top.indices  # [n, k]
        self.removed[env_ids] = rung_ids
        self.removed_force[env_ids] = force.gather(1, rung_ids)
        p0 = poses.gather(1, rung_ids.unsqueeze(-1).expand(-1, -1, 7))  # [n, k, 7]
        self.removed_p0[env_ids] = p0
        target = p0.clone()
        target[..., 2] -= self.removal_depth
        idx = (rung_ids * self.num_envs + env_ids.unsqueeze(1)).reshape(-1)
        full = self.view.get_transforms().clone()
        full[idx] = target.reshape(-1, 7)
        self.view.set_transforms(full, idx)

    def on_reset(self, env_ids, was_triggered):
        ids = env_ids[was_triggered]
        if len(ids) and not self.ladder_replaced_on_reset:
            idx = (self.removed[ids] * self.num_envs + ids.unsqueeze(1)).reshape(-1)
            full = self.view.get_transforms().clone()
            full[idx] = self.removed_p0[ids].reshape(-1, 7)
            self.view.set_transforms(full, idx)
        self.removed[env_ids] = -1
        self.removed_force[env_ids] = 0.0


class lambda_reach_push(Randomization):
    """The push of lambda_reach's 37-DoF safety-rollout envs (G1FlatEnvCfg_SAFETY_ROLLOUT, push_by_setting_velocity).

    Every `interval_s` of episode time (4 s: pushes at 4, 8, 12, ... s), dv_x and dv_y are drawn independently from
    N(mean, std) = N(0, 1) m/s in the world frame, redrawn up to `max_attempts` times while outside +-saturation
    (3 m/s) and then set to the mean, and ADDED to the root velocity. The push is applied right before the first
    physics substep of policy step k * interval_s / step_dt, i.e. on the state at exactly t = k * interval_s.

    Publishes env.eval_event (time = first push, triggered = after the first push) with the episode's draws:
    push_dv_w [N, K, 3] (K = pushes that fit in max_episode_length) and num_pushes [N] (pushes applied so far).
    """

    event_name = "lambda_reach_push"

    def __init__(self, env, interval_s: float = 4.0, mean=(0.0, 0.0), std=(1.0, 1.0), saturation=(3.0, 3.0),
                 max_attempts: int = 10, enabled: bool = True):
        super().__init__(env)
        self.enabled = enabled
        self.every = max(1, int(round(float(interval_s) / float(self.env.step_dt))))
        self.mean, self.std, self.sat = [float(m) for m in mean], [float(s) for s in std], [float(s) for s in saturation]
        self.max_attempts = int(max_attempts)
        self.asset = self.env.scene["robot"]
        N, K = self.num_envs, max(1, int(self.env.max_episode_length) // self.every)
        self.push_dv_w = torch.zeros(N, K, 3, device=self.device)
        self.num_pushes = torch.zeros(N, dtype=torch.long, device=self.device)
        self.triggered = torch.zeros(N, dtype=torch.bool, device=self.device)
        self.event = {"name": self.event_name, "time": torch.full((N,), self.every * float(self.env.step_dt),
                                                                  device=self.device),
                      "triggered": self.triggered, "push_dv_w": self.push_dv_w, "num_pushes": self.num_pushes}
        if not self.enabled:
            return
        if getattr(self.env, "eval_event", None) is not None:
            raise ValueError(f"only one eval perturbation per env ({self.env.eval_event['name']} and {self.event_name})")
        self.env.eval_event = self.event

    def _sample(self, n: int) -> torch.Tensor:
        out = torch.zeros(n, 3, device=self.device)
        for a in range(2):
            v = self.mean[a] + self.std[a] * torch.randn(n, device=self.device)
            bad = (v < -self.sat[a]) | (v > self.sat[a])
            for _ in range(self.max_attempts):
                if not bad.any():
                    break
                v[bad] = self.mean[a] + self.std[a] * torch.randn(int(bad.sum()), device=self.device)
                bad = (v < -self.sat[a]) | (v > self.sat[a])
            v[bad] = self.mean[a]
            out[:, a] = v
        return out

    def reset(self, env_ids: torch.Tensor):
        if not self.enabled or len(env_ids) == 0:
            return
        K = self.push_dv_w.shape[1]
        self.push_dv_w[env_ids] = self._sample(len(env_ids) * K).view(len(env_ids), K, 3)
        self.num_pushes[env_ids] = 0
        self.triggered[env_ids] = False

    def step(self, substep: int):
        if not self.enabled or substep != 0:
            return
        t = self.env.episode_length_buf  # policy steps completed in this episode
        k = self.num_pushes
        due = (t > 0) & (t % self.every == 0) & (t // self.every == k + 1) & (k < self.push_dv_w.shape[1])
        if not due.any():
            return
        ids = due.nonzero().squeeze(-1)
        vel = self.asset.data.root_com_vel_w[ids].clone()
        vel[:, :3] += self.push_dv_w[ids, k[ids]]
        self.asset.write_root_com_velocity_to_sim(vel, env_ids=ids)
        self.num_pushes[ids] += 1
        self.triggered[ids] = True

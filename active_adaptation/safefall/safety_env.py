"""Expert-in-the-loop environment for the SafeFall safety policy.

Each env cycles through:
    1. expert phase: the ladder expert climbs from a random phase of the clip (on the ladder). After
       U(delay_s) s it is perturbed (push / slip / push_slip, the same perturbations as record_failures.py).
       The GRU fall predictor runs every step from the reset on.
    2. safety phase: as soon as P(fall) > threshold, control goes to the safety policy for `episode_steps`
       steps (SafeFall: 40 steps = 0.8 s, from the fall detection to the end of the ground impact). These are
       the only steps the learners see. The reward is the damage-aware reward (damage.py), nothing else.
    3. reset. Envs whose predictor never fires within `expert_timeout_s` s of the perturbation, or that fall
       without a detection, are reset as well and only counted in the stats.
This replaces SafeFall's Stage II initial states ("dataset states the predictor classifies as unsafe") with states
produced online by the same expert + perturbation + predictor, so the ladder, the contacts and the expert's
history are consistent.

Safety-policy observations (SafeFall Sec. IV-B), stacked over `history` steps:
    actor:  pelvis roll / pitch, base angular velocity (body), projected gravity, joint positions (rel. default),
            joint velocities, previous action. Observation noise as in Table II.
    critic: the noiseless actor observation + root position (env frame) and linear velocity, centre of mass
            (relative to the root), and the time in the safety episode.
Actions: target joint positions through the expert's JointPosition action manager (same scaling, delay and
filter), bounded by the soft joint limits.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict
from torchrl.envs.utils import step_mdp

from active_adaptation.safefall.damage import DamageReward
from active_adaptation.safefall.predictor import predictor_features, quat_rotate_inv, roll_pitch

EXPERT, SAFE = 0, 1


def _where_td(mask, a, b):
    """Leaf-wise where(mask, a, b) over two tensordicts with the same keys (mask: [N])."""
    out = b.clone()
    for k in a.keys(True, True):
        va, vb = a.get(k), b.get(k)
        if not isinstance(va, torch.Tensor) or va.shape[:1] != mask.shape:
            continue
        m = mask.reshape(-1, *([1] * (va.dim() - 1)))
        out.set(k, torch.where(m, va, vb))
    return out


class SafetyEnv:
    def __init__(self, cfg, env, expert_policy, predictor, perturber_cls):
        self.cfg = cfg
        self.env, self.expert = env, expert_policy
        base = env.base_env
        self.base = base
        self.robot, self.cmd = base.robot, base.command_manager
        self.N, self.dev, self.dt = base.num_envs, base.device, base.step_dt
        N, dev = self.N, self.dev
        self.predictor = predictor
        self.threshold = float(cfg.get("threshold", None) or predictor.threshold.item())
        self.L = int(cfg.episode_steps)
        self.H = int(cfg.history)
        self.damage = DamageReward(base, cfg.reward)

        # perturbations, sampled per env at each reset
        self.pert = perturber_cls(cfg, base)
        cs = base.scene["contact_forces"]
        self.contact_foot_ids = [cs.body_names.index(f) for f in ["left_ankle_roll_link", "right_ankle_roll_link"]]

        # random start phase inside the on-ladder window (reference hand-rung contact labels)
        T = int(self.cmd.dataset.lengths[0].item())
        oc = self.cmd._object_contact[:T].cpu().numpy()
        on = (oc > 0).any(-1).nonzero()[0]
        max_needed = int((cfg.perturb.delay_s[1] + cfg.expert_timeout_s) / self.dt) + self.L
        lo = max(int(on[0]) - int(cfg.perturb.delay_s[0] / self.dt), 0)
        hi = max(min(int(on[-1]), T - max_needed - 2), lo + 1)
        self.cmd.reset_range = (lo, hi)
        base.train()  # random start phase + reset pose noise (training mode of the tracking command)

        # action space: the expert's action manager; bounds from the soft joint limits
        am = base.action_manager
        self.act_joint_ids = am.joint_ids
        self.A = am.action_dim
        lim = self.robot.data.soft_joint_pos_limits[0, am.joint_ids]  # [A, 2]
        d0 = am.default_joint_pos[0, am.joint_ids]
        self.act_lo = (lim[:, 0] - d0) / am.action_scaling
        self.act_hi = (lim[:, 1] - d0) / am.action_scaling
        self.act_scale = torch.maximum(self.act_lo.abs(), self.act_hi.abs())  # symmetric half-range around 0

        # state
        self.t = 0
        self.phase = torch.full((N,), EXPERT, dtype=torch.long, device=dev)
        self.ep_t = torch.zeros(N, dtype=torch.long, device=dev)      # steps since reset
        self.safe_t = torch.zeros(N, dtype=torch.long, device=dev)    # steps in the safety phase
        self.h = predictor.init_hidden(N, dev)
        self.prev_action = torch.zeros(N, self.A, device=dev)
        self.obs_dim = 2 + 3 + 3 + 2 * self.robot.num_joints + self.A
        self.hist = torch.zeros(N, self.H, self.obs_dim, device=dev)       # noisy, for the actor
        self.hist_clean = torch.zeros(N, self.H, self.obs_dim, device=dev)
        self.p_fall = torch.zeros(N, device=dev)
        self.stats = {k: 0 for k in ["episodes", "triggered", "triggered_before_perturb", "timeouts", "missed_falls"]}
        self.default_joint_pos = self.robot.data.default_joint_pos.clone()
        self.masses = self.robot.root_physx_view.get_masses().to(dev)
        self.td = None

    # ------------------------------------------------------------------ observations
    def _proprio(self):
        r = self.robot
        q = r.data.root_link_quat_w
        g = quat_rotate_inv(q, torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(self.N, 3))
        return torch.cat([roll_pitch(q), quat_rotate_inv(q, r.data.root_com_ang_vel_w), g,
                          r.data.joint_pos - self.default_joint_pos, r.data.joint_vel, self.prev_action], -1)

    def _noise(self):
        n = self.cfg.obs_noise
        nj = self.robot.num_joints
        scale = torch.cat([torch.full((2,), n.rpy), torch.full((3,), n.ang_vel), torch.full((3,), n.gravity),
                           torch.full((nj,), n.joint_pos), torch.full((nj,), n.joint_vel), torch.zeros(self.A)]).to(self.dev)
        return (torch.rand(self.N, self.obs_dim, device=self.dev) * 2 - 1) * scale

    def _push_history(self, env_ids=None):
        o = self._proprio()
        if env_ids is None:
            self.hist_clean = torch.cat([o[:, None], self.hist_clean[:, :-1]], 1)
            self.hist = torch.cat([(o + self._noise())[:, None], self.hist[:, :-1]], 1)
        else:  # fill the whole history (after a reset)
            self.hist_clean[env_ids] = o[env_ids, None].expand(-1, self.H, -1)
            self.hist[env_ids] = o[env_ids, None].expand(-1, self.H, -1)

    def actor_obs(self):
        return self.hist.reshape(self.N, -1)

    def critic_obs(self):
        r = self.robot
        root = r.data.root_link_pos_w
        com = (r.data.body_com_pos_w * self.masses[..., None]).sum(1) / self.masses.sum(1, keepdim=True)
        return torch.cat([self.hist_clean.reshape(self.N, -1), root - self.base.scene.env_origins,
                          r.data.root_com_lin_vel_w, quat_rotate_inv(r.data.root_link_quat_w, com - root),
                          (self.safe_t.float() / self.L)[:, None]], -1)

    @property
    def actor_dim(self):
        return self.H * self.obs_dim

    @property
    def critic_dim(self):
        return self.H * self.obs_dim + 10

    # ------------------------------------------------------------------ reset / step
    @torch.inference_mode()
    def reset(self):
        """Everything runs in inference mode (Isaac Lab buffers are inference tensors); clone outputs to train."""
        td = self.env.reset()
        self.td = td.clone()
        ids = torch.arange(self.N, device=self.dev)
        self._reset_state(ids)
        return self.actor_obs(), self.critic_obs()

    def _reset_state(self, ids):
        self.phase[ids] = EXPERT
        self.ep_t[ids] = 0
        self.safe_t[ids] = 0
        self.h[:, ids] = 0
        self.prev_action[ids] = 0
        self.p_fall[ids] = 0
        self.pert.resample(ids, self.t)
        self._push_history(ids)

    def _reset_envs(self, mask):
        ids = mask.nonzero().squeeze(-1)
        if len(ids) == 0:
            return
        with torch.inference_mode():
            td_r = self.env.reset(TensorDict({"_reset": mask[:, None]}, [self.N], device=self.dev))
            self.td = _where_td(mask, td_r, self.td)
        self._reset_state(ids)

    def safe_mask(self):
        return self.phase == SAFE

    @torch.inference_mode()
    def step(self, safe_action: torch.Tensor):
        """safe_action [N, A] (used where phase == SAFE). Returns a dict with, for the envs that acted with the
        safety policy this step (`acted`): reward, terms, done; and the next observations of every env."""
        r = self.robot
        acted = self.phase == SAFE
        foot_force = self.base.scene["contact_forces"].data.net_forces_w[:, self.contact_foot_ids].norm(dim=-1)
        self.pert.apply(self.t, foot_force)
        with torch.inference_mode():
            td = self.expert(self.td.clone())
            a = td["action"].clone()
        a_safe = torch.maximum(torch.minimum(safe_action, self.act_hi), self.act_lo)
        a = torch.where(acted[:, None], a_safe, a)
        td.set("action", a)
        with torch.inference_mode():
            td = self.env.step(td)
            self.td = step_mdp(td)
        self.t += 1
        self.ep_t += 1
        self.prev_action = a.clone()

        reward, terms = self.damage()
        self.safe_t += acted.long()
        self._push_history()

        # predictor on every env
        feat = predictor_features(r.data.root_link_quat_w, r.data.root_com_ang_vel_w, r.data.joint_pos,
                                  r.data.joint_vel, self.default_joint_pos)
        self.p_fall, self.h = self.predictor.step(feat, self.h)

        done = acted & (self.safe_t >= self.L)
        first = self.pert.first_step()  # global step of the perturbation (-1 = none)
        perturbed = (first >= 0) & (self.t > first)
        expert = self.phase == EXPERT
        trigger = expert & (self.p_fall > self.threshold) & (self.ep_t >= int(self.cfg.min_expert_steps))
        if not self.cfg.get("allow_trigger_before_perturb", True):
            trigger &= perturbed
        # falls the predictor missed (expert phase, pelvis already low) and timeouts
        low = r.data.root_link_pos_w[:, 2] < float(self.cfg.missed_fall_z)
        missed = expert & ~trigger & low
        timeout = expert & ~trigger & perturbed & ((self.t - first) * self.dt > float(self.cfg.expert_timeout_s))
        self.phase = torch.where(trigger, torch.full_like(self.phase, SAFE), self.phase)
        self.stats["triggered"] += int(trigger.sum())
        self.stats["triggered_before_perturb"] += int((trigger & ~perturbed).sum())
        self.stats["timeouts"] += int(timeout.sum())
        self.stats["missed_falls"] += int(missed.sum())
        self.stats["episodes"] += int(done.sum())
        out = {"acted": acted, "reward": reward, "terms": terms, "done": done, "trigger": trigger,
               "actor_obs_pre_reset": self.actor_obs().clone(), "critic_obs_pre_reset": self.critic_obs().clone()}
        self._reset_envs(done | missed | timeout)
        out["actor_obs"], out["critic_obs"] = self.actor_obs(), self.critic_obs()
        out["safe"] = self.safe_mask()
        return out

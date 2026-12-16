"""Expert PPO with a second, separately normalized advantage (safety methods M1 / M2).

M1 (aux="damage"): the damage penalty terms (cfg/task/damage/damage_penalty.yaml) form their own reward group,
    hence their own critic head. A_aux = GAE advantage of that group.
M2 (aux="avoid"): a separate safety critic V_s(s) is trained on DOHJ-PPO's Avoid lambda-returns
    (active_adaptation/dohj/avoid.py) with q = -l, l = ground_contact_margin (the `safety_` observation group,
    +1 = a non-foot link on the ground). A_aux = R_avoid - V_s. The expert rewards are unchanged.

In both cases A_exp is the unchanged teacher advantage over the expert reward groups (scale, sum), and

    A = normalize(w_exp * n(A_exp) + w_aux * n(A_aux))

where n() is either the per-batch standardization (adv_norm="batch") or a standardization by an EMA of the batch
mean / std across iterations (adv_norm="ema"). The EMA version does not blow up the aux advantage in batches with
almost no safety events (see scripts/safety_methods/check_mixing.py).

Initialization from the expert checkpoint: the actor and encoder load as is; the critic loads the heads it has in
common with the checkpoint (the extra damage head of M1 / the safety critic of M2 start fresh). During the first
`critic_warmup_iters` updates only the critics are trained.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributions as D
import torch.nn as nn
import torch.utils._pytree as pytree
from hydra.core.config_store import ConfigStore
from tensordict import TensorDict
from tensordict.nn import TensorDictModule as Mod, TensorDictSequential as Seq

from .common import ACTION_KEY, CMD_KEY, DONE_KEY, OBJECT_KEY, OBS_KEY, OBS_PRIV_KEY, REWARD_KEY, TERM_KEY, \
    CatTensors, make_batch, make_mlp, orthogonal_init_
from .ppo_teacher import PPOTeacher, TeacherConfig

SAFETY_VALUE_KEY = "safety_value"


@dataclass
class MixedConfig(TeacherConfig):
    _target_: str = "active_adaptation.learning.ppo.ppo_mixed.PPOMixed"
    name: str = "ppo_mixed"
    aux: str = "damage"               # damage | avoid
    aux_group: str = "damage"         # aux="damage": the reward group holding the damage terms
    w_exp: float = 0.5
    w_aux: float = 0.5
    adv_norm: str = "batch"           # batch | ema
    adv_ema_decay: float = 0.99
    critic_warmup_iters: int = 50
    # aux="avoid"
    margin_key: str = "safety_"       # observation group whose first column is l(s) (> 0 = failure)
    avoid_gamma: float = 0.995
    avoid_lam: float = 0.95
    safety_lr: float = 3e-4


cs = ConfigStore.instance()
cs.store("ppo_mixed", node=MixedConfig(), group="algo")


class _EmaStd:
    def __init__(self, decay, device):
        self.decay, self.mean, self.var, self.init = decay, torch.zeros((), device=device), torch.ones((), device=device), False

    def __call__(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:
            m, v = x.mean(), x.var()
            if not self.init:
                self.mean.copy_(m), self.var.copy_(v)
                self.init = True
            else:
                self.mean.lerp_(m, 1 - self.decay)
                self.var.lerp_(v, 1 - self.decay)
        return (x - self.mean) / (self.var.sqrt() + 1e-8)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "init": self.init}

    def load_state_dict(self, s):
        self.mean.copy_(s["mean"]), self.var.copy_(s["var"])
        self.init = bool(s["init"])


def _standardize(x):
    return (x - x.mean()) / (x.std() + 1e-8)


class PPOMixed(PPOTeacher):
    def __init__(self, cfg: MixedConfig, observation_spec, action_spec, reward_spec, device, env):
        super().__init__(cfg, observation_spec, action_spec, reward_spec, device, env)
        assert cfg.aux in ("damage", "avoid"), cfg.aux
        assert cfg.adv_norm in ("batch", "ema"), cfg.adv_norm
        groups = self.reward_groups
        if cfg.aux == "damage":
            assert cfg.aux_group in groups, f"reward group {cfg.aux_group} missing: {groups}"
            self.aux_idx = groups.index(cfg.aux_group)
            self.exp_idx = [i for i, g in enumerate(groups) if g != cfg.aux_group]
        else:
            assert cfg.margin_key in observation_spec.keys(), f"{cfg.margin_key} observation group missing"
            self.aux_idx = None
            self.exp_idx = list(range(len(groups)))
            in_keys = [OBS_PRIV_KEY, OBS_KEY, CMD_KEY, cfg.margin_key]
            if observation_spec.get(OBJECT_KEY, None) is not None:
                in_keys.append(OBJECT_KEY)
            # same architecture as build_critic, writing its own keys so both values live in one tensordict
            self.safety_critic = Seq(
                CatTensors(in_keys, "_safety_input", del_keys=False),
                Mod(nn.Sequential(make_mlp([512, 256, 128]), nn.LazyLinear(1)), ["_safety_input"], [SAFETY_VALUE_KEY]),
            ).to(device)
            self.safety_critic(observation_spec.zero())
            self.safety_critic.apply(orthogonal_init_)
            self.opt_safety = torch.optim.Adam(self.safety_critic.parameters(), lr=cfg.safety_lr)
        self.norm_exp = _EmaStd(cfg.adv_ema_decay, device)
        self.norm_aux = _EmaStd(cfg.adv_ema_decay, device)
        self.ft_updates = 0  # updates since the start of this fine-tuning run (warmup counter)

    # ------------------------------------------------------------------ hooks used by scripts/safety_methods/train_ppo.py
    @property
    def extra_next_keys(self):
        return (self.cfg.margin_key,) if self.cfg.aux == "avoid" else ()

    @torch.no_grad()
    def post_rollout(self, data: TensorDict, carry: TensorDict):
        """Safety values of the rollout [N, T] (aux="avoid"): V_s(s_t) and the bootstrap of s_{t+1}."""
        if self.cfg.aux != "avoid":
            return
        self.safety_critic(data)
        v = data[SAFETY_VALUE_KEY]
        v_last = self.safety_critic(carry.copy())[SAFETY_VALUE_KEY].unsqueeze(1)
        data["next", SAFETY_VALUE_KEY] = torch.where(data["next", "done"], v, torch.cat([v[:, 1:], v_last], 1))

    # ------------------------------------------------------------------ training
    @property
    def warmup(self):
        return self.ft_updates < self.cfg.critic_warmup_iters

    def train_op(self, tensordict: TensorDict):
        info = super().train_op(tensordict)
        self.ft_updates += 1
        info["mix/warmup"] = float(self.warmup)
        return info

    def _avoid_returns(self, td):
        """Avoid lambda-returns [N, T, 1] (dohj/avoid.py), q = -l. Terminated steps: V(s') = q(s')."""
        from active_adaptation.dohj.avoid import avoid_lambda_returns
        k = self.cfg.margin_key
        q = -td[k][..., 0]
        q_next = -td["next", k][..., 0]
        term = td[TERM_KEY][..., 0]
        done = td[DONE_KEY][..., 0]
        v_next = torch.where(term, q_next, td["next", SAFETY_VALUE_KEY][..., 0])
        R = avoid_lambda_returns(q.T, v_next.T, done.T, self.cfg.avoid_gamma, self.cfg.avoid_lam).T
        return R.unsqueeze(-1), q

    @torch.no_grad()
    def _compute_advantage(self, tensordict, critic, adv_key="adv", ret_key="ret", update_value_norm=True):
        keys = tensordict.keys(True, True)
        if not ("state_value" in keys and ("next", "state_value") in keys):
            with tensordict.view(-1) as flat:
                critic(flat)
                critic(flat["next"])
        values = self.value_norm.denormalize(tensordict["state_value"])
        next_values = self.value_norm.denormalize(tensordict["next", "state_value"])
        rewards = tensordict[REWARD_KEY]
        adv, ret = self.gae(rewards, tensordict[TERM_KEY], tensordict[DONE_KEY], values, next_values,
                            tensordict["next", "discount"])
        a_exp = (adv[..., self.exp_idx] * self.reward_scales[self.exp_idx]).sum(-1, keepdim=True)
        info = {}
        if self.cfg.aux == "damage":
            a_aux = adv[..., self.aux_idx:self.aux_idx + 1]
        else:
            R, q = self._avoid_returns(tensordict)
            a_aux = R - tensordict[SAFETY_VALUE_KEY]
            tensordict.set("safety_ret", R)
            info["safety/q_neg_frac"] = (q < 0).float().mean().item()
            info["safety/return_mean"] = R.mean().item()
            info["safety/value_mean"] = tensordict[SAFETY_VALUE_KEY].mean().item()
            ev = 1 - (R - tensordict[SAFETY_VALUE_KEY]).var() / (R.var() + 1e-8)
            info["safety/explained_var"] = ev.item()
        if self.cfg.adv_norm == "batch":
            n_exp, n_aux = _standardize(a_exp), _standardize(a_aux)
        else:
            n_exp, n_aux = self.norm_exp(a_exp), self.norm_aux(a_aux)
        mixed = self.cfg.w_exp * n_exp + self.cfg.w_aux * n_aux
        adv_final = _standardize(mixed)
        # diagnostics: how strongly each source drives the update
        c_exp, c_aux = (self.cfg.w_exp * n_exp).abs(), (self.cfg.w_aux * n_aux).abs()
        info.update({
            "mix/adv_exp_std_raw": a_exp.std().item(), "mix/adv_aux_std_raw": a_aux.std().item(),
            "mix/adv_exp_std_norm": n_exp.std().item(), "mix/adv_aux_std_norm": n_aux.std().item(),
            "mix/aux_share": (c_aux.sum() / (c_exp.sum() + c_aux.sum() + 1e-8)).item(),
            "mix/aux_dominates_frac": (c_aux > c_exp).float().mean().item(),
            "mix/corr": torch.corrcoef(torch.stack([a_exp.reshape(-1), a_aux.reshape(-1)]))[0, 1].item(),
            "mix/aux_nonzero_frac": (a_aux.abs() > 1e-6).float().mean().item(),
        })
        if self.cfg.aux == "damage":
            dmg = rewards[..., self.aux_idx]
            info["mix/damage_step_frac"] = (dmg < 0).float().mean().item()
        self._mix_info = info
        if update_value_norm:
            self.value_norm.update(ret)
        tensordict.set(adv_key, adv_final)
        tensordict.set(ret_key, self.value_norm.normalize(ret))
        return tensordict

    def train_policy(self, tensordict: TensorDict):
        infos = []
        self._compute_advantage(tensordict, self.critic, "adv", "ret", update_value_norm=True)
        entropy_progress = float(np.clip(self.env.current_iter / self.cfg.entropy_decay_iters, 0., 1.))
        self.entropy_coef = self.cfg.entropy_coef_start + (self.cfg.entropy_coef_end - self.cfg.entropy_coef_start) * entropy_progress
        warm = self.warmup
        for epoch in range(self.cfg.ppo_epochs):
            for minibatch in make_batch(tensordict, self.cfg.num_minibatches):
                infos.append(self._update_ppo(minibatch, train_actor=not warm))
                if self.desired_kl is not None and not warm:  # adaptive learning rate (not during the critic warmup)
                    kl = infos[-1]["actor/kl"]
                    if kl > self.desired_kl * 2.0:
                        self.lr_policy = max(1e-5, self.lr_policy / 1.5)
                    elif kl < self.desired_kl / 2.0 and kl > 0.0:
                        self.lr_policy = min(1e-2, self.lr_policy * 1.5)
                for param_group in self.opt_policy.param_groups:
                    param_group["lr"] = self.lr_policy
        infos = pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
        infos["actor/lr"] = self.lr_policy
        infos["actor/entropy_coef"] = self.entropy_coef
        ret = tensordict["ret"]
        ret_mean, ret_std = ret.mean(dim=(0, 1)), ret.std(dim=(0, 1))
        for i, group_name in enumerate(self.reward_groups):
            infos[f"critic/{group_name}.ret_mean"] = ret_mean[i].item()
            infos[f"critic/{group_name}.ret_std"] = ret_std[i].item()
            infos[f"critic/{group_name}.neg_rew_ratio"] = (tensordict[REWARD_KEY][:, :, i] <= 0.).float().mean().item()
        infos.update(self._mix_info)
        return dict(sorted(infos.items()))

    def _update_ppo(self, tensordict: TensorDict, train_actor: bool = True):
        dist_kwargs_old = tensordict.select(*self.dist_keys)
        self.encoder_priv(tensordict)
        dist: D.Independent = self.actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[ACTION_KEY])
        entropy = dist.entropy().mean()
        valid = (tensordict["step_count"] > 1).squeeze(-1)

        adv = tensordict["adv"]
        log_ratio = (log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        ratio = torch.exp(log_ratio)
        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1. - self.clip_param, 1. + self.clip_param)
        policy_loss = -(torch.min(surr1, surr2)[valid]).mean()
        entropy_loss = -self.entropy_coef * entropy

        b_returns = tensordict["ret"]
        values = self.critic(tensordict)["state_value"]
        value_loss = self.critic_loss_fn(b_returns, values)[valid].mean(dim=0)

        loss = value_loss.mean()
        if train_actor:
            loss = loss + policy_loss + entropy_loss
        self.opt_policy.zero_grad()
        self.opt_critic.zero_grad()
        loss.backward()
        actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        priv_grad_norm = nn.utils.clip_grad_norm_(self.encoder_priv.parameters(), self.cfg.max_grad_norm)
        if train_actor:
            self.opt_policy.step()
        self.opt_critic.step()

        info = {}
        if self.cfg.aux == "avoid":
            sv = self.safety_critic(tensordict)[SAFETY_VALUE_KEY]
            s_loss = ((sv - tensordict["safety_ret"]) ** 2)[valid].mean()
            self.opt_safety.zero_grad()
            s_loss.backward()
            info["safety/grad_norm"] = nn.utils.clip_grad_norm_(self.safety_critic.parameters(), self.cfg.max_grad_norm)
            self.opt_safety.step()
            info["safety/value_loss"] = s_loss.detach()

        with torch.no_grad():
            explained_var = 1 - value_loss / b_returns[valid].var(dim=0)
            clipfrac = ((ratio - 1.0).abs() > self.clip_param).float().mean()
            kl = D.kl_divergence(self.dist_cls(**dist_kwargs_old), dist).mean()
        info.update({
            "actor/policy_loss": policy_loss.detach(),
            "actor/entropy": entropy.detach(),
            "actor/mean_std": tensordict["scale"].detach().mean(),
            "actor/grad_norm": actor_grad_norm,
            "actor/clamp_ratio": clipfrac,
            "actor/kl": kl,
            "actor/priv_grad_norm": priv_grad_norm,
            "actor/approx_kl": ((ratio - 1) - log_ratio).mean(),
            "critic/grad_norm": critic_grad_norm,
        })
        for i, group_name in enumerate(self.reward_groups):
            info[f"critic/{group_name}.explained_var"] = explained_var[i]
            info[f"critic/{group_name}.value_loss"] = value_loss[i].detach()
        return info

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self):
        sd = super().state_dict()
        if self.cfg.aux == "avoid":
            sd["safety_critic"] = self.safety_critic.state_dict()
            sd["opt_safety"] = self.opt_safety.state_dict()
        sd["norm_exp"], sd["norm_aux"] = self.norm_exp.state_dict(), self.norm_aux.state_dict()
        sd["ft_updates"] = self.ft_updates
        sd["opt_policy"], sd["opt_critic"] = self.opt_policy.state_dict(), self.opt_critic.state_dict()
        return sd

    def load_state_dict(self, state_dict, strict=True):
        """Full load of our own checkpoints; from the expert's: critic heads in common (rows of the last layer)."""
        state_dict = dict(state_dict)
        critic_sd = state_dict.pop("critic", None)
        failed = super().load_state_dict(state_dict, strict=strict)  # warns about the critic, loaded below
        if critic_sd is not None:
            own = self.critic.state_dict()
            partial = []
            for k, v in critic_sd.items():
                if k not in own:
                    continue
                if own[k].shape == v.shape:
                    own[k] = v
                elif own[k].dim() == v.dim() and own[k].shape[1:] == v.shape[1:] and own[k].shape[0] > v.shape[0]:
                    own[k][: v.shape[0]] = v  # last layer: heads of the groups the checkpoint has (same order)
                    partial.append(k)
                else:
                    raise ValueError(f"critic {k}: checkpoint {tuple(v.shape)} vs {tuple(own[k].shape)}")
            self.critic.load_state_dict(own)
            if partial:
                warnings.warn(f"critic: partially loaded {partial} (new heads keep their init)")
        if "safety_critic" in state_dict and self.cfg.aux == "avoid":
            self.safety_critic.load_state_dict(state_dict["safety_critic"])
            self.opt_safety.load_state_dict(state_dict["opt_safety"])
        for k, n in (("norm_exp", self.norm_exp), ("norm_aux", self.norm_aux)):
            if k in state_dict:
                n.load_state_dict(state_dict[k])
        if "opt_policy" in state_dict:
            self.opt_policy.load_state_dict(state_dict["opt_policy"])
            self.opt_critic.load_state_dict(state_dict["opt_critic"])
            for param_group in self.opt_policy.param_groups:
                param_group["lr"] = self.lr_policy
        self.ft_updates = int(state_dict.get("ft_updates", 0))
        return [f for f in failed if f != "critic"]

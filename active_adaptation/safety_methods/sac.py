"""SAC safety policy + safety Q (FlashSAC critic, PR #4 / safefall/flashsac.py) + Q -> V distillation (M3 / M4).

Actor: a copy of the expert's networks (encoder_priv [priv, object] -> priv_feature; actor MLP [command, policy,
priv_feature] -> mean), loaded from the expert checkpoint, with every reference-trajectory input zeroed (the command
group and the ref_* / diff_* priv terms, obs_layout.py). The action is a hold-pose offset:

    a_env = (q_now - q_default) / action_scaling + y,    y = c tanh(u / c),  u ~ N(mean(o_noref), std)

i.e. the network's output is added to the robot's current joint pose instead of the reference pose (ref_joint_pos_);
y = 0 holds the current pose. The soft clip c tanh(./c) is ~identity for |u| << c and keeps the log-density finite.

Critic: FlashSAC's DoubleCritic (2 distributional C51 heads, BatchNorm-embedded residual trunks, unit-norm weights)
on [noref_vector(o), y], Polyak target (tau), min-Q target selection, learned temperature.

    M3 (target="sac"): r = the standard damage penalty (the `damage` reward group), normalized by FlashSAC's running
        return scale; y = r + gamma (Z'(s', a') - alpha log pi(a'|s')) (1 - terminal), a' ~ pi(s').
    M4 (target="hj"): l(s) = -ground_contact_margin(s) (+1 safe, -1 on the ground), the discounted avoid backup
        y = (1 - gamma) l(s) + gamma min(l(s), Z'(s', pi_target(s'))) applied to every atom of the target critic's
        distribution (monotone, so the distribution maps exactly) and projected back on the bins; pi_target is a
        Polyak copy of the actor, deterministic (mean) action; terminal (absorbing) s': Z'(s') := l(s').
        No entropy term in the target; the entropy bonus only enters the actor loss.

V(s): MLP on noref_vector(o) regressing E_{a ~ pi(s)} [min_i E Z_i(s, a)] (online critic), on replay states.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from active_adaptation.learning.ppo.common import make_mlp
from active_adaptation.safefall.flashsac import DoubleCritic, RewardNormalizer, _normalize_all, safe_tanh_log_det_jacobian


# ----------------------------------------------------------------------------------------------- actor
class ExpertInitActor(nn.Module):
    """The expert's encoder + actor as plain modules (state-dict layout of build_priv_encoder / build_actor)."""

    def __init__(self, dims: dict, action_dim: int, latent_dim: int = 256, init_std: float = 0.3, clip: float = 3.0,
                 log_std_range=(-5.0, 0.5)):
        super().__init__()
        self.dims = dict(dims)  # command, policy, object, priv (full widths, reference columns zero)
        self.enc = nn.Sequential(make_mlp([latent_dim]), nn.LazyLinear(latent_dim))
        self.mlp = make_mlp([512, 256, 256])
        self.mean = nn.LazyLinear(action_dim)
        with torch.no_grad():
            self.enc(torch.zeros(1, dims["priv"] + dims["object"]))
            self.mean(self.mlp(torch.zeros(1, dims["command"] + dims["policy"] + latent_dim)))
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(init_std)))
        self.clip, self.log_std_range = float(clip), log_std_range

    def load_expert(self, actor_sd: dict, encoder_sd: dict):
        """actor_sd / encoder_sd: policy.state_dict()['actor' / 'encoder_priv'] of the expert checkpoint."""
        enc = {k[len("module.1.module."):]: v for k, v in encoder_sd.items() if k.startswith("module.1.module.")}
        mlp = {k[len("module.0.module.1.module."):]: v for k, v in actor_sd.items() if k.startswith("module.0.module.1.module.")}
        self.enc.load_state_dict(enc)
        self.mlp.load_state_dict(mlp)
        self.mean.load_state_dict({"weight": actor_sd["module.0.module.2.module.actor_mean.weight"],
                                   "bias": actor_sd["module.0.module.2.module.actor_mean.bias"]})
        std = actor_sd["module.0.module.2.module.actor_std"].clamp_min(1e-3)
        with torch.no_grad():
            self.log_std.copy_(std.log())

    def forward(self, g: dict):
        """g: full-width groups (reference columns already zero). Returns the Gaussian mean / std of u."""
        feat = self.enc(torch.cat([g["priv"], g["object"]], -1))
        h = self.mlp(torch.cat([g["command"], g["policy"], feat], -1))
        log_std = self.log_std.clamp(*self.log_std_range)
        mean = self.mean(h)
        return mean, log_std.exp().expand_as(mean)

    def squash(self, u):
        return self.clip * torch.tanh(u / self.clip)

    def log_prob(self, u, mean, std):
        """log density of y = squash(u)."""
        lp = torch.distributions.Normal(mean, std).log_prob(u) - safe_tanh_log_det_jacobian(u / self.clip)
        return lp.sum(-1)

    def sample(self, g, deterministic=False):
        mean, std = self(g)
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        return self.squash(u), self.log_prob(u, mean, std)


class NorefToGroups:
    """Rebuild the full-width actor groups (zeros at the reference columns) from the stored non-reference vector."""

    def __init__(self, masker, dims: dict, device):
        self.masker, self.dims, self.dev = masker, dims, device
        self.slices, i = {}, 0
        for g in masker.groups:
            n = len(masker.idx[g])
            self.slices[g] = (i, i + n)
            i += n

    def __call__(self, x):
        B = x.shape[0]
        out = {}
        for g, D in self.dims.items():
            full = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            if g in self.slices:
                s, e = self.slices[g]
                full[:, self.masker.idx[g]] = x[:, s:e]
            out[g] = full
        return out


# ----------------------------------------------------------------------------------------------- replay
class TransitionReplay:
    """Ring buffer of transitions [cap] (obs / next_obs in bf16)."""

    def __init__(self, capacity, obs_dim, action_dim, device, obs_dtype=torch.bfloat16):
        self.cap, self.dev = int(capacity), device
        self.obs = torch.zeros(self.cap, obs_dim, dtype=obs_dtype, device=device)
        self.next_obs = torch.zeros(self.cap, obs_dim, dtype=obs_dtype, device=device)
        self.act = torch.zeros(self.cap, action_dim, device=device)
        self.rew = torch.zeros(self.cap, device=device)
        self.l = torch.zeros(self.cap, device=device)
        self.l_next = torch.zeros(self.cap, device=device)
        self.term = torch.zeros(self.cap, device=device)
        self.ptr, self.size = 0, 0

    def add(self, obs, act, rew, l, l_next, term, next_obs):
        n = obs.shape[0]
        idx = (self.ptr + torch.arange(n, device=self.dev)) % self.cap
        self.obs[idx] = obs.to(self.obs.dtype)
        self.next_obs[idx] = next_obs.to(self.obs.dtype)
        self.act[idx], self.rew[idx], self.l[idx], self.l_next[idx], self.term[idx] = act, rew, l, l_next, term.float()
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, B):
        i = torch.randint(0, self.size, (B,), device=self.dev)
        return {"obs": self.obs[i].float(), "next_obs": self.next_obs[i].float(), "act": self.act[i], "rew": self.rew[i],
                "l": self.l[i], "l_next": self.l_next[i], "term": self.term[i]}


# ----------------------------------------------------------------------------------------------- targets
def project_categorical(values, probs, min_v, max_v):
    """Project atoms `values` [B, nb] with probabilities `probs` [B, nb] onto the fixed support linspace(min_v, max_v)."""
    B, nb = values.shape
    width = (max_v - min_v) / (nb - 1)
    b = (values.clamp(min_v, max_v) - min_v) / width
    lo = b.floor().long().clamp(0, nb - 1)
    up = (lo + 1).clamp(0, nb - 1)
    frac = b - lo.float()
    out = torch.zeros(B, nb, dtype=probs.dtype, device=probs.device)
    out.scatter_add_(1, lo, probs * (1 - frac))
    out.scatter_add_(1, up, probs * frac)
    return out


def hj_categorical_target(target_logp, l, l_next, term, gamma, min_v, max_v):
    """Discounted avoid backup on every atom z_j: (1 - gamma) l + gamma min(l, z_j); absorbing terminal: z := l(s')."""
    nb = target_logp.shape[-1]
    bins = torch.linspace(min_v, max_v, nb, device=target_logp.device, dtype=target_logp.dtype).view(1, -1)
    z = torch.where(term[:, None] > 0, l_next[:, None].expand(-1, nb), bins.expand(len(l), -1))
    tv = (1 - gamma) * l[:, None] + gamma * torch.minimum(l[:, None], z)
    return project_categorical(tv, target_logp.exp(), min_v, max_v)


def sac_categorical_target(target_logp, reward, term, entropy, gamma, min_v, max_v):
    """FlashSAC's categorical_td_target with a 1-step return: r + gamma (z_j - entropy) (1 - terminal)."""
    nb = target_logp.shape[-1]
    bins = torch.linspace(min_v, max_v, nb, device=target_logp.device, dtype=target_logp.dtype).view(1, -1)
    tv = reward[:, None] + gamma * (bins - entropy[:, None]) * (1.0 - term[:, None])
    return project_categorical(tv, target_logp.exp(), min_v, max_v)


# ----------------------------------------------------------------------------------------------- algorithm
class ValueNet(nn.Module):
    def __init__(self, in_dim, hidden=(512, 512, 256)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SafetySAC:
    def __init__(self, cfg, actor: ExpertInitActor, to_groups: NorefToGroups, obs_dim, action_dim, device):
        c = self.cfg = cfg
        self.dev = device
        assert c.target in ("sac", "hj"), c.target
        self.actor, self.to_groups = actor.to(device), to_groups
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.min_v, self.max_v = float(c.v_min), float(c.v_max)
        self.critic = DoubleCritic(obs_dim + action_dim, c.critic_hidden_dim, c.critic_num_blocks, c.num_bins,
                                   self.min_v, self.max_v).to(device)
        _normalize_all(self.critic)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.value = ValueNet(obs_dim, tuple(c.value_hidden)).to(device)
        self.log_temp = nn.Parameter(torch.tensor([math.log(c.temp_initial_value)], device=device))
        self.target_entropy = 0.5 * action_dim * math.log(2 * math.pi * math.e * c.temp_target_sigma ** 2)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=c.critic_lr)
        self.t_opt = torch.optim.Adam([self.log_temp], lr=c.critic_lr)
        self.v_opt = torch.optim.Adam(self.value.parameters(), lr=c.critic_lr)
        self.reward_norm = RewardNormalizer(c.gamma, c.v_max, device) if c.target == "sac" else None
        self.update_step = 0

    @property
    def temp(self):
        return self.log_temp.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        y, _ = self.actor.sample(self.to_groups(obs), deterministic)
        return y

    def _q(self, critic, obs, act, training):
        qs, logp = critic(obs, act, training=training)
        return qs, logp

    def update(self, buf, train_actor: bool = True):
        c = self.cfg
        b = buf.sample(c.batch_size)
        info = {}
        g_obs = self.to_groups(b["obs"])
        if train_actor and self.update_step % c.actor_update_period == 0:
            mean, std = self.actor(g_obs)
            u = mean + std * torch.randn_like(mean)
            y = self.actor.squash(u)
            logp = self.actor.log_prob(u, mean, std)
            self.critic.requires_grad_(False)
            qs, _ = self.critic(b["obs"], y, training=False)
            self.critic.requires_grad_(True)
            a_loss = (logp * self.temp.detach() - torch.minimum(qs[0], qs[1])).mean()
            self.a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), c.max_grad_norm)
            self.a_opt.step()
            ent = -logp.detach().mean()
            t_loss = self.temp * (ent - self.target_entropy)
            self.t_opt.zero_grad(set_to_none=True)
            t_loss.backward()
            self.t_opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(self.actor_target.parameters()), list(self.actor.parameters()), c.tau)
            info.update(actor_loss=a_loss.item(), entropy=ent.item(), temperature=self.temp.item(),
                        action_std=std.mean().item(), action_abs_mean=y.abs().mean().item())
        with torch.no_grad():
            g_next = self.to_groups(b["next_obs"])
            if c.target == "sac":
                na, nlogp = self.actor.sample(g_next)
            else:
                na, _ = self.actor_target.sample(g_next, deterministic=True)
            obs_all = torch.cat([b["obs"], b["next_obs"]], 0)
            act_all = torch.cat([b["act"], na], 0)
            qs_all, logp_q = self.critic_target(obs_all, act_all, training=True)
            nq, nlq = qs_all.chunk(2, 1)[1], logp_q.chunk(2, 1)[1]
            sel = torch.gather(nlq, 0, nq.argmin(0)[None, :, None].expand(1, -1, nlq.shape[-1]))[0]
            if c.target == "sac":
                r = self.reward_norm.normalize_rewards(b["rew"])
                target = sac_categorical_target(sel, r, b["term"], self.temp * nlogp, c.gamma, self.min_v, self.max_v)
            else:
                target = hj_categorical_target(sel, b["l"], b["l_next"], b["term"], c.gamma, self.min_v, self.max_v)
        qs_pred, logp_pred = self.critic(obs_all, act_all, training=True)
        c_loss = -(target.unsqueeze(0) * logp_pred.chunk(2, 1)[0]).sum(-1).mean()
        self.c_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        self.c_opt.step()
        _normalize_all(self.critic)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.critic_target.parameters()), list(self.critic.parameters()), c.tau)
            q_now = torch.minimum(qs_pred[0], qs_pred[1])[: len(b["obs"])]
        # Q -> V distillation: V(s) ~ E_{a ~ pi(s)} min_i Q_i(s, a)
        with torch.no_grad():
            K = int(c.value_samples)
            gk = {k: v.repeat(K, 1) for k, v in g_obs.items()}
            ak, _ = self.actor.sample(gk)
            qk, _ = self.critic(b["obs"].repeat(K, 1), ak, training=False)
            v_tgt = torch.minimum(qk[0], qk[1]).view(K, -1).mean(0)
        v = self.value(b["obs"])
        v_loss = F.mse_loss(v, v_tgt)
        self.v_opt.zero_grad(set_to_none=True)
        v_loss.backward()
        self.v_opt.step()
        self.update_step += 1
        info.update(critic_loss=c_loss.item(), q_mean=q_now.mean().item(), q_std=q_now.std().item(),
                    v_loss=v_loss.item(), v_mean=v.mean().item(), v_target_mean=v_tgt.mean().item(),
                    v_explained_var=(1 - (v_tgt - v.detach()).var() / (v_tgt.var() + 1e-8)).item())
        return info

    @torch.no_grad()
    def value_of(self, obs):
        return self.value(obs)

    def scale(self):
        """Factor from the critic's normalized units back to reward units (M3), 1 for M4."""
        if self.reward_norm is None:
            return 1.0
        rn = self.reward_norm
        return float(torch.maximum(torch.sqrt(rn.var + rn.eps), rn.G_r_max / rn.G_max))

    def state_dict(self):
        sd = {"actor": self.actor.state_dict(), "actor_target": self.actor_target.state_dict(),
              "critic": self.critic.state_dict(), "critic_target": self.critic_target.state_dict(),
              "value": self.value.state_dict(), "log_temp": self.log_temp.data,
              "a_opt": self.a_opt.state_dict(), "c_opt": self.c_opt.state_dict(), "t_opt": self.t_opt.state_dict(),
              "v_opt": self.v_opt.state_dict(), "update_step": self.update_step, "reward_scale": self.scale()}
        if self.reward_norm is not None:
            sd["reward_norm"] = self.reward_norm.state_dict()
        return sd

    def load_state_dict(self, sd):
        for k in ("actor", "actor_target", "critic", "critic_target", "value"):
            getattr(self, k).load_state_dict(sd[k])
        self.log_temp.data.copy_(sd["log_temp"])
        for k in ("a_opt", "c_opt", "t_opt", "v_opt"):
            getattr(self, k).load_state_dict(sd[k])
        if self.reward_norm is not None and "reward_norm" in sd:
            self.reward_norm.load_state_dict(sd["reward_norm"])
        self.update_step = int(sd["update_step"])

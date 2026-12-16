"""FlashSAC (arXiv 2604.04539) for the SafeFall safety policy.

Ported from Holiday-Robot/rsl_rl_flashsac (BSD-3-Clause; its FlashSAC reference port is MIT), algorithm layer
only, without the rsl_rl / tensordict>=0.13 dependencies that conflict with this repo's torchrl 0.7 stack:
    - BatchNorm-embedded residual trunks whose linear weights are re-normalized to unit norm after every step
      (UnitLinear / UnitBatchNorm / UnitRMSNorm), no separate observation normalization;
    - Tanh-Gaussian actor, categorical (C51-style, 101 bins on [-5, 5]) double critic trained with cross entropy,
      Polyak target (tau 0.01), min-Q target selection;
    - reward normalization by the running std of the discounted return, capped so |G| <= normalized_G_max;
    - n-step returns (n = 3), actor / temperature updated every `actor_update_period` critic updates;
    - temporally correlated exploration noise (one noise sample repeated for a zeta-distributed number of steps);
    - warmup + cosine learning-rate schedule.
Defaults are the official FlashSAC Isaac Lab benchmark values (rsl_rl_flashsac/isaaclab_flashsac/rl_cfg.py).
Differences: the replay buffer stores whole fixed-length safety episodes (n-step targets are cut at the episode
end, which is terminal), and torch.compile is not used.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------- layers
def safe_tanh_log_det_jacobian(x):
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class UnitLinear(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.w = nn.Linear(i, o, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1)

    def forward(self, x):
        return self.w(x)

    def normalize_parameters(self):
        self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    def __init__(self, d, momentum=0.01, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))
        self.momentum, self.eps = momentum, eps

    def forward(self, x, training):
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, training=training,
                            momentum=self.momentum, eps=self.eps)

    def normalize_parameters(self):
        s, b = self.weight.data, self.bias.data
        f = math.sqrt(s.shape[-1]) * torch.rsqrt((s * s + b * b).sum(-1, keepdim=True) + 1e-8)
        self.weight.data.copy_(s * f)
        self.bias.data.copy_(b * f)


class UnitRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight

    def normalize_parameters(self):
        s = self.weight.data
        self.weight.data.copy_(s * math.sqrt(s.shape[-1]) * torch.rsqrt((s * s).sum(-1, keepdim=True) + 1e-8))


class Block(nn.Module):
    def __init__(self, d, expansion=4):
        super().__init__()
        self.w1, self.w2 = UnitLinear(d, d * expansion), UnitLinear(d * expansion, d)
        self.norm1, self.norm2 = UnitBatchNorm(d * expansion), UnitBatchNorm(d)

    def forward(self, x, training):
        return x + F.relu(self.norm2(self.w2(F.relu(self.norm1(self.w1(x), training))), training))


class EnsembleUnitLinear(nn.Module):
    def __init__(self, n, i, o):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, o, i))
        for k in range(n):
            nn.init.orthogonal_(self.weight.data[k], gain=1)

    def forward(self, x):
        return torch.einsum("nbi,noi->nbo", x, self.weight)

    def normalize_parameters(self):
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class EnsembleUnitBatchNorm(nn.Module):
    def __init__(self, n, d, momentum=0.01, eps=1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(n, d))
        self.bias = nn.Parameter(torch.zeros(n, d))
        self.register_buffer("running_mean", torch.zeros(n, d))
        self.register_buffer("running_var", torch.ones(n, d))

    def forward(self, x, training):
        if training:
            mean = x.mean(1, keepdim=True)
            var = x.var(1, correction=0, keepdim=True)
            with torch.no_grad():
                B = x.shape[1]
                self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                self.running_var.lerp_((var.squeeze(1) * (B / (B - 1))).float(), self.momentum)
            x = (x - mean) * torch.rsqrt(var + self.eps)
        else:
            x = (x - self.running_mean.unsqueeze(1)) * torch.rsqrt(self.running_var.unsqueeze(1) + self.eps)
        return x * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    normalize_parameters = UnitBatchNorm.normalize_parameters


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, n, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, d))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.weight.unsqueeze(1)

    normalize_parameters = UnitRMSNorm.normalize_parameters


class EnsembleBlock(nn.Module):
    def __init__(self, n, d, expansion=4):
        super().__init__()
        self.w1, self.w2 = EnsembleUnitLinear(n, d, d * expansion), EnsembleUnitLinear(n, d * expansion, d)
        self.norm1, self.norm2 = EnsembleUnitBatchNorm(n, d * expansion), EnsembleUnitBatchNorm(n, d)

    def forward(self, x, training):
        return x + F.relu(self.norm2(self.w2(F.relu(self.norm1(self.w1(x), training))), training))


def _normalize_all(module):
    with torch.no_grad():
        for m in module.modules():
            if m is not module and hasattr(m, "normalize_parameters"):
                m.normalize_parameters()


# ----------------------------------------------------------------------------------------------- models
class Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=128, num_blocks=2, log_std_min=-10.0, log_std_max=2.0):
        super().__init__()
        self.norm = UnitBatchNorm(obs_dim)
        self.embed = UnitLinear(obs_dim, hidden_dim)
        self.blocks = nn.ModuleList([Block(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.mean_w, self.std_w = UnitLinear(hidden_dim, action_dim), UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.action_dim = action_dim

    def mean_std(self, x, training):
        x = self.embed(self.norm(x, training))
        for b in self.blocks:
            x = b(x, training)
        x = self.post_norm(x)
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw = F.linear(x, self.std_w.w.weight, self.std_bias)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (1 + torch.tanh(raw))
        return mean, log_std.exp()

    def sample(self, x, training):
        mean, std = self.mean_std(x, training)
        d = torch.distributions.Normal(mean, std)
        raw = d.rsample()
        logp = (d.log_prob(raw) - safe_tanh_log_det_jacobian(raw)).sum(1)
        return torch.tanh(raw), logp


class DoubleCritic(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, num_blocks=2, num_bins=101, min_v=-5.0, max_v=5.0, num_qs=2):
        super().__init__()
        self.num_qs = num_qs
        self.norm = EnsembleUnitBatchNorm(num_qs, in_dim)
        self.embed = EnsembleUnitLinear(num_qs, in_dim, hidden_dim)
        self.blocks = nn.ModuleList([EnsembleBlock(num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(num_qs, hidden_dim)
        self.head = EnsembleUnitLinear(num_qs, hidden_dim, num_bins)
        self.head_bias = nn.Parameter(torch.zeros(num_qs, num_bins))
        self.register_buffer("bins", torch.linspace(min_v, max_v, num_bins).reshape(1, 1, -1))

    def forward(self, obs, act, training):
        x = torch.cat([obs, act], -1).unsqueeze(0).expand(self.num_qs, -1, -1)
        x = self.embed(self.norm(x, training))
        for b in self.blocks:
            x = b(x, training)
        logits = self.head(self.post_norm(x)) + self.head_bias.unsqueeze(1)
        logp = F.log_softmax(logits, -1)
        return (logp.exp() * self.bins).sum(-1), logp  # [num_qs, B], [num_qs, B, bins]


# ----------------------------------------------------------------------------------------------- utils
class RewardNormalizer:
    """Scale rewards by the running std of the discounted return, lower-bounded so |G| <= G_max."""

    def __init__(self, gamma, G_max, device, eps=1e-8):
        self.gamma, self.G_max, self.eps, self.dev = gamma, G_max, eps, device
        self.G_r = None
        self.G_r_max = torch.zeros(1, device=device)
        self.mean = torch.zeros(1, device=device)
        self.var = torch.ones(1, device=device)
        self.count = torch.tensor(0.0, device=device)

    def update_reward_stats(self, reward, terminated, truncated):
        if self.G_r is None or self.G_r.shape != reward.shape:
            self.G_r = torch.zeros_like(reward)
        done = torch.logical_or(terminated > 0, truncated > 0).float()
        self.G_r = self.gamma * (1.0 - done) * self.G_r + reward
        self.G_r_max = torch.maximum(self.G_r_max, self.G_r.abs().max())
        x = self.G_r.reshape(-1)
        m, v, n = x.mean(), x.var(unbiased=False), float(x.numel())
        d = m - self.mean
        tot = self.count + n
        ratio = n / tot
        M2 = self.var * (self.count + 1e-4) + v * n + d * d * self.count * ratio
        self.mean = self.mean + d * ratio
        self.var = M2 / tot
        self.count = tot

    def normalize_rewards(self, r):
        return r / torch.maximum(torch.sqrt(self.var + self.eps), self.G_r_max / self.G_max)

    def state_dict(self):
        return {"G_r_max": self.G_r_max, "mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, s):
        self.G_r_max, self.mean, self.var, self.count = (s[k].to(self.dev) for k in ["G_r_max", "mean", "var", "count"])


def categorical_td_target(target_logp, reward, done, entropy, gamma, min_v, max_v):
    B, nb = target_logp.shape
    width = (max_v - min_v) / (nb - 1)
    bins = torch.linspace(min_v, max_v, nb, device=target_logp.device, dtype=target_logp.dtype).view(1, -1)
    tv = (reward[:, None] + gamma * (bins - entropy[:, None]) * (1.0 - done[:, None])).clamp(min_v, max_v)
    b = (tv - min_v) / width
    lo = b.floor().long()
    up = (lo + 1).clamp(0, nb - 1)
    frac = b - lo.float()
    p = target_logp.exp()
    out = torch.zeros(B, nb, dtype=p.dtype, device=p.device)
    out.scatter_add_(1, lo, p * (1 - frac))
    out.scatter_add_(1, up, p * frac)
    return out


def warmup_cosine(init, peak, end, warmup, decay):
    def f(step):
        if step < warmup:
            return init + (peak - init) * step / warmup
        if step < decay:
            prog = (step - warmup) / (decay - warmup)
            return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * prog))
        return end
    return f


class EpisodeReplay:
    """Fixed-length episodes [capacity, L, ...] (obs in `obs_dtype`), sampled as n-step transitions."""

    def __init__(self, capacity_episodes, L, actor_dim, critic_dim, action_dim, device, obs_dtype=torch.bfloat16):
        self.cap, self.L, self.dev = capacity_episodes, L, device
        self.obs = torch.zeros(self.cap, L, actor_dim, dtype=obs_dtype, device=device)
        self.cobs = torch.zeros(self.cap, L, critic_dim, dtype=obs_dtype, device=device)
        self.act = torch.zeros(self.cap, L, action_dim, device=device)
        self.rew = torch.zeros(self.cap, L, device=device)
        self.ptr, self.size = 0, 0

    def add(self, obs, cobs, act, rew):
        E = obs.shape[0]
        idx = (self.ptr + torch.arange(E, device=self.dev)) % self.cap
        self.obs[idx], self.cobs[idx], self.act[idx], self.rew[idx] = obs.to(self.obs.dtype), cobs.to(self.cobs.dtype), act, rew
        self.ptr = (self.ptr + E) % self.cap
        self.size = min(self.size + E, self.cap)

    @property
    def transitions(self):
        return self.size * self.L

    def sample(self, B, n, gamma, reward_scale_fn):
        e = torch.randint(0, self.size, (B,), device=self.dev)
        k = torch.randint(0, self.L, (B,), device=self.dev)
        steps = k[:, None] + torch.arange(n, device=self.dev)[None]          # [B, n]
        valid = steps < self.L
        r = self.rew[e[:, None], steps.clamp_max(self.L - 1)] * valid
        disc = gamma ** torch.arange(n, device=self.dev, dtype=torch.float32)
        ret = (reward_scale_fn(r) * disc).sum(-1)
        nk = (k + n).clamp_max(self.L - 1)
        done = (k + n >= self.L).float()
        return {"obs": self.obs[e, k].float(), "cobs": self.cobs[e, k].float(), "act": self.act[e, k], "ret": ret,
                "done": done, "next_obs": self.obs[e, nk].float(), "next_cobs": self.cobs[e, nk].float()}


# ----------------------------------------------------------------------------------------------- algorithm
class FlashSAC:
    def __init__(self, cfg, actor_dim, critic_dim, action_dim, device, total_updates):
        self.cfg, self.dev = cfg, device
        c = cfg
        self.actor = Actor(actor_dim, action_dim, c.actor_hidden_dim, c.actor_num_blocks).to(device)
        self.critic = DoubleCritic(critic_dim + action_dim, c.critic_hidden_dim, c.critic_num_blocks, c.num_bins,
                                   -c.normalized_G_max, c.normalized_G_max).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_temp = nn.Parameter(torch.tensor([math.log(c.temp_initial_value)], device=device))
        for m in (self.actor, self.critic, self.critic_target):
            _normalize_all(m)
        self.target_entropy = 0.5 * action_dim * math.log(2 * math.pi * math.e * c.temp_target_sigma ** 2)
        self.a_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr_peak)
        self.c_opt = torch.optim.Adam(self.critic.parameters(), lr=c.lr_peak)
        self.t_opt = torch.optim.Adam([self.log_temp], lr=c.lr_peak)
        sched = warmup_cosine(c.lr_init, c.lr_peak, c.lr_end, c.lr_warmup_steps, max(total_updates, 1))
        lam = lambda s: sched(s) / c.lr_peak  # noqa: E731
        self.scheds = [torch.optim.lr_scheduler.LambdaLR(o, lam) for o in (self.a_opt, self.c_opt, self.t_opt)]
        self.reward_norm = RewardNormalizer(c.gamma, c.normalized_G_max, device)
        ns = torch.arange(1, c.noise_zeta_max + 1, dtype=torch.float32)
        pmf = ns ** (-c.noise_zeta_mu)
        self.zeta_cdf = torch.cumsum(pmf / pmf.sum(), 0)
        self._noise, self._noise_n, self._noise_cnt = None, 1, 0
        self.update_step = 0

    @property
    def temp(self):
        return self.log_temp.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        mean, std = self.actor.mean_std(obs, training=False)
        if deterministic:
            return torch.tanh(mean)
        if self._noise is None or self._noise.shape != mean.shape or self._noise_cnt >= self._noise_n:
            self._noise = torch.randn_like(mean)
            self._noise_n = int(torch.argmax((torch.rand(()) < self.zeta_cdf).int())) + 1
            self._noise_cnt = 0
        self._noise_cnt += 1
        return torch.tanh(mean + std * self._noise)

    def observe_episodes(self, rew):
        """Update the return statistics with complete episodes rew [E, L] (terminal at the end)."""
        E, L = rew.shape
        for k in range(L):
            self.reward_norm.update_reward_stats(rew[:, k], torch.full((E,), float(k == L - 1), device=self.dev),
                                                 torch.zeros(E, device=self.dev))

    def update(self, buf):
        c = self.cfg
        b = buf.sample(c.batch_size, c.n_steps, c.gamma, self.reward_norm.normalize_rewards)
        gamma_n = c.gamma ** c.n_steps
        info = {}
        if self.update_step % c.actor_update_period == 0:
            obs_all = torch.cat([b["obs"], b["next_obs"]], 0)  # both through the actor BatchNorm, as in the reference
            a_all, logp_all = self.actor.sample(obs_all, training=True)
            a, logp = a_all.chunk(2)[0], logp_all.chunk(2)[0]
            self.critic.requires_grad_(False)
            qs, _ = self.critic(b["cobs"], a, training=False)
            self.critic.requires_grad_(True)
            a_loss = (logp * self.temp.detach() - torch.minimum(qs[0], qs[1])).mean()
            self.a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            self.a_opt.step()
            self.scheds[0].step()
            _normalize_all(self.actor)
            ent = -logp.detach().mean()
            t_loss = self.temp * (ent - self.target_entropy)
            self.t_opt.zero_grad(set_to_none=True)
            t_loss.backward()
            self.t_opt.step()
            self.scheds[2].step()
            info.update(actor_loss=a_loss.item(), entropy=ent.item(), temperature=self.temp.item())
        with torch.no_grad():
            na, nlogp = self.actor.sample(b["next_obs"], training=False)
            obs_all = torch.cat([b["cobs"], b["next_cobs"]], 0)
            act_all = torch.cat([b["act"], na], 0)
            qs_all, logp_q = self.critic_target(obs_all, act_all, training=True)
            nq, nlq = qs_all.chunk(2, 1)[1], logp_q.chunk(2, 1)[1]
            sel = torch.gather(nlq, 0, nq.argmin(0)[None, :, None].expand(1, -1, nlq.shape[-1]))[0]
            target = categorical_td_target(sel, b["ret"], b["done"], self.temp * nlogp, gamma_n,
                                           -c.normalized_G_max, c.normalized_G_max)
        _, logp_pred = self.critic(obs_all, act_all, training=True)
        c_loss = -(target.unsqueeze(0) * logp_pred.chunk(2, 1)[0]).sum(-1).mean()
        self.c_opt.zero_grad(set_to_none=True)
        c_loss.backward()
        self.c_opt.step()
        self.scheds[1].step()
        _normalize_all(self.critic)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.critic_target.parameters()), list(self.critic.parameters()), c.tau)
        self.update_step += 1
        info["critic_loss"] = c_loss.item()
        return info

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(), "log_temp": self.log_temp.data,
                "a_opt": self.a_opt.state_dict(), "c_opt": self.c_opt.state_dict(), "t_opt": self.t_opt.state_dict(),
                "scheds": [s.state_dict() for s in self.scheds], "reward_norm": self.reward_norm.state_dict(),
                "update_step": self.update_step}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.critic_target.load_state_dict(sd["critic_target"])
        self.log_temp.data.copy_(sd["log_temp"])
        self.a_opt.load_state_dict(sd["a_opt"])
        self.c_opt.load_state_dict(sd["c_opt"])
        self.t_opt.load_state_dict(sd["t_opt"])
        for s, d in zip(self.scheds, sd["scheds"]):
            s.load_state_dict(d)
        self.reward_norm.load_state_dict(sd["reward_norm"])
        self.update_step = sd["update_step"]

"""PPO for the SafeFall safety policy (SafeFall trains it with PPO: 3-layer MLP actor and critic, Adam lr 1e-3
with an adaptive schedule).

The learner consumes complete safety episodes (fixed length L, terminal at the end). Actions are in the normalized
space u (env action = u * act_scale); the Gaussian sample is clipped to [-1, 1] in the env, not here.
Rewards are scaled by the running std of the discounted return (FlashSAC's normalizer, so both learners see the
same reward scale); the critic gets privileged observations.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from active_adaptation.safefall.flashsac import RewardNormalizer


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = m - self.mean
        tot = self.count + n
        self.mean += d * n / tot
        self.var = (self.var * self.count + v * n + d * d * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-self.clip, self.clip)


def mlp(i, o, hidden, act=nn.ELU):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class PPO:
    def __init__(self, cfg, actor_dim, critic_dim, action_dim, device):
        self.cfg, self.dev = cfg, device
        self.actor_norm = RunningNorm(actor_dim).to(device)
        self.critic_norm = RunningNorm(critic_dim).to(device)
        self.actor = mlp(actor_dim, action_dim, cfg.actor_hidden).to(device)
        self.critic = mlp(critic_dim, 1, cfg.critic_hidden).to(device)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.log_std = nn.Parameter(torch.full((action_dim,), float(cfg.init_std), device=device).log())
        self.params = list(self.actor.parameters()) + list(self.critic.parameters()) + [self.log_std]
        self.lr = float(cfg.lr)
        self.opt = torch.optim.Adam(self.params, lr=self.lr)
        self.reward_norm = RewardNormalizer(cfg.gamma, cfg.normalized_G_max, device)
        self.updates = 0

    def dist(self, obs):
        mean = self.actor(self.actor_norm(obs))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    @torch.no_grad()
    def act(self, obs, critic_obs, deterministic=False):
        d = self.dist(obs)
        u = d.mean if deterministic else d.sample()
        return u, d.log_prob(u).sum(-1), self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def update(self, ep):
        """ep: dict of [E, L, ...] tensors: obs, critic_obs, action, logp, value, reward."""
        c = self.cfg
        E, L = ep["reward"].shape
        with torch.no_grad():
            for k in range(L):
                self.reward_norm.update_reward_stats(ep["reward"][:, k], torch.full((E,), float(k == L - 1), device=self.dev),
                                                     torch.zeros(E, device=self.dev))
            rew = self.reward_norm.normalize_rewards(ep["reward"])
            val = ep["value"]
            adv = torch.zeros_like(rew)
            last = torch.zeros(E, device=self.dev)
            for k in reversed(range(L)):
                nv = val[:, k + 1] if k + 1 < L else torch.zeros(E, device=self.dev)  # terminal at the end
                delta = rew[:, k] + c.gamma * nv - val[:, k]
                last = delta + c.gamma * c.lam * last
                adv[:, k] = last
            ret = adv + val
            self.actor_norm.update(ep["obs"])
            self.critic_norm.update(ep["critic_obs"])
        flat = {"obs": ep["obs"], "critic_obs": ep["critic_obs"], "action": ep["action"], "logp": ep["logp"],
                "value": val, "ret": ret, "adv": adv}
        flat = {k: v.reshape(E * L, *v.shape[2:]) for k, v in flat.items()}
        flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
        n = E * L
        mb = n // c.num_minibatches
        info = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        cnt = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(c.num_minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                b = {k: v[idx] for k, v in flat.items()}
                d = self.dist(b["obs"])
                logp = d.log_prob(b["action"]).sum(-1)
                ratio = (logp - b["logp"]).exp()
                s1 = ratio * b["adv"]
                s2 = ratio.clamp(1 - c.clip, 1 + c.clip) * b["adv"]
                pl = -torch.min(s1, s2).mean()
                v = self.critic(self.critic_norm(b["critic_obs"])).squeeze(-1)
                v_clip = b["value"] + (v - b["value"]).clamp(-c.clip, c.clip)
                vl = torch.max((v - b["ret"]) ** 2, (v_clip - b["ret"]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + c.value_coef * vl - c.entropy_coef * ent
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - b["logp"])).mean()
                if c.desired_kl:  # rsl_rl-style adaptive learning rate
                    if kl > 2.0 * c.desired_kl:
                        self.lr = max(self.lr / 1.5, 1e-5)
                    elif 0 < kl < 0.5 * c.desired_kl:
                        self.lr = min(self.lr * 1.5, 1e-2)
                    for gparam in self.opt.param_groups:
                        gparam["lr"] = self.lr
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(min=float(torch.tensor(c.min_std).log()))
                info["policy_loss"] += pl.item()
                info["value_loss"] += vl.item()
                info["entropy"] += ent.item()
                info["kl"] += kl.item()
                cnt += 1
        self.updates += 1
        info = {k: v / cnt for k, v in info.items()}
        info.update({"lr": self.lr, "action_std": self.log_std.exp().mean().item(),
                     "value_mean": val.mean().item(), "norm_reward_mean": rew.mean().item()})
        return info

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "log_std": self.log_std.data,
                "actor_norm": self.actor_norm.state_dict(), "critic_norm": self.critic_norm.state_dict(),
                "opt": self.opt.state_dict(), "lr": self.lr, "reward_norm": self.reward_norm.state_dict(),
                "updates": self.updates}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.log_std.data.copy_(sd["log_std"])
        self.actor_norm.load_state_dict(sd["actor_norm"])
        self.critic_norm.load_state_dict(sd["critic_norm"])
        self.opt.load_state_dict(sd["opt"])
        self.lr = sd["lr"]
        self.reward_norm.load_state_dict(sd["reward_norm"])
        self.updates = sd["updates"]

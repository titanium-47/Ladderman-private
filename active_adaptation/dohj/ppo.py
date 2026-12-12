"""DOHJ-PPO learner for the Avoid problem (safety policy pi and safety value V ~ V_A^pi).

Recipe (Sharpless, Hirsch et al., ICLR 2026, Alg. 1 / App. E and Tables 2-5), restricted to the single Avoid
objective: the actor is trained with the Avoid-GAE advantage (avoid.py), the critic regresses the Avoid lambda-return,
rollouts start from coupled resets (here: dataset states, reset_env.py). Hyper-parameters as in the paper's tables:
MLP 2 x 256 tanh, Adam, lr 3e-4 -> 0 and entropy 1e-2 -> 0 linearly, gamma annealed 0.995 -> 0.999, GAE lambda 0.95,
clip 0.2, 10 epochs, 32 minibatches.

The policy is a residual on the ladder expert: a = a_expert(o) + u, u ~ N(mu(o), sigma). The last actor layer starts
near zero, so training starts from the expert's behaviour (the Avoid objective has no reach term that would teach
climbing from scratch). residual=false learns a from scratch instead.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from active_adaptation.dohj.avoid import avoid_lambda_returns, linear_schedule


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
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


def mlp(i, o, hidden, act=nn.Tanh):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class AvoidPPO:
    def __init__(self, cfg, actor_dim, critic_dim, action_dim, device, total_updates: int):
        self.cfg, self.dev = cfg, device
        self.total_updates = max(int(total_updates), 1)
        self.actor_norm = RunningNorm(actor_dim).to(device)
        self.critic_norm = RunningNorm(critic_dim).to(device)
        self.actor = mlp(actor_dim, action_dim, cfg.hidden).to(device)
        self.critic = mlp(critic_dim, 1, cfg.hidden).to(device)
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.log_std = nn.Parameter(torch.full((action_dim,), float(cfg.init_std), device=device).log())
        self.opt = torch.optim.Adam(
            [{"params": list(self.actor.parameters()) + [self.log_std], "lr": cfg.actor_lr[0]},
             {"params": list(self.critic.parameters()), "lr": cfg.critic_lr[0]}], eps=1e-5)
        self.updates = 0

    # schedules (paper: linear decay of lr and entropy, linear anneal of gamma over training)
    @property
    def progress(self):
        return self.updates / self.total_updates

    @property
    def gamma(self):
        return linear_schedule(*self.cfg.gamma, self.progress)

    def dist(self, obs):
        mean = self.actor(self.actor_norm(obs))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        d = self.dist(obs)
        u = d.mean if deterministic else d.sample()
        return u, d.log_prob(u).sum(-1)

    @torch.no_grad()
    def value(self, critic_obs):
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)

    def update(self, b):
        """b: dict of [T, N, ...]: obs, critic_obs, u, logp, value, q, v_next, done."""
        c = self.cfg
        gamma = self.gamma
        frac = self.progress
        actor_lr = linear_schedule(*c.actor_lr, frac)
        critic_lr = linear_schedule(*c.critic_lr, frac)
        ent_coef = linear_schedule(*c.entropy_coef, frac)
        self.opt.param_groups[0]["lr"], self.opt.param_groups[1]["lr"] = actor_lr, critic_lr
        with torch.no_grad():
            ret = avoid_lambda_returns(b["q"], b["v_next"], b["done"], gamma, c.lam)
            adv = ret - b["value"]
            self.actor_norm.update(b["obs"])
            self.critic_norm.update(b["critic_obs"])
        T, N = ret.shape
        flat = {"obs": b["obs"], "critic_obs": b["critic_obs"], "u": b["u"], "logp": b["logp"], "ret": ret, "adv": adv}
        flat = {k: v.reshape(T * N, *v.shape[2:]) for k, v in flat.items()}
        n = T * N
        mb = n // c.num_minibatches
        info = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        cnt, epochs_run = 0, 0
        target_kl = c.get("target_kl", None)
        for _ in range(c.epochs):
            epochs_run += 1
            epoch_kl, epoch_n = 0.0, 0
            perm = torch.randperm(n, device=self.dev)
            for i in range(c.num_minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                x = {k: v[idx] for k, v in flat.items()}
                a = (x["adv"] - x["adv"].mean()) / (x["adv"].std() + 1e-8)
                d = self.dist(x["obs"])
                logp = d.log_prob(x["u"]).sum(-1)
                ratio = (logp - x["logp"]).exp()
                pl = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v = self.critic(self.critic_norm(x["critic_obs"])).squeeze(-1)
                vl = 0.5 * ((v - x["ret"]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + c.value_coef * vl - ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + [self.log_std], c.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(float(torch.tensor(c.std_range[0]).log()), float(torch.tensor(c.std_range[1]).log()))
                    kl = ((ratio - 1) - (logp - x["logp"])).mean().item()
                    info["approx_kl"] += kl
                    epoch_kl += kl
                    epoch_n += 1
                    info["clip_frac"] += ((ratio - 1).abs() > c.clip).float().mean().item()
                info["policy_loss"] += pl.item()
                info["value_loss"] += vl.item()
                info["entropy"] += ent.item()
                cnt += 1
            # standard PPO safeguard (not in the paper's tables): stop the update once the policy moved too far
            if target_kl is not None and epoch_kl / max(epoch_n, 1) > float(target_kl):
                break
        self.updates += 1
        info = {k: v / cnt for k, v in info.items()}
        with torch.no_grad():
            ev = 1 - (ret - b["value"]).var() / (ret.var() + 1e-8)
        info.update({"epochs_run": epochs_run, "gamma": gamma, "actor_lr": actor_lr, "critic_lr": critic_lr, "entropy_coef": ent_coef,
                     "action_std": self.log_std.exp().mean().item(), "value_mean": b["value"].mean().item(),
                     "return_mean": ret.mean().item(), "explained_variance": ev.item(),
                     "q_mean": b["q"].mean().item()})
        return info

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "log_std": self.log_std.data,
                "actor_norm": self.actor_norm.state_dict(), "critic_norm": self.critic_norm.state_dict(),
                "opt": self.opt.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.log_std.data.copy_(sd["log_std"])
        self.actor_norm.load_state_dict(sd["actor_norm"])
        self.critic_norm.load_state_dict(sd["critic_norm"])
        self.opt.load_state_dict(sd["opt"])
        self.updates = sd["updates"]

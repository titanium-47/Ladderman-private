"""SimDist-style online finetuning of the M4 dynamics model (only f_theta; heads, BC, values frozen), the counterpart
of finetune_m4_online.py (SAC on M4) for the expert -> MPPI-on-M4 deployment (simdist.md, "Online finetuning").

    python scripts/safety_methods/finetune_dyn_online.py eval_env=rung_removal out_dir=<dir> values_dir=<dir> \
        mppi_m4.dynamics=<dyn_k25/dynamics.pt> mppi_m4.heads=<heads.pt>

`robots` robots (envs) run one rollout each per batch, all starting at t = 0 of the reference clip (eval mode, the
expert's domain randomization, the eval env's perturbation): the expert acts until the MC value (value_sv) alarm
(armed once V <= 0 at some t >= 1, fires at the first V > 0 after that; eval_methods expert_sv_mppi_m4), then
MPPIPlanner (model_shield.py: SimDist MPPI, bc warm start, margin + V_M4 score) acts for the rest of the rollout with
the current dynamics model. A rollout ends at the first ground contact or at the clip end (as finetune_m4_online.py).
After each batch (the robots are parked) `utd` x (new planner transitions) gradient steps update the dynamics model
on the online buffer only (SimDist Eq. 3: prediction loss on real data, nothing else updated):

    windows start at a planner step t (history s_{t-4..t}, a_{t-4..t} from the rollout, expert frames included);
    open-loop rollout of up to K steps with the recorded actions, loss = mean over the valid k of
    ((s^_{t+k+1} - s_{t+k+1}) / (delta_std (k + 1)))^2 (train_dynamics_m4.py); steps that apply a push (safety_training)
    or leave the rollout are masked out.

The planner uses the updated model from the next batch on. With `robots` = 1 this is SimDist's one-robot loop; more
robots batch `robots` rollouts between updates (simdist.md: chosen for wall-clock).
Outputs (out_dir): ft_ep<k>.pt after k rollouts (the dynamics.pt format: eval_methods mppi_m4.dynamics loads it),
episodes.npz (one row per rollout, finetune_m4_online.py keys where they apply), done.json, wandb (group dyn_online).
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.safety_methods.common import (abspath, add_damage_group, add_margin_obs, atomic_save,  # noqa: E402
                                           expert_task_cfg, init_wandb)

EP_KEYS = ["switched", "switch_step", "m4_steps", "fell", "fall_step", "fell_after_switch", "length", "max_damage",
           "mean_damage", "event_step", "updates", "replay_size", "sim_s", "update_s", "dyn_loss", "pred_err_joint",
           "pred_err_root", "bc_score_switch"]


class OnlineBuffer:
    """Frames of the rollouts: rows (s_t, a_t) in order, one rollout after the other (the final state of a rollout is a
    row with a zero action). step_ok[i]: the step i -> i + 1 is a recorded dynamics step (same rollout, no push);
    start_ok[i]: a planner step with H - 1 rollout frames before it."""

    def __init__(self, S, A, H, device):
        self.S, self.A, self.H, self.dev = S, A, H, device
        self.sa = torch.zeros(0, S + A, device=device)
        self.step_ok = torch.zeros(0, dtype=torch.bool, device=device)
        self.start_ok = torch.zeros(0, dtype=torch.bool, device=device)
        self.ctx = None

    def add(self, s, a, push, planner, ctx):
        """s [L + 1, S] (frames 0..L), a [L, A], push [L], planner [L] (bool), ctx [C] (the rollout's initial ladder)."""
        L = a.shape[0]
        sa = torch.cat([s, torch.cat([a, torch.zeros(1, self.A, device=self.dev)])], -1)
        ok = torch.cat([~push, torch.zeros(1, dtype=torch.bool, device=self.dev)])
        st = torch.cat([planner, torch.zeros(1, dtype=torch.bool, device=self.dev)])
        st[:self.H - 1] = False
        st &= ok
        self.sa = torch.cat([self.sa, sa])
        self.step_ok = torch.cat([self.step_ok, ok])
        self.start_ok = torch.cat([self.start_ok, st])
        c = ctx[None].expand(L + 1, -1)
        self.ctx = c.clone() if self.ctx is None else torch.cat([self.ctx, c])

    @property
    def transitions(self):
        return int(self.start_ok.sum())

    def batch(self, B, K, gen):
        starts = self.start_ok.nonzero().squeeze(-1)
        i = starts[torch.randint(len(starts), (B,), device=self.dev, generator=gen)]
        H, M = self.H, len(self.sa)
        idx = (i[:, None] + torch.arange(-H + 1, K + 1, device=self.dev)[None]).clamp(0, M - 1)
        w = self.sa[idx]                                                     # [B, H + K, S + A]
        ok = self.step_ok[(i[:, None] + torch.arange(K, device=self.dev)[None]).clamp(0, M - 1)]
        valid = ok.long().cumprod(1).bool()                                  # steps t .. t+k all recorded
        return w, valid, self.ctx[i]


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_finetune_dyn", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    values_dir = abspath(cfg.values_dir)
    dyn_path, heads_path = abspath(cfg.mppi_m4.dynamics), abspath(cfg.mppi_m4.heads)
    R = int(cfg.robots)
    cfg.task.num_envs = R
    cfg = expert_task_cfg(cfg)
    st = OmegaConf.load(os.path.join(REPO_ROOT, "cfg", "task", "eval", "safety_training.yaml"))
    cfg.task = OmegaConf.merge(cfg.task, {"termination": st.termination})   # ground contact + timeout only
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    OmegaConf.resolve(cfg)
    torch.manual_seed(int(cfg.seed))
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841

    from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
    from active_adaptation.safety_methods.model_shield import Dynamics, MPPIPlanner, StateHeads, TorchFK
    from active_adaptation.safety_methods.obs_layout import ObsLayout, RefMasker
    from scripts.helpers import make_env_policy
    from scripts.record_rollout import ladder_pose_physx
    from scripts.safety_methods.eval_methods import load_value

    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.eval()
    dev = base.device
    robot, cmd, ladder = base.robot, base.command_manager, base.ladder
    origins = base.scene.env_origins.clone()
    dt = float(base.step_dt)
    dmg_idx = list(base.reward_groups.keys()).index("damage")
    T = int(cmd.dataset.lengths[0].item())
    event = getattr(base, "eval_event", None)
    push = base.randomizations.get("lambda_reach_push") if hasattr(base.randomizations, "get") else None
    print(f"[dft] {cfg.eval_env}: {R} robots, terminations {list(base.termination_funcs.keys())}, clip {T} steps, "
          f"push {'yes' if push is not None else 'no'}", flush=True)
    expert = policy.get_rollout_policy("eval")
    vfn, vgroups, D = load_value(os.path.join(values_dir, "value_sv.pt"), dev)
    vm = RefMasker(ObsLayout.from_env(base, vgroups), vgroups, dev)

    dyn = Dynamics(dyn_path, dev)
    heads = StateHeads(heads_path, dev)
    planner = MPPIPlanner(dyn, heads, TorchFK(robot.joint_names, dev), R, dev, OmegaConf.to_container(cfg.mppi_m4.mppi),
                          seed=int(cfg.seed))
    src = torch.load(dyn_path, map_location="cpu", weights_only=False)
    model = dyn.model
    ft = cfg.finetune
    opt = torch.optim.AdamW(model.parameters(), lr=float(ft.lr), weight_decay=float(ft.weight_decay))
    H, S, A, K = dyn.H, dyn.S, dyn.A, int(ft.horizon)
    buf = OnlineBuffer(S, A, H, dev)
    gen = torch.Generator(device=dev).manual_seed(int(cfg.seed))
    kscale = torch.arange(1, K + 1, device=dev, dtype=torch.float32)[None, :, None]
    q_sl = dyn.sl["root_quat"]

    def step_model(win, ctx_n):
        x = torch.cat([((win - dyn.sa_mean) / dyn.sa_std).flatten(1), ctx_n], -1)
        d = model(x) * dyn.delta_std + dyn.delta_mean
        s = win[:, -1, :S] + d
        q = s[:, q_sl]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = torch.where(q[:, :1] < 0, -q, q)
        return torch.cat([s[:, :q_sl.start], q, s[:, q_sl.stop:]], -1)

    def loss_on(w, valid, ctx_n):
        buf_w = w.clone()
        preds = []
        for k in range(K):
            s_next = step_model(buf_w[:, k:k + H], ctx_n)
            preds.append(s_next)
            buf_w = torch.cat([buf_w[:, :k + H], torch.cat([s_next, w[:, k + H, S:]], -1)[:, None], buf_w[:, k + H + 1:]], 1)
        pred = torch.stack(preds, 1)
        err = ((pred - w[:, H:, :S]) / (dyn.delta_std * kscale)) ** 2           # [B, K, S]
        m = valid.float()[..., None]
        return (err * m).sum() / (m.sum() * S).clamp_min(1)

    run = init_wandb(cfg, out_dir, cfg.wandb.name or f"dyn_online_{cfg.eval_env}",
                     OmegaConf.to_container(cfg) | {"dynamics": dyn_path, "heads": heads_path})
    run.tags = tuple(dict.fromkeys(list(run.tags) + [cfg.eval_env]))
    OmegaConf.save(cfg, os.path.join(out_dir, "cfg.yaml"))
    save_at = sorted(int(k) for k in cfg.save_at)
    rows = defaultdict(list)
    n_upd_total, planner_total = 0, 0

    def save(k):
        payload = dict(src)
        payload["model"] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        payload["finetune"] = {"episodes": k, "updates": n_upd_total, "planner_transitions": planner_total,
                               "eval_env": cfg.eval_env, "robots": R, "source": dyn_path, "cfg": OmegaConf.to_container(ft)}
        p = os.path.join(out_dir, f"ft_ep{k}.pt")
        atomic_save(payload, p)
        print(f"[dft] saved {p}", flush=True)

    t_run = time.time()
    n_batches = int(math.ceil(int(cfg.episodes) / R))
    ep_done = 0
    for b in range(n_batches):
        t0 = time.time()
        model.eval()
        planner.n_hist.zero_()
        planner.active.zero_()
        alive = torch.ones(R, dtype=torch.bool, device=dev)
        armed = torch.zeros(R, dtype=torch.bool, device=dev)
        switched = torch.zeros(R, dtype=torch.bool, device=dev)
        r = {k: np.full(R, -1 if k.endswith("_step") else 0, dtype=float) for k in
             ("switched", "switch_step", "m4_steps", "fell", "fall_step", "fell_after_switch", "length", "event_step")}
        r["bc_score_switch"] = np.full(R, np.nan)
        S_l, A_l, P_l, PL_l, V_l, dmg_l = [], [], [], [], [], []
        pe_j, pe_r = [], []
        p_pred = None
        with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
            td = env.reset()
            ctx0 = None
            for t in range(T - 1):
                if t >= 1:
                    v = vfn(vm.noref_vector(td.get))
                    flip = alive & armed & ~switched & (v > 0)
                    r["switch_step"][flip.cpu().numpy()] = t
                    switched |= flip
                    armed |= v <= 0
                action = expert(td.clone(False))["action"]
                rq = robot.data.root_link_quat_w
                s_now = torch.cat([robot.data.root_link_pos_w - origins, torch.where(rq[:, :1] < 0, -rq, rq),
                                   robot.data.root_com_lin_vel_w, robot.data.root_com_ang_vel_w,
                                   robot.data.joint_pos, robot.data.joint_vel], -1)
                if ctx0 is None:
                    lp, lq = ladder_pose_physx(ladder, R)
                    ctx0 = torch.cat([(lp - origins[:, None]).flatten(1), lq.flatten(1)], -1)
                planner.push_state(s_now)
                if p_pred is not None:
                    pm, pr = p_pred
                    e = s_now[pm] - pr
                    pe_j.append(e[:, dyn.sl["joint_pos"]].pow(2).mean(-1).sqrt().cpu())
                    pe_r.append(e[:, dyn.sl["root_pos"]].norm(dim=-1).cpu())
                pmask = switched & alive & planner.ready()
                if pmask.any():
                    a_pl, _, bc_sc = planner.plan(ctx0, pmask)
                    first = pmask.cpu().numpy() & np.isnan(r["bc_score_switch"])
                    r["bc_score_switch"][first] = bc_sc.cpu().numpy()[first]
                    action = torch.where(pmask[:, None], a_pl, action)
                    ids = pmask.nonzero().squeeze(-1)
                    a_win = torch.cat([planner.a_prev[ids], action[ids, None]], 1)
                    p_pred = (pmask.clone(), dyn.step(planner.s_hist[ids], a_win, dyn.norm_ctx(ctx0[ids])))
                else:
                    planner.active[:] = False
                    p_pred = None
                planner.push_action(action)
                ep_len = base.episode_length_buf
                pushed = torch.zeros(R, dtype=torch.bool, device=dev)
                if push is not None:
                    pushed = (ep_len > 0) & (ep_len % int(push.every) == 0) & (ep_len // int(push.every) <= push.push_dv_w.shape[1])
                S_l.append(s_now.clone())
                A_l.append(action.clone())
                P_l.append(pushed.clone())
                PL_l.append(pmask.clone())
                V_l.append(alive.clone())
                td["action"] = action
                td = env.step(td)
                nxt = td["next"]
                m_next = nxt["safety_"][:, 0].float()
                dmg_l.append(-nxt["reward"][:, dmg_idx].clone())
                if event is not None:
                    trg = event["triggered"].reshape(-1).bool() & alive & torch.from_numpy(r["event_step"] < 0).to(dev)
                    r["event_step"][trg.cpu().numpy()] = t + 1
                r["length"] += alive.cpu().numpy()
                r["m4_steps"] += (alive & switched).cpu().numpy()
                contact = alive & (m_next > 0)
                cn = contact.cpu().numpy()
                r["fell"][cn] = 1
                r["fall_step"][cn] = t + 1
                r["fell_after_switch"][cn & switched.cpu().numpy()] = 1
                done = contact | nxt["terminated"].reshape(R).bool() | nxt["truncated"].reshape(R).bool()
                alive &= ~done
                if not alive.any():
                    break
                td = step_mdp(td)
            # final states (frame after the last recorded step)
            rq = robot.data.root_link_quat_w
            S_l.append(torch.cat([robot.data.root_link_pos_w - origins, torch.where(rq[:, :1] < 0, -rq, rq),
                                  robot.data.root_com_lin_vel_w, robot.data.root_com_ang_vel_w,
                                  robot.data.joint_pos, robot.data.joint_vel], -1))
        r["switched"] = switched.cpu().numpy().astype(float)
        Sx, Ax = torch.stack(S_l, 1), torch.stack(A_l, 1)          # [R, L + 1, S], [R, L, A]
        Px, PLx, Vx = torch.stack(P_l, 1), torch.stack(PL_l, 1), torch.stack(V_l, 1)
        dmgx = torch.stack(dmg_l, 1)
        new_tr = 0
        for n in range(R):
            L = int(r["length"][n])
            buf.add(Sx[n, :L + 1], Ax[n, :L], Px[n, :L], PLx[n, :L], ctx0[n].clone())
            new_tr += int(PLx[n, :L].sum())
        planner_total += new_tr
        t1 = time.time()
        # ---- learn: only the dynamics model (the robots are parked)
        model.train()
        n_upd = int(float(ft.utd) * new_tr) if buf.transitions >= int(ft.learning_starts) else 0
        losses = []
        for _ in range(n_upd):
            w, valid, ctx_b = buf.batch(int(ft.batch_size), K, gen)
            loss = loss_on(w, valid, dyn.norm_ctx(ctx_b))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        n_upd_total += n_upd
        t2 = time.time()
        pj = torch.cat(pe_j).mean().item() if pe_j else float("nan")
        prr = torch.cat(pe_r).mean().item() if pe_r else float("nan")
        for n in range(R):
            L = int(r["length"][n])
            row = {k: r[k][n] for k in r}
            row.update(max_damage=float(dmgx[n, :L].max()), mean_damage=float(dmgx[n, :L].mean()),
                       updates=n_upd_total, replay_size=buf.transitions, sim_s=(t1 - t0) / R, update_s=(t2 - t1) / R,
                       dyn_loss=float(np.mean(losses)) if losses else np.nan, pred_err_joint=pj, pred_err_root=prr)
            for k in EP_KEYS:
                rows[k].append(row[k])
        ep_done += R
        sw = r["switched"].astype(bool)
        log = {"batch/fall_rate": float(r["fell"].mean()), "batch/switch_rate": float(sw.mean()),
               "batch/fall_rate_after_switch": float(r["fell_after_switch"][sw].mean()) if sw.any() else None,
               "batch/m4_survival_time": float(r["m4_steps"][sw].mean() * dt) if sw.any() else None,
               "batch/max_damage": float(np.mean(rows["max_damage"][-R:])),
               "dyn/loss": float(np.mean(losses)) if losses else None, "dyn/updates_this_batch": n_upd,
               "dyn/pred_err_joint": pj, "dyn/pred_err_root": prr, "updates": n_upd_total,
               "replay_size": buf.transitions, "time/sim_s": t1 - t0, "time/update_s": t2 - t1,
               "time/total_h": (t2 - t_run) / 3600}
        run.log({k: v for k, v in log.items() if v is not None and not (isinstance(v, float) and math.isnan(v))},
                step=ep_done)
        print(f"[dft {cfg.eval_env} ep {ep_done}] switched {int(sw.sum())}/{R} fell {int(r['fell'].sum())} "
              f"(after switch {int(r['fell_after_switch'].sum())}) planner steps {new_tr} | buffer {buf.transitions} "
              f"upd {n_upd} loss {np.mean(losses) if losses else float('nan'):.4f} pred err {pj:.4f} rad {prr:.4f} m | "
              f"sim {t1 - t0:.0f}s upd {t2 - t1:.0f}s", flush=True)
        if ep_done in save_at:
            save(ep_done)
            np.savez(os.path.join(out_dir, "episodes.npz"), **{k: np.array(v) for k, v in rows.items()}, dt=dt)
    np.savez(os.path.join(out_dir, "episodes.npz"), **{k: np.array(v) for k, v in rows.items()}, dt=dt)
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"episodes": ep_done, "planner_transitions": planner_total, "updates": n_upd_total,
                   "hours": (time.time() - t_run) / 3600}, f)
    print(f"[dft] done: {ep_done} rollouts, {planner_total} planner transitions, {n_upd_total} updates, "
          f"{(time.time() - t_run) / 60:.1f} min", flush=True)
    run.finish()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

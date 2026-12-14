"""Browse the safety-method eval rollouts (scripts/safety_methods/eval_methods.py) in viser.

    python scripts/safety_methods/viser_eval.py --root outputs/safety_eval/incl57.0_sp0.25     # http://localhost:8080

Pick the env, the method and the episode. Per frame: ground_contact_margin (+1 = a non-foot link on the ground), the
lambda-reachability and Monte-Carlo supervised values (> 0 = predicts a fall for the expert, trained offline on the
expert dataset), the damage penalty of the step and its terms, and which policy is acting (expert_*_m4 switch to M4
when their value goes from <= 0 to > 0). Plots of the whole episode below. Needs only viser + yourdfpy.

Rollouts recorded with record_plan=true (expert_sv_mppi_m4, merge_mppi_rollouts.py) also show the MPPI planner: a pink
ghost at the predicted state s^_{t+k} of the final MPPI mean (horizon slider k), the predicted pelvis paths of the MPPI
plan (pink) and of the bc base-policy chunk (grey) over the 25-step horizon, and a plot of the planner diagnostics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import yourdfpy

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from scripts.safety_methods.summarize_eval import torso_progress  # noqa: E402
from scripts.viser_teachers import (  # noqa: E402
    LADDER_COLOR, REF_GHOST_RGBA, SLIPPERY_LADDER_COLOR, URDF_PATH, joint_cfg,
)

ENVS = ["safety_training", "rung_removal", "shaky_rungs", "ladder_friction_drop"]
NAMES = {"m1": "M1 (damage PPO)", "m2": "M2 (DOHJ-mix PPO)", "m4": "M4 (HJ SAC)",
         "expert_sv_m4": "expert -> M4 at MC value alarm", "expert_lambda_m4": "expert -> M4 at lambda value alarm",
         "expert_sv_mppi_m4": "expert -> MPPI on M4 at MC value alarm", "expert": "expert (reference)"}
PLAN_RGBA = (238, 127, 172, 0.55)
GREEN, ORANGE, RED, BLUE = (40, 180, 80), (245, 150, 30), (220, 40, 40), (40, 110, 230)
TERMS = ["contact", "joint reaction", "joint torque"]


class EnvData:
    def __init__(self, path):
        d = np.load(path)
        self.meta = json.loads(str(d["meta"]))
        self.a = {k: d[k] for k in d.files if k != "meta"}
        self.methods = list(self.meta["methods"])
        self.E = int(self.meta["episodes_per_method"])
        self.dt = float(self.a["dt"])
        self.joint_names = [str(x) for x in self.a["joint_names"]]
        self.event = self.meta.get("event_name") or ("push" if self.meta["eval_env"] == "safety_training" else "event")
        groups = self.meta.get("reward_groups", [])
        self.track = None
        if "reward" in self.a and "tracking" in groups:   # cumulative tracking reward (x dt) per frame
            self.track = np.nancumsum(self.a["reward"][..., groups.index("tracking")], 1)

    def has_plan(self, n) -> bool:
        return "plan_score" in self.a and bool(np.isfinite(self.a["plan_score"][n]).any())

    def ctrl(self, n) -> str:
        """Who acts after the switch: the MPPI planner or M4."""
        if "plan_score" in self.a:
            return "MPPI" if self.has_plan(n) or "mppi" in self.methods[n // self.E].lower() else "M4"
        return "MPPI" if "mppi" in self.methods[n // self.E].lower() else "M4"

    def index(self, m, k):
        return self.methods.index(m) * self.E + k

    def label(self, n):
        a, dt = self.a, self.dt
        k = n % self.E
        tag = f"FELL @ {a['fall_step'][n] * dt:.1f}s" if a["fell"][n] else "no fall"
        if a["switch_step"][n] >= 0:
            tag += f" | -> {self.ctrl(n)} @ {a['switch_step'][n] * dt:.1f}s"
        if a["event_step"][n] >= 0:
            tag += f" | {self.event} @ {a['event_step'][n] * dt:.1f}s"
        return f"{k:02d}: {tag} | max dmg {np.nanmax(a['damage'][n]):.1f}"

    def method_md(self, m):
        s = np.arange(self.E) + self.methods.index(m) * self.E
        a = self.a
        fell = a["fell"][s]
        ft = a["fall_step"][s][fell] * self.dt
        md = (f"**{NAMES.get(m, m)}** on **{self.meta['eval_env']}** ({self.E} episodes): fell **{100 * fell.mean():.0f}%**"
              f"{f', after {ft.mean():.2f} s' if fell.any() else ''}; max damage {np.nanmax(a['damage'][s], 1).mean():.2f}, "
              f"mean damage {np.nanmean(a['damage'][s], 1).mean():.3f} per step")
        sw = a["switch_step"][s] >= 0
        if sw.any():
            md += f"; switched to {self.ctrl(s[0])} in {100 * sw.mean():.0f}%"
        if "shield_pred_err" in a and np.isfinite(a["shield_pred_err"][s, :, 0]).any():
            md += (f"; planner 1-step error {np.nanmean(a['shield_pred_err'][s, :, 0]):.4f} rad joints, "
                   f"{100 * np.nanmean(a['shield_pred_err'][s, :, 1]):.2f} cm root")
        if self.track is not None:
            md += f"; total tracking reward {np.mean([self.track[n, a['length'][n] - 1] for n in s]):.2f}"
        if not self.meta.get("safety_termination", True):
            md += "  \n(expert training env: episodes end at the expert's tracking terminations)"
        return md


class Viewer:
    def __init__(self, server, root, envs):
        from viser.extras import ViserUrdf
        self.server, self.root = server, root
        self.envs = envs
        self.cache = {}
        self.lock = threading.Lock()
        sc = server.scene
        sc.set_up_direction("+z")
        sc.add_grid("/ground", width=8, height=8, cell_size=0.25, section_size=1.0, plane="xy")
        self.robot_frame = sc.add_frame("/robot", show_axes=False)
        self.ref_frame = sc.add_frame("/ref", show_axes=False)
        self.robot = ViserUrdf(server, yourdfpy.URDF.load(URDF_PATH), root_node_name="/robot")
        self.ref = ViserUrdf(server, yourdfpy.URDF.load(URDF_PATH), root_node_name="/ref",
                             mesh_color_override=REF_GHOST_RGBA)
        self.plan_frame = sc.add_frame("/plan", show_axes=False)
        self.plan = ViserUrdf(server, yourdfpy.URDF.load(URDF_PATH), root_node_name="/plan",
                              mesh_color_override=PLAN_RGBA)
        self.plan_frame.visible = False
        self.urdf_joint_names = list(self.robot.get_actuated_joint_names())
        self.ladder_handles, self.path_handle = [], None
        self.g_plot_v = self.g_plot_d = self.g_plot_p = self.g_plot_m = None
        self.prog = self.torso_err = None
        gui = server.gui
        with gui.add_folder("Episode"):
            self.g_env = gui.add_dropdown("env", envs)
            self.g_method = gui.add_dropdown("method", ["-"])
            self.g_ep = gui.add_dropdown("episode", ["-"])
            self.g_summary = gui.add_markdown("")
        with gui.add_folder("Playback"):
            self.g_play = gui.add_checkbox("play", True)
            self.g_speed = gui.add_slider("speed", 0.1, 3.0, 0.1, 1.0)
            self.g_t = gui.add_slider("step", 0, 1, 1, 0)
            self.g_info = gui.add_markdown("")
        with gui.add_folder("Show"):
            self.g_show_ref = gui.add_checkbox("reference ghost", False)
            self.g_show_path = gui.add_checkbox("pelvis path", True)
        with gui.add_folder("MPPI plan (record_plan rollouts)"):
            self.g_plan_ghost = gui.add_checkbox("plan ghost (pink)", True)
            self.g_plan_k = gui.add_slider("ghost horizon k (steps)", 1, 25, 1, 10)
            self.g_plan_paths = gui.add_checkbox("predicted pelvis paths", True)
            self.g_plan_info = gui.add_markdown("")
        self.g_env.on_update(lambda _: self.select_env())
        self.g_method.on_update(lambda _: self.select_method())
        self.g_ep.on_update(lambda _: self.select_episode())
        self.g_t.on_update(lambda _: self.draw())
        self.g_show_ref.on_update(lambda _: self.draw())
        self.g_show_path.on_update(lambda _: self.draw())
        for g in (self.g_plan_ghost, self.g_plan_k, self.g_plan_paths):
            g.on_update(lambda _: self.draw())
        self.select_env()

    @property
    def d(self) -> EnvData:
        e = self.g_env.value
        if e not in self.cache:
            self.cache[e] = EnvData(os.path.join(self.root, e, "rollouts.npz"))
        return self.cache[e]

    def select_env(self):
        d = self.d
        self.idx = joint_cfg(d.joint_names, self.urdf_joint_names)
        opts = [NAMES.get(m, m) for m in d.methods]
        cur = self.g_method.value
        self.g_method.options = opts
        self.g_method.value = cur if cur in opts else opts[0]
        self.select_method()

    def select_method(self):
        d = self.d
        self.m = d.methods[[NAMES.get(m, m) for m in d.methods].index(self.g_method.value)]
        self.g_summary.content = d.method_md(self.m)
        self.g_ep.options = [d.label(d.index(self.m, k)) for k in range(d.E)]
        self.g_ep.value = self.g_ep.options[0]
        self.select_episode()

    def select_episode(self):
        d, a = self.d, self.d.a
        self.n = d.index(self.m, int(self.g_ep.value.split(":")[0]))
        n = self.n
        self.L = int(a["length"][n])
        sc = self.server.scene
        for h in self.ladder_handles:
            h.remove()
        self.ladder_handles = []
        for k, name in enumerate(a["ladder_names"]):
            self.ladder_handles.append(sc.add_box(
                f"/ladder/{name}", color=LADDER_COLOR, dimensions=tuple(a["ladder_size"][k]),
                position=a["ladder_pos"][n, 0, k], wxyz=a["ladder_quat"][n, 0, k]))
        lp = a["ladder_pos"][n, :self.L]
        self.ladder_moves = bool(np.abs(lp - lp[:1]).max() > 1e-4)
        self._slip_drawn = False
        if self.path_handle is not None:
            self.path_handle.remove()
        self.path_handle = sc.add_spline_catmull_rom("/path", a["robot_root_pos"][n, :self.L:5], color=(230, 60, 60),
                                                     thickness=0.008)
        if "robot_torso_pos" in a:   # task progress along the reference torso path (summarize_eval.torso_progress)
            self.prog = torso_progress(a["robot_torso_pos"][n], a["ref_torso_pos"][n], self.L) / (a["ref_torso_pos"].shape[1] - 1)
            self.torso_err = np.linalg.norm(a["robot_torso_pos"][n, :self.L] - a["ref_torso_pos"][n, :self.L], axis=-1)
            self.torso_err[0] = np.nan                                  # reset frame: stale keypoint buffers
        else:
            self.prog = self.torso_err = None
        self.g_t.max = max(1, self.L - 1)
        self.g_t.value = 0
        self.plots()
        self.draw()

    def plots(self):
        import viser.uplot as up
        d, a, n, L = self.d, self.d.a, self.n, self.L
        t = np.arange(L) * d.dt
        zero = np.zeros(L)
        f64 = lambda x: np.nan_to_num(np.asarray(x[:L], np.float64), nan=0.0)  # noqa: E731
        marks = np.zeros(L)
        for key in ("event_step", "switch_step", "fall_step"):
            s = int(a[key][n])
            if 0 <= s < L:
                marks[s] = 1.0
        acting = a["switched"][n, :L].astype(np.float64)
        sc = {"x": up.Scale(time=False), "y": up.Scale(range=(-2.0, 1.5))}
        data = [t, f64(a["margin"][n]), f64(a["v_lambda"][n]), f64(a["v_sv"][n]), acting, zero]
        series = [up.Series(label="t (s)"), up.Series(label="ground_contact_margin", stroke="#d62728", width=3),
                  up.Series(label="V_lambda", stroke="#ff7f0e", width=2),
                  up.Series(label="V_MC (supervised)", stroke="#1f77b4", width=2),
                  up.Series(label="M4 acting", stroke="#2ca02c", dash=(6, 3), width=1.5),
                  up.Series(label="0", stroke="#000", dash=(4, 4), width=1)]
        kw_v = dict(data=tuple(data), series=tuple(series), scales=sc, axes=(up.Axis(), up.Axis(label="> 0 = failure")),
                    aspect=1.6)
        dmg = f64(a["damage"][n])
        terms = [f64(a["damage_terms"][n, :, k]) for k in range(3)]
        sc_d = {"x": up.Scale(time=False), "y": up.Scale(range=(0.0, max(1.0, float(dmg.max()) * 1.05)))}
        data = [t, dmg] + terms
        series = [up.Series(label="t (s)"), up.Series(label="damage (sum)", stroke="#000", width=2.5)] + \
            [up.Series(label=nm, stroke=c, width=1.5) for nm, c in zip(TERMS, ("#d62728", "#9467bd", "#1f77b4"))]
        kw_d = dict(data=tuple(data), series=tuple(series), scales=sc_d,
                    axes=(up.Axis(), up.Axis(label="damage per step (x dt)")), aspect=1.6)
        if self.prog is not None:
            data = [t, np.asarray(self.prog, np.float64), np.nan_to_num(self.torso_err.astype(np.float64), nan=0.0)]
            series = [up.Series(label="t (s)"), up.Series(label="progress fraction", stroke="#2ca02c", width=2.5),
                      up.Series(label="torso error (m)", stroke="#d62728", width=2)]
            kw_p = dict(data=tuple(data), series=tuple(series),
                        scales={"x": up.Scale(time=False), "y": up.Scale(range=(0.0, max(1.05, float(np.nanmax(self.torso_err)) * 1.05)))},
                        axes=(up.Axis(), up.Axis(label="progress / torso error (m)")), aspect=1.6)
        else:
            kw_p = dict(data=(t, zero), series=(up.Series(label="t (s)"), up.Series(label="(no torso data)")), aspect=1.6)
        if d.has_plan(n):
            f0 = lambda x: np.asarray(x[:L], np.float64)  # noqa: E731   (NaN = gaps: the planner is not acting)
            data = [t, f0(a["plan_score"][n]), f0(a["shield_nominal"][n]), f0(a["plan_lmax"][n]),
                    f0(a["action_dev"][n]), 10 * f0(a["shield_pred_err"][n, :, 0]), zero]
            series = [up.Series(label="t (s)"), up.Series(label="plan score_mc", stroke="#ee7fac", width=2.5),
                      up.Series(label="bc chunk score_mc", stroke="#7f7f7f", width=2),
                      up.Series(label="plan max predicted margin", stroke="#d62728", width=1.5),
                      up.Series(label="RMS(a - a_bc)", stroke="#9467bd", width=1.5),
                      up.Series(label="10 x 1-step joint err (rad)", stroke="#1f77b4", width=1.5),
                      up.Series(label="0", stroke="#000", dash=(4, 4), width=1)]
            kw_m = dict(data=tuple(data), series=tuple(series), scales={"x": up.Scale(time=False),
                        "y": up.Scale(range=(-2.0, 1.5))}, axes=(up.Axis(), up.Axis(label="score < 0 = predicted fall")),
                        aspect=1.6)
        else:
            kw_m = dict(data=(t, zero), series=(up.Series(label="t (s)"), up.Series(label="(no MPPI plan)")), aspect=1.6)
        if self.g_plot_v is None:
            with self.server.gui.add_folder("Plots"):
                self.g_plot_v = self.server.gui.add_uplot(title="margin and safety values", **kw_v)
                self.g_plot_m = self.server.gui.add_uplot(title="MPPI planner", **kw_m)
                self.g_plot_d = self.server.gui.add_uplot(title="damage penalty", **kw_d)
                self.g_plot_p = self.server.gui.add_uplot(title="task progress (torso vs reference)", **kw_p)
        else:
            for h, kw in ((self.g_plot_v, kw_v), (self.g_plot_m, kw_m), (self.g_plot_d, kw_d), (self.g_plot_p, kw_p)):
                for k, v in kw.items():
                    setattr(h, k, v)

    def draw(self):
        with self.lock:
            d, a, n = self.d, self.d.a, self.n
            t = int(np.clip(self.g_t.value, 0, self.L - 1))
            sc = self.server.scene
            on_m4 = self.m == "m4" or bool(a["switched"][n, t])
            who = d.ctrl(n)
            margin = float(a["margin"][n, t])
            col = RED if margin > 0 else (BLUE if on_m4 else GREEN)
            root = a["robot_root_pos"][n, t]
            with self.server.atomic():
                self.robot_frame.position = root
                self.robot_frame.wxyz = a["robot_root_quat"][n, t]
                self.robot.update_cfg(a["robot_joint_pos"][n, t][self.idx])
                self.ref_frame.visible = bool(self.g_show_ref.value)
                if self.g_show_ref.value:
                    self.ref_frame.position = a["ref_root_pos"][n, t]
                    self.ref_frame.wxyz = a["ref_root_quat"][n, t]
                    self.ref.update_cfg(a["ref_joint_pos"][n, t][self.idx])
                self.path_handle.visible = bool(self.g_show_path.value)
                if self.ladder_moves:
                    for k, h in enumerate(self.ladder_handles):
                        p = a["ladder_pos"][n, t, k]
                        h.visible = bool(p[2] > -5.0)    # removed rungs sit far below the ground
                        h.position = p
                        h.wxyz = a["ladder_quat"][n, t, k]
                slip = bool(a["ladder_slippery"][n, t])
                if slip != self._slip_drawn:
                    self._slip_drawn = slip
                    for h in self.ladder_handles:
                        h.color = SLIPPERY_LADDER_COLOR if slip else LADDER_COLOR
                top = root + np.array([0.0, 0.0, 0.95])
                sc.add_icosphere("/status/sphere", radius=0.06, color=col, position=top)
                if "robot_torso_pos" in a:
                    sc.add_icosphere("/torso/robot", radius=0.035, color=(230, 60, 60), position=a["robot_torso_pos"][n, t])
                    sc.add_icosphere("/torso/ref", radius=0.035, color=(40, 200, 80), position=a["ref_torso_pos"][n, t])
                self.draw_plan(t)
                sc.add_label("/status/text", f"{who if on_m4 else 'EXPERT'}  l={margin:+.0f}  "
                             f"Vλ={a['v_lambda'][n, t]:+.2f}  V_MC={a['v_sv'][n, t]:+.2f}  dmg={a['damage'][n, t]:.2f}",
                             position=top + np.array([0.0, 0.0, 0.1]), anchor="bottom-center")
            ev, sw, fs = int(a["event_step"][n]), int(a["switch_step"][n]), int(a["fall_step"][n])
            when = lambda s: "-" if s < 0 else f"{s * d.dt:.2f} s" + (" (passed)" if t >= s else "")  # noqa: E731
            dt_terms = ", ".join(f"{nm} {a['damage_terms'][n, t, k]:.3f}" for k, nm in enumerate(TERMS))
            self.g_info.content = (
                f"t = {t * d.dt:.2f} s / {(self.L - 1) * d.dt:.2f} s (episode end: "
                f"{'1 s after ground contact' if a['terminated'][n] else 'clip end'})  \n"
                f"acting: **{who if on_m4 else 'expert'}**  \n"
                f"ground_contact_margin **{margin:+.0f}**, V_lambda **{a['v_lambda'][n, t]:+.3f}**, "
                f"V_MC **{a['v_sv'][n, t]:+.3f}**  \n"
                f"damage **{a['damage'][n, t]:.3f}** ({dt_terms})  \n"
                + (f"progress **{self.prog[t]:.2f}** of the clip (episode {self.prog[-1]:.2f}), torso error "
                   f"**{np.nan_to_num(self.torso_err[t]):.3f} m** (red / green dots: robot / reference torso)  \n"
                   if self.prog is not None else "")
                + (f"tracking reward so far **{d.track[n, t]:.2f}** (episode total {d.track[n, self.L - 1]:.2f})  \n"
                   if d.track is not None else "") +
                f"{d.event}: {when(ev)}; switch to {who}: {when(sw)}; ground contact: {when(fs)}  \n"
                f"sphere: green = expert, blue = {who} acting, red = on the ground. Frame 0 is the reset frame "
                f"(observations not yet computed, values meaningless)."
            )

    def draw_plan(self, t):
        """MPPI plan at step t: pink ghost at s^_{t+k}, predicted pelvis paths (plan pink, bc grey)."""
        d, a, n, sc = self.d, self.d.a, self.n, self.server.scene
        ok = d.has_plan(n) and np.isfinite(a["plan_score"][n, t])
        self.plan_frame.visible = bool(ok and self.g_plan_ghost.value)
        for name in ("plan", "bc"):
            if getattr(self, f"_{name}_path", None) is not None:
                getattr(self, f"_{name}_path").remove()
                setattr(self, f"_{name}_path", None)
        if not ok:
            self.g_plan_info.content = "no MPPI plan at this step" if "plan_score" in a else \
                "(these rollouts were recorded without record_plan)"
            return
        P = a["plan_pose"][n, t].astype(np.float32)          # [K, 3 + 4 + J]
        B = a["bc_pose"][n, t].astype(np.float32)
        K = P.shape[0]
        k = int(np.clip(self.g_plan_k.value, 1, K))
        if self.g_plan_ghost.value:
            q = P[k - 1, 3:7]
            self.plan_frame.position = P[k - 1, :3]
            self.plan_frame.wxyz = q / max(np.linalg.norm(q), 1e-6)
            self.plan.update_cfg(P[k - 1, 7:][self.idx])
        if self.g_plan_paths.value:
            root = a["robot_root_pos"][n, t]
            self._plan_path = sc.add_spline_catmull_rom("/plan_path", np.concatenate([root[None], P[:, :3]]),
                                                        color=(238, 127, 172), thickness=0.012)
            self._bc_path = sc.add_spline_catmull_rom("/bc_path", np.concatenate([root[None], B[:, :3]]),
                                                      color=(120, 120, 120), thickness=0.008)
        L = self.L
        err = ""
        if t + k < L:
            e = np.linalg.norm(P[k - 1, :3] - a["robot_root_pos"][n, t + k])
            ej = np.sqrt(np.mean((P[k - 1, 7:] - a["robot_joint_pos"][n, t + k]) ** 2))
            err = (f"  \nghost vs the real robot at t+{k}: root {100 * e:.1f} cm, joints {ej:.3f} rad RMS (MPPI replans "
                   f"every step, so only k = 1 is the model error on the executed action)")
        pe = a["shield_pred_err"][n, t]
        self.g_plan_info.content = (
            f"plan (pink): score_mc **{a['plan_score'][n, t]:+.2f}** (= min(min_k -l(s^_k), -V_M4(s^_K)), < 0 = predicted "
            f"fall), max predicted margin {a['plan_lmax'][n, t]:+.0f}, V_M4(s^_K) {a['plan_v'][n, t]:+.2f}  \n"
            f"bc chunk (grey): score_mc **{a['shield_nominal'][n, t]:+.2f}**, max predicted margin "
            f"{a['bc_lmax'][n, t]:+.0f}, V_M4 {a['bc_v'][n, t]:+.2f}  \n"
            f"executed action vs bc: RMS {a['action_dev'][n, t]:.3f}; 1-step error of the last step: "
            f"{np.nan_to_num(pe[0]):.4f} rad joints, {100 * np.nan_to_num(pe[1]):.2f} cm root  \n"
            f"ghost = s^_(t+{k}) ({k * d.dt:.2f} s ahead) of the final MPPI mean" + err)

    def run(self):
        while True:
            if self.g_play.value:
                self.g_t.value = (int(self.g_t.value) + 1) % max(1, self.L)   # triggers draw()
            time.sleep(self.d.dt / max(self.g_speed.value, 1e-3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="eval_methods.sh output root (<root>/<env>/rollouts.npz)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    envs = [e for e in ENVS if os.path.exists(os.path.join(args.root, e, "rollouts.npz"))]
    envs += sorted(e for e in os.listdir(args.root) if e not in envs and os.path.exists(os.path.join(args.root, e, "rollouts.npz")))
    if not envs:
        raise SystemExit(f"no <env>/rollouts.npz under {args.root}")
    import viser
    server = viser.ViserServer(port=args.port)
    Viewer(server, args.root, envs).run()


if __name__ == "__main__":
    main()

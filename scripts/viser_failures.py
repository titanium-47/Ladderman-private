"""Browse the SafeFall-style failure dataset written by `scripts/record_failures.py` in viser.

    python scripts/viser_failures.py                                   # outputs/safefall/*/failures.npz
    python scripts/viser_failures.py --file outputs/safefall/incl57.0_sp0.25/failures.npz --port 8081

Shows the perturbed policy robot, the reference ghost, the ladder (poses read back from PhysX) and the
perturbations: a red arrow at the pelvis for the push (its velocity change, 1 m = 1 m/s), shown for
`--arrow-s` seconds, and an orange arrow at the slipping foot, with the foot drawn as an orange sphere
while its friction is lowered. The info panel gives the SafeFall phase label of the current frame, with
T = ground impact (recovered rollouts are all safe): safe (t <= 2T/3), ambiguous (masked from the loss), falling (t > T - 100 ms).
Needs only `pip install viser yourdfpy`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time

import numpy as np
import yourdfpy

from viser_teachers import REF_GHOST_RGBA, LADDER_COLOR, ROBOT_KP_COLOR, REF_KP_COLOR, URDF_PATH, joint_cfg

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PUSH_COLOR = (230, 30, 30)
SLIP_COLOR = (255, 140, 0)
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]


class Failures:
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.summary = json.loads(str(d["summary"]))
        self.a = {k: d[k] for k in d.files if k != "summary"}
        a = self.a
        self.N, self.T = a["robot_root_pos"].shape[:2]
        if "fell" not in a:  # older files hold failures only
            a["fell"] = np.ones(self.N, bool)
        self.dt = float(a["dt"])
        self.modes = [str(m) for m in a["modes"]]
        self.joint_names = [str(x) for x in a["joint_names"]]
        self.body_names = [str(x) for x in a["body_names"]]
        self.foot_body = [self.body_names.index(f) for f in FEET]
        p = self.summary["perturb"]
        self.slip_steps = int(p.get("slip_hold_steps", 1))
        self.friction_steps = int(round(p["slip_friction_s"] / self.dt)) if p.get("slip_friction") is not None else 0

    def impact(self, i):
        """Ground-impact frame T of rollout i (the fall frame if no impact was found; -1 = did not fall)."""
        if not self.a["fell"][i]:
            return -1
        s = int(self.a["impact_step"][i])
        return s if s >= 0 else int(self.a["fall_step"][i])

    def torque_off(self, i):
        return int(self.a["torque_off_step"][i]) if "torque_off_step" in self.a else -1

    def motors_off(self, i, t):
        off = self.torque_off(i)
        on = int(self.a["torque_on_step"][i]) if "torque_on_step" in self.a else -1
        return off >= 0 and t >= off and (on < 0 or t < on)

    def first_perturb(self, i):
        steps = [x for x in (int(self.a["push_step"][i]), int(self.a["slip_step"][i]), self.torque_off(i)) if x >= 0]
        return min(steps) if steps else -1

    def label(self, i):
        a = self.a
        note = ""
        if "spawn_ejected" in a and a["spawn_ejected"][i]:
            note = " [spawn-ejected]"
        elif "fell_before_perturb" in a and a["fell_before_perturb"][i]:
            note = " [fell BEFORE perturbation]"
        if not a["fell"][i]:
            return (f"{i:02d}: {self.modes[a['perturb_mode'][i]]:9s} perturb {self.first_perturb(i) * self.dt:4.1f}s, "
                    f"RECOVERED (no fall){note}")
        return (f"{i:02d}: {self.modes[a['perturb_mode'][i]]:9s} perturb {self.first_perturb(i) * self.dt:4.1f}s, "
                f"fell {a['fall_step'][i] * self.dt:4.1f}s, impact {self.impact(i) * self.dt:4.1f}s{note}")

    def phase(self, i, t):
        T = self.impact(i)
        if T < 0:
            return "safe (recovered rollout)"
        if t <= 2 * T / 3:
            return "safe"
        if t <= T - round(0.1 / self.dt):
            return "ambiguous (masked)"
        return "**falling**" if t <= T else "**post-impact**"


class Viewer:
    def __init__(self, server, data: dict[str, Failures], arrow_s: float):
        from viser.extras import ViserUrdf

        self.server, self.data, self.arrow_steps = server, data, None
        self.arrow_s = arrow_s
        self.lock = threading.Lock()
        sc = server.scene
        sc.set_up_direction("+z")
        sc.add_grid("/ground", width=8, height=8, cell_size=0.25, section_size=1.0, plane="xy")
        self.robot_frame = sc.add_frame("/robot", show_axes=False)
        self.ref_frame = sc.add_frame("/ref", show_axes=False)
        self.robot = ViserUrdf(server, yourdfpy.URDF.load(URDF_PATH), root_node_name="/robot")
        self.ref = ViserUrdf(server, yourdfpy.URDF.load(URDF_PATH), root_node_name="/ref",
                             mesh_color_override=REF_GHOST_RGBA)
        self.urdf_joint_names = list(self.robot.get_actuated_joint_names())
        self.ladder_handles, self.path_handles = [], []

        gui = server.gui
        with gui.add_folder("Dataset"):
            self.g_set = gui.add_dropdown("expert", list(data.keys()))
            self.g_filter = gui.add_dropdown("show", ["all", "fell", "recovered"])
            self.g_traj = gui.add_dropdown("trajectory", ["00"])
            self.g_summary = gui.add_markdown("")
        with gui.add_folder("Playback"):
            self.g_play = gui.add_checkbox("play", True)
            self.g_speed = gui.add_slider("speed", 0.1, 3.0, 0.1, 1.0)
            self.g_t = gui.add_slider("step", 0, 1, 1, 0)
            self.g_from = gui.add_checkbox("loop from 1 s before perturbation", True)
            b_pert = gui.add_button("jump to perturbation")
            b_imp = gui.add_button("jump to impact")
            self.g_info = gui.add_markdown("")
        with gui.add_folder("Show"):
            self.g_show_ref = gui.add_checkbox("reference ghost", True)
            self.g_show_path = gui.add_checkbox("pelvis paths", True)
            self.g_show_pert = gui.add_checkbox("perturbation arrows", True)
            self.g_show_kp = gui.add_checkbox("keypoints", False)
        with gui.add_folder("Per-mode failure rate"):
            self.g_table = gui.add_markdown("")

        self.g_set.on_update(lambda _: self.select_set())
        self.g_filter.on_update(lambda _: self.fill_traj())
        self.g_traj.on_update(lambda _: self.select_traj())
        self.g_t.on_update(lambda _: self.draw())
        b_pert.on_click(lambda _: self._jump(self.cur.first_perturb(self.i)))
        b_imp.on_click(lambda _: self._jump(self.cur.impact(self.i)) if self.cur.impact(self.i) >= 0 else None)
        for g in (self.g_show_ref, self.g_show_path, self.g_show_pert, self.g_show_kp):
            g.on_update(lambda _: self.apply_visibility())
        self.select_set()

    @property
    def cur(self) -> Failures:
        return self.data[self.g_set.value]

    def _jump(self, t):
        self.g_play.value = False
        self.g_t.value = int(np.clip(t, 0, self.cur.T - 1))

    def select_set(self):
        f = self.cur
        s = f.summary
        self.idx = joint_cfg(f.joint_names, self.urdf_joint_names)
        counts = {m: int((f.a["perturb_mode"] == k).sum()) for k, m in enumerate(f.modes)}
        p = s["perturb"]
        self.g_summary.content = (
            f"**{s['expert']}** (`{s['checkpoint']}`): incl {s['inclination_deg']}°, spacing {s['rung_spacing']} m  \n"
            f"{s['num_failures']} failures + {s.get('num_recoveries', 0)} recovered rollouts "
            f"(of {s['num_rollouts']} perturbed): "
            + ", ".join(f"{m} {c}" for m, c in counts.items()) + "  \n"
            f"modes {p['modes']} over the {p.get('window', 'ladder')} window; " + (f"push |dv| U{p['push_speed']} m/s, random direction" if p.get('push_speed') else f"push dv_x {p['push_vx']}, dv_y {p['push_vy']} m/s") + f"; slip-push gap <= {p.get('push_slip_max_gap_s')} s; slip {p['slip_speed']} m/s "
            f"({p.get('push_slip_slip_speed') or p['slip_speed']} m/s in push_slip) held "
            f"{p['slip_hold_steps']} steps, foot mu {p.get('slip_friction')} for {p.get('slip_friction_s')} s  \n"
            f"slip: median foot slide in 0.2 s {s.get('slip_slide_0.2s_median_m', float('nan')) * 100:.1f} cm")
        rows = ["| mode | rollouts | failures | rate | fell before perturb |", "|---|---|---|---|---|"]
        for m, st in s["per_mode"].items():
            rows.append(f"| {m} | {st['valid']} | {st['fell_after_perturb']} | {st['failure_rate'] * 100:.0f}% | "
                        f"{st['fell_before_perturb']} |")
        self.g_table.content = "\n".join(rows) + "\n\n(excluding spawn-ejected rollouts)"
        self.g_t.max = f.T - 1
        self.fill_traj()

    def fill_traj(self):
        f, want = self.cur, self.g_filter.value
        ids = [i for i in range(f.N) if want == "all" or (want == "fell") == bool(f.a["fell"][i])] or list(range(f.N))
        self.g_traj.options = [f.label(i) for i in ids]
        self.g_traj.value = self.g_traj.options[0]
        self.select_traj()

    def select_traj(self):
        f, a = self.cur, self.cur.a
        self.i = i = int(self.g_traj.value.split(":")[0])
        sc = self.server.scene
        for h in self.ladder_handles + self.path_handles:
            h.remove()
        self.ladder_handles = [
            sc.add_box(f"/ladder/{n}", color=LADDER_COLOR, dimensions=tuple(a["ladder_size"][k]),
                       position=a["ladder_pos"][i, 0, k], wxyz=a["ladder_quat"][i, 0, k])
            for k, n in enumerate(a["ladder_names"])]
        self.path_handles = [
            sc.add_spline_catmull_rom("/paths/robot", a["robot_root_pos"][i, ::3], color=ROBOT_KP_COLOR, thickness=0.008),
            sc.add_spline_catmull_rom("/paths/ref", a["ref_root_pos"][i, ::3], color=REF_KP_COLOR, thickness=0.008),
        ]
        self.g_t.value = max(0, f.first_perturb(i) - int(1.0 / f.dt))
        self.apply_visibility()

    def apply_visibility(self):
        self.ref_frame.visible = self.g_show_ref.value
        for h in self.path_handles:
            h.visible = self.g_show_path.value
        self.draw()

    def draw(self):
        with self.lock:
            f, a, i = self.cur, self.cur.a, self.i
            t = int(np.clip(self.g_t.value, 0, f.T - 1))
            sc = self.server.scene
            arrow_n = int(round(self.arrow_s / f.dt))
            ps, ss, foot = int(a["push_step"][i]), int(a["slip_step"][i]), int(a["slip_foot"][i])
            show_push = self.g_show_pert.value and ps >= 0 and ps <= t < ps + arrow_n
            show_slip = self.g_show_pert.value and ss >= 0 and ss <= t < ss + arrow_n
            low_mu = ss >= 0 and ss <= t < ss + f.friction_steps
            with self.server.atomic():
                self.robot_frame.position = a["robot_root_pos"][i, t]
                self.robot_frame.wxyz = a["robot_root_quat"][i, t]
                self.robot.update_cfg(a["robot_joint_pos"][i, t][self.idx])
                self.ref_frame.position = a["ref_root_pos"][i, t]
                self.ref_frame.wxyz = a["ref_root_quat"][i, t]
                self.ref.update_cfg(a["ref_joint_pos"][i, t][self.idx])
                pelvis = a["robot_root_pos"][i, t]
                dv = a["push_dv_world"][i]
                sc.add_arrows("/pert/push", np.array([[pelvis, pelvis + dv]]), PUSH_COLOR, shaft_radius=0.015,
                              head_radius=0.04, head_length=0.08, visible=show_push)
                fp = a["body_pos"][i, t, f.foot_body[max(foot, 0)]]
                sv = a["slip_dv"][i]
                sc.add_arrows("/pert/slip", np.array([[fp, fp + 0.5 * sv]]), SLIP_COLOR, shaft_radius=0.01,
                              head_radius=0.03, head_length=0.06, visible=show_slip)
                sc.add_icosphere("/pert/slip_foot", radius=0.05, color=SLIP_COLOR, position=fp,
                                 visible=bool(self.g_show_pert.value and low_mu))
                sc.add_label("/pert/motors_off", "MOTORS OFF", position=pelvis + np.array([0.0, 0.0, 0.75]),
                             anchor="bottom-center", visible=bool(self.g_show_pert.value and f.motors_off(i, t)))
                kp = self.g_show_kp.value
                sc.add_point_cloud("/kp/robot", a["robot_keypoints"][i, t], ROBOT_KP_COLOR, point_size=0.03,
                                   point_shape="circle", visible=kp)
                sc.add_point_cloud("/kp/ref", a["ref_keypoints"][i, t], REF_KP_COLOR, point_size=0.03,
                                   point_shape="circle", visible=kp)
            mode = f.modes[a["perturb_mode"][i]]
            lines = [f"t = {t * f.dt:.2f} s / {(f.T - 1) * f.dt:.2f} s, phase: {f.phase(i, t)}"]
            if f.torque_off(i) >= 0:
                lines.append(f"motor torques -> 0 @ {f.torque_off(i) * f.dt:.2f} s "
                             f"({'OFF' if f.motors_off(i, t) else 'on'} now)")
            if ps >= 0:
                db = a["push_dv_body"][i]
                lines.append(f"push @ {ps * f.dt:.2f} s: dv = ({db[0]:+.2f}, {db[1]:+.2f}) m/s (fwd, left)")
            if ss >= 0:
                lines.append(f"slip @ {ss * f.dt:.2f} s: {FEET[foot].split('_')[0]} foot, "
                             f"{np.linalg.norm(a['slip_dv'][i]):.1f} m/s, slid "
                             f"{a['slip_slide_0p2s'][i] * 100:.1f} cm in 0.2 s")
            elif mode in ("slip", "push_slip"):
                lines.append("slip: never applied (no stance foot after the scheduled time)")
            forces = ", ".join(f"{str(n).replace('_link', '')} {v:.0f}N"
                               for n, v in zip(a["contact_body_names"], a["contact_force"][i, t]) if v > 1.0) or "none"
            lines.append(f"pelvis z {pelvis[2]:.2f} m (ref {a['ref_root_pos'][i, t, 2]:.2f}); contact: {forces}")
            self.g_info.content = "  \n".join(lines)

    def run(self):
        while True:
            f = self.cur
            if self.g_play.value:
                start = max(0, f.first_perturb(self.i) - int(1.0 / f.dt)) if self.g_from.value else 0
                imp = f.impact(self.i)
                last = imp + int(1.5 / f.dt) if imp >= 0 else f.first_perturb(self.i) + int(4.0 / f.dt)
                end = min(f.T - 1, last) if self.g_from.value else f.T - 1
                t = int(self.g_t.value) + 1
                self.g_t.value = start if t > end or t < start else t
            time.sleep(f.dt / max(self.g_speed.value, 1e-3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO_ROOT, "outputs/safefall"))
    ap.add_argument("--file", default=None, help="a single failures.npz (overrides --root)")
    ap.add_argument("--name", default="failures.npz")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--arrow-s", type=float, default=0.5, help="how long the perturbation arrows stay visible")
    args = ap.parse_args()
    paths = [args.file] if args.file else sorted(glob.glob(os.path.join(args.root, "*", args.name)))
    if not paths:
        raise SystemExit(f"no {args.name} under {args.root}/*/ -- run scripts/record_failures.py first")
    data = {os.path.basename(os.path.dirname(os.path.abspath(p))): Failures(p) for p in paths}
    for n, f in data.items():
        print(f"{n}: {f.N} rollouts ({int(f.a['fell'].sum())} fell), {f.T} frames, falls per mode: "
              + ", ".join(f"{m} {s['fell_after_perturb']}/{s['valid']}" for m, s in f.summary["per_mode"].items()))

    import viser
    server = viser.ViserServer(port=args.port)
    Viewer(server, data, args.arrow_s).run()


if __name__ == "__main__":
    main()

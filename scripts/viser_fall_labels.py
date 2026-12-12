"""View perturbed-expert rollouts with the per-frame fall-predictor labels they get in training.

    python scripts/viser_fall_labels.py --file outputs/safefall_labels/incl57.0_sp0.25/failures.npz \
        --predictor outputs/safefall_big/incl57.0_sp0.25/predictor_v2.pt

The labels come from scripts/safefall/train_predictor.py:frame_labels (the training code itself):
    recoverable (SAFE)    every frame of a rollout that does not fall; for a fall, t <= t0 + 2T/3
    ambiguous (masked)    t0 + 2T/3 < t < impact - 100 ms (no loss)
    failure (FALL)        impact - 100 ms <= t <= impact + 0.5 s
    post-impact (masked)  t > impact + 0.5 s
t0 = first perturbation, impact = first frame after it with a non-foot link origin below impact_z (0.12 m),
T = impact - t0. The robot carries a coloured sphere and label of the current frame's class, the pelvis path is
coloured frame by frame, and a plot shows the label, P(fall) of the GRU predictor and its threshold.
Reuses scripts/viser_failures.py for the scene (robot, reference ghost, ladder, perturbation arrows).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viser_failures import REPO_ROOT, Failures, Viewer  # noqa: E402

sys.path.insert(0, REPO_ROOT)
from scripts.safefall.train_predictor import FALL, MASK, SAFE, frame_labels  # noqa: E402

CLASSES = {  # name, colour, plot level
    "recoverable": ((40, 180, 60), 0.0),
    "ambiguous": ((240, 190, 0), 0.5),
    "failure": ((220, 30, 30), 1.0),
    "post-impact (masked)": ((140, 140, 140), 1.0),
}


class LabeledFailures(Failures):
    def __init__(self, path, predictor=None):
        super().__init__(path)
        a = self.a
        y, fell, imp, t0, _ = frame_labels(a)
        T = np.arange(self.T)[None]
        cls = np.full(y.shape, "recoverable", object)
        cls[y == MASK] = "ambiguous"
        cls[y == FALL] = "failure"
        cls[(y == MASK) & fell[:, None] & (T > imp[:, None])] = "post-impact (masked)"
        assert not ((y == SAFE) & (cls != "recoverable")).any()
        self.cls, self.y, self.imp_l, self.t0_l = cls, y, imp, t0
        self.P, self.thr, self.p_name = None, None, "P(fall)"
        if predictor:
            self.P, self.thr = self._predict(predictor)

    def _predict(self, path):
        import torch

        from active_adaptation.safefall.predictor import FallPredictor, predictor_features
        a = self.a
        m = FallPredictor.load(path, "cpu")
        if torch.load(path, map_location="cpu", weights_only=False).get("kind") == "post_vs_pre_perturbation":
            self.p_name = "P(post-perturb)"  # scripts/safefall/train_perturb_classifier.py
        q = torch.as_tensor(a["robot_root_quat"], dtype=torch.float32)
        x = predictor_features(q / q.norm(dim=-1, keepdim=True), torch.as_tensor(a["root_ang_vel"], dtype=torch.float32),
                               torch.as_tensor(a["robot_joint_pos"], dtype=torch.float32),
                               torch.as_tensor(a["robot_joint_vel"], dtype=torch.float32),
                               torch.as_tensor(a["default_joint_pos"], dtype=torch.float32))
        with torch.no_grad():
            P = torch.sigmoid(m(x)[0]).numpy()
        return P, float(m.threshold)

    def first_flag(self, i):
        """First frame at/after the perturbation where P(fall) > threshold (-1 = never)."""
        if self.P is None:
            return -1
        f = (self.P[i] > self.thr) & (np.arange(self.T) >= max(self.first_perturb(i), 0))
        return int(f.argmax()) if f.any() else -1

    def window(self, i):
        imp = self.impact(i)
        if self.first_perturb(i) < 0:  # unperturbed: the 3 s before a fall, or the whole clip
            return (max(0, imp - int(3.0 / self.dt)), min(self.T - 1, imp + int(1.5 / self.dt))) if imp >= 0 \
                else (0, self.T - 1)
        start = max(0, self.first_perturb(i) - int(1.0 / self.dt))
        last = imp + int(1.5 / self.dt) if imp >= 0 else self.first_perturb(i) + int(4.0 / self.dt)
        return start, min(self.T - 1, last)

    def label(self, i):
        dt, a = self.dt, self.a
        unpert = self.first_perturb(i) < 0
        head = f"{i:02d}: unperturbed" if unpert else \
            f"{i:02d}: {self.modes[a['perturb_mode'][i]]:9s} perturb {self.first_perturb(i) * dt:4.1f}s"
        if a["spawn_ejected"][i]:
            head += " [spawn-ejected, dropped from training]"
        fl = self.first_flag(i)
        if not a["fell"][i]:
            return head + ", no fall: all recoverable" + (f" (FALSE ALARM @ {fl * dt:.2f}s)" if fl >= 0 else "")
        imp = self.impact(i)
        amb = int(np.argmax(self.cls[i] == "ambiguous")) if (self.cls[i] == "ambiguous").any() else imp
        s = head + (f", ambiguous {amb * dt:.2f}s, failure {(imp - round(0.1 / dt)) * dt:.2f}s, impact {imp * dt:.2f}s")
        if a["fell_before_perturb"][i] and not unpert:
            s += " [fell BEFORE perturbation]"
        if self.P is not None:
            s += f", flag {fl * dt:.2f}s ({(imp - fl) * dt:+.2f}s lead)" if fl >= 0 else ", never flagged"
        return s

    def phase(self, i, t):
        s = self.cls[i, t]
        if self.P is not None:
            s += f", {self.p_name} {self.P[i, t]:.4f} (thr {self.thr:.4f})"
        return f"**{s}**"


class LabelViewer(Viewer):
    def select_traj(self):
        super().select_traj()
        f, a, i = self.cur, self.cur.a, self.i
        p = a["robot_root_pos"][i]
        cols = np.array([CLASSES[c][0] for c in f.cls[i]], np.uint8)
        seg = np.stack([p[:-1], p[1:]], 1)
        self.path_handles.append(self.server.scene.add_line_segments(
            "/paths/labels", seg, np.repeat(cols[:-1, None], 2, 1), thickness=4.0, thickness_units="screen"))
        self.path_handles[0].visible = False  # the plain robot path, replaced by the coloured one
        self.g_t.value = f.window(i)[0]
        self._plot(i)

    def apply_visibility(self):
        super().apply_visibility()
        if len(self.path_handles) > 2:
            self.path_handles[0].visible = False

    def _plot(self, i):
        import viser.uplot as up
        f = self.cur
        s, e = f.window(i)
        t = np.arange(s, e + 1) * f.dt
        lvl = np.array([CLASSES[c][1] for c in f.cls[i, s:e + 1]])
        data = [t, lvl]
        series = [up.Series(label="t (s)"), up.Series(label="label (0 rec / .5 amb / 1 fail)", stroke="#888", width=2)]
        if f.P is not None:
            data += [f.P[i, s:e + 1], np.full_like(t, f.thr)]
            series += [up.Series(label=f.p_name, stroke="#d62728", width=2),
                       up.Series(label="threshold", stroke="#1f77b4", dash=(6, 4), width=1)]
        data.append(f.a["robot_root_pos"][i, s:e + 1, 2])
        series.append(up.Series(label="pelvis z (m)", stroke="#2ca02c", width=1.5, scale="m"))
        kw = dict(data=tuple(np.asarray(d, np.float64) for d in data), series=tuple(series),
                  scales={"x": up.Scale(time=False), "y": up.Scale(range=(0.0, 1.05)), "m": up.Scale(range=(0.0, 1.4))},
                  axes=(up.Axis(), up.Axis(label="label / P"), up.Axis(scale="m", side=1, label="pelvis z (m)")),
                  aspect=1.6)
        if getattr(self, "g_plot", None) is None:
            with self.server.gui.add_folder("Label / predictor"):
                self.g_legend = self.server.gui.add_markdown(
                    "Colour of the sphere, label and pelvis path: green = recoverable (SAFE), yellow = ambiguous "
                    "(masked), red = failure (FALL), grey = post-impact (masked). Labels as in "
                    "`train_predictor.frame_labels`: SAFE t <= t0 + 2T/3; FALL from impact - 100 ms to impact + 0.5 s; "
                    "impact = first non-foot link origin below 0.12 m.")
                self.g_plot = self.server.gui.add_uplot(title=f"label, {f.p_name}, pelvis z", **kw)
        else:
            for k, v in kw.items():
                setattr(self.g_plot, k, v)

    def draw(self):
        super().draw()
        f, i = self.cur, self.i
        t = int(np.clip(self.g_t.value, 0, f.T - 1))
        c = f.cls[i, t]
        col = CLASSES[c][0]
        top = f.a["robot_root_pos"][i, t] + np.array([0.0, 0.0, 0.95])
        txt = c.upper()
        if f.P is not None:
            txt += f"  P={f.P[i, t]:.3f}" + ("  FLAG" if f.P[i, t] > f.thr and t >= f.first_perturb(i) else "")
        with self.server.atomic():
            self.server.scene.add_icosphere("/label/sphere", radius=0.07, color=col, position=top)
            self.server.scene.add_label("/label/text", txt, position=top + np.array([0.0, 0.0, 0.1]),
                                        anchor="bottom-center")

    def run(self):
        import time
        while True:
            f = self.cur
            if self.g_play.value:
                start, end = f.window(self.i) if self.g_from.value else (0, f.T - 1)
                t = int(self.g_t.value) + 1
                self.g_t.value = start if t > end or t < start else t
            time.sleep(f.dt / max(self.g_speed.value, 1e-3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="+",
                    default=[os.path.join(REPO_ROOT, "outputs/safefall_labels/incl57.0_sp0.25/failures.npz")],
                    help="one or more failures.npz; each is a dataset in the dropdown, named by its folder")
    ap.add_argument("--predictor", default=None, help="predictor.pt: also show P(fall) and the first flag")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--arrow-s", type=float, default=0.5)
    args = ap.parse_args()
    data = {}
    for path in args.file:
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
        f = data[name] = LabeledFailures(path, args.predictor)
        n = {c: int((f.cls == c).sum()) for c in CLASSES}
        print(f"{name}: {f.N} rollouts ({int(f.a['fell'].sum())} fell), {f.T} frames, frames per class {n}")
        for i in range(f.N):
            print(" ", f.label(i))
    import viser
    server = viser.ViserServer(port=args.port)
    LabelViewer(server, data, args.arrow_s).run()


if __name__ == "__main__":
    main()

"""Browse teacher rollouts (policy robot + reference ghost + ladder) in viser.

Reads the `rollout.npz` files written by `scripts/record_rollout.py` and needs no Isaac Sim, only
`pip install viser yourdfpy`.

    python scripts/viser_teachers.py --root outputs/teachers/paper12            # http://localhost:8080
    python scripts/viser_teachers.py --root outputs/teachers/paper12 --check    # contact consistency check, no server
    python scripts/viser_teachers.py --root ... --render-compare incl61.0_sp0.25 # Isaac-vs-viser image overlay

The ladder is drawn only from the poses and sizes the recorder read back from PhysX and the spawned
USD cubes. It is never rebuilt from the nominal inclination/spacing, so it matches the simulated ladder
exactly, including the geometry randomization.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
import time

import numpy as np
import trimesh
import yourdfpy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
URDF_PATH = os.path.join(REPO_ROOT, "active_adaptation/assets/g1/g1_29dof_rubberhand-complexfeet-complex.urdf")

ROBOT_KP_COLOR = (230, 60, 60)
REF_KP_COLOR = (40, 200, 80)
REF_GHOST_RGBA = (0.25, 0.55, 1.0, 0.35)
LADDER_COLOR = (102, 51, 0)
SLIPPERY_LADDER_COLOR = (140, 205, 255)  # ladder_friction_drop eval env: friction 0.001 ladder in place


# ----------------------------------------------------------------------------- data
class Rollouts:
    def __init__(self, path: str):
        d = np.load(path, allow_pickle=False)
        self.path = path
        self.name = os.path.basename(os.path.dirname(path))
        self.summary = json.loads(str(d["summary"]))
        self.camera = json.loads(str(d["camera"])) if str(d["camera"]) else None
        self.arr = {k: d[k] for k in d.files if k not in ("summary", "camera")}
        self.N, self.T = self.arr["robot_root_pos"].shape[:2]
        self.dt = float(self.arr["dt"])
        self.joint_names = [str(x) for x in self.arr["joint_names"]]
        a = self.arr
        if "spawn_ejected" not in a:  # older recordings: same rule as record_rollout.py (spawn_thres=0.05)
            a["spawn_ejected"] = np.linalg.norm(a["robot_root_pos"][:, 0] - a["ref_root_pos"][:, 0], axis=-1) > 0.05
        valid = ~a["spawn_ejected"]
        s = self.summary
        s["spawn_ejected_rate"] = float(a["spawn_ejected"].mean())
        s["policy_success_rate"] = float(a["success"][valid].mean()) if valid.any() else float("nan")
        s["policy_fall_rate"] = float(a["fell"][valid].mean()) if valid.any() else float("nan")
        s["median_keypoint_err_m"] = float(np.median(a["keypoint_err"][valid])) if valid.any() else float("nan")

    def label(self, i: int) -> str:
        a = self.arr
        if a["spawn_ejected"][i]:
            tag = "spawn-ejected (kicked in first sim step)"
        elif a["success"][i]:
            tag = "success"
        elif a["fell"][i]:
            tag = f"FELL @ {a['fall_step'][i] * self.dt:.1f}s"
        else:
            tag = "did not complete"
        if "event_step" in a:
            es = int(a["event_step"][i])
            tag += f" | {self.summary.get('event_name', 'event')} @ {es * self.dt:.1f}s" if es >= 0 else " | no event"
            if a["fell_before_event"][i]:
                tag += " (fell before it)"
        return f"{i:02d}: {tag}"


def load_all(root: str, name: str) -> dict[str, Rollouts]:
    paths = sorted(glob.glob(os.path.join(root, "*", name)))
    if not paths:
        raise SystemExit(f"no {name} under {root}/*/ -- run scripts/record_teachers.sh first")
    out = {}
    for p in paths:
        r = Rollouts(p)
        out[r.name] = r
    return out


def joint_cfg(joint_names_src: list[str], joint_names_dst: list[str]) -> np.ndarray:
    """Index array so that q_dst = q_src[idx]; fails loudly if a joint is missing."""
    missing = set(joint_names_dst) - set(joint_names_src)
    assert not missing, f"joints missing in rollout: {missing}"
    return np.array([joint_names_src.index(n) for n in joint_names_dst])


# ----------------------------------------------------------------------------- geometry helpers
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R):
    return trimesh.transformations.quaternion_from_matrix(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))


def pose_mat(pos, quat):
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(quat)
    M[:3, 3] = pos
    return M


def point_box_distance(p, box_pos, box_quat, box_size):
    """p [P, 3]; one box. Unsigned distance (0 inside)."""
    local = (p - box_pos) @ quat_to_mat(box_quat)  # R^T (p - c)
    d = np.clip(np.abs(local) - 0.5 * box_size, 0.0, None)
    return np.linalg.norm(d, axis=-1)


def link_collision_points(urdf: yourdfpy.URDF, link: str) -> np.ndarray:
    """Vertices of the link's URDF collision geometry, expressed in the link frame."""
    pts = []
    for c in urdf.link_map[link].collisions:
        g = c.geometry
        if g.mesh is not None:
            m = trimesh.load(os.path.join(os.path.dirname(URDF_PATH), g.mesh.filename), force="mesh")
            v = m.vertices * (np.asarray(g.mesh.scale) if g.mesh.scale is not None else 1.0)
        elif g.cylinder is not None:
            v = trimesh.creation.cylinder(radius=g.cylinder.radius, height=g.cylinder.length, sections=24).vertices
        elif g.box is not None:
            v = trimesh.creation.box(extents=g.box.size).vertices
        elif g.sphere is not None:
            v = trimesh.creation.icosphere(subdivisions=2, radius=g.sphere.radius).vertices
        else:
            continue
        origin = c.origin if c.origin is not None else np.eye(4)
        pts.append(v @ origin[:3, :3].T + origin[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def merged_link_points(urdf: yourdfpy.URDF, link: str) -> np.ndarray:
    """Collision points of `link` plus all links attached to it by fixed joints (e.g. the rubber hand).

    Isaac Lab imports the URDF with merge_fixed_joints=True, so PhysX reports their contacts on `link`.
    """
    pts = [link_collision_points(urdf, link)]
    for j in urdf.robot.joints:
        if j.parent == link and j.type == "fixed":
            child = merged_link_points(urdf, j.child)
            T = j.origin if j.origin is not None else np.eye(4)
            pts.append(child @ T[:3, :3].T + T[:3, 3])
    return np.concatenate(pts)


# ----------------------------------------------------------------------------- --check
def contact_check(rolls: dict[str, Rollouts], force_thres: float, stride: int, max_rollouts: int):
    """End-to-end check of the robot + ladder geometry.

    On every frame where PhysX reports contact force > force_thres on a foot or wrist link, place that
    link's URDF collision geometry with the recorded root pose and joint angles (URDF forward kinematics,
    as viser does). Then measure its distance to the nearest recorded ladder box or the ground plane.
    If robot and ladder are placed consistently, this distance is ~0 (a few mm from collision-shape
    approximations and contact offsets).
    """
    urdf = yourdfpy.URDF.load(URDF_PATH, load_collision_meshes=False, build_collision_scene_graph=False)
    names = list(urdf.actuated_joint_names)
    for name, r in rolls.items():
        a = r.arr
        idx = joint_cfg(r.joint_names, names)
        bodies = [str(b) for b in a["contact_body_names"]]
        link_pts = {b: merged_link_points(urdf, b) for b in bodies}
        dists = {b: [] for b in bodies}
        n_roll = min(r.N, max_rollouts)
        for i in range(n_roll):
            lp, lq, ls = a["ladder_pos"][i, 0], a["ladder_quat"][i, 0], a["ladder_size"]
            for t in range(0, r.T, stride):
                f = a["contact_force"][i, t]
                active = [b for j, b in enumerate(bodies) if f[j] > force_thres]
                if not active:
                    continue
                urdf.update_cfg(a["robot_joint_pos"][i, t][idx])
                root = pose_mat(a["robot_root_pos"][i, t], a["robot_root_quat"][i, t])
                for b in active:
                    T = root @ urdf.get_transform(b, urdf.base_link)
                    p = link_pts[b] @ T[:3, :3].T + T[:3, 3]
                    d_ground = max(p[:, 2].min(), 0.0)
                    d_ladder = min(point_box_distance(p, lp[k], lq[k], ls[k]).min() for k in range(len(ls)))
                    dists[b].append(min(d_ground, d_ladder))
        print(f"\n== {name}  ({n_roll} rollouts, every {stride} steps, |F| > {force_thres} N)")
        for b, d in dists.items():
            if d:
                d = np.asarray(d)
                print(f"  {b:24s} n={len(d):5d}  median={np.median(d) * 1e3:6.1f} mm  "
                      f"p90={np.percentile(d, 90) * 1e3:6.1f} mm  max={d.max() * 1e3:6.1f} mm")
        geo = r.summary.get("ladder_geometry_check", {})
        print(f"  recorder: PhysX-vs-buffer pose err {geo.get('pose_pos_max_err_m')} m, "
              f"USD-vs-recorded size err {geo.get('size_max_err_m')} m, "
              f"ladder motion during episode {r.summary.get('ladder_max_motion_during_episode_m')} m")


# ----------------------------------------------------------------------------- viewer
def look_at_wxyz(eye, target):
    """viser camera orientation (OpenCV: +z forward, +y down) looking from eye to target, world up = +z."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    return mat_to_quat(np.stack([right, down, f], axis=1))


class Viewer:
    def __init__(self, server, rolls: dict[str, Rollouts]):
        import viser
        from viser.extras import ViserUrdf

        self.server = server
        self.rolls = rolls
        self.lock = threading.Lock()
        sc = server.scene
        sc.set_up_direction("+z")
        sc.add_grid("/ground", width=8, height=8, cell_size=0.25, section_size=1.0, plane="xy")

        urdf = yourdfpy.URDF.load(URDF_PATH)
        urdf_ref = yourdfpy.URDF.load(URDF_PATH)
        self.robot_frame = sc.add_frame("/robot", show_axes=False)
        self.ref_frame = sc.add_frame("/ref", show_axes=False)
        self.robot = ViserUrdf(server, urdf, root_node_name="/robot")
        self.ref = ViserUrdf(server, urdf_ref, root_node_name="/ref", mesh_color_override=REF_GHOST_RGBA)
        self.urdf_joint_names = list(self.robot.get_actuated_joint_names())
        self.ladder_handles = []

        gui = server.gui
        names = list(rolls.keys())
        with gui.add_folder("Expert"):
            self.g_expert = gui.add_dropdown("expert", [self._expert_label(n) for n in names])
            self.g_rollout = gui.add_dropdown("rollout", ["00"])
            self.g_summary = gui.add_markdown("")
        with gui.add_folder("Playback"):
            self.g_play = gui.add_checkbox("play", True)
            self.g_speed = gui.add_slider("speed", 0.1, 3.0, 0.1, 1.0)
            self.g_t = gui.add_slider("step", 0, 1, 1, 0)
            self.g_info = gui.add_markdown("")
        with gui.add_folder("Show"):
            self.g_show_robot = gui.add_checkbox("policy robot", True)
            self.g_show_ref = gui.add_checkbox("reference ghost", True)
            self.g_show_kp = gui.add_checkbox("keypoints (red=robot, green=ref)", False)
            self.g_show_path = gui.add_checkbox("pelvis paths", True)
        with gui.add_folder("All experts"):
            gui.add_markdown(self._table_md())

        self._label_to_name = {self._expert_label(n): n for n in names}
        self.g_expert.on_update(lambda _: self.select_expert())
        self.g_rollout.on_update(lambda _: self.select_rollout())
        self.g_t.on_update(lambda _: self.draw())
        for g in (self.g_show_robot, self.g_show_ref, self.g_show_kp, self.g_show_path):
            g.on_update(lambda _: self.apply_visibility())
        self.select_expert()

    # ---- labels
    def _expert_label(self, name):
        s = self.rolls[name].summary
        return f"{name}  ({s['policy_success_rate'] * 100:.0f}% success)"

    def _table_md(self):
        rows = ["| expert | success | post-event | fell | ejected | kp err |", "|---|---|---|---|---|---|"]
        for n, r in self.rolls.items():
            s = r.summary
            post = f"{s['post_event_success_rate'] * 100:.0f}%" if "post_event_success_rate" in s else "-"
            rows.append(f"| {n} | {s['policy_success_rate'] * 100:.0f}% | {post} | {s['policy_fall_rate'] * 100:.0f}% | "
                        f"{s['spawn_ejected_rate'] * 100:.0f}% | {s['median_keypoint_err_m'] * 100:.1f} cm |")
        return ("\n".join(rows) + "\n\nsuccess / fell exclude spawn-ejected episodes; kp err = median over "
                "frames of the mean keypoint error")

    # ---- selection
    @property
    def cur(self) -> Rollouts:
        return self.rolls[self._label_to_name[self.g_expert.value]]

    def select_expert(self):
        r = self.cur
        self.idx = joint_cfg(r.joint_names, self.urdf_joint_names)
        s = r.summary
        self.g_summary.content = (
            f"**{r.name}**: incl {s['inclination_deg']}°, rung spacing {s['rung_spacing']} m, `{s['checkpoint']}`  \n"
            f"success **{s['policy_success_rate'] * 100:.0f}%**, fell {s['policy_fall_rate'] * 100:.0f}% "
            f"(of {s['num_rollouts']} rollouts, excluding {s['spawn_ejected_rate'] * 100:.0f}% spawn-ejected); "
            f"raw success {s['success_rate'] * 100:.0f}%  \n"
            f"peak climb {s['mean_peak_climb_m']:.2f} m (ref {s['ref_peak_climb_m']:.2f} m), "
            f"median keypoint err {s['median_keypoint_err_m'] * 100:.1f} cm"
        )
        if "event_name" in s:
            self.g_summary.content += (
                f"  \neval env **{s['event_name']}**: success among rollouts still up at the event "
                f"**{s['post_event_success_rate'] * 100:.0f}%** (n={s['post_event_num_rollouts']}), "
                f"fell before the event {s['fell_before_event_rate'] * 100:.0f}%"
            )
            if s.get("num_saved_rollouts", s["num_rollouts"]) != s["num_rollouts"]:
                self.g_summary.content += f"  \nrates over {s['num_rollouts']} rollouts, {s['num_saved_rollouts']} shown"

        self.g_rollout.options = [r.label(i) for i in range(r.N)]
        self.g_rollout.value = self.g_rollout.options[0]
        self.g_t.max = r.T - 1
        self.select_rollout()

    def select_rollout(self):
        r, a = self.cur, self.cur.arr
        self.i = int(self.g_rollout.value.split(":")[0])
        sc = self.server.scene
        for h in self.ladder_handles:
            h.remove()
        self.ladder_handles = []
        for k, n in enumerate(a["ladder_names"]):
            self.ladder_handles.append(sc.add_box(
                f"/ladder/{n}", color=LADDER_COLOR, dimensions=tuple(a["ladder_size"][k]),
                position=a["ladder_pos"][self.i, 0, k], wxyz=a["ladder_quat"][self.i, 0, k]))
        lp = a["ladder_pos"][self.i]
        self.ladder_moves = bool(np.abs(lp - lp[:1]).max() > 1e-4)
        self.slippery = a["ladder_slippery"][self.i] if "ladder_slippery" in a else None
        self._ladder_slippery_drawn = False
        self.path_handles = [
            sc.add_spline_catmull_rom("/paths/robot", a["robot_root_pos"][self.i, ::5], color=ROBOT_KP_COLOR,
                                      thickness=0.008),
            sc.add_spline_catmull_rom("/paths/ref", a["ref_root_pos"][self.i, ::5], color=REF_KP_COLOR,
                                      thickness=0.008),
        ]
        self.g_t.value = min(self.g_t.value, r.T - 1)
        self.apply_visibility()
        self.draw()

    def apply_visibility(self):
        self.robot_frame.visible = self.g_show_robot.value
        self.ref_frame.visible = self.g_show_ref.value
        for h in self.path_handles:
            h.visible = self.g_show_path.value
        self.draw()

    # ---- drawing
    def draw(self):
        with self.lock:
            r, a, i = self.cur, self.cur.arr, self.i
            t = int(np.clip(self.g_t.value, 0, r.T - 1))
            sc = self.server.scene
            with self.server.atomic():
                self.robot_frame.position = a["robot_root_pos"][i, t]
                self.robot_frame.wxyz = a["robot_root_quat"][i, t]
                self.robot.update_cfg(a["robot_joint_pos"][i, t][self.idx])
                self.ref_frame.position = a["ref_root_pos"][i, t]
                self.ref_frame.wxyz = a["ref_root_quat"][i, t]
                self.ref.update_cfg(a["ref_joint_pos"][i, t][self.idx])
                if self.ladder_moves:
                    for k, h in enumerate(self.ladder_handles):
                        p = a["ladder_pos"][i, t, k]
                        h.visible = bool(p[2] > -5.0)  # removed rungs sit far below the ground
                        h.position = p
                        h.wxyz = a["ladder_quat"][i, t, k]
                if self.slippery is not None and bool(self.slippery[t]) != self._ladder_slippery_drawn:
                    self._ladder_slippery_drawn = bool(self.slippery[t])
                    for h in self.ladder_handles:
                        h.color = SLIPPERY_LADDER_COLOR if self._ladder_slippery_drawn else LADDER_COLOR
                show_kp = self.g_show_kp.value
                sc.add_point_cloud("/kp/robot", a["robot_keypoints"][i, t], ROBOT_KP_COLOR, point_size=0.03,
                                   point_shape="circle", visible=show_kp)
                sc.add_point_cloud("/kp/ref", a["ref_keypoints"][i, t], REF_KP_COLOR, point_size=0.03,
                                   point_shape="circle", visible=show_kp)
            forces = ", ".join(f"{str(n).replace('_link', '')} {f:.0f}N"
                               for n, f in zip(a["contact_body_names"], a["contact_force"][i, t]) if f > 1.0) or "none"
            fired = [str(k) for k, f in zip(a["term_keys"], a["terminations"][i, t]) if f]
            self.g_info.content = (
                f"t = {t * r.dt:.2f} s / {(r.T - 1) * r.dt:.2f} s  \n"
                f"keypoint err {a['keypoint_err'][i, t] * 100:.1f} cm, pelvis z err "
                f"{(a['ref_root_pos'][i, t, 2] - a['robot_root_pos'][i, t, 2]) * 100:.1f} cm  \n"
                f"contact: {forces}  \n"
                f"training terminations firing: {', '.join(fired) if fired else 'none'}"
            )
            if "event_step" in a:
                self.g_info.content += "  \n" + self._event_md(i, t)

    def _event_md(self, i, t):
        r, a = self.cur, self.cur.arr
        es = int(a["event_step"][i])
        name = r.summary.get("event_name", "event")
        if es < 0:
            return f"**{name}**: not triggered (sampled at {a['event_time'][i]:.2f} s)"
        state = "ACTIVE" if t >= es else f"in {(es - t) * r.dt:.2f} s"
        md = f"**{name}** at {es * r.dt:.2f} s: {state}"
        if "event_removed_rungs" in a:
            md += ", removed rungs " + ", ".join(
                f"{int(k)} ({f:.0f} N)" for k, f in zip(a["event_removed_rungs"][i], a["event_removed_force"][i]))
        if "event_friction" in a:
            md += f", ladder friction -> {a['event_friction'][i]:g} (light blue ladder)"
        if "event_amplitude" in a:
            md += ", rung (amp m, freq Hz): " + ", ".join(
                f"{amp:.2f}/{fr:.2f}" for amp, fr in zip(a["event_amplitude"][i], a["event_frequency"][i]))
        return md

    def run(self):
        while True:
            r = self.cur
            if self.g_play.value:
                self.g_t.value = (int(self.g_t.value) + 1) % r.T  # triggers draw()
            time.sleep(r.dt / max(self.g_speed.value, 1e-3))


def render_compare(server, viewer: Viewer, name: str, out_dir: str):
    """Render the same camera that Isaac used for `record_rollout.py render_check=true` and blend the images."""
    import imageio

    r = viewer.rolls[name]
    assert r.camera, f"{name}: record with task.num_envs=1 render_check=true first"
    viewer.g_expert.value = viewer._expert_label(name)
    viewer.g_play.value = False
    print("waiting for a browser client to connect (open the viser URL) ...")
    while not server.get_clients():
        time.sleep(0.5)
    client = next(iter(server.get_clients().values()))
    cam = r.camera
    w, h = cam["resolution"]
    for png in sorted(glob.glob(os.path.join(os.path.dirname(r.path), "rollout_render_*.png"))):
        step = int(os.path.basename(png).split("_")[-1].split(".")[0])
        viewer.g_t.value = step
        viewer.draw()
        time.sleep(1.0)
        img = client.get_render(height=h, width=w, position=np.asarray(cam["eye"]),
                                wxyz=look_at_wxyz(cam["eye"], cam["lookat"]), fov=cam["vfov_rad"],
                                transport_format="png")
        isaac = imageio.imread(png)[..., :3]
        mine = img[..., :3]
        blend = (0.5 * isaac.astype(float) + 0.5 * mine.astype(float)).astype(np.uint8)
        base = os.path.join(out_dir, f"{name}_step{step}")
        imageio.imwrite(base + "_viser.png", mine)
        imageio.imwrite(base + "_blend.png", blend)
        imageio.imwrite(base + "_side.png", np.concatenate([isaac, mine], axis=1))
        print(f"saved {base}_{{viser,blend,side}}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO_ROOT, "outputs/teachers/paper12"))
    ap.add_argument("--name", default="rollout.npz", help="rollout file name inside each expert dir")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--check", action="store_true", help="run the contact consistency check and exit")
    ap.add_argument("--check-force", type=float, default=30.0)
    ap.add_argument("--check-stride", type=int, default=5)
    ap.add_argument("--check-rollouts", type=int, default=4)
    ap.add_argument("--render-compare", default=None, metavar="EXPERT",
                    help="save Isaac-vs-viser overlays for EXPERT (needs a render_check recording)")
    ap.add_argument("--out", default=None, help="output dir for --render-compare (default: expert dir)")
    args = ap.parse_args()

    rolls = load_all(args.root, args.name)
    print(f"loaded {len(rolls)} experts: " + ", ".join(
        f"{n} {r.summary['policy_success_rate'] * 100:.0f}%" for n, r in rolls.items()))
    if args.check:
        contact_check(rolls, args.check_force, args.check_stride, args.check_rollouts)
        return

    import viser
    server = viser.ViserServer(port=args.port)
    viewer = Viewer(server, rolls)
    if args.render_compare:
        render_compare(server, viewer, args.render_compare,
                       args.out or os.path.dirname(rolls[args.render_compare].path))
        return
    viewer.run()


if __name__ == "__main__":
    main()

"""Does a GRU classifier (fall predictor or post-perturbation classifier) fire before the expert falls?

Runs each classifier over whole rollouts (as deployed, from a zero hidden state at t = 0) and reports, per dataset:
falls (spawn-ejected rollouts dropped), detection = a flag (P > the checkpoint's threshold) before the ground
impact, the lead time (impact - first flag) and the first flag relative to the fall frame (pelvis 0.3 m below the
reference), and the false-alarm rate on rollouts that do not fall. Meant for unperturbed rollouts, e.g. on a
ladder the expert was not trained on (record_failures.py "perturb.modes=[none]" "+ladder_override={...}").

    python scripts/safefall/eval_classifier.py --data outputs/safefall_ood/incl57.0_sp0.25/{sp0.27,sp0.29} \
        --model outputs/safefall_pushslip/incl57.0_sp0.25/perturb_classifier.pt \
        --model outputs/safefall_big/incl57.0_sp0.25/predictor_v2.pt
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from active_adaptation.safefall.predictor import FallPredictor, predictor_features  # noqa: E402


def load(path):
    d = np.load(path, allow_pickle=False)
    f = lambda k: torch.as_tensor(d[k].astype(np.float32))  # noqa: E731
    q = f("robot_root_quat")
    x = predictor_features(q / q.norm(dim=-1, keepdim=True), f("root_ang_vel"), f("robot_joint_pos"),
                           f("robot_joint_vel"), f("default_joint_pos"))
    s = json.loads(str(d["summary"]))
    return x, {k: d[k] for k in ("fell", "fall_step", "impact_step", "spawn_ejected", "dt")}, s


@torch.no_grad()
def probs(model, x, device):
    return torch.cat([torch.sigmoid(model(x[k:k + 512].to(device))[0]).cpu() for k in range(0, len(x), 512)]).numpy()


def q(a):
    return np.percentile(a, [10, 50, 90]).round(2).tolist() if len(a) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="dirs with failures*.npz, or npz files")
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", default=None, help="write the results as json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {os.path.basename(m): FallPredictor.load(m, device) for m in args.model}
    res = {}
    for dpath in args.data:
        files = sorted(glob.glob(os.path.join(dpath, "failures*.npz"))) if os.path.isdir(dpath) else [dpath]
        for fp in files:
            x, d, s = load(fp)
            name = os.path.basename(os.path.dirname(fp)) if os.path.isdir(dpath) else fp
            dt = float(d["dt"])
            keep = ~d["spawn_ejected"].astype(bool)
            fell = d["fell"].astype(bool) & keep
            ok = keep & ~fell
            imp = np.where(d["impact_step"] >= 0, d["impact_step"], d["fall_step"])
            T = x.shape[1]
            t = np.arange(T)[None]
            r = {"ladder": {"rung_spacing": s.get("rung_spacing"), "inclination_deg": s.get("inclination_deg")},
                 "rollouts": int(keep.sum()), "falls": int(fell.sum()), "fall_rate": float(fell.sum() / max(keep.sum(), 1)),
                 "fall_time_s": q(d["fall_step"][fell] * dt)}
            for mn, m in models.items():
                thr = float(m.threshold)
                flag = probs(m, x, device) > thr
                any_flag = flag.any(1)
                first = np.where(any_flag, flag.argmax(1), -1)
                det = fell & any_flag & (first < imp)
                r[mn] = {
                    "threshold": thr,
                    "falls_flagged_before_impact": float(det.sum() / max(fell.sum(), 1)),
                    "falls_flagged_at_all": float((fell & any_flag).sum() / max(fell.sum(), 1)),
                    "lead_before_impact_s": q((imp - first)[det] * dt),
                    "first_flag_minus_fall_frame_s": q((first - d["fall_step"])[det] * dt),
                    "false_alarm_rate_no_fall": float(any_flag[ok].mean()) if ok.any() else None,
                    "false_alarm_time_s": q(first[ok & any_flag] * dt),
                }
            res[name] = r
            print(f"== {name}: {json.dumps(r)}")
            sys.stdout.flush()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

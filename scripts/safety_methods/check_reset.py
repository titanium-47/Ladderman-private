"""Fidelity check of the dataset resets (reset_env.SafetyResetEnv) used by M3 / M4.

    python scripts/safety_methods/check_reset.py dataset_dir=<dir> out_dir=<dir> task.num_envs=256

1) observations right after resetting into recorded frames vs the recorded observations of those frames
   (per group, mean |diff| in VecNorm units; the policy group has observation noise, priv / command do not);
2) from those frames, roll out (a) the expert (with its reference inputs) and (b) the zero-offset hold-pose action,
   for `horizon` steps, and compare the ground-contact rate with the recorded continuation of the same frames.
"""
import json
import os
import sys

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
sys.path.insert(0, REPO_ROOT)

import active_adaptation  # noqa: E402,F401
from scripts.safety_methods.common import abspath, add_damage_group, add_margin_obs, expert_task_cfg  # noqa: E402


@hydra.main(config_path=os.path.join(REPO_ROOT, "cfg"), config_name="safety_sac", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    out_dir = abspath(cfg.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    dataset_dir = abspath(cfg.dataset_dir)
    H = int(cfg.get("horizon", 50))
    cfg = expert_task_cfg(cfg)
    add_damage_group(cfg.task)
    add_margin_obs(cfg.task)
    cfg.task.randomization.ladder_geometry_randomization.enabled = False
    OmegaConf.resolve(cfg)
    app = AppLauncher(OmegaConf.to_container(cfg.app)).app  # noqa: F841
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from active_adaptation.safety_methods.data import SafetyDataset
    from active_adaptation.safety_methods.reset_env import SafetyResetEnv, reset_candidates
    from scripts.helpers import make_env_policy

    env, policy, _ = make_env_policy(cfg)
    base = env.base_env
    base.train()
    am, robot = base.action_manager, base.robot
    ds = SafetyDataset(dataset_dir)
    index = reset_candidates(ds, 9, H + 1)
    # only frames whose recorded episode continues >= H steps (so the recorded outcome over H steps is known)
    end = ds.episode_end()
    keep = end[index[:, 0], index[:, 1]] - index[:, 0] >= H
    index = index[keep]
    margin = np.asarray(ds.arr("margin"))
    rec_contact = np.array([(margin[t + 1:t + 1 + H, n] > 0).any() for t, n in index])
    expert = policy.get_rollout_policy("eval")
    res = {}
    for mode in ("expert", "hold"):
        renv = SafetyResetEnv(env, ds, index, H + 5, terminate="first_contact", seed=1)
        td = renv.reset_envs()
        fr = renv.frame.numpy()
        if mode == "expert":
            diffs = {}
            for g in ("command", "policy", "object", "priv", "ref_joint_pos_"):
                rec = torch.from_numpy(np.asarray(ds.arr(f"obs_{g}"))[fr[:, 0], fr[:, 1]].astype(np.float32)).to(base.device)
                d = (td[g].float() - rec).abs()
                diffs[g] = {"mean_abs": float(d.mean()), "p99_abs": float(d.flatten().quantile(0.99)) if d.numel() < 16_000_000 else None,
                            "rec_abs_mean": float(rec.abs().mean())}
            res["obs_diff_after_reset"] = diffs
        sel = np.array([np.nonzero((index == f).all(1))[0][0] for f in fr])
        contact = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
        alive = torch.ones_like(contact)
        q_def = am.default_joint_pos[:, am.joint_ids]
        with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
            for _ in range(H):
                if mode == "expert":
                    a = expert(renv.td.clone())["action"]
                else:
                    a = (robot.data.joint_pos[:, am.joint_ids] - q_def) / am.action_scaling
                out = renv.step(a)
                contact |= alive & (out["l_next"] > 0)
                alive &= ~out["done"]
        res[mode] = {"contact_rate": float(contact.float().mean()), "recorded_contact_rate": float(rec_contact[sel].mean()),
                     "agree": float((contact.cpu().numpy() == rec_contact[sel]).mean())}
        print(f"[check_reset] {mode}: {res[mode]}", flush=True)
        base._reset = renv._orig_reset
        base.command_manager.sample_init = renv._orig_sample_init
    print("[check_reset] " + json.dumps(res, indent=1), flush=True)
    with open(os.path.join(out_dir, "check_reset.json"), "w") as f:
        json.dump(res, f, indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()

"""Shared setup of the safety-method scripts: the expert's task + the safety_training env, W&B, checkpoints."""
from __future__ import annotations

import glob
import os
import re
import uuid
import sys

import torch
from omegaconf import OmegaConf

FILE_PATH = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(FILE_PATH, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DAMAGE_CFG = os.path.join(REPO_ROOT, "cfg", "task", "damage", "damage_penalty.yaml")


def abspath(p):
    from hydra.utils import to_absolute_path
    return p if p is None or os.path.isabs(p) else to_absolute_path(p)


def expert_task_cfg(cfg):
    """Replace cfg.task / cfg.algo with the expert's (record_rollout.build_cfg) and add the safety_training env
    (cfg.eval_env, merged by build_cfg)."""
    from scripts.record_rollout import build_cfg
    OmegaConf.set_struct(cfg, False)
    cfg.headless = True
    cfg.app.headless = True
    num_envs = cfg.task.num_envs
    cfg = build_cfg(cfg)
    cfg.task.num_envs = num_envs
    return cfg


def add_damage_group(task_cfg, group: str = "damage"):
    """The standard damage penalty (cfg/task/damage/damage_penalty.yaml: same terms, weights, calibration), as its own
    reward group (appended last) instead of inside `loco`."""
    d = OmegaConf.load(DAMAGE_CFG)
    terms = OmegaConf.to_container(d.reward.loco)
    for t in terms.values():
        if "calibration_path" in t and not os.path.isabs(t["calibration_path"]):
            t["calibration_path"] = os.path.join(REPO_ROOT, t["calibration_path"])
    task_cfg.body_contact_sensor = bool(d.body_contact_sensor)
    task_cfg.reward[group] = terms
    return task_cfg


def add_margin_obs(task_cfg, key: str = "safety_"):
    """ground_contact_margin (observations/priv_body.py, +1 = a non-foot link within 0.12 m of the ground) as an
    extra observation group (not normalized, kept although the policy does not read it)."""
    task_cfg.observation[key] = {"ground_contact_margin": {}}
    return task_cfg


def init_wandb(cfg, out_dir: str, name: str, config: dict):
    """W&B run that resumes across requeues (the id is kept in out_dir/wandb_id.txt). Falls back to offline."""
    import wandb
    w = cfg.wandb
    id_file = os.path.join(out_dir, "wandb_id.txt")
    run_id = open(id_file).read().strip() if os.path.exists(id_file) else uuid.uuid4().hex[:12]
    with open(id_file, "w") as f:
        f.write(run_id)
    kw = dict(project=w.project, entity=w.get("entity", None), group=w.get("group", None), name=name, id=run_id,
              resume="allow", dir=out_dir, config=config, tags=list(w.get("tags", []) or []))
    mode = w.get("mode", "online")
    try:
        return wandb.init(mode=mode, **kw)
    except Exception as e:  # no network / no key on the node: keep the logs, `wandb sync` them later
        if mode == "online":
            print(f"[wandb] online init failed ({e}); falling back to offline", flush=True)
            return wandb.init(mode="offline", **kw)
        raise


def latest_checkpoint(ckpt_dir: str):
    """Newest checkpoint_<k>.pt in ckpt_dir (by k), or None."""
    c = glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt"))
    c = [p for p in c if re.search(r"checkpoint_(\d+)\.pt$", p)]
    if not c:
        return None
    return max(c, key=lambda p: int(re.search(r"checkpoint_(\d+)\.pt$", p).group(1)))


def atomic_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

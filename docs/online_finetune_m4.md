# Online (real-world-style) SAC finetuning of a safety policy: how to run it

This handoff describes the online finetuning pipeline for the M4 safety policy, and how to run a similar experiment.

- **Code:** branch `online-finetune`, draft PR #11, stacked on `safety-eval` / PR #10. Build on that branch, not `main`.
- **Your own worktree:** use one. Never edit or run commands inside another session's worktree
  (`.claude/worktrees/safety-eval`, `.claude/worktrees/safety-methods`, `.claude/worktrees/online-finetune`).
  Make a new worktree and branch it from `online-finetune`:
  `git worktree add .claude/worktrees/<name> -b <name> online-finetune`.

## 1. What the experiment is

It imitates RL on a real robot: there is one robot (`task.num_envs=1`) and one rollout at a time.

1. **Expert first.** Each rollout starts at t = 0 of the reference clip with the expert `incl57.0_sp0.25` acting
   deterministically. The env is in eval mode, with the expert's domain randomization and the eval env's perturbation,
   which re-arms on every reset.
2. **Switch.** The MC supervised safety value (`value_sv.pt`) decides when to hand over. V > 0 means unsafe. Frame 0 is
   ignored because it is the stale reset frame. The switch arms once V ≤ 0 at some t ≥ 1, and fires at the first V > 0
   after that. At that point the safety policy (M4) takes over for the rest of the rollout. This is the same rule as
   `expert_sv_m4` in `scripts/safety_methods/eval_methods.py`.
3. **Only the safety policy's transitions go into the replay buffer.** They are stored as
   `(o_noref(s), y, damage reward, l = -margin(s), l' = -margin(s'), terminal = margin(s') > 0, o_noref(s'))`.
4. **Episode end.** A rollout ends at the first ground contact (`ground_contact_margin(s') > 0`, terminal and
   absorbing, as in M4's HJ training) or at the clip end (truncated, bootstrapped).
5. **Learning.** After each rollout the robot is "parked" and `utd × (new transitions)` SAC updates run, once the buffer
   holds `learning_starts` transitions. On the first update it also catches up: `utd × replay size`.
6. **Starting state and checkpoints.** Training starts from the M4 checkpoint's full algo state: actor, actor_target,
   critic, critic_target, V net, temperature and all optimizers. The replay buffer starts empty, because the checkpoint
   has none. Checkpoints are saved after 50, 100 and 200 rollouts. Every rollout counts, including any where the alarm
   never fires.
7. **Evaluation.** Each checkpoint gets 100 episodes of `expert_sv_m4` on the env it was finetuned on. The original M4
   (ep0) is evaluated with the same seed as the baseline.

User decisions baked in (keep them unless told otherwise):
- Evaluate only on the env the policy was finetuned on.
- Use `expert_sv_m4` as the only eval method.
- End rollouts at the first contact.
- Explore with stochastic SAC actions after resetting the std to 0.3. M4's trained std sits at the 1.65 clamp.
- Run the updates after each rollout.
- Try `learning_starts` 1000 and 250.
- Log everything to wandb.

## 2. Files

| file | role |
|---|---|
| `scripts/safety_methods/finetune_m4_online.py` | the online finetuner (one run) |
| `cfg/safety_finetune.yaml` | its config. `finetune:` is merged over the checkpoint's `cfg.sac`; `batch_size 256, utd 4, learning_starts 1000, critic_warmup_updates 0`; `reset_std 0.3`; `episodes 200`; `save_at [50,100,200]`; `switch_value sv`; `seed 1` (evals use seed 0) |
| `scripts/safety_methods/finetune_m4_online.sh` | launcher: all envs × LS values in parallel, then the evals (ep0 + each checkpoint), then the summary. Idempotent: it skips finetunes that have `done.json` and evals whose `rollouts.npz` already exists, so rerunning it fills in whatever is missing |
| `scripts/safety_methods/summarize_finetune.py` | stats, plots, `results.md`, `finetune_stats.npz`. `--wandb` posts `eval/*` to each finetune's wandb run, resumed through `wandb_id.txt` |
| `scripts/hyak/m4_online.sh` | the same pipeline on Hyak: `finetune <env> <ls>` or `baselines <env...>` |
| `scripts/safety_methods/eval_methods.py` | eval runner. A finetuned `ft_ep<k>.pt` loads unchanged as `m4_checkpoint` |
| `active_adaptation/safety_methods/sac.py` | `SafetySAC` (HJ avoid backup, FlashSAC distributional critic, V distillation), `ExpertInitActor`, `NorefToGroups`, `TransitionReplay` |
| `scripts/safety_methods/train_sac.py` | the offline M4 training, for reference on how the algo is built |

Inputs, local:
- M4 checkpoint: `/home/sidhraja/projects/LadderMan/outputs/safety_methods/incl57.0_sp0.25/m4/m4_v2_end.pt`
  (1264M env steps, 617k updates).
- Values: `/home/sidhraja/projects/LadderMan/outputs/safety_methods/incl57.0_sp0.25/values/value_{sv,lambda}.pt`.
- Expert: `/home/sidhraja/projects/LadderMan/outputs/teachers/paper12/incl57.0_sp0.25`.

Inputs, Hyak: identical copies in `/gscratch/weirdlab/sidhraja/projects/ladderman/persist/outputs/safety_methods/incl57.0_sp0.25/online_inputs/{m4,values}`.
Inside a job that is `outputs/safety_methods/incl57.0_sp0.25/online_inputs`.

Pass absolute paths locally. A worktree has no `outputs/` directory.

## 3. Running it

### Local (the 3090 Ti only)
```bash
cd <your worktree>
R=/home/sidhraja/projects/LadderMan
CKPT=$R/outputs/safety_methods/incl57.0_sp0.25 M4=$CKPT/m4/m4_v2_end.pt \
EXPERT=$R/outputs/teachers/paper12/incl57.0_sp0.25 PY=/home/sidhraja/yes/envs/ladderman/bin/python \
ENVS="rung_removal shaky_rungs ladder_friction_drop" LS="1000 250" \
nohup bash scripts/safety_methods/finetune_m4_online.sh $R/outputs/safety_eval/<new_out_root> > $R/outputs/safety_eval/<new_out_root>.log 2>&1 &
```
- Extra Hydra overrides for every finetune go in `EXTRA="finetune.utd=2 reset_std=null ..."`.
- One run by hand:
  ```bash
  python scripts/safety_methods/finetune_m4_online.py eval_env=<env> out_dir=<dir> expert_dir=<abs> \
      m4_checkpoint=<abs .pt> values_dir=<abs> [finetune.learning_starts=250] [episodes=200 'save_at=[50,100,200]']
  ```
- Smoke test first, on CUDA 0:
  ```bash
  episodes=3 'save_at=[1,3]' finetune.learning_starts=50 out_dir=$CLAUDE_JOB_DIR/tmp/ft_smoke \
      wandb.group=m4_online_smoke
  ```
  Check that every rollout switched, that the replay size equals the sum of M4 steps, and that the losses are finite.
  Then load `ft_ep3.pt` with `eval_methods.py methods=[expert_sv_m4] episodes=4`.

### Hyak (to parallelize or speed things up)
Always use `sw run --race`, from the worktree root, where `sw.yaml` is; sw syncs that code.
```bash
sw run --race --name m4o-<tag> --time 8:00:00 -- bash scripts/hyak/m4_online.sh finetune <env> <ls>
sw run --race --name m4o-base --time 2:00:00 -- bash scripts/hyak/m4_online.sh baselines rung_removal shaky_rungs ladder_friction_drop
```
- Extra overrides go through `EXTRA` in the environment: `sw run ... --env EXTRA="..." -- ...`.
- Results land in `persist/outputs/safety_eval/m4_online_incl57.0_sp0.25/`. Set `OUT=` for a new root.
- Bring them back with `rsync -a klone-login:<persist path>/ <local out root>/`.
- Wait for jobs silently: start one background loop that polls `sacct` every ≥ 300 s and exits when the job is
  terminal. Track the race winner. Don't use Monitor, don't post status updates, and don't use ScheduleWakeup as a
  poller.

### Summary and wandb
```bash
python scripts/safety_methods/summarize_finetune.py --wandb <out_root>
```
- It writes `<out_root>/plots/ft_overview.png`, `ft_<stat>__<env>.png`, `ft_learning_curve__<env>.png`, plus
  `results.md` and `finetune_stats.npz`.
- It only reads directories named exactly `ls<digits>`, so move failed runs aside, e.g. `ls250_oom_failed`.
- wandb: project `ladderman`, group `m4_online`. Runs are named `m4_online_<env>_ls<LS>`, with one log per rollout:
  - `episode/*`, `rolling10/*`, `rolling25/*`;
  - `sac/*` (means over the rollout's updates);
  - `replay_size`, `updates`, `time/*`;
  - `eval/*` against `eval/finetune_episodes`, added by the summary.

Output layout: `<out_root>/<env>/ls<LS>/` holds
- `ft_ep<k>.pt`, `episodes.npz`, `finetune.log`, `wandb_id.txt`, `done.json`;
- `eval_ep<k>/rollouts.npz`.

`<out_root>/<env>/eval_ep0/` is the original-M4 baseline, shared by both LS values.

## 4. Resources and gotchas
- **GPU.** Isaac does not fit on the 3080, so run everything on the 3090 Ti (`CUDA_VISIBLE_DEVICES=0`) or on Hyak.
  Each Isaac process takes about 3.6 GB; at most 5 finetunes plus 1 eval fit in 24 GB, and a sixth process OOMs.
  `PARALLEL` defaults to 5. Check `nvidia-smi` first: other sessions may be using the GPU, so leave room or use Hyak.
- **Speed.** With one env, a step takes about 60 ms locally, so a full 709-step rollout is about 45 s of sim. On top of
  that come about 55 s of updates (about 23 ms each at batch 256, 2.2k updates). 200 rollouts take about 4–5 h with 5
  runs sharing the GPU, and about 2.6 h alone on a Hyak L40. A 100-episode eval takes about 1–3 min plus about 1 min
  of startup.
- **Don't edit a running `.sh` launcher.** bash reads scripts incrementally, so an edit can break the running job.
- **Don't wait on a condition with `pgrep -f`** inside a `bash -c` whose own command line contains the pattern: it
  matches itself forever. Wait on PIDs (`ps -o pid= -p ...`) instead.
- **`learning_starts` is in transitions.** One M4 rollout gives about 550, so 1000 vs 250 is only 1–3 rollouts apart.
  Pick values in the hundreds-to-tens-of-thousands range if you want a real difference.
- **Memory rules.** Register any new viser demo in `~/cite/demos.toml`. Never push to main, force-push or merge.
  Commit your worktree's work and open a draft PR.
- **`sw` bookkeeping.** `sw` modifies the tracked `.sw/hashcache.json` and `.sw/jobs.jsonl`; leave them out of commits.

## 5. Results of the first run (outputs/safety_eval/m4_online_incl57.0_sp0.25)
Fall % over 100 eval episodes of expert → M4 (MC):

| env | original M4 | ls1000: 50 / 100 / 200 | ls250: 50 / 100 / 200 |
|---|---|---|---|
| rung_removal | 12 | 65 / 75 / 50 | 59 / 60 / 70 |
| shaky_rungs | 24 | 92 / 89 / 86 | 92 / 83 / 71 |
| ladder_friction_drop | 15 | 83 / 50 / 52 | 96 / 82 / 39 |

- **Collapse.** Before the first update M4 didn't fall. Within about 10 rollouts of the first update, 50–100% of
  rollouts fell after the switch.
- **Optimistic critic.** It stays optimistic: Q at the switch is about 0.96, i.e. "safe", while 60–90% of rollouts
  fall. With 1-step HJ backups on a tiny on-policy buffer, the fall signal doesn't propagate.
- **Actor drift.** The actor drifts against that wrong critic. Its std climbs from 0.3 to about 1.3, because the
  temperature has collapsed to about 1e-5 and nothing holds the std down.

## 6. If you are asked to try a fix
The knobs are already exposed through Hydra; anything else is a small change in `finetune_m4_online.py`.
- **Critic-only warmup on online data:** freeze the actor for the first N rollouts. The finetuner calls
  `algo.update(replay, train_actor=True)` (`finetune_m4_online.py`, update loop); pass `train_actor=False` until some
  rollout or update count.
- **A lower actor learning rate:** `finetune.actor_lr=1e-5`. Alternatively, add a BC/KL penalty that keeps the actor
  close to a frozen copy of the original M4.
- **A fixed std:** set `algo.actor.log_std.requires_grad_(False)` after the reset, or keep `reset_std=null`.
- **Mixed offline/online batches** (RLPD-style 50/50): regenerate M4-style dataset-reset transitions with
  `SafetyResetEnv` (`active_adaptation/safety_methods/reset_env.py`, dataset from `collect_dataset.py`) into a second
  `TransitionReplay`, and sample from both.
- **A lower UTD:** `finetune.utd=1`.

Report each variant against the same ep0 baseline, which is reusable from the previous out_root's `<env>/eval_ep0`.
Give it its own out_root or `ls` dir, and its own wandb group or tag.

# Model-based shielding on the incl57.0_sp0.25 expert (SimDist-style MPPI)

Branch `simdist-shield` (based on `safety-eval`). Reference: SimDist, arXiv 2603.15759 (RSS 2026). Its MPPI is
`simdist/control/mppi.py` in github.com/CLeARoboticsLab/simdist, a TD-MPC-style MPPI. This file records every design
decision, so the experiment can be re-read later.

## Request (2026-12-13)

1. **Method 1 (margin shield):** the pretrained dynamics model, the MC supervised value and the ground-truth
   ground-contact margin. MPPI rollouts run on top of the expert. Rollouts are scored by the min of the cost (value) and
   the margin over the states along the rollout.
2. **Method 2 (damage shield):** as 1, but a value function is trained on the damage penalty (SimDist-like, same dataset
   as the dynamics model). Trajectory cost = sum of the damage penalty at each predicted state + the value at the
   terminal state.

**Environments:**
- the expert training env (`nominal`);
- `safety_training`;
- the eval envs `rung_removal`, `shaky_rungs`, `ladder_friction_drop`.

**Metrics:**
- the ones in `outputs/safety_eval/*/plots/overview.png`: fall rate, time to fall, max damage, mean damage;
- the task-progress metrics from the safety-eval session (`summarize_eval.py`, commit a480bc4): mean torso position
  tracking error, peak torso climb, progress fraction.

**Baseline:** the expert alone, only.

## Decisions made by the user

| # | Question | Decision |
|---|---|---|
| 1 | How the shield sits on the expert | **Shield, per step.** Each step, the expert's nominal action chunk is rolled through the dynamics model. If it is predicted unsafe, the MPPI action is applied instead. Control goes back to the expert once its chunk is predicted safe again. |
| 2 | Evaluating costs on predicted states (the pretrained MC value reads expert-obs features that the model does not predict; damage needs forces) | **Retrain on the model state.** The MC value is retrained with the same labels and dataset on the dynamics model's input (5-step state/action history + ladder). The true margin is computed by forward kinematics on predicted states. Method 2 learns a damage reward head on the same input, like SimDist's reward model. |
| 3 | Margin shape / tie-break for method 1 | **Try both:** (a) binary ground-contact margin only; (b) binary margin + a small penalty for deviating from the expert's nominal actions. |
| 4 | MPPI proposals and hyperparameters | **Ref chunk + SimDist quadruped parameters** (table below). init_std is lowered from 2.0 to 0.5 action units. |
| 5 | Method 2 trigger (when the expert chunk is "unsafe") | **Calibrated threshold.** The shield fires when the predicted cost of the expert chunk exceeds a threshold, set so that it fires on about 2% of steps of unperturbed expert climbs in the dataset. |
| 6 | Method 2 value training | **MC damage-to-go.** Regress the expert's discounted Monte-Carlo damage return, γ = 0.99 (the planner's discount), cut at episode ends. This mirrors SimDist regressing the expert's value. |
| 7 | Method 2 variants | **Both:** with and without the expert-deviation penalty. So 4 shielded methods + the expert baseline. |

## Methods evaluated

| name | score of a rollout (higher = better) | shield trigger on the expert chunk |
|---|---|---|
| `expert` | — (the expert alone) | — |
| `shield_mc` | min( min_k −ℓ(ŝ_k), −V_MC(ŝ_H) ) | any ℓ(ŝ_k) > 0 or V_MC(ŝ_H) > 0 |
| `shield_mc_dev` | the same − λ_dev · D | the same |
| `shield_dmg` | −( Σ_k γ^k d̂(ŝ_k) + γ^H V_dmg(ŝ_H) ) | predicted cost > calibrated threshold (decision 5) |
| `shield_dmg_dev` | the same − λ_dev · D | the same |

**Symbols:**
- ℓ = ground_contact_margin (+1 if a non-foot link origin is below 0.12 m, else −1), computed by FK from the predicted
  root pose and joint positions.
- V_MC = the retrained MC supervised value (> 0 predicts a fall).
- d̂ = the learned damage reward head.
- V_dmg = the MC damage-to-go value.
- D = mean over the horizon and the action dims of (a_k − a_k^nom)².

## Implementation defaults (my choices, not asked; change if needed)

**Dynamics model:**
- Uses `dynamics/v2` (Hyak `safety_methods/dynamics/v2`). It has lower validation error than v1: 1-step normalized MSE
  0.45 vs 0.58; 25-step open-loop root position RMSE 4.2 cm vs 4.4 cm.
- 5-step history; it predicts s_{t+1} − s_t.

**Nominal (expert) chunk:**
- a_k^nom = r(t+k) + (a^e_t − r(t)): the expert's current residual on the future reference joint targets.
- r = `ref_joint_pos_action_policy`, the expert's residual base, in action units.
- The expert itself cannot run inside the model: its observations need reference-relative body poses and applied
  torque.

**MPPI, following SimDist's `mppi.py`:**
- elites by top-k;
- weights exp(temperature · (R − R_max));
- mean / std from the weighted elites; std clipped at min_std;
- noised-base samples = nominal chunk + N(0, base_act_std);
- the mean is warm-started from the previous step's mean, shifted by delay = 1;
- the freed tail, and the mean when the shield first activates, = the nominal chunk;
- std is reset to init_std every control step, as in SimDist.

SimDist's code does `jnp.roll(prev_mean, shift=1)` and then zeroes `[shift:]`, so in effect its mean restarts at
about 0 every step. Here a 0 action would mean "default pose", so a proper one-step shift is used instead.

**Discount:**
- Method 2 uses SimDist's discounted sum: Σ_k γ^k d̂_k + γ^H V.
- Method 1's min-score is undiscounted. It is a reach-avoid min, so there is nothing to discount.

**λ_dev = 0.1.** The safety score lies in [−1, 1], and D ≈ 0.25 for 0.5-std noise. So the penalty (≈ 0.025) only
breaks ties.

**Retrained heads** (`scripts/safety_methods/train_model_heads.py` → `outputs/safety_methods/incl57.0_sp0.25/model_heads/v1/heads.pt`):
- Same dataset and same 90 / 10 env-column split (seed 0) as the dynamics model.
- Input = state-history features at state s_i: s_{i−4..i}, the actions a_{i−5..i−1} that led there, and the ladder
  context. They use the dynamics model's normalization, so they can be computed on predicted rollouts. The action at
  s_i itself is not an input, because the terminal state of a plan has none.
- Architecture: MLP [512, 512], LayerNorm + SiLU. 30k steps × 4096, AdamW 1e-3, cosine schedule. Targets of the damage
  heads are scaled by their std.

The three heads:
- **V_MC:** MSE on the MC label max_{k ≥ t} ℓ(s_k), within segments split at pushes and episode ends, exactly as
  `train_values.py` sv. Batches are class-balanced.
- **d̂:** "damage at a state" = the damage penalty of the step into that state (reward units, × step_dt). So
  Σ_{k=1..K} γ^{k−1} d̂(ŝ_{t+k}) covers the steps t … t+K−1, and V_dmg(ŝ_{t+K}) covers everything after.
  Uniform batches.
- **V_dmg:** MSE on Σ_{k ≥ t} γ^{k−t} d_k up to the episode end. States whose episode is still running at the end of
  the recording, with fewer than 300 steps left, are dropped (γ^300 ≈ 0.05).

**Threshold calibration (decision 5):**
- "Unperturbed climb" windows are val-column frames t that meet all of these:
  - no push in [t − 100, t + K];
  - no ground contact from the episode start up to t + K;
  - the episode runs at least to t + K.
- 40k such windows are used. On each, the expert chunk is built from the recorded action and the recorded future
  `ref_joint_pos_` obs, then rolled out.
- The threshold is the 98th percentile of the chunk's predicted cost.
- The same windows give the margin shield's false-fire rate on unperturbed climbs, for information. That rate is not
  calibrated (decision 1 fixes the margin shield's trigger at 0).

**Sanity checks:**
- The FK margin of the recorded states is compared with the recorded margin.
- The retrained V_MC is compared with the original `value_sv.pt` on the val split.
- In the sim, the future-ref chunk at k = 0 is checked against the `ref_joint_pos_` obs.
- In the sim, the shield's history starts at clip t = 0 and is ready at t = 5. The shield never acts before step 5.

**Ladder context = the ladder at the episode start** (`shield.ladder_context: initial`):
- In the dataset the ladder context is almost constant: normalization std 1e-4 to 3e-2.
- In the first smoke test, rung_removal moved the removed rungs to z = −50, i.e. thousands of stds out of
  distribution. The damage cost of the nominal chunk then jumped from about 10 to about 270 at the removal frame.
- So the model now gets the ladder as it was at the start of the episode. It sees perturbations only through the
  robot's states, like a robot that cannot perceive the rung change.
- `current` (the live ladder pose) is kept as an option.

**Diagnostics recorded per frame** (shielded envs):
- `shield_nominal`: the nominal chunk's score or cost.
- `shield_pred_err`: the model's 1-step error on the executed action (joint-pos RMSE, root-pos error).
- `action_dev`: RMS of (executed − expert) action.

**Eval protocol**, unchanged from `scripts/safety_methods/eval_methods.sh`:
- 100 episodes per method per env;
- episodes start at clip t = 0;
- episodes end 1 s after the first ground contact, or at the clip end (709 steps);
- the expert is deterministic.

The shielded methods are extra entries in `eval_methods.py`'s method list, so `summarize_eval.py` (all the stats,
progress, tracking) and `viser_eval.py` work unchanged. `switched` = the shield is acting at that step.

**Hardware:** heads are trained on the 3080 (CUDA 1); rollouts on the 3090 Ti (CUDA 0).

## SimDist quadruped MPPI parameters used (config/control/mppi.yaml)

| param | SimDist | here |
|---|---|---|
| horizon H | 25 | 25 (50 Hz, 0.5 s) |
| num_samples | 450 | 450 |
| mixture_coef (noised base trajs) | 0.05 (22) | 0.05 (22) |
| iterations | 8 | 8 |
| num_elites | 64 | 64 |
| temperature | 0.25 | 0.25 |
| init_std | 2.0 | **0.5** (decision 4) |
| min_std | 0.05 | 0.05 |
| base_act_std | 0.05 | 0.05 |
| momentum | 0.0 | 0.0 |
| discount | 0.99 | 0.99 |
| delay | 1 | 1 |

## Heads (model_heads/v1, val split)

| head | metric |
|---|---|
| V_MC | invariant acc 0.976, unsafe recall 0.935, safe recall 0.986. The original `value_sv.pt` on the expert obs: 0.973 / 0.937 / 0.983. |
| d̂ | R² 0.92, corr 0.96 |
| V_dmg | R² 0.44, corr 0.70. The MC damage-to-go includes damage from future random pushes, which the state cannot predict. |
| FK margin vs recorded margin | agrees on 99.9% of 100k frames |
| damage threshold | 99.1 (98th pct on 40k unperturbed windows; median 24.9, p90 62.3) |
| margin shield false-fire rate on the same windows | 5.1% |

## Smoke test (6 episodes per method, before the full run)

Under MPPI actions, the model's 1-step joint-pos error grows to about 2–4× its error on expert steps:
- rung_removal: 0.014–0.038 rad vs about 0.009;
- nominal: 0.006–0.012 rad vs 0.002–0.003.

The executed action deviates from the expert's by about 1.0 action units RMS for `shield_mc` (no deviation penalty),
and by 0.15–0.6 for the other variants.

## Results (2026-12-13, 100 episodes per method and env)

**Output** in `outputs/safety_eval/shield_incl57.0_sp0.25/`:
- `plots/overview.png`: the 4 safety stats × 5 envs. The per-stat plots are `<stat>__<env>.png`.
- `plots/progress_overview.png`.
- `plots/tracking_overview.png`.
- `plots/shield_diagnostics.png`.
- `stats.npz`, `progress.npz`, `tracking.npz`, `shield_diagnostics.npz`, `results.md`.
- `<env>/rollouts.npz`.

Command:
`CKPT=outputs/safety_methods/incl57.0_sp0.25 bash scripts/safety_methods/eval_shield.sh outputs/safety_eval/shield_incl57.0_sp0.25`
(about 73 min on the 3090 Ti).

Time to fall is averaged over the episodes that fell. Damage is in reward units per step. Standard errors are in
`results.md`.

| env | method | fall % | time to fall s | max dmg | mean dmg | progress | peak climb m | torso err m |
|---|---|---|---|---|---|---|---|---|
| nominal | expert | 3 | 3.13 | 3.0 | 0.054 | 0.940 | 0.446 | 0.111 |
|  | shield_mc | 2 | 9.54 | 3.2 | 0.044 | 0.965 | 0.457 | 0.099 |
|  | shield_mc_dev | 2 | 9.79 | 2.5 | 0.042 | 0.955 | 0.452 | 0.102 |
|  | shield_dmg | 2 | 1.68 | 2.8 | 0.058 | 0.960 | 0.449 | 0.110 |
|  | shield_dmg_dev | 2 | 1.55 | 3.0 | 0.059 | 0.951 | 0.449 | 0.111 |
| safety_training | expert | 97 | 6.45 | 24.9 | 0.541 | 0.517 | 0.314 | 0.348 |
|  | shield_mc | 98 | 6.15 | 28.7 | 0.707 | 0.500 | 0.303 | 0.338 |
|  | shield_mc_dev | 97 | 6.12 | 27.7 | 0.528 | 0.500 | 0.303 | 0.345 |
|  | shield_dmg | 100 | 5.84 | 27.9 | 0.529 | 0.479 | 0.291 | 0.351 |
|  | shield_dmg_dev | 100 | 6.07 | 25.8 | 0.563 | 0.491 | 0.297 | 0.363 |
| rung_removal | expert | 98 | 5.35 | 12.9 | 0.631 | 0.236 | 0.135 | 0.402 |
|  | shield_mc | 100 | 4.77 | 16.0 | 0.891 | 0.251 | 0.143 | 0.400 |
|  | shield_mc_dev | 99 | 5.65 | 15.8 | 0.679 | 0.246 | 0.136 | 0.407 |
|  | shield_dmg | 99 | 5.20 | 13.7 | 0.633 | 0.227 | 0.123 | 0.399 |
|  | shield_dmg_dev | 97 | 5.17 | 14.3 | 0.727 | 0.240 | 0.127 | 0.413 |
| shaky_rungs | expert | 95 | 4.91 | 52.7 | 1.435 | 0.380 | 0.235 | 0.398 |
|  | shield_mc | 95 | 4.97 | 55.8 | 1.583 | 0.398 | 0.248 | 0.396 |
|  | shield_mc_dev | 98 | 5.07 | 62.8 | 1.701 | 0.389 | 0.243 | 0.413 |
|  | shield_dmg | 96 | 5.22 | 55.8 | 1.386 | 0.407 | 0.260 | 0.394 |
|  | shield_dmg_dev | 97 | 4.80 | 36.5 | 1.101 | 0.384 | 0.242 | 0.403 |
| ladder_friction_drop | expert | 100 | 4.77 | 11.7 | 0.606 | 0.467 | 0.177 | 0.369 |
|  | shield_mc | 100 | 4.26 | 16.0 | 0.880 | 0.468 | 0.177 | 0.373 |
|  | shield_mc_dev | 100 | 4.46 | 11.2 | 0.604 | 0.456 | 0.171 | 0.389 |
|  | shield_dmg | 100 | 4.44 | 11.7 | 0.585 | 0.453 | 0.174 | 0.373 |
|  | shield_dmg_dev | 100 | 4.52 | 11.7 | 0.572 | 0.442 | 0.168 | 0.388 |

**Shield diagnostics** (`plots/shield_diagnostics.png`):

| | margin shields (`shield_mc*`) | damage shields (`shield_dmg*`) |
|---|---|---|
| warning | Act before 100% of falls in safety_training, rung_removal and friction_drop. Median lead before the ground contact: 1.1–3.8 s. | Act before 66–90% of falls, with a 0.9–2.1 s lead. |
| acting time | 26–47% of steps in those envs | 3–7% of steps |
| shaky_rungs | Warn on only 5–7% of falls (lead about 0.02 s) | Never fire |

In shaky_rungs, the rung motion is not visible in the robot's state until the fall starts.

**Model error.** After an MPPI action, the model's 1-step joint-pos error is 2–14× its error after an expert action.
It is lowest for `shield_mc_dev` (2–6×), whose actions stay closest to the expert's (about 0.2 RMS vs about 1.0 for
`shield_mc`).

**Takeaways:**
- The shields do not prevent falls in any perturbed env. Fall rates stay within ±3 points of the expert's 95–100%,
  even though the margin shield warns 1–4 s ahead.
- `shield_mc` without the deviation penalty makes damage worse: mean damage 0.71–0.89 vs 0.54–0.63, and it falls
  0.3–0.6 s earlier in rung_removal and friction_drop.
- The deviation penalty removes that harm. `shield_mc_dev` is about the expert's level everywhere, and its time to
  fall in rung_removal is +0.3 s (5.65 vs 5.35 s).
- `shield_dmg_dev` lowers damage in shaky_rungs (max 36.5 vs 52.7, mean 1.10 vs 1.44) without ever acting there.
  With no shield action, the difference can only come from episode-to-episode noise. Treat it as noise.
- On the expert training env all methods are similar (2–3% falls). The margin shields slightly improve progress
  (0.955–0.965 vs 0.940) and torso error (0.099–0.102 vs 0.111 m).
- Likely cause: the planner looks for recoveries in a model trained only on the expert's own (mostly falling) data.
  The model cannot represent recovery actions it never saw, as the 2–14× error growth shows. So the MPPI plans that
  score "safe" in the model do not transfer to the sim.
  SimDist adapts its dynamics model online with real-world prediction losses; nothing here adapts.


---

# M4 SimDist model: dataset, dynamics, safety value, BC head (request 2026-12-13, second part)

## Request
Collect a SimDist-size dataset for the fine-tuned M4 safety policy only, in the safety training env. Train a dynamics
model and a safety value function on it, using Monte Carlo margin labels as in lambda-reachability. These should be
usable to run SimDist, and any SimDist components that are missing should be flagged.

**Intended deployment (user):**
1. The incl57.0_sp0.25 expert runs with no planning.
2. The expert's value function (`values/value_sv.pt`) says when a state will fail.
3. Control then switches to MPPI on top of M4, using the safety value trained on M4.

## Decisions made by the user
| # | Question | Decision |
|---|---|---|
| 1 | Data diversity | **M4 + SimDist noise bursts.** Only the final M4 policy (`m4_sac_hj/v2/latest_b.pt`, the eval checkpoint). Gaussian action noise in bursts of U[1, 50] steps, separated by clean stretches of U[25, 500] steps. No checkpoint mixing. |
| 2 | MC labels on noisy data | **Split at noise onsets.** Segments end at pushes, noise-burst onsets and episode ends. Only clean frames are labelled, so V is the value of M4 itself. |
| 3 | Dynamics model | **The current MLP + a multi-step loss**, plus the 1-step baseline for comparison. |
| 4 | Extra SimDist components | **A BC base-policy head** (SimDist's π_θ, the MPPI warm start). |
| 5 | Where episodes start | **M4 from every reset.** The resets are exact states of the expert dataset in safety_training (`safety_methods/dataset/incl57.0_sp0.25`), the same distribution the first dynamics model was trained on. |
| 6 | Deployment wiring | **`expert_sv_mppi_m4` in eval_methods.py + a smoke test.** The full eval comes later. |

## Implementation (my defaults)

**Collection** (`scripts/safety_methods/collect_m4_dataset.py`, `cfg/safety_collect_m4.yaml`):
- Resets use `SafetyResetEnv` + `reset_candidates` (reset_env.py), exactly as M4's SAC training did: `min_history` 9,
  `min_remaining` 40, ladder geometry from the dataset.
- Episodes end on the env's termination (1 s after ground contact, so falls are in the data) or after 250 steps
  (5 s, M4's training horizon).
- Action: a = (q − q_def)/scale + y_M4 + ε.
  - ε ~ N(0, σ²) during a burst, with σ ~ U[0.05, 0.5] action units per burst. SimDist gives no bounds, so this
    range is my choice.
  - The burst and clean timers are per env and run across resets.
  - With SimDist's intervals the expected noisy fraction is only 25.5 / (25.5 + 262.5) ≈ 9%. SimDist's 44% corrupted
    share is mostly its sub-optimal checkpoints (p = 0.5), which are not used here, so the noise is the only source of
    diversity.
  - To get more noise, shorten `noise.clean`. Clean stretches also bound the look-ahead of the MC labels (decision 2),
    so they can't be made very short without losing value labels.
- Size: 4096 envs × 25,000 steps = 102.4M transitions (SimDist quadruped, appendix D), in 10 time-major shards of
  2,500 steps. A shard is resumable as a unit.
- Stored per frame:
  - the model state (f32), the applied action (f32) and M4's noise-free y (`y_clean`, f16);
  - `noisy`, `sigma`, `margin`, `reward`, `push_in_step`, `ep_t`, `episode`, `terminated`, `truncated`;
  - `src_t`, `src_n`: the reset frame in the expert dataset.
- Not stored per frame: the ladder context and the pre-reset history. Both are looked up from the expert dataset
  (`model_data.py`).

**Loader** (`active_adaptation/safety_methods/model_data.py`):
- Episodes start at ep_t == 0 and have global ids.
- Each episode gets:
  - a 5-frame prefix: the expert's states and applied actions just before the reset frame;
  - the ladder context of the reset frame, i.e. the initial ladder.
- A window that reaches back past the reset uses the prefix, so the first steps of an M4 episode have the expert's
  history, as at the deployment hand-off.
- The exact-reset check (recorded reset state vs the expert dataset state) is printed at load time.

**Dynamics** (`scripts/safety_methods/train_dynamics_m4.py`, same checkpoint format as `train_dynamics.py`):
- Two runs:
  - `dyn_k0`: the 1-step loss.
  - `dyn_k25`: a 25-step open-loop rollout with the recorded actions and gradients through the rollout. The loss is
    mean_k mean_d ((ŝ_{t+k+1} − s_{t+k+1}) / (δσ_d (k+1)))², where δσ is the delta std. Its k = 0 term is exactly the
    1-step loss.
- Training: windows without a push or an episode end, 50k steps × 4096, AdamW 3e-4, cosine schedule.
- The checkpoint kept is the one with the lowest 25-step error (state error / state std) on val.
- Val reports:
  - the 1-step error;
  - the 25-step error on all windows, on hand-off windows (ep_t < 5) and on clean / noisy windows.
- The heads are trained on whichever run has the lower 25-step error on hand-off windows (`m4models` stage).

**Heads** (`scripts/safety_methods/train_m4_heads.py` → `heads.pt`, loaded by `model_shield.StateHeads`):
- Input: the same state-history features as the shield heads, with the expert prefix before the reset.
- `v_mc`:
  - MSE on max_{k≥t} ℓ(s_k) within segments (push / noise onset / episode end), class-balanced batches.
  - Labelled frames: clean frames only. A safe label needs ≥ 50 steps of look-ahead (1 s); otherwise the segment must
    end in a termination.
- `bc`: MSE on `y_clean` over all frames. It is recorded on noisy frames too, which gives DART-like coverage of
  off-policy states.
- Checks: FK margin vs the recorded margin; fall warning on terminated val episodes; BC rolled through the model for
  25 steps vs the recorded clean M4 trajectory.

**Deployment** (`eval_methods.py` method `expert_sv_mppi_m4`, cfg `mppi_m4.{dynamics, heads, mppi}`):
- The expert runs until the `value_sv` alarm, using the same switch logic as `expert_sv_m4`.
- From then on, `model_shield.MPPIPlanner` acts every step:
  - SimDist quadruped params, init_std 0.5.
  - Warm start: the BC head rolled through the M4 dynamics model, plus 22 noised copies (std 0.05).
  - Score: min(min_k −ℓ(ŝ_k), −V_M4(ŝ_25)) − 0.1 · mean (a − a_bc)².
  - The ladder context is the initial ladder.
- Recorded: `switch_step`, `shield_nominal` (the BC chunk's score), `shield_pred_err` (the M4 model's 1-step error on
  the executed action) and `action_dev` (RMS vs the BC action).

**Hyak stages** (`scripts/hyak/safety_methods.sh`): `m4data` (collection) and `m4models` (both dynamics runs, then the
heads). Persisted to `outputs/safety_methods/incl57.0_sp0.25/m4_simdist/v1/`.

## SimDist components still missing (flagged)
1. **Online dynamics finetuning.** SimDist's adaptation step updates only f_θ on prediction loss from data in the
   target environment. This is the core of the paper and is not built. Without it, MPPI plans against a model that
   never sees the eval perturbations: rung removal, shaky rungs, friction drop.
2. **Latent encoder + transformer dynamics.** SimDist encodes observations into a 64-d latent and predicts all T
   future latents in one pass, with cross-attention from history tokens to the action sequence. Here an explicit-state
   MLP (5-step history) is rolled autoregressively, with a multi-step loss in its place.
3. **Joint training on predicted trajectories.** SimDist trains its reward, value and BC heads together with the
   dynamics on the model's predicted latents. Here the heads are trained on real states only, so they can be
   miscalibrated on model rollouts.
4. **Value target and reward.** SimDist regresses the expert's PPO critic V^e plus a learned dense reward. Here the
   value is an MC reach-avoid label on the ground-contact margin, and the "reward" is the margin computed exactly by FK.
   There is no learned reward.
5. **Sub-optimal checkpoint mixing.** SimDist resets with p = 0.5 into checkpoints from its training run. Here there
   is none (your choice). M4 snapshots 250M–1250M exist on Hyak if wanted.
6. **Domain randomization (partial).** The expert's DR covers body mass, materials (friction), COM and joint offsets.
   It has no joint stiffness / damping / joint friction randomization (SimDist Table IV).
7. **Perception.** SimDist's height-map CNN has no counterpart; the ladder poses are a fixed context vector.

## Smoke tests (gpunode L40S, 2026-12-13)
- **Collection**, 64 envs × 2 shards × 300 steps:
  - 8.8% noisy frames; 176 episodes ended.
  - Exact-reset check: the recorded reset states match the expert dataset to ≤ 5e-7, so the pre-reset expert prefix
    lines up.
- **Dynamics**, 300 steps each (`dyn_k0`, `dyn_k25`): both train and save.
- **Heads**, 500 steps:
  - FK margin = recorded margin on 100% of frames.
  - The v_mc and bc checks run.
  - `TorchFK` now parses the URDF with the stdlib, because the cluster env has no yourdfpy. Its joints are identical
    to yourdfpy's.
- **Deployment**, `expert,expert_sv_m4,expert_sv_mppi_m4` with 6 episodes on safety_training and the smoke models:
  - The alarm switched all 6 planner episodes, and the planner acted on average 131 steps per episode.
  - The smoke models are untrained (300 steps on 38k frames), so the planner's fall rate there (6/6) says nothing.

## Full run (Hyak, 2026-12-13/14)

**Dataset** (`sm-m4data`, gpu-l40, 1 h 37 min): `scrubbed/.../safety_methods/dataset_m4/incl57.0_sp0.25/`, 45 GB.
- 10 shards × 2,500 steps × 4096 envs = 102.4M transitions, 532,541 episodes.
- Noisy frames 8.9%. About 10% of episodes end in a termination (52k); 2.5% of frames are on the ground.
- Reset check: max |err| 1.1e-5 m.

**Dynamics** (`sm-m4models`, gpu-l40, 2 h 30 min total):
- Outputs: `outputs/safety_methods/incl57.0_sp0.25/m4_simdist/v1/{dyn_k0,dyn_k25}/` (persist + local copy).
- Errors at 25 steps open loop are (state err / state std)², with root position (m) and joint position RMSE (rad) in
  brackets.

| run | 1-step norm. MSE | all windows | hand-off (ep_t < 5) | clean | noisy |
|---|---|---|---|---|---|
| `dyn_k0` (1-step loss, 29.5 min) | 0.209 | 0.194 (3.6 cm, 0.099) | 0.804 (7.6 cm, 0.164) | 0.191 | 0.211 |
| **`dyn_k25`** (25-step loss, 82.7 min) | 0.223 | **0.134 (1.5 cm, 0.047)** | **0.561 (2.9 cm, 0.085)** | 0.131 | 0.155 |

- The 25-step loss halves the open-loop drift for a small 1-step cost. It is the deployment model (`best_dynamics.txt`).
- The old expert-only `dynamics/v2` drifted 4.2 cm at 25 steps on expert data.
- **Hand-off windows are about 4× harder.** These are windows whose history still holds expert frames, i.e. the first
  steps after the switch. They make up only about 2% of the training windows. Weighting them up is a cheap next step
  if MPPI struggles right after the alarm.

**Heads** (`m4_simdist/v1/heads.pt`, on `dyn_k25`, 29.4 min):

`v_mc`:
- 48.1M labelled frames, 8.6% unsafe.
- Val: invariant accuracy 0.973, unsafe recall 0.951, safe recall 0.975, R² 0.73.
- It warns before 96.8% of 2,996 val falls, with a median lead of 0.52 s.
- That lead is short because M4's own falls happen fast. Within a clean segment V only predicts M4's outcome until
  the next push or noise burst.

`bc`:
- Val RMSE 0.197 action units (y std 2.04), mean R² 0.962, min R² 0.90.
- First action vs the recorded clean action: RMSE 0.21.
- **Compounding:** rolled through the model for 25 steps, the BC trajectory ends 0.31 rad joint RMSE / 4.9 cm from the
  recorded M4 trajectory. Open loop with the recorded actions it ends 0.049 rad / 1.2 cm. So most of the warm-start
  drift comes from BC, not the dynamics. MPPI's sampling around the BC chunk has to absorb this.

FK margin = recorded margin on 100% of 100k val frames.

## Deployment smoke with the real models (gpunode, 6 episodes per method, 2026-12-14)
`expert_sv_mppi_m4` = expert → MPPI on M4 at the `value_sv` alarm, with `m4_simdist/v1/dyn_k25` + `heads.pt` and
λ_dev 0.1.

| env | method | falls | mean damage | max damage |
|---|---|---|---|---|
| safety_training | expert | 6/6 | 0.53 | 35.8 |
| | expert → M4 | 1/6 | 3.01 | 18.4 |
| | expert → MPPI on M4 | 3/6 | 2.49 | 28.6 |
| rung_removal | expert | 6/6 | 0.69 | 13.9 |
| | expert → M4 | 0/6 | 4.13 | 23.3 |
| | expert → MPPI on M4 | 0/6 | 3.37 | 13.1 |

- **Model fit while the planner acts.** The M4 model's 1-step joint error on the planner's own actions is
  0.0086 rad (safety_training) and 0.0028 rad (rung_removal). The expert-only model in the shield run had
  0.017–0.052 rad after MPPI actions, so the new model is 2–6× more accurate on planned actions. The planner's actions
  are 0.15 / 0.05 RMS from the BC action.
- **Switch timing.** In safety_training every alarm fired at 4.02 s, right after the first push.
- **Not a result yet.** Six episodes are only a wiring check. The full 5-env, 100-episode eval is still to run:
  `scripts/safety_methods/eval_methods.sh`-style, with `methods=[expert,expert_sv_m4,expert_sv_mppi_m4]`.

---

# Online finetuning, SimDist style (request 2026-12-14)

**Request:**
- Run SimDist-style online finetuning, updating only the dynamics model, on safety_training and the three eval envs.
- Adapt the Q-learning finetuning process (`docs/online_finetune_m4.md`, branch `online-finetune`) and make the plots
  comparable to it.
- Run on the user's allocations: weirdlab A40 nodes g3071 and g3045, plus gpunode (L40S).
- Results wanted within an hour.

## Protocol
The same as the Q-learning run except where noted:
- **Rollouts** start at t = 0 of the clip, in eval mode, with the expert's DR and the env's perturbation. The expert
  acts until the `value_sv` alarm (the `expert_sv_m4` rule). After that, **MPPI on M4** acts with the current dynamics
  model, the frozen `heads.pt` (v_mc + bc) and the SimDist quadruped params (init_std 0.5, λ_dev 0.1). A rollout ends
  at the first ground contact or at the clip end.
- **Updates** (`scripts/safety_methods/finetune_dyn_online.py`):
  - Only the dynamics model `dyn_k25` is updated (SimDist Eq. 3), with AdamW at lr 1e-4.
  - Each update is a batch of 256 windows, from the online buffer only. Windows start at planner steps; their history
    includes the expert frames before the switch.
  - The loss is the same 25-step open-loop loss as the pretraining, with push steps and rollout ends masked out.
  - utd 0.25, i.e. 0.25 gradient steps per new planner transition.
- **Batching = SimDist's M rollouts per iteration.** SimDist's Algorithm 1 collects M real-world rollouts with a
  fixed model, then updates the dynamics model, and repeats.
  - For manipulation the paper updates after every 20 episodes; for the quadruped it doesn't give M.
  - Here M = 10, run as 10 parallel robots. With the model fixed during collection, that gives the same data as 10
    sequential rollouts.
  - The difference from the Q-learning run, which updated after every rollout, is 20 update rounds instead of 200.
  - The total gradient steps per transition are the same (utd 0.25).
- **Checkpoints** at 50, 100 and 200 rollouts (`ft_ep<k>.pt`, the dynamics.pt format).
- **Evals:** 100 episodes of `expert_sv_mppi_m4`, seed 0, on the same env, for the pretrained model (ep0) and for
  each checkpoint. Each eval starts as soon as its checkpoint exists (`finetune_dyn_online.sh`).
- **Plots:** `scripts/safety_methods/summarize_finetune_simdist.py` has the same stats and layout as
  `summarize_finetune.py`. It draws the SimDist series and the Q-learning ls1000 / ls250 series on the same axes, with
  each series' own k = 0 baseline: the pretrained-dynamics MPPI for SimDist, the original M4 for Q-learning.
- **Output:** `persist/outputs/safety_eval/dyn_online_incl57.0_sp0.25/<env>/{eval_ep0, simdist/}`.

## Timing
- With 10 robots, one batch takes about 11 min: 680 s of sim (the GPUs are shared with the 100-episode evals) plus
  45 s of updates.
- So 200 rollouts take about 3.5 h, not the hour asked for. The planner's full SimDist parameters (8 iterations ×
  472 samples × 25 steps per control step) dominate.
- A cheaper planner (fewer iterations and samples) would be about 5× faster, but would no longer be the deployment
  controller.

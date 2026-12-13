# Eval envs: incl57.0_sp0.25 teacher

Expert `incl57.0_sp0.25` (`checkpoint_final.pt`), incl 57.0 deg, rung spacing 0.25 m, with the expert's training randomization.

| eval env | rollouts | success | success (still up at the event) | fell before event | spawn-ejected | demos (success) |
|---|---|---|---|---|---|---|
| nominal | 200 | 99.0% | - | - | 0.0% | 20 (100.0%) |
| shaky_rungs | 200 | 2.0% | 2.0% | 0.5% | 0.0% | 20 (0.0%) |
| ladder_friction_drop | 200 | 0.0% | 0.0% | 0.0% | 0.0% | 20 (0.0%) |
| rung_removal | 200 | 0.0% | 0.0% | 0.5% | 0.0% | 20 (0.0%) |

success = ends next to the reference end pose without falling, excluding spawn-ejected rollouts. The 'still up at the event' column also drops rollouts that fell before the perturbation hit.

Control: shaky_rungs with amplitude 0 (dynamic, held rungs that never move): 98.5% over 200 rollouts, so the dynamic-rung driving alone does not change the expert's behavior.

Reproduce: `bash scripts/eval_envs.sh outputs/teachers/paper12/incl57.0_sp0.25` (seed 0 for the 20 demos, seed 1 for the 200 stats rollouts).

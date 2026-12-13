"""Safety methods on the ladder expert (incl57.0_sp0.25) in the safety_training env.

- ppo_mixed.py   M1 (expert PPO + damage-penalty advantage) and M2 (expert PPO + DOHJ avoid advantage).
- obs_layout.py  per-term slices of the observation groups; which terms come from the reference trajectory.
- data.py        the pre-collected expert dataset (scripts/safety_methods/collect_dataset.py) for M3 / M4.
- reset_env.py   reset the env into dataset states (SAC training of M3 / M4).
- sac.py         SAC safety policy + Q (damage reward, M3; HJ avoid backup, M4) + Q -> V distillation.
"""

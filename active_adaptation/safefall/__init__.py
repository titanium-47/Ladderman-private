"""SafeFall (arXiv 2511.18509) for LadderMan: fall predictor, damage-aware reward and safety-policy learners.

- predictor.py   GRU fall predictor and its proprioceptive features.
- damage.py      the damage-aware reward (contact, joint reaction and torque penalties).
- ppo.py         PPO for fixed-length safety episodes.
- flashsac.py    FlashSAC (arXiv 2604.04539), ported from Holiday-Robot/rsl_rl_flashsac.
- safety_env.py  expert-in-the-loop environment: perturb the expert, hand over to the safety policy on a
                 predicted fall.
"""

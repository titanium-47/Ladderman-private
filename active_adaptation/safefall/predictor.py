"""SafeFall fall predictor: a 1-layer GRU (64 hidden units) + linear head over proprioception.

Input per control step (SafeFall Sec. IV-A): pelvis roll and pitch (world frame), base angular velocity (body
frame, as an IMU measures it), joint positions relative to the default pose and joint velocities.
Output: the logit of P(falling). The predictor runs every step from the episode start; its hidden state is
reset with the episode.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by the inverse of the wxyz quaternion q. q: [..., 4], v: [..., 3]."""
    w, xyz = q[..., :1], -q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def roll_pitch(q: torch.Tensor) -> torch.Tensor:
    """Roll and pitch (xyz Euler) of the wxyz quaternion q [..., 4] -> [..., 2]."""
    w, x, y, z = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1.0, 1.0))
    return torch.stack([roll, pitch], -1)


def predictor_features(root_quat_w, root_ang_vel_w, joint_pos, joint_vel, default_joint_pos) -> torch.Tensor:
    """[..., 2 + 3 + 2 * num_joints] features from the robot state (world-frame quaternion / angular velocity)."""
    return torch.cat([
        roll_pitch(root_quat_w),
        quat_rotate_inv(root_quat_w, root_ang_vel_w),
        joint_pos - default_joint_pos,
        joint_vel,
    ], -1)


class FallPredictor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        self.register_buffer("threshold", torch.tensor(0.5))  # P(fall) above which a fall is declared
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        """x: [B, T, D] raw features. Returns logits [B, T] and the final hidden state [1, B, H]."""
        x = (x - self.feat_mean) / self.feat_std
        y, h = self.gru(x, h)
        return self.head(y).squeeze(-1), h

    @torch.no_grad()
    def step(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One control step for a batch of envs. x: [B, D], h: [1, B, H]. Returns P(fall) [B] and the new h."""
        logit, h = self.forward(x[:, None], h)
        return torch.sigmoid(logit[:, 0]), h

    def init_hidden(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(1, batch, self.hidden_dim, device=device)

    @classmethod
    def load(cls, path: str, device="cpu") -> "FallPredictor":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(ckpt["input_dim"], ckpt.get("hidden_dim", 64)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

"""WPILib SwerveDriveOdometry replica and pose helpers (supports both homogeneous and per-env robot geometry)."""

from __future__ import annotations

import math

import torch


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def yaw_of(q):  # xyzw
    return torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


def pose_exp(x, y, th, dx, dy, dth):
    """Pose2d.exp(Twist2d(dx, dy, dth)) applied to (x, y, th); returns new (x, y) (rotation set by caller)."""
    small = dth.abs() < 1e-9
    s = torch.where(small, 1 - dth**2 / 6, torch.sin(dth) / torch.where(small, torch.ones_like(dth), dth))
    c = torch.where(small, dth / 2, (1 - torch.cos(dth)) / torch.where(small, torch.ones_like(dth), dth))
    tx, ty = dx * s - dy * c, dx * c + dy * s
    return x + tx * torch.cos(th) - ty * torch.sin(th), y + tx * torch.sin(th) + ty * torch.cos(th)


def solve_swerve_fk_xy(vx_m: torch.Tensor, vy_m: torch.Tensor, module_pos: torch.Tensor) -> torch.Tensor:
    """Closed-form least-squares swerve forward kinematics for arbitrary 4-module layouts.

    vx_m, vy_m: [B, 4] module linear displacements or velocities along robot X, Y.
    module_pos: [4, 2] or [B, 4, 2] module coordinates (x_i, y_i) [m].
    Returns [B, 3]: (dx, dy, dtheta) or (vx, vy, omega), exact match to pinv(A) @ [vx_m; vy_m].
    """
    if module_pos.ndim == 2:
        module_pos = module_pos.unsqueeze(0)
    mx, my = module_pos[..., 0], module_pos[..., 1]
    x_bar = mx.mean(dim=-1, keepdim=True)
    y_bar = my.mean(dim=-1, keepdim=True)
    dx, dy = mx - x_bar, my - y_bar
    r2 = (dx * dx + dy * dy).sum(dim=-1).clamp_min(1e-6)
    dth = (dx * vy_m - dy * vx_m).sum(dim=-1) / r2
    tx = vx_m.mean(dim=-1) + y_bar.squeeze(-1) * dth
    ty = vy_m.mean(dim=-1) - x_bar.squeeze(-1) * dth
    return torch.stack((tx, ty, dth), dim=-1)


class WpilibOdometry:
    """Batched WPILib SwerveDriveOdometry supporting either legacy `fk_pinv` [3, 8] or per-env `module_pos` [B, 4, 2]."""

    def __init__(self, fk_pinv_or_pos, wheel_r, couple_over_ratio, x, y, yaw, wheel_pos, az):
        self.geom = fk_pinv_or_pos
        self._use_pinv = isinstance(fk_pinv_or_pos, torch.Tensor) and fk_pinv_or_pos.shape == (3, 8)
        self.r = wheel_r
        self.cr = couple_over_ratio
        self.x, self.y, self.yaw = x.clone(), y.clone(), yaw.clone()
        self.prev_pos, self.prev_az = wheel_pos.clone(), az.clone()

    def update(self, gyro_yaw, drive_pos, az):
        """drive_pos = rotor position / ratio (incl. coupling) [n,4]; az = module angle [n,4]."""
        d_az = wrap(az - self.prev_az)
        dist = (drive_pos - self.prev_pos - self.cr * d_az) * self.r
        dx_m, dy_m = dist * torch.cos(az), dist * torch.sin(az)
        if self._use_pinv:
            sol = torch.cat((dx_m, dy_m), 1) @ self.geom.T
        else:
            sol = solve_swerve_fk_xy(dx_m, dy_m, self.geom)
        dth = wrap(gyro_yaw - self.yaw)
        self.x, self.y = pose_exp(self.x, self.y, self.yaw, sol[:, 0], sol[:, 1], dth)
        self.yaw = gyro_yaw.clone()
        self.prev_pos, self.prev_az = drive_pos.clone(), az.clone()
        return sol

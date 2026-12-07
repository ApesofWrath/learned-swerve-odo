"""Learned chassis-state estimators: single-robot `EstimatorGRU` + multi-robot `UniversalEstimatorGRU`.

1. `EstimatorGRU` (legacy ABI: `forward(x, h) -> (y, h)`):
   Preserved for existing single-robot checkpoints and RL policies.

2. `UniversalEstimatorGRU` (`forward(x, h, p) -> (y, h)` + `.bind(p)` -> `forward(x, h) -> (y, h)`):
   Handles arbitrary swerve robot morphologies (wheelbase width/length, asymmetric modules, wheel size,
   drive/steer ratios, coupling factors, motor types, masses, CG heights, IMU offsets, bumper heights):
   - Physics-canonicalized inputs `x` [B, 68]: decoupled linear wheel speeds [m/s], closed-form arbitrary-layout
     forward kinematics, per-module rigid-body kinematic discrepancy, lever-arm-compensated IMU dv, and
     weight-normalized tractive force / steer scrub effort.
   - Static robot parameter conditioning `p` [B, 16] via `RobotEncoder` -> GRU gate conditioning + FiLM
     modulation on the top GRU hidden state + head concatenation.
   - `.bind(p)` folds `RobotEncoder`, GRU conditioning, and FiLM analytically into standard `GRUCell` + `Linear`
     weights/biases at export time -> exact 2-input `(x, h)` ABI and zero extra FLOPs on SystemCore / Raspberry Pi 5.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import torch
from torch import nn

from ..robot.spec import ROBOT_PARAM_DIM
from .odometry import solve_swerve_fk_xy

# --- Legacy single-robot sensor layout (41 sensors + 12 actions = 53) ------------------
SIN, COS, STEER_VEL, DRIVE_VEL, DRIVE_DPOS, GYRO, GRAV, ACCEL, VBUS, IMU_DV, IMU_PEAK = (
    slice(0, 4), slice(4, 8), slice(8, 12), slice(12, 16), slice(16, 20), slice(20, 23), slice(23, 26),
    slice(26, 29), slice(29, 30), slice(30, 32), slice(32, 33),
)
BASE_SENSOR_DIM = 33
DRIVE_CUR, STEER_CUR = slice(33, 37), slice(37, 41)
SENSOR_DIM = 41
IMU_DV_SCALE = 0.5
ACTION_DIM = 12
OUT_DIM = 3 + 3 + 4  # velocity (3), log-variance (3), slip logits (4)
STEER_VEL_SCALE = 0.1
GYRO_SCALE = 0.25

# --- Universal physics-canonicalized sensor layout (56 sensors + 12 actions = 68) ------
U_SIN = slice(0, 4)           # sin(azimuth)
U_COS = slice(4, 8)           # cos(azimuth)
U_AZ_DPOS = slice(8, 12)      # tick-averaged azimuth rate * 0.1 [rad/s * 0.1]
U_STEER_VEL = slice(12, 16)   # instantaneous steer encoder vel * 0.1 [rad/s * 0.1]
U_WHEEL_VEL = slice(16, 20)   # decoupled instantaneous wheel linear speed / 5.0 [m/s / 5]
U_WHEEL_DPOS = slice(20, 24)  # decoupled tick-averaged wheel linear speed / 5.0 [m/s / 5]
U_ODO = slice(24, 27)         # exact closed-form FK [vx_odo / 5.0, vy_odo / 5.0, omega_fk * 0.25]
U_MOD_DISCREP = slice(27, 35) # per-module rigid-body discrepancy [(v_i - v_odo)_x / 2, (v_i - v_odo)_y / 2]
U_GYRO = slice(35, 38)        # gyro rates * 0.25 [rad/s * 0.25]
U_GRAV = slice(38, 41)        # projected gravity unit vector
U_ACCEL = slice(41, 44)       # lever-arm-compensated body accel / 9.81 [g]
U_VBUS = slice(44, 45)        # (v_bus - 12.0) / 2.0
U_IMU_DV = slice(45, 47)      # lever-arm-compensated integrated body accel / 0.5 [m/s / 0.5]
U_IMU_PEAK = slice(47, 48)    # peak |a_xy| over tick / 20.0
U_DRIVE_FORCE = slice(48, 52) # tractive force / nominal wheel weight: (Kt_d * I_d * N_d / r_w) / (m g / 4)
U_STEER_EFFORT = slice(52, 56)# steer torque / nominal wheel scrub scale: (Kt_s * I_s * N_s / ((m g / 4) r_w)) * 0.2
UNIV_SENSOR_DIM = 56
UNIV_VEL_SCALE = 5.0
UNIV_DISCREP_SCALE = 2.0
UNIV_IN_DIM = UNIV_SENSOR_DIM + ACTION_DIM


def canonicalize_sensors(
    azimuth: torch.Tensor,
    az_dpos_rate: torch.Tensor,
    steer_vel: torch.Tensor,
    steer_dpos_rate: torch.Tensor,
    drive_vel: torch.Tensor,
    drive_dpos_rate: torch.Tensor,
    gyro: torch.Tensor,
    gravity: torch.Tensor,
    accel_center: torch.Tensor,
    v_bus: torch.Tensor,
    imu_dv_center: torch.Tensor,
    imu_peak_center: torch.Tensor,
    drive_cur: torch.Tensor,
    steer_cur: torch.Tensor,
    module_pos: torch.Tensor,
    wheel_r: torch.Tensor,
    couple_over_ratio: torch.Tensor,
    drive_force_per_amp: torch.Tensor,
    steer_torque_per_amp: torch.Tensor,
    wheel_normal_load: torch.Tensor,
) -> torch.Tensor:
    """Convert raw latent CAN signals + nominal robot parameters into the [B, 56] canonical sensor vector.

    All parameter tensors broadcast along batch B (`[B, 1]` or `[B, 4, 2]`). Runs identically in
    batched simulation and at batch=1 on SystemCore / Raspberry Pi 5.
    """
    sin_az, cos_az = torch.sin(azimuth), torch.cos(azimuth)
    # Remove coupling in linear velocity space; tick-averaged wheel speed uses tick-averaged steer delta
    v_w_inst = (drive_vel - couple_over_ratio * steer_vel) * wheel_r
    v_w_avg = (drive_dpos_rate - couple_over_ratio * steer_dpos_rate) * wheel_r

    vx_m, vy_m = v_w_avg * cos_az, v_w_avg * sin_az
    odo = solve_swerve_fk_xy(vx_m, vy_m, module_pos)  # [B, 3]: vx, vy, omega_fk
    odo_scaled = torch.stack(
        (odo[:, 0] / UNIV_VEL_SCALE, odo[:, 1] / UNIV_VEL_SCALE, (odo[:, 2] - gyro[:, 2]) * GYRO_SCALE), dim=-1
    )

    # Per-module rigid-body velocity prediction at robot center vs consensus odometry
    if module_pos.ndim == 2:
        module_pos = module_pos.unsqueeze(0)
    w_z = gyro[:, 2:3]
    v_ix = vx_m + w_z * module_pos[..., 1] - odo[:, 0:1]
    v_iy = vy_m - w_z * module_pos[..., 0] - odo[:, 1:2]
    discrep = torch.cat((v_ix, v_iy), dim=-1) / UNIV_DISCREP_SCALE

    w_load = wheel_normal_load.clamp_min(20.0)
    f_drive_norm = (drive_cur * drive_force_per_amp) / w_load
    t_steer_norm = (steer_cur * steer_torque_per_amp) / (w_load * wheel_r.clamp_min(0.02)) * 0.2

    return torch.cat(
        (
            sin_az,
            cos_az,
            az_dpos_rate * STEER_VEL_SCALE,
            steer_vel * STEER_VEL_SCALE,
            v_w_inst / UNIV_VEL_SCALE,
            v_w_avg / UNIV_VEL_SCALE,
            odo_scaled,
            discrep,
            gyro * GYRO_SCALE,
            gravity,
            accel_center / 9.81,
            (v_bus - 12.0) / 2.0,
            imu_dv_center / IMU_DV_SCALE,
            imu_peak_center / 20.0,
            f_drive_norm,
            t_steer_norm,
        ),
        dim=-1,
    )


def pack_segments_cpu(first_cpu: torch.Tensor):
    """Precompute segment packing indices on CPU (eliminates all 3 GPU->CPU syncs in forward_sequence)."""
    T, B = first_cpu.shape
    starts = first_cpu.clone()
    starts[0] = True
    seg_in_col = torch.cumsum(starts.long(), 0) - 1
    n_seg_col = seg_in_col[-1] + 1
    col_off = torch.cumsum(n_seg_col, 0) - n_seg_col
    seg = seg_in_col + col_off[None, :]
    S = int(n_seg_col[-1].item() + col_off[-1].item())
    t_idx = torch.arange(T)[:, None].expand(T, B)
    seg_start = torch.full((S,), T, dtype=torch.long).scatter_reduce(
        0, seg.reshape(-1), t_idx.reshape(-1), reduce="amin"
    )
    pos = t_idx - seg_start[seg]
    lengths_cpu = torch.bincount(seg.reshape(-1), minlength=S)
    Lmax = int(lengths_cpu.max().item())
    return S, Lmax, pos, seg, lengths_cpu


def fk_pseudo_inverse(module_pos: torch.Tensor) -> torch.Tensor:
    """Pseudo-inverse of the swerve forward-kinematics matrix, [3, 8]."""
    x, y = module_pos[:, 0], module_pos[:, 1]
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)
    A = torch.cat((torch.stack((ones, zeros, -y), 1), torch.stack((zeros, ones, x), 1)), 0)
    return torch.linalg.pinv(A)


def classical_odometry(sensors: torch.Tensor, fk_pinv: torch.Tensor, wheel_r: float, max_wheel_vel: float,
                       couple_over_ratio: float) -> torch.Tensor:
    """WPILib-style swerve forward kinematics (least squares) with gyro yaw rate. -> [B, 3]."""
    az = torch.atan2(sensors[:, SIN], sensors[:, COS])
    steer_vel = sensors[:, STEER_VEL] / STEER_VEL_SCALE
    wheel_vel = sensors[:, DRIVE_DPOS] * max_wheel_vel - couple_over_ratio * steer_vel
    v = wheel_vel * wheel_r
    sol = torch.cat((v * torch.cos(az), v * torch.sin(az)), 1) @ fk_pinv.T
    gyro_w = sensors[:, GYRO][:, 2] / GYRO_SCALE
    return torch.stack((sol[:, 0], sol[:, 1], gyro_w), dim=1)


class EstimatorGRU(nn.Module):
    """Single-robot GRU state estimator (preserved for backward compatibility with existing checkpoints)."""

    def __init__(self, module_pos: torch.Tensor, wheel_r: float, max_wheel_vel: float, couple_over_ratio: float,
                 hidden_dim: int = 128, head_dims=(128, 64), base: str = "imu_cf", dt: float = 0.02,
                 cf_alpha: float = 0.6, cf_slip_threshold: float = 0.4, num_layers: int = 1,
                 sensor_dim: int = SENSOR_DIM):
        super().__init__()
        self.in_dim = sensor_dim + ACTION_DIM
        self.hidden_dim = hidden_dim
        self.use_cf = base == "imu_cf"
        self.dt, self.cf_alpha, self.cf_thresh = dt, cf_alpha, cf_slip_threshold
        self.num_layers = num_layers
        self.state_dim = num_layers * hidden_dim + (2 if self.use_cf else 0)
        self.register_buffer("state_dim_t", torch.tensor(self.state_dim))
        self.wheel_r, self.max_wheel_vel, self.couple_over_ratio = wheel_r, max_wheel_vel, couple_over_ratio
        self.register_buffer("fk_pinv", fk_pseudo_inverse(module_pos.float()))
        self.register_buffer("in_mean", torch.zeros(self.in_dim))
        self.register_buffer("in_std", torch.ones(self.in_dim))
        self.register_buffer("out_scale", torch.ones(3))
        self.register_buffer("logvar_offset", torch.zeros(3))
        self.gru = nn.GRUCell(self.in_dim, hidden_dim)
        self.gru_upper = nn.ModuleList(nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers - 1))
        layers, d = [], hidden_dim + self.in_dim + (4 if self.use_cf else 0)
        for h in head_dims:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, OUT_DIM + (1 if self.use_cf else 0)))
        self.head = nn.Sequential(*layers)

    def set_normalization(self, x: torch.Tensor, y: torch.Tensor):
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-3))
        self.out_scale.copy_((y[:, :3] - self.odometry(x)).std(0).clamp_min(1e-3))

    def odometry(self, x: torch.Tensor) -> torch.Tensor:
        return classical_odometry(x[:, :BASE_SENSOR_DIM], self.fk_pinv, self.wheel_r, self.max_wheel_vel,
                                  self.couple_over_ratio)

    def complementary_filter(self, x: torch.Tensor, v_cf: torch.Tensor, odo: torch.Tensor):
        dv = x[:, IMU_DV] * IMU_DV_SCALE
        w = x[:, GYRO][:, 2] / GYRO_SCALE
        rot = torch.stack((-w * v_cf[:, 1], w * v_cf[:, 0]), dim=1) * self.dt
        v_pred = v_cf + dv - rot
        resid = odo[:, :2] - v_pred
        slipping = torch.linalg.norm(resid, dim=1, keepdim=True) > self.cf_thresh
        alpha = torch.where(slipping, torch.full_like(resid[:, :1], 0.98), torch.full_like(resid[:, :1], self.cf_alpha))
        return v_pred + (1 - alpha) * resid, resid

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.in_mean) / self.in_std
        odo = self.odometry(x)
        H, L = self.hidden_dim, self.num_layers
        g = self.gru(xn, h[:, :H])
        hs = [g]
        for i, cell in enumerate(self.gru_upper):
            g = cell(g, h[:, (i + 1) * H:(i + 2) * H])
            hs.append(g)
        if self.use_cf:
            v_cf, resid = self.complementary_filter(x, h[:, L * H:], odo)
            base = torch.cat((v_cf, odo[:, 2:3]), dim=1)
            z = self.head(torch.cat((g, xn, v_cf / 2.0, resid / 2.0), dim=1))
            h_out = torch.cat(hs + [v_cf], dim=1)
        else:
            base = odo
            z = self.head(torch.cat((g, xn), dim=1))
            h_out = torch.cat(hs, dim=1)
        vel = base + z[:, :3] * self.out_scale
        if self.use_cf:
            gate = torch.sigmoid(z[:, OUT_DIM:OUT_DIM + 1])
            vel = torch.cat((gate * vel[:, :2] + (1 - gate) * odo[:, :2], vel[:, 2:3]), dim=1)
        logvar = (z[:, 3:6] + 2.0 * torch.log(self.out_scale) + self.logvar_offset).clamp(-12.0, 4.0)
        return torch.cat((vel, logvar, z[:, 6:OUT_DIM]), dim=1), h_out

    def gru_params(self) -> list[torch.Tensor]:
        params = [self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh]
        for cell in self.gru_upper:
            params += [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
        return params

    def flatten_gru_weights(self):
        if not (self.gru.weight_ih.is_cuda and torch._use_cudnn_rnn_flatten_weight()):
            return
        from torch.backends import cudnn  # noqa: F401
        with torch.no_grad():
            torch._cudnn_rnn_flatten_weight(self.gru_params(), 4, self.gru.weight_ih.shape[1], 3,
                                            self.hidden_dim, 0, self.num_layers, False, False)

    def _cf_step(self, x: torch.Tensor, v: torch.Tensor, odo: torch.Tensor, first: torch.Tensor):
        return self.complementary_filter(x, v * (~first).float().unsqueeze(1), odo)

    def compile_filter(self):
        self._cf_step_fn = torch.compile(self._cf_step, fullgraph=True, dynamic=False)

    def forward_sequence(self, x: torch.Tensor, first: torch.Tensor, gru_dtype: torch.dtype | None = None,
                         packed_meta=None) -> torch.Tensor:
        T, B, D = x.shape
        H, L = self.hidden_dim, self.num_layers
        xn = (x - self.in_mean) / self.in_std
        odo = self.odometry(x.reshape(T * B, D)).reshape(T, B, 3)
        if packed_meta is None:
            S, Lmax, pos_cpu, seg_cpu, lengths_cpu = pack_segments_cpu(first.cpu())
            pos, seg = pos_cpu.to(x.device), seg_cpu.to(x.device)
        else:
            S, Lmax, pos, seg, lengths_cpu = packed_meta
        padded = xn.new_zeros(Lmax, S, D)
        padded[pos, seg] = xn
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths_cpu, enforce_sorted=False)
        params = self.gru_params()
        h0 = xn.new_zeros(L, S, H)
        if gru_dtype is not None:
            with torch.autocast(x.device.type, enabled=False):
                out_data, _ = torch._VF.gru(packed.data.to(gru_dtype), packed.batch_sizes, h0.to(gru_dtype),
                                            [p.to(gru_dtype) for p in params], True, L, 0.0, self.training, False)
            out_data = out_data.float()
        else:
            out_data, _ = torch._VF.gru(packed.data, packed.batch_sizes, h0, params, True, L, 0.0, self.training, False)
        step_off = torch.cumsum(packed.batch_sizes, 0) - packed.batch_sizes
        rows = step_off.to(x.device)[pos] + packed.unsorted_indices[seg]
        g = out_data[rows]
        if not self.use_cf:
            z = self.head(torch.cat((g, xn), dim=-1))
            vel = odo + z[..., :3] * self.out_scale
        else:
            step = getattr(self, "_cf_step_fn", None) or self._cf_step
            with torch.no_grad():
                v = x.new_zeros(B, 2)
                vcf, res = [], []
                for t in range(T):
                    v, r = step(x[t], v, odo[t], first[t])
                    vcf.append(v)
                    res.append(r)
                vcf, res = torch.stack(vcf), torch.stack(res)
            z = self.head(torch.cat((g, xn, vcf / 2.0, res / 2.0), dim=-1))
            base = torch.cat((vcf, odo[..., 2:3]), dim=-1)
            vel = base + z[..., :3] * self.out_scale
            gate = torch.sigmoid(z[..., OUT_DIM:OUT_DIM + 1])
            vel = torch.cat((gate * vel[..., :2] + (1 - gate) * odo[..., :2], vel[..., 2:3]), dim=-1)
        logvar = (z[..., 3:6] + 2.0 * torch.log(self.out_scale) + self.logvar_offset).clamp(-12.0, 4.0)
        return torch.cat((vel, logvar, z[..., 6:OUT_DIM]), dim=-1)

    @torch.no_grad()
    def debug_step(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        y, h_out = self.forward(x, h)
        info = {"odo": self.odometry(x)}
        if self.use_cf:
            L, H = self.num_layers, self.hidden_dim
            v_cf, resid = self.complementary_filter(x, h[:, L * H:], info["odo"])
            xn = (x - self.in_mean) / self.in_std
            z = self.head(torch.cat((h_out[:, (L - 1) * H:L * H], xn, v_cf / 2.0, resid / 2.0), dim=1))
            info.update({
                "v_cf": v_cf,
                "cf_slipping": (torch.linalg.norm(resid, dim=1) > self.cf_thresh).float(),
                "resid": resid,
                "imu_path": v_cf + (z[:, :3] * self.out_scale)[:, :2],
                "gate": torch.sigmoid(z[:, OUT_DIM]),
            })
        return y, h_out, info


class BoundUniversalEstimator(nn.Module):
    """A UniversalEstimatorGRU with a single robot's `p` folded analytically into its weights/biases.

    Exposes the exact 2-input `forward(x, h) -> (y, h)` interface with zero runtime conditioning
    overhead on SystemCore / Raspberry Pi 5, and quantizes directly with `to_matmul` (fp16 / int8w / int8).
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, head_dims, dt: float,
                 cf_alpha: float, cf_thresh: float, use_cf: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_cf = use_cf
        self.dt, self.cf_alpha, self.cf_thresh = dt, cf_alpha, cf_thresh
        self.state_dim = num_layers * hidden_dim + (2 if use_cf else 0)
        self.register_buffer("state_dim_t", torch.tensor(self.state_dim))
        self.register_buffer("in_dim_t", torch.tensor(in_dim))
        self.register_buffer("universal_flag", torch.tensor(1))
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.register_buffer("out_scale", torch.ones(3))
        self.register_buffer("total_logvar_offset", torch.zeros(3))
        self.gru = nn.GRUCell(in_dim, hidden_dim)
        self.gru_upper = nn.ModuleList(nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers - 1))
        layers, d = [], hidden_dim + in_dim + (4 if use_cf else 0)
        for h in head_dims:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, OUT_DIM + (1 if use_cf else 0)))
        self.head = nn.Sequential(*layers)

    def odometry(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack((x[..., 24] * UNIV_VEL_SCALE, x[..., 25] * UNIV_VEL_SCALE, x[..., 37] / GYRO_SCALE), dim=-1)

    def complementary_filter(self, x: torch.Tensor, v_cf: torch.Tensor, odo: torch.Tensor):
        dv = x[:, U_IMU_DV] * IMU_DV_SCALE
        w = x[:, U_GYRO][:, 2] / GYRO_SCALE
        rot = torch.stack((-w * v_cf[:, 1], w * v_cf[:, 0]), dim=1) * self.dt
        v_pred = v_cf + dv - rot
        resid = odo[:, :2] - v_pred
        slipping = torch.linalg.norm(resid, dim=1, keepdim=True) > self.cf_thresh
        alpha = torch.where(slipping, torch.full_like(resid[:, :1], 0.98), torch.full_like(resid[:, :1], self.cf_alpha))
        return v_pred + (1 - alpha) * resid, resid

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.in_mean) / self.in_std
        odo = self.odometry(x)
        H, L = self.hidden_dim, self.num_layers
        g = self.gru(xn, h[:, :H])
        hs = [g]
        for i, cell in enumerate(self.gru_upper):
            g = cell(g, h[:, (i + 1) * H:(i + 2) * H])
            hs.append(g)
        if self.use_cf:
            v_cf, resid = self.complementary_filter(x, h[:, L * H:], odo)
            base = torch.cat((v_cf, odo[:, 2:3]), dim=1)
            z = self.head(torch.cat((g, xn, v_cf / 2.0, resid / 2.0), dim=1))
            h_out = torch.cat(hs + [v_cf], dim=1)
        else:
            base = odo
            z = self.head(torch.cat((g, xn), dim=1))
            h_out = torch.cat(hs, dim=1)
        vel = base + z[:, :3] * self.out_scale
        if self.use_cf:
            gate = torch.sigmoid(z[:, OUT_DIM:OUT_DIM + 1])
            vel = torch.cat((gate * vel[:, :2] + (1 - gate) * odo[:, :2], vel[:, 2:3]), dim=1)
        logvar = (z[:, 3:6] + self.total_logvar_offset).clamp(-12.0, 4.0)
        return torch.cat((vel, logvar, z[:, 6:OUT_DIM]), dim=1), h_out


class UniversalEstimatorGRU(nn.Module):
    """Multi-robot GRU state estimator conditioned on static RobotSpec parameters `p` [B, 16]."""

    def __init__(
        self,
        hidden_dim: int = 512,
        head_dims=(256, 128),
        cond_dim: int = 64,
        gru_cond_dim: int = 32,
        base: str = "imu_cf",
        dt: float = 0.02,
        cf_alpha: float = 0.6,
        cf_slip_threshold: float = 0.4,
        num_layers: int = 2,
        sensor_dim: int = UNIV_SENSOR_DIM,
        param_dim: int = ROBOT_PARAM_DIM,
    ):
        super().__init__()
        self.sensor_dim = sensor_dim
        self.in_dim = sensor_dim + ACTION_DIM
        self.param_dim = param_dim
        self.cond_dim = cond_dim
        self.gru_cond_dim = gru_cond_dim
        self.hidden_dim = hidden_dim
        self.head_dims = tuple(head_dims)
        self.use_cf = base == "imu_cf"
        self.dt, self.cf_alpha, self.cf_thresh = dt, cf_alpha, cf_slip_threshold
        self.num_layers = num_layers
        self.state_dim = num_layers * hidden_dim + (2 if self.use_cf else 0)

        self.register_buffer("state_dim_t", torch.tensor(self.state_dim))
        self.register_buffer("param_dim_t", torch.tensor(self.param_dim))
        self.register_buffer("in_dim_t", torch.tensor(self.in_dim))
        self.register_buffer("universal_flag", torch.tensor(1))

        self.register_buffer("in_mean", torch.zeros(self.in_dim))
        self.register_buffer("in_std", torch.ones(self.in_dim))
        self.register_buffer("p_mean", torch.zeros(self.param_dim))
        self.register_buffer("p_std", torch.ones(self.param_dim))
        self.register_buffer("out_scale", torch.ones(3))
        self.register_buffer("logvar_offset", torch.zeros(3))

        self.robot_encoder = nn.Sequential(
            nn.Linear(param_dim, cond_dim),
            nn.ELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.ELU(),
        )
        self.gru_cond_proj = nn.Linear(cond_dim, gru_cond_dim)
        self.film_proj = nn.Linear(cond_dim, 2 * hidden_dim)
        # Identity-FiLM init: gamma starts at 1.0, beta starts at 0.0
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

        self.gru_in_dim = self.in_dim + gru_cond_dim
        self.gru = nn.GRUCell(self.gru_in_dim, hidden_dim)
        self.gru_upper = nn.ModuleList(nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers - 1))

        layers = []
        d = hidden_dim + self.in_dim + cond_dim + (4 if self.use_cf else 0)
        for h in head_dims:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, OUT_DIM + (1 if self.use_cf else 0)))
        self.head = nn.Sequential(*layers)

    def set_normalization(self, x: torch.Tensor, y: torch.Tensor, p: torch.Tensor):
        self.in_mean.copy_(x.mean(0))
        self.in_std.copy_(x.std(0).clamp_min(1e-3))
        self.p_mean.copy_(p.mean(0))
        self.p_std.copy_(p.std(0).clamp_min(1e-2))
        self.out_scale.copy_((y[:, :3] - self.odometry(x)).std(0).clamp_min(1e-3))

    def odometry(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack((x[..., 24] * UNIV_VEL_SCALE, x[..., 25] * UNIV_VEL_SCALE, x[..., 37] / GYRO_SCALE), dim=-1)

    def encode_robot(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pn = (p - self.p_mean) / self.p_std
        ep = self.robot_encoder(pn)
        g_cond = self.gru_cond_proj(ep)
        dgamma, beta = self.film_proj(ep).chunk(2, dim=-1)
        return ep, g_cond, 1.0 + dgamma, beta

    def complementary_filter(self, x: torch.Tensor, v_cf: torch.Tensor, odo: torch.Tensor):
        dv = x[:, U_IMU_DV] * IMU_DV_SCALE
        w = x[:, U_GYRO][:, 2] / GYRO_SCALE
        rot = torch.stack((-w * v_cf[:, 1], w * v_cf[:, 0]), dim=1) * self.dt
        v_pred = v_cf + dv - rot
        resid = odo[:, :2] - v_pred
        slipping = torch.linalg.norm(resid, dim=1, keepdim=True) > self.cf_thresh
        alpha = torch.where(slipping, torch.full_like(resid[:, :1], 0.98), torch.full_like(resid[:, :1], self.cf_alpha))
        return v_pred + (1 - alpha) * resid, resid

    def forward(self, x: torch.Tensor, h: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One control tick. x: [B, 68], h: [B, state_dim], p: [B, 16] -> (y [B, 10], h_out [B, state_dim])."""
        xn = (x - self.in_mean) / self.in_std
        ep, g_cond, gamma, beta = self.encode_robot(p)
        gru_in = torch.cat((xn, g_cond), dim=1)
        odo = self.odometry(x)
        H, L = self.hidden_dim, self.num_layers
        g = self.gru(gru_in, h[:, :H])
        hs = [g]
        for i, cell in enumerate(self.gru_upper):
            g = cell(g, h[:, (i + 1) * H:(i + 2) * H])
            hs.append(g)
        g_mod = gamma * g + beta
        if self.use_cf:
            v_cf, resid = self.complementary_filter(x, h[:, L * H:], odo)
            base = torch.cat((v_cf, odo[:, 2:3]), dim=1)
            z = self.head(torch.cat((g_mod, xn, ep, v_cf / 2.0, resid / 2.0), dim=1))
            h_out = torch.cat(hs + [v_cf], dim=1)
        else:
            base = odo
            z = self.head(torch.cat((g_mod, xn, ep), dim=1))
            h_out = torch.cat(hs, dim=1)
        vel = base + z[:, :3] * self.out_scale
        if self.use_cf:
            gate = torch.sigmoid(z[:, OUT_DIM:OUT_DIM + 1])
            vel = torch.cat((gate * vel[:, :2] + (1 - gate) * odo[:, :2], vel[:, 2:3]), dim=1)
        logvar = (z[:, 3:6] + 2.0 * torch.log(self.out_scale) + self.logvar_offset).clamp(-12.0, 4.0)
        return torch.cat((vel, logvar, z[:, 6:OUT_DIM]), dim=1), h_out

    def gru_params(self) -> list[torch.Tensor]:
        params = [self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh]
        for cell in self.gru_upper:
            params += [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
        return params

    def flatten_gru_weights(self):
        if not (self.gru.weight_ih.is_cuda and torch._use_cudnn_rnn_flatten_weight()):
            return
        from torch.backends import cudnn  # noqa: F401
        with torch.no_grad():
            torch._cudnn_rnn_flatten_weight(self.gru_params(), 4, self.gru_in_dim, 3,
                                            self.hidden_dim, 0, self.num_layers, False, False)

    def _cf_step(self, x: torch.Tensor, v: torch.Tensor, odo: torch.Tensor, first: torch.Tensor):
        return self.complementary_filter(x, v * (~first).float().unsqueeze(1), odo)

    def compile_filter(self):
        self._cf_step_fn = torch.compile(self._cf_step, fullgraph=True, dynamic=False)

    def forward_sequence(self, x: torch.Tensor, first: torch.Tensor, p: torch.Tensor,
                         gru_dtype: torch.dtype | None = None, packed_meta=None) -> torch.Tensor:
        """Packed cuDNN sequence forward over [T, B, in_dim] with per-column robot params `p` [B, 16] (or [T, B, 16])."""
        T, B, D = x.shape
        H, L = self.hidden_dim, self.num_layers
        xn = (x - self.in_mean) / self.in_std
        odo = self.odometry(x)
        if p.ndim == 2:
            ep, g_cond, gamma, beta = self.encode_robot(p)  # [B, *]
            ep_t = ep.unsqueeze(0).expand(T, B, -1)
            g_cond_t = g_cond.unsqueeze(0).expand(T, B, -1)
            gamma_t, beta_t = gamma.unsqueeze(0), beta.unsqueeze(0)
        else:
            ep_t, g_cond_t, gamma_t, beta_t = self.encode_robot(p.reshape(T * B, -1))
            ep_t = ep_t.reshape(T, B, -1)
            g_cond_t = g_cond_t.reshape(T, B, -1)
            gamma_t = gamma_t.reshape(T, B, -1)
            beta_t = beta_t.reshape(T, B, -1)

        gru_in = torch.cat((xn, g_cond_t), dim=-1)
        if packed_meta is None:
            S, Lmax, pos_cpu, seg_cpu, lengths_cpu = pack_segments_cpu(first.cpu())
            pos, seg = pos_cpu.to(x.device), seg_cpu.to(x.device)
        else:
            S, Lmax, pos, seg, lengths_cpu = packed_meta
        padded = gru_in.new_zeros(Lmax, S, self.gru_in_dim)
        padded[pos, seg] = gru_in
        packed = nn.utils.rnn.pack_padded_sequence(padded, lengths_cpu, enforce_sorted=False)
        params = self.gru_params()
        h0 = gru_in.new_zeros(L, S, H)
        if gru_dtype is not None:
            with torch.autocast(x.device.type, enabled=False):
                out_data, _ = torch._VF.gru(packed.data.to(gru_dtype), packed.batch_sizes, h0.to(gru_dtype),
                                            [par.to(gru_dtype) for par in params], True, L, 0.0, self.training, False)
            out_data = out_data.float()
        else:
            out_data, _ = torch._VF.gru(packed.data, packed.batch_sizes, h0, params, True, L, 0.0, self.training, False)
        step_off = torch.cumsum(packed.batch_sizes, 0) - packed.batch_sizes
        rows = step_off.to(x.device)[pos] + packed.unsorted_indices[seg]
        g = out_data[rows]
        g_mod = gamma_t * g + beta_t
        if not self.use_cf:
            z = self.head(torch.cat((g_mod, xn, ep_t), dim=-1))
            vel = odo + z[..., :3] * self.out_scale
        else:
            step = getattr(self, "_cf_step_fn", None) or self._cf_step
            with torch.no_grad():
                v = x.new_zeros(B, 2)
                vcf, res = [], []
                for t in range(T):
                    v, r = step(x[t], v, odo[t], first[t])
                    vcf.append(v)
                    res.append(r)
                vcf, res = torch.stack(vcf), torch.stack(res)
            z = self.head(torch.cat((g_mod, xn, ep_t, vcf / 2.0, res / 2.0), dim=-1))
            base = torch.cat((vcf, odo[..., 2:3]), dim=-1)
            vel = base + z[..., :3] * self.out_scale
            gate = torch.sigmoid(z[..., OUT_DIM:OUT_DIM + 1])
            vel = torch.cat((gate * vel[..., :2] + (1 - gate) * odo[..., :2], vel[..., 2:3]), dim=-1)
        logvar = (z[..., 3:6] + 2.0 * torch.log(self.out_scale) + self.logvar_offset).clamp(-12.0, 4.0)
        return torch.cat((vel, logvar, z[..., 6:OUT_DIM]), dim=-1)

    @torch.no_grad()
    def bind(self, p: torch.Tensor) -> BoundUniversalEstimator:
        """Analytically fold a single robot's `p` ([16] or [1, 16]) into a zero-overhead 2-input estimator."""
        p1 = p.reshape(1, self.param_dim).to(self.in_mean.device, dtype=torch.float32)
        ep, g_cond, gamma, beta = self.encode_robot(p1)  # [1, *]
        b = BoundUniversalEstimator(
            in_dim=self.in_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            head_dims=self.head_dims,
            dt=self.dt,
            cf_alpha=self.cf_alpha,
            cf_thresh=self.cf_thresh,
            use_cf=self.use_cf,
        ).to(self.in_mean.device)
        b.in_mean.copy_(self.in_mean)
        b.in_std.copy_(self.in_std)
        b.out_scale.copy_(self.out_scale)
        b.total_logvar_offset.copy_(2.0 * torch.log(self.out_scale) + self.logvar_offset)

        # Layer 1 GRU: fold W_ih[:, D:] @ g_cond into bias_ih
        D, H, C = self.in_dim, self.hidden_dim, self.cond_dim
        b.gru.weight_ih.copy_(self.gru.weight_ih[:, :D])
        b.gru.weight_hh.copy_(self.gru.weight_hh)
        b.gru.bias_ih.copy_(self.gru.bias_ih + (g_cond @ self.gru.weight_ih[:, D:].T).squeeze(0))
        b.gru.bias_hh.copy_(self.gru.bias_hh)
        for dst_cell, src_cell in zip(b.gru_upper, self.gru_upper):
            dst_cell.load_state_dict(src_cell.state_dict())

        # First Linear of head: input was [gamma * g + beta (H), xn (D), ep (C), cf (4)]
        src_l0: nn.Linear = self.head[0]
        dst_l0: nn.Linear = b.head[0]
        w_g = src_l0.weight[:, :H]
        w_x = src_l0.weight[:, H:H + D]
        w_e = src_l0.weight[:, H + D:H + D + C]
        w_cf = src_l0.weight[:, H + D + C:]
        dst_l0.weight.copy_(torch.cat((w_g * gamma, w_x, w_cf), dim=1))
        dst_l0.bias.copy_(src_l0.bias + (beta @ w_g.T).squeeze(0) + (ep @ w_e.T).squeeze(0))
        for i in range(1, len(self.head)):
            if isinstance(self.head[i], nn.Linear):
                b.head[i].load_state_dict(self.head[i].state_dict())
        return b.eval()


def is_universal_estimator(est) -> bool:
    return hasattr(est, "universal_flag") and int(est.universal_flag) == 1


def estimator_takes_params(est) -> bool:
    """True when `est` expects 3 inputs `(x, h, p)` (un-bound UniversalEstimatorGRU)."""
    return hasattr(est, "param_dim_t")


def estimator_state_dim(est) -> int:
    if hasattr(est, "state_dim_t"):
        return int(est.state_dim_t)
    return int(est.gru.weight_hh.shape[1])


def estimator_sensor_dim(est) -> int:
    if hasattr(est, "in_dim_t"):
        return int(est.in_dim_t) - ACTION_DIM
    return int(est.gru.weight_ih.shape[1]) - ACTION_DIM


def step_estimator(est, est_extras: dict, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified caller for legacy EstimatorGRU, bound BoundUniversalEstimator, and 3-input UniversalEstimatorGRU."""
    if is_universal_estimator(est):
        x = torch.cat((est_extras["univ_sensors"], est_extras["univ_actions"]), dim=1)
        if estimator_takes_params(est):
            return est(x, h, est_extras["robot_params"])
        return est(x, h)
    sdim = estimator_sensor_dim(est)
    x = torch.cat((est_extras["sensors"][:, :sdim], est_extras["actions"]), dim=1)
    return est(x, h)


def policy_features(y: torch.Tensor, max_speed, max_omega) -> torch.Tensor:
    """What the controller policy sees from the estimator: normalized velocity, log-std, slip prob. [B, 10]."""
    if isinstance(max_speed, torch.Tensor):
        scale = torch.cat((max_speed, max_speed, max_omega), dim=1)
    else:
        scale = torch.tensor([max_speed, max_speed, max_omega], device=y.device)
    return torch.cat((y[:, :3] / scale, (0.5 * y[:, 3:6]).clamp(-6.0, 2.0) / 3.0, torch.sigmoid(y[:, 6:10])), dim=1)


def export_estimator_onnx(model: nn.Module, inputs: tuple[torch.Tensor, ...], path: str | Path) -> None:
    """Export a 2-input `(x, h)` or 3-input `(x, h, p)` estimator to ONNX with dynamic batch axis.

    Uses the TorchScript ONNX exporter (`dynamo=False`) so downstream ORT dynamic int8 and 8-bit block
    quantizers receive a flat `MatMul` graph without `torch.export` function-decomposition wrappers.
    """
    in_names = ["x", "h_in", "p"] if len(inputs) == 3 else ["x", "h_in"]
    dyn_axes = {k: {0: "batch"} for k in in_names + ["y", "h_out"]}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            model, inputs, path,
            input_names=in_names, output_names=["y", "h_out"],
            dynamic_axes=dyn_axes, dynamo=False,
        )

"""RobotPy 2027 & Offline Log-Replay Runtime for Learned Swerve Odometry & Pose Estimation.

Provides pure NumPy + ONNX Runtime (and native ``estimator.bin``) drop-in replacements for:
  * ``wpimath.kinematics.SwerveDriveOdometry``  -> :class:`LearnedSwerveOdometry`
  * ``wpimath.estimator.SwerveDrivePoseEstimator`` -> :class:`LearnedSwervePoseEstimator`
  * ``phoenix6.swerve.SwerveDrivetrain``        -> :class:`CtreLearnedSwerveAdapter`

Compatible with both ``wpimath.geometry`` / ``wpimath.kinematics`` objects when RobotPy 2027 is
installed and lightweight built-in geometry types for standalone / CI / log-replay usage.
"""

from __future__ import annotations

import json
import math
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GRAVITY = 9.81
UNIV_VEL_SCALE = 5.0
UNIV_DISCREP_SCALE = 2.0
STEER_VEL_SCALE = 0.1
GYRO_SCALE = 0.25
IMU_DV_SCALE = 0.5
OUT_DIM = 10
BIN_MAGIC = b"SWEST27\x00"


def wrap_to_pi(angle_rad: float) -> float:
    return ((angle_rad + math.pi) % (2.0 * math.pi)) - math.pi


def _wrap_array(angles: np.ndarray) -> np.ndarray:
    return np.remainder(angles + math.pi, 2.0 * math.pi) - math.pi


# ---------------------------------------------------------------------------
# Lightweight RobotPy 2027 compatible geometry & kinematics types
# (Duck-type compatible with wpimath.geometry / wpimath.kinematics)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rotation2d:
    radians_val: float = 0.0

    @classmethod
    def fromDegrees(cls, degrees: float) -> Rotation2d:
        return cls(math.radians(degrees))

    @classmethod
    def fromRotations(cls, rotations: float) -> Rotation2d:
        return cls(rotations * 2.0 * math.pi)

    def radians(self) -> float:
        return self.radians_val

    def getRadians(self) -> float:
        return self.radians_val

    def degrees(self) -> float:
        return math.degrees(self.radians_val)

    def getDegrees(self) -> float:
        return math.degrees(self.radians_val)

    def cos(self) -> float:
        return math.cos(self.radians_val)

    def sin(self) -> float:
        return math.sin(self.radians_val)

    def __sub__(self, other: Rotation2d) -> Rotation2d:
        return Rotation2d(wrap_to_pi(self.radians_val - _rot_rad(other)))

    def __add__(self, other: Rotation2d) -> Rotation2d:
        return Rotation2d(wrap_to_pi(self.radians_val + _rot_rad(other)))


@dataclass(frozen=True)
class Translation2d:
    x: float = 0.0
    y: float = 0.0

    def X(self) -> float:
        return self.x

    def Y(self) -> float:
        return self.y

    def getX(self) -> float:
        return self.x

    def getY(self) -> float:
        return self.y


@dataclass(frozen=True)
class Twist2d:
    dx: float = 0.0
    dy: float = 0.0
    dtheta: float = 0.0


@dataclass(frozen=True)
class Pose2d:
    x: float = 0.0
    y: float = 0.0
    rotation_val: Rotation2d = field(default_factory=Rotation2d)

    def __init__(self, x: float | Translation2d = 0.0, y: float | Rotation2d = 0.0, rotation: Rotation2d | float | None = None):
        if isinstance(x, Translation2d) or (hasattr(x, "X") and hasattr(x, "Y")):
            tx, ty = _trans_xy(x)
            rot = y if y is not None else Rotation2d(0.0)
            object.__setattr__(self, "x", float(tx))
            object.__setattr__(self, "y", float(ty))
            object.__setattr__(self, "rotation_val", Rotation2d(_rot_rad(rot)))
        else:
            rot = rotation if rotation is not None else Rotation2d(0.0)
            object.__setattr__(self, "x", float(x))
            object.__setattr__(self, "y", float(y))
            object.__setattr__(self, "rotation_val", Rotation2d(_rot_rad(rot)))

    def X(self) -> float:
        return self.x

    def Y(self) -> float:
        return self.y

    def getX(self) -> float:
        return self.x

    def getY(self) -> float:
        return self.y

    def rotation(self) -> Rotation2d:
        return self.rotation_val

    def getRotation(self) -> Rotation2d:
        return self.rotation_val

    def translation(self) -> Translation2d:
        return Translation2d(self.x, self.y)

    def getTranslation(self) -> Translation2d:
        return Translation2d(self.x, self.y)

    def exp(self, twist: Twist2d) -> Pose2d:
        nx, ny = pose_exp_scalar(self.x, self.y, self.rotation_val.radians_val, twist.dx, twist.dy, twist.dtheta)
        return Pose2d(nx, ny, Rotation2d(wrap_to_pi(self.rotation_val.radians_val + twist.dtheta)))

    def interpolate(self, end_value: Pose2d, t: float) -> Pose2d:
        t = max(0.0, min(1.0, float(t)))
        ex, ey, eth = _pose_xyt(end_value)
        th0 = self.rotation_val.radians_val
        dth = wrap_to_pi(eth - th0)
        dx_w = ex - self.x
        dy_w = ey - self.y
        c0, s0 = math.cos(th0), math.sin(th0)
        rel_x = c0 * dx_w + s0 * dy_w
        rel_y = -s0 * dx_w + c0 * dy_w
        half_dth = 0.5 * dth
        cos_minus_one = math.cos(dth) - 1.0
        if abs(cos_minus_one) < 1e-9:
            half_tan = 1.0 - dth * dth / 12.0
        else:
            half_tan = -(half_dth * math.sin(dth)) / cos_minus_one
        twist_dx = rel_x * half_tan + rel_y * half_dth
        twist_dy = -rel_x * half_dth + rel_y * half_tan
        return self.exp(Twist2d(twist_dx * t, twist_dy * t, dth * t))


@dataclass
class SwerveModulePosition:
    distance: float = 0.0
    angle: Rotation2d = field(default_factory=Rotation2d)

    @property
    def distanceMeters(self) -> float:
        return self.distance


@dataclass
class SwerveModuleVelocity:
    velocity: float = 0.0
    angle: Rotation2d = field(default_factory=Rotation2d)

    @property
    def speed(self) -> float:
        return self.velocity


@dataclass
class ChassisVelocities:
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0


def _rot_rad(r: Any) -> float:
    if isinstance(r, (int, float, np.floating)):
        return float(r)
    if hasattr(r, "radians") and callable(r.radians):
        return float(r.radians())
    if hasattr(r, "getRadians") and callable(r.getRadians):
        return float(r.getRadians())
    raise TypeError(f"Unsupported rotation object: {type(r)}")


def _trans_xy(t: Any) -> tuple[float, float]:
    if hasattr(t, "X") and callable(t.X):
        return float(t.X()), float(t.Y())
    if hasattr(t, "getX") and callable(t.getX):
        return float(t.getX()), float(t.getY())
    return float(t[0]), float(t[1])


def _pose_xyt(p: Any) -> tuple[float, float, float]:
    if hasattr(p, "X") and callable(p.X):
        return float(p.X()), float(p.Y()), _rot_rad(p.rotation())
    if hasattr(p, "getX") and callable(p.getX):
        return float(p.getX()), float(p.getY()), _rot_rad(p.getRotation())
    return float(p[0]), float(p[1]), float(p[2])


def _mod_pos_dist_angle(mp: Any) -> tuple[float, float]:
    dist = getattr(mp, "distanceMeters", getattr(mp, "distance", 0.0))
    return float(dist), _rot_rad(mp.angle)


def _mod_vel_speed_angle(mv: Any) -> tuple[float, float]:
    vel = getattr(mv, "velocity", getattr(mv, "speedMetersPerSecond", getattr(mv, "speed", 0.0)))
    return float(vel), _rot_rad(mv.angle)


def pose_exp_scalar(x: float, y: float, th: float, dx: float, dy: float, dth: float) -> tuple[float, float]:
    """Exact scalar counterpart of ``frc_swerve.estimator.odometry.pose_exp``."""
    if abs(dth) < 1e-9:
        s = 1.0 - (dth * dth) / 6.0
        c = 0.5 * dth
    else:
        s = math.sin(dth) / dth
        c = (1.0 - math.cos(dth)) / dth
    tx = dx * s - dy * c
    ty = dx * c + dy * s
    ct, st = math.cos(th), math.sin(th)
    return x + tx * ct - ty * st, y + tx * st + ty * ct


def lever_arm_accel(gyro_rad_s: np.ndarray, alpha_rad_s2: np.ndarray, imu_offset_m: np.ndarray) -> np.ndarray:
    """``alpha x r + w x (w x r)`` in body frame [m/s^2]."""
    return np.cross(alpha_rad_s2, imu_offset_m) + np.cross(gyro_rad_s, np.cross(gyro_rad_s, imu_offset_m))


def solve_swerve_fk_xy_np(vx_m: np.ndarray, vy_m: np.ndarray, module_pos: np.ndarray) -> tuple[float, float, float]:
    """Exact NumPy counterpart of ``frc_swerve.estimator.odometry.solve_swerve_fk_xy``."""
    mx = module_pos[:, 0]
    my = module_pos[:, 1]
    x_bar = float(mx.mean())
    y_bar = float(my.mean())
    dx = mx - x_bar
    dy = my - y_bar
    r2 = max(float(np.sum(dx * dx + dy * dy)), 1e-6)
    dth = float(np.sum(dx * vy_m - dy * vx_m)) / r2
    tx = float(vx_m.mean()) + y_bar * dth
    ty = float(vy_m.mean()) - x_bar * dth
    return tx, ty, dth


# ---------------------------------------------------------------------------
# Configuration & Sensor Snapshots
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobotEstimatorConfig:
    robot_name: str
    control_dt: float
    module_positions: np.ndarray  # [4, 2] float64
    wheel_radius_m: float
    drive_ratio: float
    steer_ratio: float
    couple_ratio: float
    couple_over_ratio: float
    drive_kt: float
    steer_kt: float
    drive_force_per_amp: float
    steer_torque_per_amp: float
    wheel_normal_load_n: float
    mass_kg: float
    cg_height_m: float
    imu_offset_m: np.ndarray  # [3] float64
    bumper_length_m: float
    bumper_width_m: float
    bumper_height_m: float
    bumper_z_bottom_m: float
    robot_params_p: np.ndarray  # [16] float32
    in_dim: int = 68
    state_dim: int = 1026
    onnx_file: str = "estimator.onnx"
    onnx_int8_file: str = "estimator_int8.onnx"
    native_bin_file: str = "estimator.bin"

    @classmethod
    def from_deploy_directory(cls, deploy_dir: str | Path) -> RobotEstimatorConfig:
        p = Path(deploy_dir)
        json_path = p if p.is_file() else (p / "robot_estimator.json")
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        g = raw["geometry"]
        inr = raw["inertial"]
        dt = raw["drivetrain"]
        md = raw["model"]
        return cls(
            robot_name=str(raw["robot_name"]),
            control_dt=float(raw.get("control_dt", 0.02)),
            module_positions=np.asarray(g["module_positions_m"], dtype=np.float64),
            wheel_radius_m=float(g["wheel_radius_m"]),
            drive_ratio=float(dt["drive_ratio"]),
            steer_ratio=float(dt["steer_ratio"]),
            couple_ratio=float(dt["couple_ratio"]),
            couple_over_ratio=float(dt["couple_over_ratio"]),
            drive_kt=float(dt["drive_kt_nm_per_amp"]),
            steer_kt=float(dt["steer_kt_nm_per_amp"]),
            drive_force_per_amp=float(dt["drive_force_per_amp_n"]),
            steer_torque_per_amp=float(dt["steer_torque_per_amp_nm"]),
            wheel_normal_load_n=float(inr["wheel_normal_load_n"]),
            mass_kg=float(inr["mass_kg"]),
            cg_height_m=float(inr["cg_height_m"]),
            imu_offset_m=np.asarray(inr["imu_offset_xyz_m"], dtype=np.float64),
            bumper_length_m=float(g["bumper_length_x_m"]),
            bumper_width_m=float(g["bumper_width_y_m"]),
            bumper_height_m=float(g["bumper_height_m"]),
            bumper_z_bottom_m=float(g["bumper_z_bottom_m"]),
            robot_params_p=np.asarray(raw["robot_params_p"], dtype=np.float32),
            in_dim=int(md.get("in_dim", 68)),
            state_dim=int(md.get("state_dim", 1026)),
            onnx_file=str(md.get("onnx_file", "estimator.onnx")),
            onnx_int8_file=str(md.get("onnx_int8_file", "estimator_int8.onnx")),
            native_bin_file=str(md.get("native_bin_file", "estimator.bin")),
        )


@dataclass
class SensorSnapshot:
    """Full 20 ms tick sensor frame (supports raw coupled rotor signals or decoupled wheel signals)."""

    gyro_yaw_rad: float
    azimuth_rad: np.ndarray  # [4] rad
    drive_pos_rad: np.ndarray  # [4] rad at wheel shaft (coupled if coupled_drive_signals=True)
    drive_vel_rad_s: np.ndarray  # [4] rad/s at wheel shaft
    steer_pos_rad: np.ndarray  # [4] unwrapped rad at azimuth
    steer_vel_rad_s: np.ndarray  # [4] rad/s at azimuth
    gyro_rad_s: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    gravity_b: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0], dtype=np.float64))
    accel_imu_m_s2: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, GRAVITY], dtype=np.float64))
    alpha_b_rad_s2: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    accel_is_imu_frame: bool = False
    v_bus_v: float = 12.4
    imu_dv_center_m_s: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    imu_peak_center_m_s2: float = 0.0
    drive_current_a: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    steer_current_a: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    coupled_drive_signals: bool = True


@dataclass
class ModuleCommandSnapshot:
    """Commanded linear module velocity vectors ``(vx, vy)`` [m/s] and optional normalized feedforward."""

    cmd_vx_m_s: np.ndarray  # [4] m/s along robot +X
    cmd_vy_m_s: np.ndarray  # [4] m/s along robot +Y
    ff_norm: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))

    @classmethod
    def from_module_states(cls, states: list[Any]) -> ModuleCommandSnapshot:
        vx = np.empty(4, dtype=np.float64)
        vy = np.empty(4, dtype=np.float64)
        for i in range(4):
            spd, ang = _mod_vel_speed_angle(states[i])
            vx[i] = spd * math.cos(ang)
            vy[i] = spd * math.sin(ang)
        return cls(cmd_vx_m_s=vx, cmd_vy_m_s=vy)


# ---------------------------------------------------------------------------
# Feature Canonicalizer
# ---------------------------------------------------------------------------


class SwerveFeatureCanonicalizer:
    """Exact port of ``canonicalize_sensors`` + lever-arm compensation + action packing into ``float32[68]``."""

    def __init__(self, config: RobotEstimatorConfig):
        self.config = config
        self._x_buf = np.zeros(config.in_dim, dtype=np.float32)

    def pack(
        self,
        *,
        azimuth_rad: np.ndarray,
        az_dpos_rate: np.ndarray,
        steer_vel: np.ndarray,
        steer_dpos_rate: np.ndarray,
        drive_vel: np.ndarray,
        drive_dpos_rate: np.ndarray,
        gyro_rad_s: np.ndarray,
        gravity_b: np.ndarray,
        accel_center_m_s2: np.ndarray,
        v_bus_v: float,
        imu_dv_center_m_s: np.ndarray,
        imu_peak_center_m_s2: float,
        drive_current_a: np.ndarray,
        steer_current_a: np.ndarray,
        cmd_vx_m_s: np.ndarray | None = None,
        cmd_vy_m_s: np.ndarray | None = None,
        ff_norm: np.ndarray | None = None,
        coupled_drive: bool = True,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        cfg = self.config
        x = out if out is not None else self._x_buf

        az = np.asarray(azimuth_rad, dtype=np.float32)
        sin_az = np.sin(az)
        cos_az = np.cos(az)

        wheel_r = np.float32(cfg.wheel_radius_m)
        cr = np.float32(cfg.couple_over_ratio if coupled_drive else 0.0)
        s_vel = np.asarray(steer_vel, dtype=np.float32)
        s_dpos = np.asarray(steer_dpos_rate, dtype=np.float32)
        d_vel = np.asarray(drive_vel, dtype=np.float32)
        d_dpos = np.asarray(drive_dpos_rate, dtype=np.float32)
        az_dpos = np.asarray(az_dpos_rate, dtype=np.float32)

        v_w_inst = (d_vel - cr * s_vel) * wheel_r
        v_w_avg = (d_dpos - cr * s_dpos) * wheel_r

        vx_m = v_w_avg * cos_az
        vy_m = v_w_avg * sin_az

        mp = cfg.module_positions.astype(np.float32)
        mx, my = mp[:, 0], mp[:, 1]
        x_bar = np.mean(mx)
        y_bar = np.mean(my)
        dx = mx - x_bar
        dy = my - y_bar
        r2 = np.maximum(np.sum(dx * dx + dy * dy), np.float32(1e-6))
        omega_fk = np.sum(dx * vy_m - dy * vx_m) / r2
        vx_odo = np.mean(vx_m) + y_bar * omega_fk
        vy_odo = np.mean(vy_m) - x_bar * omega_fk

        gyro = np.asarray(gyro_rad_s, dtype=np.float32)
        w_z = gyro[2]
        v_ix = (vx_m + w_z * my - vx_odo) / np.float32(UNIV_DISCREP_SCALE)
        v_iy = (vy_m - w_z * mx - vy_odo) / np.float32(UNIV_DISCREP_SCALE)

        w_load = np.float32(max(cfg.wheel_normal_load_n, 20.0))
        r_clamp = np.float32(max(cfg.wheel_radius_m, 0.02))
        f_drive = (np.asarray(drive_current_a, dtype=np.float32) * np.float32(cfg.drive_force_per_amp)) / w_load
        t_steer = (
            (np.asarray(steer_current_a, dtype=np.float32) * np.float32(cfg.steer_torque_per_amp))
            / (w_load * r_clamp)
            * np.float32(0.2)
        )

        x[0:4] = sin_az
        x[4:8] = cos_az
        x[8:12] = az_dpos * np.float32(STEER_VEL_SCALE)
        x[12:16] = s_vel * np.float32(STEER_VEL_SCALE)
        x[16:20] = v_w_inst / np.float32(UNIV_VEL_SCALE)
        x[20:24] = v_w_avg / np.float32(UNIV_VEL_SCALE)
        x[24] = vx_odo / np.float32(UNIV_VEL_SCALE)
        x[25] = vy_odo / np.float32(UNIV_VEL_SCALE)
        x[26] = (omega_fk - w_z) * np.float32(GYRO_SCALE)
        x[27:31] = v_ix
        x[31:35] = v_iy
        x[35:38] = gyro * np.float32(GYRO_SCALE)
        x[38:41] = np.asarray(gravity_b, dtype=np.float32)
        x[41:44] = np.asarray(accel_center_m_s2, dtype=np.float32) / np.float32(GRAVITY)
        x[44] = np.float32((v_bus_v - 12.0) / 2.0)
        x[45:47] = np.asarray(imu_dv_center_m_s, dtype=np.float32) / np.float32(IMU_DV_SCALE)
        x[47] = np.float32(imu_peak_center_m_s2 / 20.0)
        x[48:52] = f_drive
        x[52:56] = t_steer

        if cmd_vx_m_s is not None and cmd_vy_m_s is not None:
            x[56:60] = np.asarray(cmd_vx_m_s, dtype=np.float32) / np.float32(UNIV_VEL_SCALE)
            x[60:64] = np.asarray(cmd_vy_m_s, dtype=np.float32) / np.float32(UNIV_VEL_SCALE)
        else:
            x[56:60] = vx_m / np.float32(UNIV_VEL_SCALE)
            x[60:64] = vy_m / np.float32(UNIV_VEL_SCALE)

        if ff_norm is not None:
            x[64:68] = np.asarray(ff_norm, dtype=np.float32)
        else:
            x[64:68] = 0.0
        return x


# ---------------------------------------------------------------------------
# Inference Backends (ONNX Runtime + Pure-NumPy estimator.bin)
# ---------------------------------------------------------------------------


class EstimatorBackend:
    """Abstract inference backend executing one 20 ms GRU tick."""

    in_dim: int
    state_dim: int

    def step(self, x: np.ndarray, h_in: np.ndarray, p: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class OnnxEstimatorBackend(EstimatorBackend):
    """ONNX Runtime backend supporting bound 2-input ``(x, h_in)`` and universal 3-input ``(x, h_in, p)`` models."""

    def __init__(self, onnx_path: str | Path, num_threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        self.takes_params = len(inputs) == 3
        self.in_dim = int(inputs[0].shape[1])
        self.state_dim = int(inputs[1].shape[1])
        self._x2d = np.zeros((1, self.in_dim), dtype=np.float32)
        self._h2d = np.zeros((1, self.state_dim), dtype=np.float32)
        self._p2d = np.zeros((1, int(inputs[2].shape[1])), dtype=np.float32) if self.takes_params else None

    def step(self, x: np.ndarray, h_in: np.ndarray, p: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._x2d[0, :] = x
        self._h2d[0, :] = h_in
        if self.takes_params:
            if p is None:
                raise ValueError("3-input ONNX model requires robot parameter vector p [16]")
            assert self._p2d is not None
            self._p2d[0, :] = p
            y, h_out = self.session.run(None, {"x": self._x2d, "h_in": self._h2d, "p": self._p2d})
        else:
            y, h_out = self.session.run(None, {"x": self._x2d, "h_in": self._h2d})
        return y[0].astype(np.float32, copy=False), h_out[0].astype(np.float32, copy=False)


class NativeNumpyEstimatorBackend(EstimatorBackend):
    """Zero-dependency NumPy backend loading ``estimator.bin`` directly."""

    def __init__(self, bin_path: str | Path):
        data = Path(bin_path).read_bytes()
        if data[:8] != BIN_MAGIC:
            raise ValueError(f"Invalid magic header in {bin_path}")
        off = 8
        (
            version,
            self.model_kind,
            self.in_dim,
            self.hidden_dim,
            self.num_layers,
            self.state_dim,
            _param_dim,
            _cond_dim,
            _gru_cond_dim,
            use_cf_i,
            num_head,
            self.dt,
            self.cf_alpha,
            self.cf_thresh,
        ) = struct.unpack_from("<11I3f", data, off)
        if version != 1:
            raise ValueError(f"Unsupported estimator.bin version: {version}")
        off += struct.calcsize("<11I3f")
        self.use_cf = bool(use_cf_i)

        def read_f32(count: int) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(data, dtype="<f4", count=count, offset=off).astype(np.float32, copy=True)
            off += 4 * count
            return arr

        self.in_mean = read_f32(self.in_dim)
        self.in_std = read_f32(self.in_dim)
        self.out_scale = read_f32(3)
        self.total_logvar_offset = read_f32(3)

        if self.model_kind == 2:
            self.wheel_r, self.max_wheel_vel, self.couple_over_ratio = struct.unpack_from("<3f", data, off)
            off += 12
            self.fk_pinv = read_f32(24).reshape(3, 8)
        else:
            self.fk_pinv = None

        self.cells: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        H = self.hidden_dim
        for _ in range(self.num_layers):
            c_in, c_h = struct.unpack_from("<2I", data, off)
            off += 8
            w_ih = read_f32(3 * c_h * c_in).reshape(3 * c_h, c_in)
            w_hh = read_f32(3 * c_h * c_h).reshape(3 * c_h, c_h)
            b_ih = read_f32(3 * c_h)
            b_hh = read_f32(3 * c_h)
            self.cells.append((w_ih, w_hh, b_ih, b_hh))
            assert c_h == H

        self.head: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(num_head):
            l_in, l_out = struct.unpack_from("<2I", data, off)
            off += 8
            w = read_f32(l_out * l_in).reshape(l_out, l_in)
            b = read_f32(l_out)
            self.head.append((w, b))

    @staticmethod
    def _sigmoid(v: np.ndarray | np.float32) -> np.ndarray | np.float32:
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-v))

    def step(self, x: np.ndarray, h_in: np.ndarray, p: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        _ = p
        x32 = np.asarray(x, dtype=np.float32)
        h32 = np.asarray(h_in, dtype=np.float32)
        xn = (x32 - self.in_mean) / self.in_std
        odo = np.array(
            [x32[24] * UNIV_VEL_SCALE, x32[25] * UNIV_VEL_SCALE, x32[37] / GYRO_SCALE],
            dtype=np.float32,
        )

        H, L = self.hidden_dim, self.num_layers
        g = xn
        hs: list[np.ndarray] = []
        for idx, (w_ih, w_hh, b_ih, b_hh) in enumerate(self.cells):
            hp = h32[idx * H : (idx + 1) * H]
            gi = w_ih @ g + b_ih
            gh = w_hh @ hp + b_hh
            r = self._sigmoid(gi[:H] + gh[:H])
            z_gate = self._sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
            n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
            g = (np.float32(1.0) - z_gate) * n + z_gate * hp
            hs.append(g)

        if self.use_cf:
            v_cf_prev = h32[L * H : L * H + 2]
            dv = x32[45:47] * np.float32(IMU_DV_SCALE)
            w = x32[37] / np.float32(GYRO_SCALE)
            rot = np.array([-w * v_cf_prev[1], w * v_cf_prev[0]], dtype=np.float32) * np.float32(self.dt)
            v_pred = v_cf_prev + dv - rot
            resid = odo[:2] - v_pred
            resid_norm = float(np.hypot(resid[0], resid[1]))
            alpha = np.float32(0.98 if resid_norm > self.cf_thresh else self.cf_alpha)
            v_cf = v_pred + (np.float32(1.0) - alpha) * resid
            base = np.array([v_cf[0], v_cf[1], odo[2]], dtype=np.float32)
            head_in = np.concatenate((g, xn, v_cf * np.float32(0.5), resid * np.float32(0.5)))
            h_out = np.concatenate(hs + [v_cf])
        else:
            base = odo
            head_in = np.concatenate((g, xn))
            h_out = np.concatenate(hs)

        act = head_in
        for idx, (w, b) in enumerate(self.head):
            act = w @ act + b
            if idx < len(self.head) - 1:
                act = np.where(act >= 0.0, act, np.expm1(act)).astype(np.float32)
        z = act

        vel = base + z[:3] * self.out_scale
        if self.use_cf:
            gate = self._sigmoid(z[OUT_DIM])
            vel[0] = gate * vel[0] + (np.float32(1.0) - gate) * odo[0]
            vel[1] = gate * vel[1] + (np.float32(1.0) - gate) * odo[1]
        logvar = np.clip(z[3:6] + self.total_logvar_offset, np.float32(-12.0), np.float32(4.0))
        y = np.concatenate((vel, logvar, z[6:OUT_DIM])).astype(np.float32, copy=False)
        return y, h_out.astype(np.float32, copy=False)


def load_default_backend(deploy_dir: str | Path, prefer_onnx: bool = True, int8: bool = False) -> EstimatorBackend:
    p = Path(deploy_dir)
    cfg = RobotEstimatorConfig.from_deploy_directory(p)
    onnx_name = cfg.onnx_int8_file if int8 else cfg.onnx_file
    onnx_path = p / onnx_name
    bin_path = p / cfg.native_bin_file
    if prefer_onnx and onnx_path.exists():
        try:
            return OnnxEstimatorBackend(onnx_path)
        except ImportError:
            pass
    if bin_path.exists():
        return NativeNumpyEstimatorBackend(bin_path)
    if onnx_path.exists():
        return OnnxEstimatorBackend(onnx_path)
    raise FileNotFoundError(f"No estimator model found in {p}")


# ---------------------------------------------------------------------------
# Drop-in #1: LearnedSwerveOdometry
# ---------------------------------------------------------------------------


class LearnedSwerveOdometry:
    """Drop-in replacement for RobotPy 2027 ``wpimath.kinematics.SwerveDriveOdometry``."""

    def __init__(
        self,
        kinematics: Any,
        gyroAngle: Any,
        modulePositions: list[Any],
        initialPose: Any = None,
        *,
        config: RobotEstimatorConfig | None = None,
        backend: EstimatorBackend | None = None,
        deploy_dir: str | Path | None = None,
        use_int8: bool = False,
    ):
        self._kinematics = kinematics
        if config is None:
            if deploy_dir is None:
                raise ValueError("Provide either deploy_dir or (config, backend)")
            config = RobotEstimatorConfig.from_deploy_directory(deploy_dir)
        if backend is None:
            if deploy_dir is None:
                raise ValueError("Provide either deploy_dir or backend")
            backend = load_default_backend(deploy_dir, prefer_onnx=True, int8=use_int8)

        self.config = config
        self.backend = backend
        self.canonicalizer = SwerveFeatureCanonicalizer(config)

        init_pose = initialPose if initialPose is not None else Pose2d()
        px, py, pth = _pose_xyt(init_pose)
        self._pose = Pose2d(px, py, Rotation2d(pth))
        yaw0 = _rot_rad(gyroAngle)
        self._gyro_offset = wrap_to_pi(pth - yaw0)
        self._prev_yaw = pth

        self._h = np.zeros(self.backend.state_dim, dtype=np.float32)
        self._last_y = np.zeros(OUT_DIM, dtype=np.float32)
        self._last_x = np.zeros(self.config.in_dim, dtype=np.float32)

        # Finite-difference state for both WPILib 2-arg mode and raw mode
        self._prev_dist_m = np.zeros(4, dtype=np.float64)
        self._prev_az = np.zeros(4, dtype=np.float64)
        self._prev_drive_pos = np.zeros(4, dtype=np.float64)
        self._prev_steer_pos = np.zeros(4, dtype=np.float64)
        self._dpos_valid = False
        if modulePositions is not None and len(modulePositions) == 4:
            for i in range(4):
                d, a = _mod_pos_dist_angle(modulePositions[i])
                self._prev_dist_m[i] = d
                self._prev_az[i] = a

        # Optional fluent auxiliary inputs for progressive migration from SwerveDriveOdometry
        self._aux_gyro: np.ndarray | None = None
        self._aux_gravity: np.ndarray | None = None
        self._aux_accel_center: np.ndarray | None = None
        self._aux_imu_dv: np.ndarray | None = None
        self._aux_imu_peak: float = 0.0
        self._aux_v_bus: float = 12.4
        self._aux_drive_cur: np.ndarray | None = None
        self._aux_steer_cur: np.ndarray | None = None
        self._aux_cmd: ModuleCommandSnapshot | None = None
        self._aux_inst_mod_vel: list[Any] | None = None

    # ---- Fluent progressive sensor enrichment ----
    def set_imu_readings(
        self,
        gyro_rad_s: np.ndarray | list[float],
        accel_m_s2: np.ndarray | list[float],
        gravity_b: np.ndarray | list[float] = (0.0, 0.0, -1.0),
        imu_dv_m_s: np.ndarray | list[float] = (0.0, 0.0),
        imu_peak_m_s2: float = 0.0,
        alpha_rad_s2: np.ndarray | list[float] | None = None,
        accel_is_imu_frame: bool = False,
    ) -> LearnedSwerveOdometry:
        g = np.asarray(gyro_rad_s, dtype=np.float64)
        acc = np.asarray(accel_m_s2, dtype=np.float64)
        if accel_is_imu_frame:
            alp = np.asarray(alpha_rad_s2, dtype=np.float64) if alpha_rad_s2 is not None else np.zeros(3)
            acc = acc - lever_arm_accel(g, alp, self.config.imu_offset_m)
        self._aux_gyro = g
        self._aux_accel_center = acc
        self._aux_gravity = np.asarray(gravity_b, dtype=np.float64)
        self._aux_imu_dv = np.asarray(imu_dv_m_s, dtype=np.float64)
        self._aux_imu_peak = float(imu_peak_m_s2)
        return self

    def set_motor_currents(
        self,
        drive_current_a: np.ndarray | list[float],
        steer_current_a: np.ndarray | list[float],
        v_bus_v: float = 12.4,
    ) -> LearnedSwerveOdometry:
        self._aux_drive_cur = np.asarray(drive_current_a, dtype=np.float64)
        self._aux_steer_cur = np.asarray(steer_current_a, dtype=np.float64)
        self._aux_v_bus = float(v_bus_v)
        return self

    def set_commanded_velocities(
        self,
        module_states_or_cmd: list[Any] | ModuleCommandSnapshot,
    ) -> LearnedSwerveOdometry:
        if isinstance(module_states_or_cmd, ModuleCommandSnapshot):
            self._aux_cmd = module_states_or_cmd
        else:
            self._aux_cmd = ModuleCommandSnapshot.from_module_states(module_states_or_cmd)
        return self

    def set_instantaneous_module_velocities(self, module_velocities: list[Any]) -> LearnedSwerveOdometry:
        self._aux_inst_mod_vel = module_velocities
        return self

    # ---- Exact WPILib SwerveDriveOdometry methods ----
    def resetPosition(self, gyroAngle: Any, modulePositions: list[Any], pose: Any) -> None:
        px, py, pth = _pose_xyt(pose)
        self._pose = Pose2d(px, py, Rotation2d(pth))
        yaw = _rot_rad(gyroAngle)
        self._gyro_offset = wrap_to_pi(pth - yaw)
        self._prev_yaw = pth
        for i in range(4):
            d, a = _mod_pos_dist_angle(modulePositions[i])
            self._prev_dist_m[i] = d
            self._prev_az[i] = a
        self._h.fill(0.0)
        self._dpos_valid = False

    def resetPose(self, pose: Any) -> None:
        px, py, pth = _pose_xyt(pose)
        raw_yaw = wrap_to_pi(self._prev_yaw - self._gyro_offset)
        self._gyro_offset = wrap_to_pi(pth - raw_yaw)
        self._prev_yaw = pth
        self._pose = Pose2d(px, py, Rotation2d(pth))
        self._h.fill(0.0)

    def resetTranslation(self, translation: Any) -> None:
        tx, ty = _trans_xy(translation)
        self._pose = Pose2d(tx, ty, self._pose.rotation())

    def resetRotation(self, rotation: Any) -> None:
        pth = _rot_rad(rotation)
        raw_yaw = wrap_to_pi(self._prev_yaw - self._gyro_offset)
        self._gyro_offset = wrap_to_pi(pth - raw_yaw)
        self._prev_yaw = pth
        self._pose = Pose2d(self._pose.X(), self._pose.Y(), Rotation2d(pth))

    def getPose(self) -> Pose2d:
        return self._pose

    def getPoseMeters(self) -> Pose2d:
        return self._pose

    def update(self, gyroAngle: Any, modulePositions: list[Any], dt: float | None = None) -> Pose2d:
        step_dt = float(dt if dt is not None and dt > 1e-6 else self.config.control_dt)
        yaw = wrap_to_pi(_rot_rad(gyroAngle) + self._gyro_offset)
        dth = wrap_to_pi(yaw - self._prev_yaw)

        az = np.empty(4, dtype=np.float64)
        dist = np.empty(4, dtype=np.float64)
        for i in range(4):
            dist[i], az[i] = _mod_pos_dist_angle(modulePositions[i])

        d_az = _wrap_array(az - self._prev_az) / step_dt
        v_avg_lin = (dist - self._prev_dist_m) / step_dt
        self._prev_dist_m[:] = dist
        self._prev_az[:] = az

        wheel_r = max(self.config.wheel_radius_m, 1e-4)
        drive_dpos_uncoupled = v_avg_lin / wheel_r
        if self._aux_inst_mod_vel is not None:
            v_inst_lin = np.array([_mod_vel_speed_angle(mv)[0] for mv in self._aux_inst_mod_vel], dtype=np.float64)
            drive_vel_uncoupled = v_inst_lin / wheel_r
        else:
            drive_vel_uncoupled = drive_dpos_uncoupled

        gyro = self._aux_gyro if self._aux_gyro is not None else np.array([0.0, 0.0, dth / step_dt], dtype=np.float64)
        gravity = self._aux_gravity if self._aux_gravity is not None else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        accel_c = self._aux_accel_center if self._aux_accel_center is not None else np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        imu_dv = self._aux_imu_dv if self._aux_imu_dv is not None else np.zeros(2, dtype=np.float64)
        drive_cur = self._aux_drive_cur if self._aux_drive_cur is not None else np.zeros(4, dtype=np.float64)
        steer_cur = self._aux_steer_cur if self._aux_steer_cur is not None else np.zeros(4, dtype=np.float64)

        cmd_vx = self._aux_cmd.cmd_vx_m_s if self._aux_cmd is not None else None
        cmd_vy = self._aux_cmd.cmd_vy_m_s if self._aux_cmd is not None else None
        ff = self._aux_cmd.ff_norm if self._aux_cmd is not None else None

        x = self.canonicalizer.pack(
            azimuth_rad=az,
            az_dpos_rate=d_az,
            steer_vel=d_az,
            steer_dpos_rate=d_az,
            drive_vel=drive_vel_uncoupled,
            drive_dpos_rate=drive_dpos_uncoupled,
            gyro_rad_s=gyro,
            gravity_b=gravity,
            accel_center_m_s2=accel_c,
            v_bus_v=self._aux_v_bus,
            imu_dv_center_m_s=imu_dv,
            imu_peak_center_m_s2=self._aux_imu_peak,
            drive_current_a=drive_cur,
            steer_current_a=steer_cur,
            cmd_vx_m_s=cmd_vx,
            cmd_vy_m_s=cmd_vy,
            ff_norm=ff,
            coupled_drive=False,
        )
        self._step_network_and_pose(x, yaw, dth, step_dt)
        # Clear transient per-tick IMU impulse accumulators
        self._aux_imu_dv = None
        self._aux_imu_peak = 0.0
        return self._pose

    def update_rich(
        self,
        sensors: SensorSnapshot,
        commands: ModuleCommandSnapshot | None = None,
        dt: float | None = None,
    ) -> Pose2d:
        """Full-fidelity 50 Hz update matching Isaac Lab's ``_get_observations`` + ``step_estimator``."""
        step_dt = float(dt if dt is not None and dt > 1e-6 else self.config.control_dt)
        az = np.asarray(sensors.azimuth_rad, dtype=np.float64)
        d_pos = np.asarray(sensors.drive_pos_rad, dtype=np.float64)
        d_vel = np.asarray(sensors.drive_vel_rad_s, dtype=np.float64)
        s_pos = np.asarray(sensors.steer_pos_rad, dtype=np.float64)
        s_vel = np.asarray(sensors.steer_vel_rad_s, dtype=np.float64)

        if self._dpos_valid:
            drive_dpos = (d_pos - self._prev_drive_pos) / step_dt
            steer_dpos = (s_pos - self._prev_steer_pos) / step_dt
            az_dpos = _wrap_array(az - self._prev_az) / step_dt
        else:
            drive_dpos = d_vel
            steer_dpos = s_vel
            az_dpos = s_vel

        self._prev_drive_pos[:] = d_pos
        self._prev_steer_pos[:] = s_pos
        self._prev_az[:] = az
        self._dpos_valid = True

        gyro = np.asarray(sensors.gyro_rad_s, dtype=np.float64)
        accel_c = np.asarray(sensors.accel_imu_m_s2, dtype=np.float64)
        if sensors.accel_is_imu_frame:
            accel_c = accel_c - lever_arm_accel(
                gyro, np.asarray(sensors.alpha_b_rad_s2, dtype=np.float64), self.config.imu_offset_m
            )

        yaw = wrap_to_pi(float(sensors.gyro_yaw_rad) + self._gyro_offset)
        dth = wrap_to_pi(yaw - self._prev_yaw)

        x = self.canonicalizer.pack(
            azimuth_rad=az,
            az_dpos_rate=az_dpos,
            steer_vel=s_vel,
            steer_dpos_rate=steer_dpos,
            drive_vel=d_vel,
            drive_dpos_rate=drive_dpos,
            gyro_rad_s=gyro,
            gravity_b=sensors.gravity_b,
            accel_center_m_s2=accel_c,
            v_bus_v=sensors.v_bus_v,
            imu_dv_center_m_s=sensors.imu_dv_center_m_s,
            imu_peak_center_m_s2=sensors.imu_peak_center_m_s2,
            drive_current_a=sensors.drive_current_a,
            steer_current_a=sensors.steer_current_a,
            cmd_vx_m_s=commands.cmd_vx_m_s if commands is not None else None,
            cmd_vy_m_s=commands.cmd_vy_m_s if commands is not None else None,
            ff_norm=commands.ff_norm if commands is not None else None,
            coupled_drive=sensors.coupled_drive_signals,
        )
        self._step_network_and_pose(x, yaw, dth, step_dt)
        return self._pose

    def _step_network_and_pose(self, x: np.ndarray, yaw: float, dth: float, step_dt: float) -> None:
        self._last_x[:] = x
        y, self._h = self.backend.step(x, self._h, self.config.robot_params_p)
        self._last_y[:] = y
        vx = float(y[0])
        vy = float(y[1])
        nx, ny = pose_exp_scalar(self._pose.X(), self._pose.Y(), self._prev_yaw, vx * step_dt, vy * step_dt, dth)
        self._pose = Pose2d(nx, ny, Rotation2d(yaw))
        self._prev_yaw = yaw

    # ---- Rich learned state outputs ----
    def getEstimatedVelocities(self) -> ChassisVelocities:
        return ChassisVelocities(float(self._last_y[0]), float(self._last_y[1]), float(self._last_y[2]))

    def getVelocityStdDevs(self) -> np.ndarray:
        return np.exp(0.5 * self._last_y[3:6].astype(np.float64))

    def getVelocityLogVars(self) -> np.ndarray:
        return self._last_y[3:6].copy()

    def getModuleSlipProbabilities(self) -> np.ndarray:
        logits = self._last_y[6:10].astype(np.float64)
        return 1.0 / (1.0 + np.exp(-logits))

    def isModuleSlipping(self, module_index: int, threshold: float = 0.5) -> bool:
        logit = float(self._last_y[6 + module_index])
        prob = 1.0 / (1.0 + math.exp(-logit))
        return prob > threshold

    @property
    def last_canonical_input(self) -> np.ndarray:
        return self._last_x.copy()

    @property
    def last_raw_output(self) -> np.ndarray:
        return self._last_y.copy()


# ---------------------------------------------------------------------------
# Drop-in #2: LearnedSwervePoseEstimator (Dynamic-Covariance Latency-Compensated Vision Fusion)
# ---------------------------------------------------------------------------


@dataclass
class _HistoryRecord:
    timestamp: float
    est_pose: Pose2d
    p_xx: float
    p_xy: float
    p_yy: float
    p_tt: float
    # Body-frame twist & velocity stds over (prev_timestamp -> timestamp) for exact replay
    dx_body: float
    dy_body: float
    dtheta: float
    sigma_vx: float
    sigma_vy: float
    sigma_omega: float
    mean_slip: float
    dt: float


class LearnedSwervePoseEstimator:
    """Drop-in replacement for RobotPy 2027 ``wpimath.estimator.SwerveDrivePoseEstimator``.

    Replaces static wheel odometry standard deviations with the GRU's calibrated per-tick
    velocity uncertainty ``sigma = exp(0.5 * logvar)`` and slip probability, rotated into field
    coordinates and propagated across a 1.5 s latency-compensated pose/covariance ring buffer.
    """

    BUFFER_DURATION_S = 1.5

    def __init__(
        self,
        kinematics: Any,
        gyroAngle: Any,
        modulePositions: list[Any],
        initialPose: Any,
        stateStdDevs: tuple[float, float, float] | list[float] | None = None,
        visionMeasurementStdDevs: tuple[float, float, float] | list[float] | None = None,
        *,
        config: RobotEstimatorConfig | None = None,
        backend: EstimatorBackend | None = None,
        deploy_dir: str | Path | None = None,
        use_int8: bool = False,
        slip_correlation_time_s: float = 1.5,
    ):
        self.odometry = LearnedSwerveOdometry(
            kinematics,
            gyroAngle,
            modulePositions,
            initialPose,
            config=config,
            backend=backend,
            deploy_dir=deploy_dir,
            use_int8=use_int8,
        )
        self._tau_corr = float(slip_correlation_time_s)
        # Baseline process variance floor (small numerical regularization)
        if stateStdDevs is not None:
            sx, sy, st = float(stateStdDevs[0]), float(stateStdDevs[1]), float(stateStdDevs[2])
            self._q_xy_floor = min(1e-6, (sx * 0.02) ** 2)
            self._q_th_floor = min(1e-7, (st * 0.02) ** 2)
        else:
            self._q_xy_floor = 1e-7
            self._q_th_floor = 1e-8

        if visionMeasurementStdDevs is not None:
            self._vis_std = np.array(
                [float(visionMeasurementStdDevs[0]), float(visionMeasurementStdDevs[1]), float(visionMeasurementStdDevs[2])],
                dtype=np.float64,
            )
        else:
            self._vis_std = np.array([0.5, 0.5, math.radians(30.0)], dtype=np.float64)

        px, py, pth = _pose_xyt(initialPose)
        self._est_pose = Pose2d(px, py, Rotation2d(pth))
        self._p_xx = 1e-4
        self._p_xy = 0.0
        self._p_yy = 1e-4
        self._p_tt = 1e-5
        self._last_time: float | None = None
        self._history: deque[_HistoryRecord] = deque()

    def setVisionMeasurementStdDevs(self, visionMeasurementStdDevs: tuple[float, float, float] | list[float]) -> None:
        self._vis_std = np.array(
            [float(visionMeasurementStdDevs[0]), float(visionMeasurementStdDevs[1]), float(visionMeasurementStdDevs[2])],
            dtype=np.float64,
        )

    def resetPosition(self, gyroAngle: Any, modulePositions: list[Any], pose: Any) -> None:
        self.odometry.resetPosition(gyroAngle, modulePositions, pose)
        px, py, pth = _pose_xyt(pose)
        self._est_pose = Pose2d(px, py, Rotation2d(pth))
        self._p_xx, self._p_xy, self._p_yy, self._p_tt = 1e-4, 0.0, 1e-4, 1e-5
        self._last_time = None
        self._history.clear()

    def resetPose(self, pose: Any) -> None:
        self.odometry.resetPose(pose)
        px, py, pth = _pose_xyt(pose)
        self._est_pose = Pose2d(px, py, Rotation2d(pth))
        self._p_xx, self._p_xy, self._p_yy, self._p_tt = 1e-4, 0.0, 1e-4, 1e-5
        self._last_time = None
        self._history.clear()

    def resetTranslation(self, translation: Any) -> None:
        self.odometry.resetTranslation(translation)
        tx, ty = _trans_xy(translation)
        self._est_pose = Pose2d(tx, ty, self._est_pose.rotation())
        self._p_xx, self._p_xy, self._p_yy = 1e-4, 0.0, 1e-4
        self._history.clear()

    def resetRotation(self, rotation: Any) -> None:
        self.odometry.resetRotation(rotation)
        pth = _rot_rad(rotation)
        self._est_pose = Pose2d(self._est_pose.X(), self._est_pose.Y(), Rotation2d(pth))
        self._p_tt = 1e-5
        self._history.clear()

    def getEstimatedPosition(self) -> Pose2d:
        return self._est_pose

    def getPoseErrorCovariance(self) -> np.ndarray:
        return np.array(
            [
                [self._p_xx, self._p_xy, 0.0],
                [self._p_xy, self._p_yy, 0.0],
                [0.0, 0.0, self._p_tt],
            ],
            dtype=np.float64,
        )

    def sampleAt(self, timestampSeconds: float) -> Pose2d | None:
        if not self._history:
            return None
        t = float(timestampSeconds)
        if t < self._history[0].timestamp:
            return None
        if t >= self._history[-1].timestamp:
            return self._history[-1].est_pose
        for i in range(len(self._history) - 1):
            a = self._history[i]
            b = self._history[i + 1]
            if a.timestamp <= t <= b.timestamp:
                span = b.timestamp - a.timestamp
                frac = 0.0 if span <= 1e-9 else (t - a.timestamp) / span
                return a.est_pose.interpolate(b.est_pose, frac)
        return self._history[-1].est_pose

    def update(self, gyroAngle: Any, modulePositions: list[Any]) -> Pose2d:
        now = time.monotonic() if self._last_time is None else (self._last_time + self.odometry.config.control_dt)
        return self.updateWithTime(now, gyroAngle, modulePositions)

    def updateWithTime(self, currentTimeSeconds: float, gyroAngle: Any, modulePositions: list[Any]) -> Pose2d:
        t = float(currentTimeSeconds)
        dt = self.odometry.config.control_dt if self._last_time is None else max(t - self._last_time, 1e-5)
        if self._last_time is None:
            self._history.append(
                _HistoryRecord(t - dt, self._est_pose, self._p_xx, self._p_xy, self._p_yy, self._p_tt, 0.0, 0.0, 0.0, 0.02, 0.02, 0.01, 0.0, 0.0)
            )
        prev_odom_yaw = self.odometry.getPose().rotation().radians()
        self.odometry.update(gyroAngle, modulePositions, dt=dt)
        new_odom_yaw = self.odometry.getPose().rotation().radians()
        dth = wrap_to_pi(new_odom_yaw - prev_odom_yaw)
        vel = self.odometry.getEstimatedVelocities()
        sig = self.odometry.getVelocityStdDevs()
        mean_slip = float(np.mean(self.odometry.getModuleSlipProbabilities()))
        self._propagate_step(t, dt, vel.vx * dt, vel.vy * dt, dth, float(sig[0]), float(sig[1]), float(sig[2]), mean_slip)
        return self._est_pose

    def update_rich_with_time(
        self,
        currentTimeSeconds: float,
        sensors: SensorSnapshot,
        commands: ModuleCommandSnapshot | None = None,
    ) -> Pose2d:
        t = float(currentTimeSeconds)
        dt = self.odometry.config.control_dt if self._last_time is None else max(t - self._last_time, 1e-5)
        if self._last_time is None:
            self._history.append(
                _HistoryRecord(t - dt, self._est_pose, self._p_xx, self._p_xy, self._p_yy, self._p_tt, 0.0, 0.0, 0.0, 0.02, 0.02, 0.01, 0.0, 0.0)
            )
        prev_odom_yaw = self.odometry.getPose().rotation().radians()
        self.odometry.update_rich(sensors, commands, dt=dt)
        new_odom_yaw = self.odometry.getPose().rotation().radians()
        dth = wrap_to_pi(new_odom_yaw - prev_odom_yaw)
        vel = self.odometry.getEstimatedVelocities()
        sig = self.odometry.getVelocityStdDevs()
        mean_slip = float(np.mean(self.odometry.getModuleSlipProbabilities()))
        self._propagate_step(t, dt, vel.vx * dt, vel.vy * dt, dth, float(sig[0]), float(sig[1]), float(sig[2]), mean_slip)
        return self._est_pose

    def _step_q_field(
        self, yaw: float, dt: float, sig_vx: float, sig_vy: float, sig_w: float, mean_slip: float
    ) -> tuple[float, float, float, float]:
        corr_time = dt + 2.0 * self._tau_corr * mean_slip
        factor = corr_time * dt
        qx = factor * (sig_vx * sig_vx) + self._q_xy_floor
        qy = factor * (sig_vy * sig_vy) + self._q_xy_floor
        qt = factor * (sig_w * sig_w) + self._q_th_floor
        c, s = math.cos(yaw), math.sin(yaw)
        q_xx = c * c * qx + s * s * qy
        q_xy = c * s * (qx - qy)
        q_yy = s * s * qx + c * c * qy
        return q_xx, q_xy, q_yy, qt

    def _propagate_step(
        self,
        t: float,
        dt: float,
        dx_b: float,
        dy_b: float,
        dth: float,
        sig_vx: float,
        sig_vy: float,
        sig_w: float,
        mean_slip: float,
    ) -> None:
        th = self._est_pose.rotation().radians()
        q_xx, q_xy, q_yy, qt = self._step_q_field(th, dt, sig_vx, sig_vy, sig_w, mean_slip)
        nx, ny = pose_exp_scalar(self._est_pose.X(), self._est_pose.Y(), th, dx_b, dy_b, dth)
        self._est_pose = Pose2d(nx, ny, Rotation2d(wrap_to_pi(th + dth)))
        self._p_xx += q_xx
        self._p_xy += q_xy
        self._p_yy += q_yy
        self._p_tt += qt
        self._last_time = t

        self._history.append(
            _HistoryRecord(
                timestamp=t,
                est_pose=self._est_pose,
                p_xx=self._p_xx,
                p_xy=self._p_xy,
                p_yy=self._p_yy,
                p_tt=self._p_tt,
                dx_body=dx_b,
                dy_body=dy_b,
                dtheta=dth,
                sigma_vx=sig_vx,
                sigma_vy=sig_vy,
                sigma_omega=sig_w,
                mean_slip=mean_slip,
                dt=dt,
            )
        )
        cutoff = t - self.BUFFER_DURATION_S
        while len(self._history) > 2 and self._history[0].timestamp < cutoff:
            self._history.popleft()

    def addVisionMeasurement(
        self,
        visionRobotPoseMeters: Any,
        timestampSeconds: float,
        visionMeasurementStdDevs: tuple[float, float, float] | list[float] | None = None,
    ) -> None:
        if not self._history:
            return
        t_vis = float(timestampSeconds)
        if t_vis < self._history[0].timestamp - 1e-9:
            return

        stds = visionMeasurementStdDevs if visionMeasurementStdDevs is not None else self._vis_std
        rx = max(float(stds[0]) ** 2, 1e-8)
        ry = max(float(stds[1]) ** 2, 1e-8)
        rt = max(float(stds[2]) ** 2, 1e-8)
        vx_vis, vy_vis, vth_vis = _pose_xyt(visionRobotPoseMeters)

        records = list(self._history)
        if t_vis >= records[-1].timestamp:
            idx_after = len(records)
            pose_at = records[-1].est_pose
            p_xx, p_xy, p_yy, p_tt = records[-1].p_xx, records[-1].p_xy, records[-1].p_yy, records[-1].p_tt
            split_record: _HistoryRecord | None = None
        else:
            idx_after = len(records) - 1
            for i in range(len(records) - 1):
                if records[i].timestamp <= t_vis <= records[i + 1].timestamp:
                    idx_after = i + 1
                    break
            a = records[idx_after - 1]
            b = records[idx_after]
            span = b.timestamp - a.timestamp
            frac = 0.0 if span <= 1e-9 else (t_vis - a.timestamp) / span
            pose_at = a.est_pose.interpolate(b.est_pose, frac)
            p_xx = (1.0 - frac) * a.p_xx + frac * b.p_xx
            p_xy = (1.0 - frac) * a.p_xy + frac * b.p_xy
            p_yy = (1.0 - frac) * a.p_yy + frac * b.p_yy
            p_tt = (1.0 - frac) * a.p_tt + frac * b.p_tt
            rem = 1.0 - frac
            split_record = _HistoryRecord(
                timestamp=b.timestamp,
                est_pose=b.est_pose,
                p_xx=b.p_xx,
                p_xy=b.p_xy,
                p_yy=b.p_yy,
                p_tt=b.p_tt,
                dx_body=b.dx_body * rem,
                dy_body=b.dy_body * rem,
                dtheta=b.dtheta * rem,
                sigma_vx=b.sigma_vx,
                sigma_vy=b.sigma_vy,
                sigma_omega=b.sigma_omega,
                mean_slip=b.mean_slip,
                dt=b.dt * rem,
            )

        # 2x2 XY Kalman update + 1D heading Kalman update at t_vis
        dx = vx_vis - pose_at.X()
        dy = vy_vis - pose_at.Y()
        dth = wrap_to_pi(vth_vis - pose_at.rotation().radians())

        s00 = p_xx + rx
        s01 = p_xy
        s11 = p_yy + ry
        det = max(s00 * s11 - s01 * s01, 1e-12)
        inv00 = s11 / det
        inv01 = -s01 / det
        inv11 = s00 / det

        k00 = p_xx * inv00 + p_xy * inv01
        k01 = p_xx * inv01 + p_xy * inv11
        k10 = p_xy * inv00 + p_yy * inv01
        k11 = p_xy * inv01 + p_yy * inv11

        upd_x = pose_at.X() + k00 * dx + k01 * dy
        upd_y = pose_at.Y() + k10 * dx + k11 * dy
        p_xx_new = max((1.0 - k00) * p_xx - k01 * p_xy, 1e-9)
        p_xy_a = (1.0 - k00) * p_xy - k01 * p_yy
        p_xy_b = -k10 * p_xx + (1.0 - k11) * p_xy
        p_xy_new = 0.5 * (p_xy_a + p_xy_b)
        p_yy_new = max(-k10 * p_xy + (1.0 - k11) * p_yy, 1e-9)

        kt = p_tt / (p_tt + rt)
        upd_th = wrap_to_pi(pose_at.rotation().radians() + kt * dth)
        p_tt_new = max((1.0 - kt) * p_tt, 1e-9)

        cur_pose = Pose2d(upd_x, upd_y, Rotation2d(upd_th))
        cur_pxx, cur_pxy, cur_pyy, cur_ptt = p_xx_new, p_xy_new, p_yy_new, p_tt_new

        if idx_after == len(records):
            records[-1].est_pose = cur_pose
            records[-1].p_xx = cur_pxx
            records[-1].p_xy = cur_pxy
            records[-1].p_yy = cur_pyy
            records[-1].p_tt = cur_ptt
        else:
            # Replay remainder of split interval + all subsequent ticks up to t_latest
            first_step = split_record
            assert first_step is not None
            th = cur_pose.rotation().radians()
            q_xx, q_xy, q_yy, qt = self._step_q_field(
                th, first_step.dt, first_step.sigma_vx, first_step.sigma_vy, first_step.sigma_omega, first_step.mean_slip
            )
            nx, ny = pose_exp_scalar(
                cur_pose.X(), cur_pose.Y(), th, first_step.dx_body, first_step.dy_body, first_step.dtheta
            )
            cur_pose = Pose2d(nx, ny, Rotation2d(wrap_to_pi(th + first_step.dtheta)))
            cur_pxx += q_xx
            cur_pxy += q_xy
            cur_pyy += q_yy
            cur_ptt += qt
            records[idx_after].est_pose = cur_pose
            records[idx_after].p_xx = cur_pxx
            records[idx_after].p_xy = cur_pxy
            records[idx_after].p_yy = cur_pyy
            records[idx_after].p_tt = cur_ptt

            for j in range(idx_after + 1, len(records)):
                rec = records[j]
                th = cur_pose.rotation().radians()
                q_xx, q_xy, q_yy, qt = self._step_q_field(
                    th, rec.dt, rec.sigma_vx, rec.sigma_vy, rec.sigma_omega, rec.mean_slip
                )
                nx, ny = pose_exp_scalar(cur_pose.X(), cur_pose.Y(), th, rec.dx_body, rec.dy_body, rec.dtheta)
                cur_pose = Pose2d(nx, ny, Rotation2d(wrap_to_pi(th + rec.dtheta)))
                cur_pxx += q_xx
                cur_pxy += q_xy
                cur_pyy += q_yy
                cur_ptt += qt
                rec.est_pose = cur_pose
                rec.p_xx = cur_pxx
                rec.p_xy = cur_pxy
                rec.p_yy = cur_pyy
                rec.p_tt = cur_ptt

        self._history = deque(records)
        self._est_pose = cur_pose
        self._p_xx, self._p_xy, self._p_yy, self._p_tt = cur_pxx, cur_pxy, cur_pyy, cur_ptt

    # ---- Delegated learned state getters ----
    def getEstimatedVelocities(self) -> ChassisVelocities:
        return self.odometry.getEstimatedVelocities()

    def getVelocityStdDevs(self) -> np.ndarray:
        return self.odometry.getVelocityStdDevs()

    def getModuleSlipProbabilities(self) -> np.ndarray:
        return self.odometry.getModuleSlipProbabilities()

    def isModuleSlipping(self, module_index: int) -> bool:
        return self.odometry.isModuleSlipping(module_index)


# ---------------------------------------------------------------------------
# Drop-in #3: CtreLearnedSwerveAdapter (Phoenix 6 RobotPy / Offline Hoot Log Replay)
# ---------------------------------------------------------------------------


class ImuHighRateIntegrator:
    """1 kHz Pigeon 2 linear acceleration integrator with off-center IMU lever-arm compensation."""

    def __init__(self, imu_offset_m: np.ndarray):
        self.imu_offset_m = np.asarray(imu_offset_m, dtype=np.float64)
        self._prev_w = np.zeros(3, dtype=np.float64)
        self._alpha_lp = np.zeros(3, dtype=np.float64)
        self._has_prev = False
        self._dv = np.zeros(2, dtype=np.float64)
        self._peak = 0.0

    def push_pigeon_sample(
        self,
        accel_g: np.ndarray | list[float],
        gravity_vec_g: np.ndarray | list[float],
        gyro_deg_s: np.ndarray | list[float],
        dt_s: float = 0.001,
    ) -> None:
        """Ingest one 1 kHz Pigeon 2 sample (``AccelerationX/Y/Z`` [g], ``GravityVectorX/Y/Z`` [g], ``AngularVelocity`` [deg/s])."""
        w = np.asarray(gyro_deg_s, dtype=np.float64) * (math.pi / 180.0)
        lin_imu = (np.asarray(accel_g, dtype=np.float64) - np.asarray(gravity_vec_g, dtype=np.float64)) * GRAVITY
        self.push_body_linear_accel(lin_imu, w, dt_s=dt_s)

    def push_body_linear_accel(self, lin_accel_imu_m_s2: np.ndarray, gyro_rad_s: np.ndarray, dt_s: float = 0.001) -> None:
        dt = max(float(dt_s), 1e-5)
        w = np.asarray(gyro_rad_s, dtype=np.float64)
        if self._has_prev:
            alpha = (w - self._prev_w) / dt
            self._alpha_lp += 0.2 * (alpha - self._alpha_lp)
        self._prev_w[:] = w
        self._has_prev = True
        a_center = np.asarray(lin_accel_imu_m_s2, dtype=np.float64) - lever_arm_accel(w, self._alpha_lp, self.imu_offset_m)
        self._dv += a_center[:2] * dt
        self._peak = max(self._peak, float(np.hypot(a_center[0], a_center[1])))

    def drain(self) -> tuple[np.ndarray, float, np.ndarray]:
        dv = self._dv.copy()
        pk = self._peak
        alp = self._alpha_lp.copy()
        self._dv.fill(0.0)
        self._peak = 0.0
        return dv, pk, alp

    def reset(self) -> None:
        self._prev_w.fill(0.0)
        self._alpha_lp.fill(0.0)
        self._has_prev = False
        self._dv.fill(0.0)
        self._peak = 0.0


class CtreLearnedSwerveAdapter:
    """Phoenix 6 ``SwerveDrivetrain`` adapter for RobotPy 2027 and offline Hoot replay."""

    def __init__(self, deploy_dir: str | Path, initial_pose: Any = None, use_int8: bool = False):
        cfg = RobotEstimatorConfig.from_deploy_directory(deploy_dir)
        backend = load_default_backend(deploy_dir, prefer_onnx=True, int8=use_int8)
        init_p = initial_pose if initial_pose is not None else Pose2d()
        zero_mods = [SwerveModulePosition(0.0, Rotation2d(0.0)) for _ in range(4)]
        self.estimator = LearnedSwervePoseEstimator(
            None,
            init_p.rotation() if hasattr(init_p, "rotation") else Rotation2d(0.0),
            zero_mods,
            init_p,
            config=cfg,
            backend=backend,
        )
        self.imu_integrator = ImuHighRateIntegrator(cfg.imu_offset_m)

    @property
    def config(self) -> RobotEstimatorConfig:
        return self.estimator.odometry.config

    @staticmethod
    def configure_signal_frequencies(drivetrain: Any, can_fd: bool = True) -> None:
        """Configure Pigeon 2 (1 kHz accel, 250 Hz gyro) and TalonFX/CANcoder (250 Hz) status signals."""
        odom_hz = 250.0 if can_fd else 100.0
        imu_hz = 1000.0 if can_fd else 200.0
        pigeon = drivetrain.get_pigeon2()
        for sig in (pigeon.get_acceleration_x(), pigeon.get_acceleration_y(), pigeon.get_acceleration_z()):
            sig.set_update_frequency(imu_hz)
        for sig in (
            pigeon.get_yaw(),
            pigeon.get_angular_velocity_x_device(),
            pigeon.get_angular_velocity_y_device(),
            pigeon.get_angular_velocity_z_device(),
            pigeon.get_gravity_vector_x(),
            pigeon.get_gravity_vector_y(),
            pigeon.get_gravity_vector_z(),
        ):
            sig.set_update_frequency(odom_hz)
        for i in range(4):
            mod = drivetrain.get_module(i)
            dm = mod.get_drive_motor()
            sm = mod.get_steer_motor()
            cc = mod.get_encoder()
            for sig in (dm.get_position(), dm.get_velocity(), dm.get_torque_current(), dm.get_supply_voltage()):
                sig.set_update_frequency(odom_hz)
            for sig in (sm.get_position(), sm.get_velocity(), sm.get_torque_current()):
                sig.set_update_frequency(odom_hz)
            for sig in (cc.get_position(), cc.get_velocity()):
                sig.set_update_frequency(odom_hz)

    def update_from_ctre_signals(
        self,
        timestamp_s: float,
        *,
        pigeon_yaw_deg: float,
        pigeon_gyro_deg_s: list[float] | np.ndarray,
        pigeon_gravity_vec_g: list[float] | np.ndarray,
        pigeon_accel_g: list[float] | np.ndarray,
        drive_rotor_rot: list[float] | np.ndarray,
        drive_rotor_rps: list[float] | np.ndarray,
        steer_rotor_rot: list[float] | np.ndarray,
        steer_rotor_rps: list[float] | np.ndarray,
        cancoder_rot: list[float] | np.ndarray,
        drive_torque_current_a: list[float] | np.ndarray,
        steer_torque_current_a: list[float] | np.ndarray,
        supply_voltage_v: float,
        target_module_states: list[Any] | None = None,
    ) -> Pose2d:
        """Convert raw CTRE Phoenix 6 hardware units into canonical SI signals and step the estimator."""
        cfg = self.config
        two_pi = 2.0 * math.pi
        yaw_rad = math.radians(pigeon_yaw_deg)
        gyro_rad_s = np.asarray(pigeon_gyro_deg_s, dtype=np.float64) * (math.pi / 180.0)
        # Pigeon 2 GravityVector is +1g upright; canonical projected_gravity_b is -1 upright
        g_vec = -np.asarray(pigeon_gravity_vec_g, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 1e-3:
            g_vec = g_vec / g_norm
        else:
            g_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        accel_imu_m_s2 = np.asarray(pigeon_accel_g, dtype=np.float64) * GRAVITY
        imu_dv, imu_peak, alpha_lp = self.imu_integrator.drain()

        az = _wrap_array(np.asarray(cancoder_rot, dtype=np.float64) * two_pi)
        drive_pos = np.asarray(drive_rotor_rot, dtype=np.float64) * two_pi / cfg.drive_ratio
        drive_vel = np.asarray(drive_rotor_rps, dtype=np.float64) * two_pi / cfg.drive_ratio
        steer_pos = np.asarray(steer_rotor_rot, dtype=np.float64) * two_pi / cfg.steer_ratio
        steer_vel = np.asarray(steer_rotor_rps, dtype=np.float64) * two_pi / cfg.steer_ratio

        snap = SensorSnapshot(
            gyro_yaw_rad=yaw_rad,
            azimuth_rad=az,
            drive_pos_rad=drive_pos,
            drive_vel_rad_s=drive_vel,
            steer_pos_rad=steer_pos,
            steer_vel_rad_s=steer_vel,
            gyro_rad_s=gyro_rad_s,
            gravity_b=g_vec,
            accel_imu_m_s2=accel_imu_m_s2,
            alpha_b_rad_s2=alpha_lp,
            accel_is_imu_frame=True,
            v_bus_v=float(supply_voltage_v),
            imu_dv_center_m_s=imu_dv,
            imu_peak_center_m_s2=imu_peak,
            drive_current_a=np.asarray(drive_torque_current_a, dtype=np.float64),
            steer_current_a=np.asarray(steer_torque_current_a, dtype=np.float64),
            coupled_drive_signals=True,
        )
        cmds = ModuleCommandSnapshot.from_module_states(target_module_states) if target_module_states is not None else None
        return self.estimator.update_rich_with_time(timestamp_s, snap, cmds)

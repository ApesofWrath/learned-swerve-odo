"""Export robot-bound WPILib 2027 + CTRE Phoenix 6 deployment bundles.

Takes a trained ``UniversalEstimatorGRU`` (or ``BoundUniversalEstimator`` / ``EstimatorGRU``)
directory and a :class:`frc_swerve.robot.spec.RobotSpec` (from a named preset, YAML, or
Phoenix Tuner X ``TunerConstants.java``), folds static robot conditioning ``p`` analytically
into a zero-overhead 2-input :class:`BoundUniversalEstimator`, and writes:

  * ``estimator.onnx``        - fp32 2-input ONNX graph ``(x [1,68], h_in [1,S]) -> (y [1,10], h_out [1,S])``
  * ``estimator_int8.onnx``   - dynamic per-channel int8 ONNX graph for CPU / SystemCore ARM64
  * ``estimator_fp16.onnx``   - optional fp16 ONNX graph
  * ``estimator.bin``         - compact little-endian float32 weight file for zero-JNI ``NativeFloatEstimatorBackend``
  * ``robot_estimator.json``  - complete ``RobotSpec`` + motor ``Kt`` + physical scales + model metadata
  * ``golden_io.json``        - deterministic multi-tick golden sensor/action/output/pose vectors for parity verification
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import yaml

from ..estimator.model import (
    ACTION_DIM,
    BoundUniversalEstimator,
    EstimatorGRU,
    UniversalEstimatorGRU,
    canonicalize_sensors,
    export_estimator_onnx,
)
from ..estimator.odometry import pose_exp
from ..estimator.quantize import HalfWrapper, to_matmul
from ..robot.drivetrain import MotorSpec
from ..robot.spec import ROBOT_PARAM_NAMES, RobotSpec

GRAVITY = 9.81
BIN_MAGIC = b"SWEST27\x00"
BIN_VERSION = 1


def load_estimator_checkpoint(estimator_dir: str | Path) -> tuple[torch.nn.Module, dict]:
    """Load an ``UniversalEstimatorGRU``, ``BoundUniversalEstimator``, or legacy ``EstimatorGRU`` from disk."""
    src = Path(estimator_dir)
    meta = yaml.safe_load((src / "meta.yaml").read_text(encoding="utf-8"))
    sd = torch.load(src / "estimator_state_dict.pt", map_location="cpu", weights_only=True)
    arch = meta.get("arch", "legacy")
    in_dim = int(meta.get("in_dim", 68 if arch == "universal" else 53))
    hidden_dim = int(meta["hidden_dim"])
    num_layers = int(meta.get("num_layers", 2 if arch == "universal" else 1))
    use_cf = meta.get("base", "imu_cf") == "imu_cf"
    dt = float(meta.get("control_dt", 0.02))
    cf_alpha = float(meta.get("cf_alpha", 0.6))
    cf_thresh = float(meta.get("cf_slip_threshold", 0.4))

    # Infer head hidden dims directly from state_dict so arbitrary head architectures load cleanly
    head_linears = sorted(
        [(int(k.split(".")[1]), v.shape[0]) for k, v in sd.items() if k.startswith("head.") and k.endswith(".weight")],
        key=lambda pair: pair[0],
    )
    head_dims = tuple(out_f for _, out_f in head_linears[:-1])

    if arch == "universal":
        if "total_logvar_offset" in sd or int(meta.get("param_dim", 16)) == 0:
            model = BoundUniversalEstimator(
                in_dim=in_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                head_dims=head_dims or (256, 128),
                dt=dt,
                cf_alpha=cf_alpha,
                cf_thresh=cf_thresh,
                use_cf=use_cf,
            )
            model.load_state_dict(sd)
            return model.eval(), meta

        model = UniversalEstimatorGRU(
            hidden_dim=hidden_dim,
            head_dims=head_dims or (256, 128),
            cond_dim=int(meta.get("cond_dim", 64)),
            gru_cond_dim=int(meta.get("gru_cond_dim", 32)),
            base=meta.get("base", "imu_cf"),
            dt=dt,
            cf_alpha=cf_alpha,
            cf_slip_threshold=cf_thresh,
            num_layers=num_layers,
            sensor_dim=in_dim - ACTION_DIM,
            param_dim=int(meta.get("param_dim", 16)),
        )
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or (set(missing) - {"logvar_offset"}):
            raise RuntimeError(f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}")
        return model.eval(), meta

    g = meta.get("geo")
    if g is None:
        sp = RobotSpec.from_legacy_cfg()
        g = {
            "module_pos": sp.module_pos,
            "wheel_r": sp.wheel_radius,
            "max_wheel_vel": 129.8,
            "couple_over_ratio": sp.couple_over_ratio,
        }
    model = EstimatorGRU(
        torch.as_tensor(g["module_pos"], dtype=torch.float32),
        float(g["wheel_r"]),
        float(g["max_wheel_vel"]),
        float(g["couple_over_ratio"]),
        hidden_dim=hidden_dim,
        head_dims=head_dims or (128, 64),
        base=meta.get("base", "imu_cf"),
        dt=dt,
        cf_alpha=cf_alpha,
        cf_slip_threshold=cf_thresh,
        num_layers=num_layers,
        sensor_dim=in_dim - ACTION_DIM,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or (set(missing) - {"logvar_offset"}):
        raise RuntimeError(f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}")
    return model.eval(), meta


def write_native_binary(model: BoundUniversalEstimator | EstimatorGRU, out_path: Path) -> Path:
    """Serialize a 2-input ``BoundUniversalEstimator`` (or ``EstimatorGRU``) to little-endian ``estimator.bin``."""
    is_bound_univ = isinstance(model, BoundUniversalEstimator)
    model_kind = 0 if is_bound_univ else 2
    head_linears = [layer for layer in model.head if isinstance(layer, torch.nn.Linear)]
    cells = [model.gru] + list(model.gru_upper)

    if is_bound_univ:
        total_logvar_offset = model.total_logvar_offset.detach().cpu().float()
    else:
        total_logvar_offset = (2.0 * torch.log(model.out_scale) + model.logvar_offset).detach().cpu().float()

    def _f32_bytes(t: torch.Tensor) -> bytes:
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
        return arr.tobytes()

    chunks: list[bytes] = [
        BIN_MAGIC,
        struct.pack(
            "<11I3f",
            BIN_VERSION,
            model_kind,
            int(model.in_dim),
            int(model.hidden_dim),
            int(model.num_layers),
            int(model.state_dim),
            0,  # param_dim (bound 2-input)
            0,  # cond_dim
            0,  # gru_cond_dim
            1 if model.use_cf else 0,
            len(head_linears),
            float(model.dt),
            float(model.cf_alpha),
            float(model.cf_thresh),
        ),
        _f32_bytes(model.in_mean),
        _f32_bytes(model.in_std),
        _f32_bytes(model.out_scale),
        _f32_bytes(total_logvar_offset),
    ]

    if not is_bound_univ:
        chunks.append(struct.pack("<3f", float(model.wheel_r), float(model.max_wheel_vel), float(model.couple_over_ratio)))
        chunks.append(_f32_bytes(model.fk_pinv.reshape(-1)))

    for cell in cells:
        w_ih = cell.weight_ih
        w_hh = cell.weight_hh
        chunks.append(struct.pack("<2I", int(w_ih.shape[1]), int(w_hh.shape[1])))
        chunks.append(_f32_bytes(w_ih.reshape(-1)))
        chunks.append(_f32_bytes(w_hh.reshape(-1)))
        chunks.append(_f32_bytes(cell.bias_ih.reshape(-1)))
        chunks.append(_f32_bytes(cell.bias_hh.reshape(-1)))

    for lin in head_linears:
        chunks.append(struct.pack("<2I", int(lin.in_features), int(lin.out_features)))
        chunks.append(_f32_bytes(lin.weight.reshape(-1)))
        chunks.append(_f32_bytes(lin.bias.reshape(-1)))

    out_path.write_bytes(b"".join(chunks))
    return out_path


def build_robot_estimator_config_dict(spec: RobotSpec, model: torch.nn.Module, meta: dict) -> dict:
    """Build the canonical ``robot_estimator.json`` dictionary consumed by Java and RobotPy runtimes."""
    dm = MotorSpec.get(spec.drive_motor)
    sm = MotorSpec.get(spec.steer_motor)
    wheel_r = float(spec.wheel_radius)
    couple_over_ratio = float(spec.couple_over_ratio)
    drive_force_per_amp = float(dm.kt * spec.drive_ratio / max(wheel_r, 0.02))
    steer_torque_per_amp = float(sm.kt * spec.steer_ratio)
    wheel_normal_load = float(max(spec.mass * GRAVITY / 4.0, 20.0))
    p_vec = [float(v) for v in spec.to_param_tensor().tolist()]

    return {
        "schema_version": 1,
        "robot_name": spec.name,
        "control_dt": float(getattr(model, "dt", meta.get("control_dt", 0.02))),
        "model": {
            "arch": "bound_universal" if isinstance(model, BoundUniversalEstimator) else meta.get("arch", "universal"),
            "in_dim": int(model.in_dim),
            "sensor_dim": int(model.in_dim) - ACTION_DIM,
            "action_dim": ACTION_DIM,
            "state_dim": int(model.state_dim),
            "hidden_dim": int(model.hidden_dim),
            "num_layers": int(model.num_layers),
            "out_dim": 10,
            "use_cf": bool(model.use_cf),
            "onnx_file": "estimator.onnx",
            "onnx_int8_file": "estimator_int8.onnx",
            "native_bin_file": "estimator.bin",
            "source_checkpoint": meta.get("source_checkpoint", ""),
        },
        "geometry": {
            "module_positions_m": [[float(x), float(y)] for x, y in spec.module_pos],
            "steer_zero_offset_rad": [float(v) for v in spec.steer_zero_offset],
            "wheel_radius_m": wheel_r,
            "wheel_width_m": float(spec.wheel_width),
            "frame_length_x_m": float(spec.frame_length_x),
            "frame_width_y_m": float(spec.frame_width_y),
            "bumper_thickness_m": float(spec.bumper_thickness),
            "bumper_length_x_m": float(spec.bumper_length_x),
            "bumper_width_y_m": float(spec.bumper_width_y),
            "bumper_height_m": float(spec.bumper_height),
            "bumper_z_bottom_m": float(spec.bumper_z_bottom),
        },
        "inertial": {
            "mass_kg": float(spec.mass),
            "com_xyz_m": [float(v) for v in spec.com_xyz],
            "cg_height_m": float(spec.com_xyz[2]),
            "imu_offset_xyz_m": [float(v) for v in spec.imu_xyz],
            "wheel_normal_load_n": wheel_normal_load,
        },
        "drivetrain": {
            "drive_motor": spec.drive_motor,
            "drive_kt_nm_per_amp": float(dm.kt),
            "drive_free_speed_rad_per_s": float(dm.free_speed_rad_s),
            "drive_ratio": float(spec.drive_ratio),
            "couple_ratio": float(spec.couple_ratio),
            "couple_over_ratio": couple_over_ratio,
            "drive_stator_limit_a": float(spec.drive_stator_limit),
            "drive_supply_limit_a": float(spec.drive_supply_limit),
            "drive_force_per_amp_n": drive_force_per_amp,
            "steer_motor": spec.steer_motor,
            "steer_kt_nm_per_amp": float(sm.kt),
            "steer_ratio": float(spec.steer_ratio),
            "steer_stator_limit_a": float(spec.steer_stator_limit),
            "steer_supply_limit_a": float(spec.steer_supply_limit),
            "steer_torque_per_amp_nm": steer_torque_per_amp,
        },
        "robot_params_p": p_vec,
        "robot_param_names": list(ROBOT_PARAM_NAMES),
        "robot_spec": spec.to_dict(),
    }


@torch.no_grad()
def generate_golden_trajectory(
    bound_model: BoundUniversalEstimator,
    spec: RobotSpec,
    ticks: int = 200,
    seed: int = 2027,
) -> dict:
    """Synthesize a realistic 200-tick swerve trajectory (including off-center IMU lever arm,
    module coupling, currents, and a mid-trajectory slip/bump impulse) with exact PyTorch outputs."""
    rng = np.random.default_rng(seed)
    dt = float(bound_model.dt)
    dm = MotorSpec.get(spec.drive_motor)
    sm = MotorSpec.get(spec.steer_motor)
    wheel_r = float(spec.wheel_radius)
    cr = float(spec.couple_over_ratio)
    f_per_amp = float(dm.kt * spec.drive_ratio / max(wheel_r, 0.02))
    t_per_amp = float(sm.kt * spec.steer_ratio)
    w_load = float(max(spec.mass * GRAVITY / 4.0, 20.0))
    mp = torch.tensor(spec.module_pos, dtype=torch.float32)  # [4, 2]
    r_imu = np.array(spec.imu_xyz, dtype=np.float64)

    # Smooth figure-8 + spin trajectory with a lateral bump/slip event around ticks 90..115
    raw_ticks: list[dict] = []
    golden_x: list[list[float]] = []
    golden_y: list[list[float]] = []
    golden_poses: list[list[float]] = []

    h = torch.zeros(1, bound_model.state_dim, dtype=torch.float32)
    px = torch.tensor([1.5], dtype=torch.float64)
    py = torch.tensor([2.25], dtype=torch.float64)
    yaw = 0.25
    drive_pos = np.zeros(4, dtype=np.float64)
    steer_pos = np.zeros(4, dtype=np.float64)
    prev_drive_pos = np.zeros(4, dtype=np.float64)
    prev_steer_pos = np.zeros(4, dtype=np.float64)
    prev_az = np.zeros(4, dtype=np.float64)
    prev_w_sub = np.zeros(3, dtype=np.float64)
    alpha_lp = np.zeros(3, dtype=np.float64)
    prev_vx, prev_vy = 0.0, 0.0

    for t_idx in range(ticks):
        t = t_idx * dt
        # Commanded chassis velocities
        cmd_vx = 2.6 * math.sin(1.4 * t) + 0.6 * math.cos(3.1 * t)
        cmd_vy = 1.8 * math.cos(1.9 * t) - 0.4 * math.sin(2.7 * t)
        cmd_wz = 1.7 * math.sin(1.1 * t + 0.3)

        # Simulated true chassis motion (with a lateral defender/bump slip impulse at ticks 90..115)
        bump_active = 90 <= t_idx <= 115
        slip_vx = -1.25 * math.sin((t_idx - 90) * math.pi / 26.0) if bump_active else 0.0
        slip_vy = 1.65 * math.sin((t_idx - 90) * math.pi / 26.0) if bump_active else 0.0
        true_vx = cmd_vx + slip_vx
        true_vy = cmd_vy + slip_vy
        true_wz = cmd_wz + (0.25 if bump_active else 0.0)

        ax_true = (true_vx - prev_vx) / dt
        ay_true = (true_vy - prev_vy) / dt
        prev_vx, prev_vy = true_vx, true_vy

        # Module kinematic velocities & commands
        mx = np.array([p[0] for p in spec.module_pos], dtype=np.float64)
        my = np.array([p[1] for p in spec.module_pos], dtype=np.float64)
        cmd_mvx = cmd_vx - cmd_wz * my
        cmd_mvy = cmd_vy + cmd_wz * mx
        # During bump, wheels spin closer to command (wheel slip!)
        wheel_mvx = 0.8 * cmd_mvx + 0.2 * (true_vx - true_wz * my) if bump_active else (true_vx - true_wz * my)
        wheel_mvy = 0.8 * cmd_mvy + 0.2 * (true_vy + true_wz * mx) if bump_active else (true_vy + true_wz * mx)

        az = np.arctan2(wheel_mvy, wheel_mvx)
        v_wheel_lin = np.hypot(wheel_mvx, wheel_mvy)
        if t_idx == 0:
            prev_az = az.copy()
            steer_pos = az.copy()
            prev_steer_pos = steer_pos.copy()

        d_az = (az - prev_az + math.pi) % (2.0 * math.pi) - math.pi
        steer_vel = d_az / dt + rng.normal(0.0, 0.03, size=4)
        steer_pos = steer_pos + d_az
        # Coupled drive velocity & position at wheel-equivalent shaft (rotor / drive_ratio)
        drive_vel = v_wheel_lin / wheel_r + cr * steer_vel + rng.normal(0.0, 0.05, size=4)
        drive_pos = drive_pos + (v_wheel_lin / wheel_r + cr * (d_az / dt)) * dt

        if t_idx == 0:
            drive_dpos = drive_vel.copy()
            steer_dpos = steer_vel.copy()
            az_dpos = steer_vel.copy()
        else:
            drive_dpos = (drive_pos - prev_drive_pos) / dt
            steer_dpos = (steer_pos - prev_steer_pos) / dt
            az_dpos = d_az / dt

        prev_drive_pos = drive_pos.copy()
        prev_steer_pos = steer_pos.copy()
        prev_az = az.copy()

        # Simulate 20 x 1 kHz IMU substeps with off-center IMU lever-arm kinematics
        imu_substeps: list[dict] = []
        imu_dv = np.zeros(2, dtype=np.float64)
        imu_peak = 0.0
        sub_dt = dt / 20.0
        for s_idx in range(20):
            w_sub = np.array([0.04 * math.sin(7.0 * t + 0.1 * s_idx), -0.03 * math.cos(5.0 * t), true_wz], dtype=np.float64)
            # True alpha at substep
            alpha_sub = (w_sub - prev_w_sub) / sub_dt if (t_idx > 0 or s_idx > 0) else np.zeros(3, dtype=np.float64)
            alpha_lp = alpha_lp + 0.2 * (alpha_sub - alpha_lp)
            prev_w_sub = w_sub.copy()
            # Body acceleration at robot center (coriolis w x v included in body accel)
            a_lin_center = np.array([ax_true - true_wz * true_vy, ay_true + true_wz * true_vx, 0.0], dtype=np.float64)
            a_lever = np.cross(alpha_lp, r_imu) + np.cross(w_sub, np.cross(w_sub, r_imu))
            a_lin_imu = a_lin_center + a_lever

            # Reconstruct center linear accel using the exact controller EMA (they cancel identically here)
            a_rec = a_lin_imu - a_lever
            imu_dv += a_rec[:2] * sub_dt
            imu_peak = max(imu_peak, float(np.hypot(a_rec[0], a_rec[1])))
            imu_substeps.append({
                "lin_accel_imu": [float(v) for v in a_lin_imu],
                "gyro_rad_s": [float(v) for v in w_sub],
            })

        gyro = prev_w_sub.copy()
        tilt_x = 0.015 * math.sin(2.0 * t)
        tilt_y = -0.012 * math.cos(2.3 * t)
        tilt_z = -math.sqrt(max(0.0, 1.0 - tilt_x**2 - tilt_y**2))
        gravity = np.array([tilt_x, tilt_y, tilt_z], dtype=np.float64)
        a_lever_end = np.cross(alpha_lp, r_imu) + np.cross(gyro, np.cross(gyro, r_imu))
        accel_raw_imu = np.array([ax_true - true_wz * true_vy, ay_true + true_wz * true_vx, 0.0]) - gravity * GRAVITY + a_lever_end
        accel_center = accel_raw_imu - a_lever_end

        v_bus = 12.4 - 0.35 * abs(math.sin(1.7 * t)) - (0.6 if bump_active else 0.0)
        drive_cur = np.clip((cmd_mvx * np.cos(az) + cmd_mvy * np.sin(az)) * 14.0 + (35.0 if bump_active else 0.0), -80.0, 80.0)
        steer_cur = np.clip(steer_vel * 2.5, -35.0, 35.0)
        ff = np.zeros(4, dtype=np.float64)

        # Canonicalize via exact PyTorch reference
        sens_t = canonicalize_sensors(
            azimuth=torch.tensor(az[None, :], dtype=torch.float32),
            az_dpos_rate=torch.tensor(az_dpos[None, :], dtype=torch.float32),
            steer_vel=torch.tensor(steer_vel[None, :], dtype=torch.float32),
            steer_dpos_rate=torch.tensor(steer_dpos[None, :], dtype=torch.float32),
            drive_vel=torch.tensor(drive_vel[None, :], dtype=torch.float32),
            drive_dpos_rate=torch.tensor(drive_dpos[None, :], dtype=torch.float32),
            gyro=torch.tensor(gyro[None, :], dtype=torch.float32),
            gravity=torch.tensor(gravity[None, :], dtype=torch.float32),
            accel_center=torch.tensor(accel_center[None, :], dtype=torch.float32),
            v_bus=torch.tensor([[v_bus]], dtype=torch.float32),
            imu_dv_center=torch.tensor(imu_dv[None, :], dtype=torch.float32),
            imu_peak_center=torch.tensor([[imu_peak]], dtype=torch.float32),
            drive_cur=torch.tensor(drive_cur[None, :], dtype=torch.float32),
            steer_cur=torch.tensor(steer_cur[None, :], dtype=torch.float32),
            module_pos=mp,
            wheel_r=torch.tensor([[wheel_r]], dtype=torch.float32),
            couple_over_ratio=torch.tensor([[cr]], dtype=torch.float32),
            drive_force_per_amp=torch.tensor([[f_per_amp]], dtype=torch.float32),
            steer_torque_per_amp=torch.tensor([[t_per_amp]], dtype=torch.float32),
            wheel_normal_load=torch.tensor([[w_load]], dtype=torch.float32),
        )
        act_t = torch.cat(
            (
                torch.tensor(cmd_mvx[None, :] / 5.0, dtype=torch.float32),
                torch.tensor(cmd_mvy[None, :] / 5.0, dtype=torch.float32),
                torch.tensor(ff[None, :], dtype=torch.float32),
            ),
            dim=1,
        )
        x_t = torch.cat((sens_t, act_t), dim=1)
        y_t, h = bound_model(x_t, h)

        # Integrate pose via exact WPILib pose_exp + gyro yaw
        dth = true_wz * dt
        yaw_next = ((yaw + dth + math.pi) % (2.0 * math.pi)) - math.pi
        vx_est = float(y_t[0, 0].item())
        vy_est = float(y_t[0, 1].item())
        px, py = pose_exp(
            px,
            py,
            torch.tensor([yaw], dtype=torch.float64),
            torch.tensor([vx_est * dt], dtype=torch.float64),
            torch.tensor([vy_est * dt], dtype=torch.float64),
            torch.tensor([dth], dtype=torch.float64),
        )
        yaw = yaw_next

        raw_ticks.append({
            "timestamp_s": round((t_idx + 1) * dt, 6),
            "gyro_yaw_rad": float(yaw),
            "azimuth_rad": [float(v) for v in az],
            "drive_pos_rad": [float(v) for v in drive_pos],
            "drive_vel_rad_s": [float(v) for v in drive_vel],
            "steer_pos_rad": [float(v) for v in steer_pos],
            "steer_vel_rad_s": [float(v) for v in steer_vel],
            "gyro_rad_s": [float(v) for v in gyro],
            "gravity_b": [float(v) for v in gravity],
            "accel_raw_imu_m_s2": [float(v) for v in accel_raw_imu],
            "accel_center_m_s2": [float(v) for v in accel_center],
            "alpha_b_rad_s2": [float(v) for v in alpha_lp],
            "v_bus_v": float(v_bus),
            "imu_dv_center_m_s": [float(v) for v in imu_dv],
            "imu_peak_center_m_s2": float(imu_peak),
            "drive_current_a": [float(v) for v in drive_cur],
            "steer_current_a": [float(v) for v in steer_cur],
            "cmd_vx_m_s": [float(v) for v in cmd_mvx],
            "cmd_vy_m_s": [float(v) for v in cmd_mvy],
            "ff_norm": [float(v) for v in ff],
            "true_vel_b": [float(true_vx), float(true_vy), float(true_wz)],
        })
        golden_x.append([float(v) for v in x_t[0].tolist()])
        golden_y.append([float(v) for v in y_t[0].tolist()])
        golden_poses.append([float(px[0].item()), float(py[0].item()), float(yaw)])

    return {
        "robot_name": spec.name,
        "dt": dt,
        "initial_pose": [1.5, 2.25, 0.25],
        "ticks": ticks,
        "inputs": raw_ticks,
        "expected_x": golden_x,
        "expected_y": golden_y,
        "expected_pose": golden_poses,
    }


def export_deployment_bundle(
    estimator_dir: str | Path,
    spec: RobotSpec,
    out_dir: str | Path,
    *,
    export_int8: bool = True,
    export_fp16: bool = False,
    golden_ticks: int = 200,
) -> dict[str, Path]:
    """Export a complete WPILib 2027 + Phoenix 6 deployment bundle for ``spec`` into ``out_dir``."""
    src_dir = Path(estimator_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, meta = load_estimator_checkpoint(src_dir)
    meta = dict(meta)
    meta["source_checkpoint"] = str(src_dir)

    if isinstance(model, UniversalEstimatorGRU):
        bound = model.bind(spec.to_param_tensor())
    elif isinstance(model, BoundUniversalEstimator):
        bound = model
    else:
        bound = model

    bound = bound.cpu().eval()
    x0 = torch.zeros(1, bound.in_dim, dtype=torch.float32)
    h0 = torch.zeros(1, bound.state_dim, dtype=torch.float32)

    artifacts: dict[str, Path] = {}

    # 1. Bound fp32 ONNX
    onnx_fp32_path = out / "estimator.onnx"
    with torch.no_grad():
        f32_mm = to_matmul(bound, "fp32")
        export_estimator_onnx(f32_mm, (x0, h0), onnx_fp32_path)
    artifacts["onnx_fp32"] = onnx_fp32_path

    # 2. Dynamic int8 ONNX
    if export_int8:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_int8_path = out / "estimator_int8.onnx"
        graph = onnx.load(str(onnx_fp32_path))
        inits = {i.name: tuple(i.dims) for i in graph.graph.initializer}
        exclude = [
            n.name
            for n in graph.graph.node
            if n.op_type == "MatMul" and any(sorted(inits.get(i, ())) == [3, 8] for i in n.input)
        ]
        quantize_dynamic(
            str(onnx_fp32_path),
            str(onnx_int8_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=exclude,
        )
        artifacts["onnx_int8"] = onnx_int8_path

    # 3. Optional fp16 ONNX
    if export_fp16:
        onnx_fp16_path = out / "estimator_fp16.onnx"
        with torch.no_grad():
            hw = HalfWrapper(to_matmul(bound, "fp32")).cpu()
            export_estimator_onnx(hw, (x0, h0), onnx_fp16_path)
        artifacts["onnx_fp16"] = onnx_fp16_path

    # 4. Zero-JNI NativeFloatEstimatorBackend weight binary
    bin_path = write_native_binary(bound, out / "estimator.bin")
    artifacts["native_bin"] = bin_path

    # 5. JSON robot configuration
    cfg_dict = build_robot_estimator_config_dict(spec, bound, meta)
    cfg_path = out / "robot_estimator.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    artifacts["config_json"] = cfg_path

    # 6. Golden multi-tick verification vectors
    if golden_ticks > 0 and isinstance(bound, BoundUniversalEstimator):
        golden = generate_golden_trajectory(bound, spec, ticks=golden_ticks)
        golden_path = out / "golden_io.json"
        golden_path.write_text(json.dumps(golden), encoding="utf-8")
        artifacts["golden_json"] = golden_path

    return artifacts

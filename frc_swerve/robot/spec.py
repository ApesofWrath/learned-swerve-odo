"""Unified configurable swerve robot specification, presets, physics-scaled gains, and Sobol sampling.

Bridges CAD/URDF geometry, motor/gearing electrical parameters, PhysX co-simulation stability limits,
and the static robot conditioning vector `p` fed to UniversalEstimatorGRU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
IN = 0.0254
LB = 0.45359237
TWO_PI = 2.0 * math.pi

# Static robot parameter conditioning layout [16] for UniversalEstimatorGRU
ROBOT_PARAM_DIM = 16
ROBOT_PARAM_NAMES = (
    "x_fl", "y_fl", "x_fr", "y_fr", "x_bl", "y_bl", "x_br", "y_br",
    "wheel_r", "bumper_length", "bumper_width", "bumper_height", "bumper_z_bottom",
    "mass_over_60kg", "cg_z", "couple_over_ratio",
)


def _load_config_yaml(name: str) -> dict:
    with open(PKG / "config" / name) as f:
        return yaml.safe_load(f)


@dataclass
class RobotSpec:
    """Complete SI specification of an FRC swerve drivetrain."""

    name: str = "x2st_26x26"
    # Frame & bumpers [m]
    frame_length_x: float = 26.0 * IN
    frame_width_y: float = 26.0 * IN
    tube_bottom_z: float = 3.375 * IN
    bumper_thickness: float = 3.25 * IN
    bumper_height: float = 5.0 * IN
    bumper_z_bottom: float = 2.5 * IN
    # 4 modules: [[x_fl, y_fl], [x_fr, y_fr], [x_bl, y_bl], [x_br, y_br]] [m]
    module_pos: list[list[float]] = field(
        default_factory=lambda: [[11.0 * IN, 11.0 * IN], [11.0 * IN, -11.0 * IN],
                                 [-11.0 * IN, 11.0 * IN], [-11.0 * IN, -11.0 * IN]]
    )
    steer_zero_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    # Wheel [m]
    wheel_radius: float = 1.75 * IN
    wheel_width: float = 1.75 * IN
    tread: str = "wcp_molded_high_grip"
    # Mass, CoM, IMU mounting offset from robot geometric center [kg, m]
    mass: float = 130.0 * LB
    com_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 4.4 * IN])
    imu_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 3.6 * IN])
    ballast_z: float = 4.5 * IN
    spawn_height: float = 0.0
    # Drive stage
    drive_motor: str = "kraken_x60_foc"
    drive_ratio: float = 4.6667
    couple_ratio: float = 1.5556
    drive_efficiency: float = 0.92
    drive_gear_inertia: float = 9.38e-5
    drive_stator_limit: float = 80.0
    drive_supply_limit: float = 40.0
    # Steer stage
    steer_motor: str = "kraken_x44_foc"
    steer_ratio: float = 25.9
    steer_efficiency: float = 0.85
    steer_gear_inertia: float = 4.0e-4
    steer_stator_limit: float = 40.0
    steer_supply_limit: float = 30.0
    # Optional explicit overrides (None = physics-derived from the baseline X2St tuning)
    drive_kp: float | None = None
    steer_kp: float | None = None
    steer_kd: float | None = None
    urdf_path: str | None = None
    base_link: str = "chassis"

    @property
    def bumper_length_x(self) -> float:
        return self.frame_length_x + 2.0 * self.bumper_thickness

    @property
    def bumper_width_y(self) -> float:
        return self.frame_width_y + 2.0 * self.bumper_thickness

    @property
    def couple_over_ratio(self) -> float:
        return self.couple_ratio / self.drive_ratio

    def wheel_spin_inertia_est(self) -> float:
        """Estimated wheel + hub spin inertia [kg m^2] scaled with wheel radius^4 * width."""
        scale = (self.wheel_radius / (1.75 * IN)) ** 4 * (self.wheel_width / (1.75 * IN))
        return 2.2e-4 * scale

    def controller_gains(self, motors_db: dict | None = None) -> dict[str, float]:
        """Physics-scaled TalonFX TorqueCurrentFOC and Voltage loop gains.

        Matches robot.yaml (40 / 2000 / 14) on the baseline X2St and preserves closed-loop chassis
        bandwidth and azimuth natural frequency/damping across arbitrary motors, ratios, wheels, and masses.
        """
        motors = motors_db or _load_config_yaml("motors.yaml")
        dm, sm = motors[self.drive_motor], motors[self.steer_motor]
        kt_d = dm["stall_torque"] / dm["stall_current"]
        kt_s = sm["stall_torque"] / sm["stall_current"]
        r_d = 12.0 / dm["stall_current"]
        r_s = 12.0 / sm["stall_current"]
        kv_d_rps = (dm["free_speed"] / 60.0) / (12.0 - r_d * dm["free_current"])

        # Reference X2St constants (kraken_x60_foc drive, kraken_x44_foc steer)
        kt_d_ref = 9.362 / 476.1
        kt_s_ref = 5.011 / 329.2
        m_ref, rw_ref, nd_ref, ns_ref = 130.0 * LB, 1.75 * IN, 4.6667, 25.9
        j_az_ref = 5.0e-4 + 4.0e-4 + (ns_ref**2) * 3.0e-5
        j_az = 5.0e-4 + self.steer_gear_inertia + (self.steer_ratio**2) * sm["rotor_inertia"]

        if self.drive_kp is not None:
            kp_d = float(self.drive_kp)
        else:
            kp_d = 40.0 * (self.mass / m_ref) * ((self.wheel_radius / rw_ref) ** 2) \
                * ((nd_ref / self.drive_ratio) ** 2) * (kt_d_ref / kt_d)
            kp_d = float(np.clip(kp_d, 0.15 * self.drive_stator_limit, 1.0 * self.drive_stator_limit))

        az_scale = (j_az / j_az_ref) * (ns_ref * kt_s_ref) / (self.steer_ratio * kt_s)
        kp_s = float(self.steer_kp) if self.steer_kp is not None else float(np.clip(2000.0 * az_scale, 300.0, 4500.0))
        kd_s = float(self.steer_kd) if self.steer_kd is not None else float(np.clip(14.0 * az_scale, 3.0, 60.0))

        ks_d = float(np.clip(2.0 * (kt_d_ref * nd_ref / rw_ref) / (kt_d * self.drive_ratio / self.wheel_radius), 0.5, 6.0))
        ks_s = float(np.clip(1.0 * (kt_s_ref * ns_ref) / (kt_s * self.steer_ratio), 0.25, 4.0))
        return {
            "drive_kp_tc": kp_d,
            "drive_ks_tc": ks_d,
            "steer_kp_tc": kp_s,
            "steer_kd_tc": kd_s,
            "steer_ks_tc": ks_s,
            "drive_kp_v": kp_d * r_d,
            "drive_ks_v": ks_d * r_d,
            "drive_kv_v": 1.0 / kv_d_rps,
            "steer_kp_v": kp_s * r_s,
            "steer_kd_v": kd_s * r_s,
            "steer_ks_v": ks_s * r_s,
        }

    def stable_mesh_params(self, physics_dt: float = 0.001, substeps: int = 2, motors_db: dict | None = None) -> dict[str, float]:
        """Torsional stiffness & damping scaled for unconditional explicit co-simulation stability."""
        motors = motors_db or _load_config_yaml("motors.yaml")
        j_dm = motors[self.drive_motor]["rotor_inertia"]
        j_sm = motors[self.steer_motor]["rotor_inertia"]
        j_w_out = self.wheel_spin_inertia_est() + self.drive_gear_inertia
        j_w_ref = 2.2e-4 + 9.38e-5
        scale_w = min(1.2, j_w_out / j_w_ref)
        k_d = 400.0 * scale_w
        c_d = 0.25 * scale_w
        # Ensure output-side Courant number (k dt^2 + 2 c dt) / J_out <= 1.6 (even when wheel is airborne)
        courant_out = (k_d * physics_dt**2 + 2.0 * c_d * physics_dt) / max(j_w_out, 1e-6)
        if courant_out > 1.6:
            s = 1.6 / courant_out
            k_d, c_d = k_d * s, c_d * s
        # Ensure rotor-side Courant number (k h^2 + 2 c h) / (N_d^2 J_dm) <= 0.8
        h = physics_dt / substeps
        courant_rot = (k_d * h**2 + 2.0 * c_d * h) / max((self.drive_ratio**2) * j_dm, 1e-9)
        if courant_rot > 0.8:
            s = 0.8 / courant_rot
            k_d, c_d = k_d * s, c_d * s

        k_s, c_s = 1000.0, 0.30
        courant_s_rot = (k_s * h**2 + 2.0 * c_s * h) / max((self.steer_ratio**2) * j_sm, 1e-9)
        if courant_s_rot > 0.8:
            s = 0.8 / courant_s_rot
            k_s, c_s = k_s * s, c_s * s
        return {"k_d": k_d, "c_d": c_d, "k_s": k_s, "c_s": c_s}

    def to_param_tensor(self, device="cpu", dtype=torch.float32) -> torch.Tensor:
        """Static robot parameter conditioning vector [16]."""
        mp = [coord for pair in self.module_pos for coord in pair]
        vals = mp + [
            self.wheel_radius,
            self.bumper_length_x,
            self.bumper_width_y,
            self.bumper_height,
            self.bumper_z_bottom,
            self.mass / 60.0,
            self.com_xyz[2],
            self.couple_over_ratio,
        ]
        return torch.tensor(vals, device=device, dtype=dtype)

    def to_dict(self) -> dict:
        def _clean(v):
            if isinstance(v, (np.floating, float)):
                return float(v)
            if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
                return int(v)
            if isinstance(v, list):
                return [_clean(x) for x in v]
            if isinstance(v, dict):
                return {k: _clean(val) for k, val in v.items()}
            return v

        return _clean(asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> RobotSpec:
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def from_legacy_cfg(cls, robot_cfg: dict | None = None, meta: dict | None = None) -> RobotSpec:
        """Build a RobotSpec matching frc_swerve/config/robot.yaml + robot_meta.yaml."""
        if robot_cfg is None:
            robot_cfg = _load_config_yaml("robot.yaml")
        urdf_rel = robot_cfg["robot"]["urdf"]
        if meta is None:
            meta_path = (REPO / urdf_rel).parent / "robot_meta.yaml"
            with open(meta_path) as f:
                meta = yaml.safe_load(f)
        # If robot_spec.yaml sits next to robot_meta.yaml, prefer its rich metadata while respecting robot_meta
        spec_sidecar = (REPO / urdf_rel).parent / "robot_spec.yaml"
        if spec_sidecar.exists():
            spec = cls.from_dict(yaml.safe_load(spec_sidecar.read_text()))
            spec.urdf_path = urdf_rel
            spec.spawn_height = float(meta["spawn_height"])
            spec.base_link = meta["base_link"]
            return spec

        mods = list(meta["modules"].values())
        pos = [list(m["position"]) for m in mods]
        offs = [float(m.get("steer_zero_offset", 0.0)) for m in mods]
        bmp = robot_cfg["robot"]["bumper"]
        th = 3.25 * IN
        dc_tc = robot_cfg["drive"]["controller"]["torque_current"]
        sc_tc = robot_cfg["steer"]["controller"]["torque_current"]
        return cls(
            name=Path(urdf_rel).parent.name,
            frame_length_x=max(0.3, float(bmp["length"]) - 2 * th),
            frame_width_y=max(0.3, float(bmp["width"]) - 2 * th),
            bumper_thickness=th,
            bumper_height=float(bmp["height"]),
            bumper_z_bottom=float(bmp["z_bottom"]),
            module_pos=pos,
            steer_zero_offset=offs,
            wheel_radius=float(meta["wheel_radius"]),
            wheel_width=float(robot_cfg["wheel"]["width"]),
            tread=str(robot_cfg["wheel"]["tread"]),
            mass=float(meta["total_mass"]),
            com_xyz=[0.0, 0.0, float(meta.get("com_z", 4.4 * IN))],
            imu_xyz=list(meta.get("imu_xyz", [0.0, 0.0, 3.6 * IN])),
            spawn_height=float(meta["spawn_height"]),
            drive_motor=str(robot_cfg["drive"]["motor"]),
            drive_ratio=float(robot_cfg["drive"]["ratio"]),
            couple_ratio=float(robot_cfg["drive"].get("couple_ratio", 0.0)),
            drive_efficiency=float(robot_cfg["drive"]["efficiency"]),
            drive_gear_inertia=float(robot_cfg["drive"].get("gear_inertia", 9.38e-5)),
            drive_stator_limit=float(robot_cfg["drive"]["stator_current_limit"]),
            drive_supply_limit=float(robot_cfg["drive"]["supply_current_limit"]),
            steer_motor=str(robot_cfg["steer"]["motor"]),
            steer_ratio=float(robot_cfg["steer"]["ratio"]),
            steer_efficiency=float(robot_cfg["steer"]["efficiency"]),
            steer_gear_inertia=float(robot_cfg["steer"].get("gear_inertia", 4.0e-4)),
            steer_stator_limit=float(robot_cfg["steer"]["stator_current_limit"]),
            steer_supply_limit=float(robot_cfg["steer"]["supply_current_limit"]),
            drive_kp=float(dc_tc["kp"]),
            steer_kp=float(sc_tc["kp"]),
            steer_kd=float(sc_tc["kd"]),
            urdf_path=urdf_rel,
            base_link=str(meta["base_link"]),
        )

    @classmethod
    def from_preset(cls, name_or_path: str) -> RobotSpec:
        """Load a named preset from presets.yaml or a YAML file path (preset-style or serialized RobotSpec)."""
        p = Path(name_or_path)
        if not p.exists() and (REPO / name_or_path).exists():
            p = REPO / name_or_path
        if p.exists():
            raw = yaml.safe_load(p.read_text())
            if "module_pos" in raw:
                return cls.from_dict(raw)
            return cls._from_preset_entry(p.stem, raw)
        presets = _load_config_yaml("presets.yaml")
        if name_or_path not in presets:
            raise KeyError(f"Unknown robot preset '{name_or_path}'. Available: {sorted(presets)}")
        return cls._from_preset_entry(name_or_path, presets[name_or_path])

    @classmethod
    def _from_preset_entry(cls, name: str, raw: dict) -> RobotSpec:
        fr, md, bmp = raw["frame"], raw["module"], raw["bumpers"]
        lx = float(fr["length_in"]) * IN
        wy = float(fr["width_in"]) * IN
        if "positions_in" in md:
            mpos = [[float(x) * IN, float(y) * IN] for x, y in md["positions_in"]]
        else:
            ax = lx / 2.0 - float(md.get("inset_x_in", 2.0)) * IN
            ay = wy / 2.0 - float(md.get("inset_y_in", 2.0)) * IN
            mpos = [[ax, ay], [ax, -ay], [-ax, ay], [-ax, -ay]]
        bz = float(raw.get("ballast", {}).get("z_in", 4.5)) * IN
        imu = [float(v) * IN for v in raw.get("imu_xyz_in", [0.0, 0.0, 3.6])]
        d, s = raw["drive"], raw["steer"]
        # Preserve exact tuned gains on the default X2St preset
        is_x2st = name == "x2st_26x26"
        return cls(
            name=name,
            frame_length_x=lx,
            frame_width_y=wy,
            tube_bottom_z=float(fr.get("tube_bottom_z_in", 3.375)) * IN,
            bumper_thickness=float(bmp.get("thickness_in", 3.25)) * IN,
            bumper_height=float(bmp.get("height_in", 5.0)) * IN,
            bumper_z_bottom=float(bmp.get("z_bottom_in", 2.5)) * IN,
            module_pos=mpos,
            wheel_radius=float(md["wheel_diameter_in"]) * 0.5 * IN,
            wheel_width=float(md.get("wheel_width_in", 1.5)) * IN,
            tread=str(md.get("tread", "wcp_molded_high_grip")),
            mass=float(raw["total_mass_lb"]) * LB,
            com_xyz=[0.0, 0.0, bz],
            imu_xyz=imu,
            ballast_z=bz,
            drive_motor=str(d["motor"]),
            drive_ratio=float(d["ratio"]),
            couple_ratio=float(d.get("couple_ratio", 0.0)),
            drive_efficiency=float(d.get("efficiency", 0.92)),
            drive_stator_limit=float(d.get("stator_limit", 80.0)),
            drive_supply_limit=float(d.get("supply_limit", 40.0)),
            steer_motor=str(s["motor"]),
            steer_ratio=float(s["ratio"]),
            steer_efficiency=float(s.get("efficiency", 0.86)),
            steer_stator_limit=float(s.get("stator_limit", 40.0)),
            steer_supply_limit=float(s.get("supply_limit", 30.0)),
            drive_kp=40.0 if is_x2st else d.get("kp"),
            steer_kp=2000.0 if is_x2st else s.get("kp"),
            steer_kd=14.0 if is_x2st else s.get("kd"),
        )


DRIVE_MOTOR_POOL = ("kraken_x60_foc", "kraken_x60", "falcon500_foc", "falcon500", "neo_vortex", "neo")
STEER_MOTOR_POOL = ("kraken_x44_foc", "kraken_x60_foc", "falcon500_foc", "neo_vortex", "neo", "neo550")
TREAD_POOL = ("wcp_molded_high_grip", "black_nitrile", "blue_nitrile", "colson", "tpu_spiky", "vex_griplock", "worn")


def sample_robot_specs(n: int, seed: int = 0) -> list[RobotSpec]:
    """Generate `n` stratified swerve RobotSpecs spanning FRC frames, wheels, bumpers, masses, CGs, and gearing."""
    sobol = torch.quasirandom.SobolEngine(dimension=12, scramble=True, seed=seed)
    u = sobol.draw(n).numpy()
    rng = np.random.default_rng(seed)
    specs: list[RobotSpec] = []
    for i in range(n):
        # Frame: 23" to 31" independently along X and Y (covers compact squares & wide/long rectangles)
        lx_in = 23.0 + 8.0 * u[i, 0]
        wy_in = 23.0 + 8.0 * u[i, 1]
        inset_x_in = 1.75 + 1.25 * u[i, 2]
        inset_y_in = 1.75 + 1.25 * u[i, 3]
        ax, ay = (lx_in / 2.0 - inset_x_in) * IN, (wy_in / 2.0 - inset_y_in) * IN
        # 25% of variants have asymmetric front/rear axle shift (intake cutout, up to 3.0 in)
        shift_x = ((u[i, 4] - 0.5) * 3.0 * IN) if (i % 4 == 3) else 0.0
        mpos = [[ax + shift_x, ay], [ax + shift_x, -ay], [-ax, ay], [-ax, -ay]]

        # Wheel diameter: continuous across 2.9" .. 4.1" (covers 3" MAXSwerve, 3.5" X2S, 4" Billet/Colson + wear)
        wheel_d_in = 2.9 + 1.2 * u[i, 5]
        wheel_w_in = 1.4 + 0.4 * u[i, 6]
        # Bumper clearance: stratified from low (0.70") through mid (1.5") to max legal (2.65")
        bmp_z_in = 0.70 + 1.95 * u[i, 7]
        bmp_th_in = 3.0 + 0.5 * u[i, 8]
        # Mass: 78 lb (lightweight) to 138 lb (full weight + bumpers/battery)
        mass_lb = 78.0 + 60.0 * u[i, 9]
        # Ballast / superstructure CG height: 4.0" (bellypan) to 9.5" (tall elevator/shooter)
        cg_z_in = 4.0 + 5.5 * u[i, 10]
        # Gearing & motors (further randomized per-env at reset!)
        d_motor = DRIVE_MOTOR_POOL[int(rng.integers(0, len(DRIVE_MOTOR_POOL)))]
        s_motor = STEER_MOTOR_POOL[int(rng.integers(0, len(STEER_MOTOR_POOL)))]
        drive_ratio = float(3.8 + 4.5 * u[i, 11])
        # Coupling: 20% uncoupled (0.0), 80% bevel-coupled (-2.0 .. +3.8)
        if rng.random() < 0.20:
            couple = 0.0
        else:
            couple = float(rng.uniform(1.0, 3.8) * (1.0 if rng.random() < 0.85 else -1.0))
        steer_ratio = float(rng.uniform(30.0, 48.0) if s_motor == "neo550" else rng.uniform(12.8, 28.0))
        d_stator = float(rng.uniform(55.0, 95.0) if "kraken" in d_motor or "falcon" in d_motor else rng.uniform(45.0, 70.0))
        s_stator = float(rng.uniform(22.0, 32.0) if s_motor == "neo550" else rng.uniform(30.0, 50.0))
        imu_xy = rng.uniform(-0.14, 0.14, size=2)
        specs.append(
            RobotSpec(
                name=f"variant_{i:02d}",
                frame_length_x=round(lx_in * IN, 5),
                frame_width_y=round(wy_in * IN, 5),
                tube_bottom_z=round(max(2.7, wheel_d_in - 0.2) * IN, 5),
                bumper_thickness=round(bmp_th_in * IN, 5),
                bumper_height=5.0 * IN,
                bumper_z_bottom=round(bmp_z_in * IN, 5),
                module_pos=[[round(x, 5), round(y, 5)] for x, y in mpos],
                wheel_radius=round(0.5 * wheel_d_in * IN, 5),
                wheel_width=round(wheel_w_in * IN, 5),
                tread=TREAD_POOL[i % len(TREAD_POOL)],
                mass=round(mass_lb * LB, 4),
                com_xyz=[0.0, 0.0, round(cg_z_in * IN, 5)],
                imu_xyz=[round(float(imu_xy[0]), 4), round(float(imu_xy[1]), 4), round(3.5 * IN, 4)],
                ballast_z=round(cg_z_in * IN, 5),
                drive_motor=d_motor,
                drive_ratio=round(drive_ratio, 4),
                couple_ratio=round(couple, 4),
                drive_stator_limit=round(d_stator, 1),
                drive_supply_limit=round(float(rng.uniform(35.0, 50.0)), 1),
                steer_motor=s_motor,
                steer_ratio=round(steer_ratio, 4),
                steer_stator_limit=round(s_stator, 1),
                steer_supply_limit=round(float(rng.uniform(20.0, 35.0)), 1),
            )
        )
    return specs

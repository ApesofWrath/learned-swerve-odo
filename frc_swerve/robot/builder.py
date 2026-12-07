"""Procedural swerve URDF + metadata builder from a parametric RobotSpec (or legacy drivetrain YAML).

Supports rectangular frames, asymmetric module positions, arbitrary wheel diameters/widths,
bumper dimensions/clearances, masses, CG heights, IMU offsets, and motor models. Every generated
URDF has the exact same 9-link, 8-joint, 5-collider topology so heterogeneous robot banks can be
replicated together in a single PhysX Articulation view.
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import yaml

from ..importer.urdf_postprocess import load_cfg, process
from .spec import IN, LB, REPO, RobotSpec, sample_robot_specs

ALU = ("alu", "0.75 0.75 0.78 1")
DARK = ("dark", "0.15 0.15 0.15 1")
MOTOR_COL = ("motor", "0.1 0.1 0.12 1")
BALLAST = ("ballast", "0.55 0.35 0.2 1")
TREAD = ("tread", "0.05 0.05 0.05 1")
ORANGE = ("orange", "0.95 0.45 0.1 1")

MOTOR_GEOM_LB = {
    "kraken_x60": (1.20, 2.36, 3.0),
    "kraken_x60_foc": (1.20, 2.36, 3.0),
    "kraken_x44": (0.75, 1.87, 2.4),
    "kraken_x44_foc": (0.75, 1.87, 2.4),
    "falcon500": (1.10, 2.36, 3.1),
    "falcon500_foc": (1.10, 2.36, 3.1),
    "neo": (0.94, 2.36, 2.3),
    "neo_vortex": (1.18, 2.36, 2.7),
    "neo550": (0.31, 1.42, 2.0),
}


class Body:
    """Rigid body accumulated from primitives: mass, COM, inertia about COM (all SI, link frame)."""

    def __init__(self):
        self.parts = []

    def add(self, m, com, I):
        self.parts.append((float(m), np.asarray(com, float), np.asarray(I, float)))

    def box(self, m, size, com):
        x, y, z = size
        self.add(m, com, np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12.0)

    def cylinder(self, m, r_out, length, com, axis="z", r_in=0.0):
        a = m * (r_out**2 + r_in**2) / 2.0
        t = m * (3.0 * (r_out**2 + r_in**2) + length**2) / 12.0
        d = {"x": [a, t, t], "y": [t, a, t], "z": [t, t, a]}[axis]
        self.add(m, com, np.diag(d))

    def point(self, m, com):
        self.add(m, com, np.zeros((3, 3)))

    @property
    def mass(self):
        return sum(p[0] for p in self.parts)

    @property
    def com(self):
        return sum(p[0] * p[1] for p in self.parts) / self.mass

    @property
    def inertia(self):
        c = self.com
        I = np.zeros((3, 3))
        for m, p, Ip in self.parts:
            d = p - c
            I += Ip + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return I

    def urdf_inertial(self):
        I, c = self.inertia, self.com
        return (f'<inertial><origin xyz="{c[0]:.6g} {c[1]:.6g} {c[2]:.6g}" rpy="0 0 0"/><mass value="{self.mass:.6g}"/>'
                f'<inertia ixx="{I[0, 0]:.6g}" ixy="{I[0, 1]:.6g}" ixz="{I[0, 2]:.6g}" '
                f'iyy="{I[1, 1]:.6g}" iyz="{I[1, 2]:.6g}" izz="{I[2, 2]:.6g}"/></inertial>')


def visual_box(size, xyz, color):
    return (f'<visual><origin xyz="{xyz[0]:.5g} {xyz[1]:.5g} {xyz[2]:.5g}"/>'
            f'<geometry><box size="{size[0]:.5g} {size[1]:.5g} {size[2]:.5g}"/></geometry>'
            f'<material name="{color[0]}"><color rgba="{color[1]}"/></material></visual>')


def visual_cyl(r, length, xyz, rpy, color):
    return (f'<visual><origin xyz="{xyz[0]:.5g} {xyz[1]:.5g} {xyz[2]:.5g}" rpy="{rpy}"/>'
            f'<geometry><cylinder radius="{r:.5g}" length="{length:.5g}"/></geometry>'
            f'<material name="{color[0]}"><color rgba="{color[1]}"/></material></visual>')


def build_raw_urdf_from_spec(spec: RobotSpec) -> tuple[str, dict]:
    """Generate a raw CAD-style URDF string and physical summary dict from a RobotSpec."""
    lx, wy = spec.frame_length_x, spec.frame_width_y
    half_x, half_y = 0.5 * lx, 0.5 * wy
    wheel_r, wheel_w = spec.wheel_radius, spec.wheel_width
    steer_z = spec.tube_bottom_z

    # Scale wheel & module masses smoothly with wheel diameter (3.5" reference = 0.563 lb wheel, 1.0 lb azimuth)
    w_scale = (wheel_r / (1.75 * IN)) ** 2 * (wheel_w / (1.75 * IN))
    hub_lb = 0.300 * w_scale
    tread_lb = 0.183 * w_scale
    extra_lb = 0.080 * w_scale
    wheel_lb = hub_lb + tread_lb + extra_lb
    az_lb = 0.75 + 0.25 * (wheel_r / (1.75 * IN))
    static_lb = 2.00

    base = Body()
    visuals = []
    # 2x1x1/16 6061 frame rails along X and Y
    t_h, t_w, t_wall = 2.0, 1.0, 0.0625
    area_in2 = 2 * (t_h + t_w) * t_wall - 4 * t_wall**2
    len_x_in = max(4.0, lx / IN - 9.0)
    len_y_in = max(4.0, wy / IN - 9.0)
    rail_x_m = area_in2 * len_x_in * 0.0975 * LB
    rail_y_m = area_in2 * len_y_in * 0.0975 * LB
    zc = steer_z + 0.5 * t_h * IN
    cx = half_x - 0.5 * t_w * IN
    cy = half_y - 0.5 * t_w * IN
    # Left / right rails (run along X at +-cy)
    for sy in (1.0, -1.0):
        sz = [len_x_in * IN, t_w * IN, t_h * IN]
        xyz = [0.0, sy * cy, zc]
        base.box(rail_x_m, sz, xyz)
        visuals.append(visual_box(sz, xyz, ALU))
    # Front / back rails (run along Y at +-cx)
    for sx in (1.0, -1.0):
        sz = [t_w * IN, len_y_in * IN, t_h * IN]
        xyz = [sx * cx, 0.0, zc]
        base.box(rail_y_m, sz, xyz)
        visuals.append(visual_box(sz, xyz, ALU))

    keys = ("fl", "fr", "bl", "br")
    dm_lb, dm_d_in, dm_l_in = MOTOR_GEOM_LB.get(spec.drive_motor, (1.1, 2.36, 2.8))
    sm_lb, sm_d_in, sm_l_in = MOTOR_GEOM_LB.get(spec.steer_motor, (0.75, 1.87, 2.4))
    for key, (mx, my) in zip(keys, spec.module_pos):
        sx = 1.0 if mx >= 0 else -1.0
        sy = 1.0 if my >= 0 else -1.0
        u, v = np.array([-sx, 0.0]), np.array([0.0, -sy])
        ax = np.array([mx, my])
        sb = [4.2 * IN, 4.2 * IN, 2.5 * IN]
        p = ax + (u + v) * 0.25 * IN
        static_z = steer_z + 1.3 * IN
        base.box(static_lb * LB, sb, [p[0], p[1], static_z])
        visuals.append(visual_box([sb[0], sb[1], 0.25 * IN], [p[0], p[1], static_z + 0.5 * sb[2]], ALU))
        for (mlb, md_in, ml_in), off_xy in (((dm_lb, dm_d_in, dm_l_in), (3.5, -0.25)),
                                            ((sm_lb, sm_d_in, sm_l_in), (2.1, 1.4))):
            mp = ax + u * off_xy[0] * IN + v * off_xy[1] * IN
            mz = steer_z + 0.1 * IN
            base.cylinder(mlb * LB, 0.5 * md_in * IN, ml_in * IN, [mp[0], mp[1], mz])
            visuals.append(visual_cyl(0.5 * md_in * IN, ml_in * IN, [mp[0], mp[1], mz], "0 0 0", MOTOR_COL))

    # Pigeon 2.0 at spec.imu_xyz
    base.point(0.03039, spec.imu_xyz)
    visuals.append(visual_box([0.06, 0.05, 0.02], spec.imu_xyz, ORANGE))

    moving_kg = 4.0 * (az_lb + wheel_lb) * LB
    ballast_kg = max(2.0 * LB, spec.mass - base.mass - moving_kg)
    bsize = [max(0.20, lx - 6.0 * IN), max(0.20, wy - 6.0 * IN), 2.0 * IN]
    b_xyz = [spec.com_xyz[0], spec.com_xyz[1], spec.ballast_z]
    base.box(ballast_kg, bsize, b_xyz)
    visuals.append(visual_box(bsize, b_xyz, BALLAST))

    parts = ['<?xml version="1.0"?>', f'<robot name="{spec.name}">',
             f'<link name="chassis">{base.urdf_inertial()}{"".join(visuals)}</link>']

    az_z_rel = -0.75 * IN
    hub_r = min(0.75 * wheel_r, 1.55 * IN)
    bore_r = min(0.4 * hub_r, 0.4375 * IN)
    for key, (mx, my) in zip(keys, spec.module_pos):
        az = Body()
        az.box(az_lb * LB, [2.6 * IN, 2.4 * IN, 2.6 * IN], [0.0, 0.0, az_z_rel])
        az_vis = (visual_box([2.4 * IN, 0.3 * IN, 2.0 * IN], [0.0, 0.9 * IN, az_z_rel], DARK)
                  + visual_box([2.4 * IN, 0.3 * IN, 2.0 * IN], [0.0, -0.9 * IN, az_z_rel], DARK))
        parts.append(f'<link name="azimuth_{key}">{az.urdf_inertial()}{az_vis}</link>')

        wh = Body()
        wh.cylinder(hub_lb * LB, hub_r, wheel_w, [0, 0, 0], axis="y", r_in=bore_r)
        wh.cylinder(tread_lb * LB, wheel_r, wheel_w, [0, 0, 0], axis="y", r_in=hub_r)
        wh.cylinder(extra_lb * LB, 0.5 * hub_r, 0.4 * IN, [0, 0, 0], axis="y", r_in=0.5 * bore_r)
        parts.append(f'<link name="wheel_{key}">{wh.urdf_inertial()}'
                     f'{visual_cyl(wheel_r, wheel_w, [0, 0, 0], "1.5708 0 0", TREAD)}</link>')
        drive_axis = "0 -1 0" if my < 0 else "0 1 0"
        parts.append(
            f'<joint name="steer_{key}" type="revolute"><origin xyz="{mx:.6g} {my:.6g} {steer_z:.6g}" rpy="0 0 0"/>'
            f'<parent link="chassis"/><child link="azimuth_{key}"/><axis xyz="0 0 1"/>'
            '<limit effort="1000" velocity="1000" lower="-3.14159" upper="3.14159"/></joint>'
        )
        parts.append(
            f'<joint name="drive_{key}" type="continuous"><origin xyz="0 0 {wheel_r - steer_z:.6g}" rpy="0 0 0"/>'
            f'<parent link="azimuth_{key}"/><child link="wheel_{key}"/><axis xyz="{drive_axis}"/>'
            '<limit effort="1000" velocity="1000"/></joint>'
        )
    parts.append("</robot>")
    total_mass = base.mass + 4.0 * (az.mass + wh.mass)
    summary = {
        "total_mass_kg": round(float(total_mass), 4),
        "total_mass_lb": round(float(total_mass / LB), 2),
        "com_z_m": round(float(base.com[2]), 5),
        "chassis_yaw_inertia": round(float(base.inertia[2, 2]), 4),
        "wheel_spin_inertia": float(f"{wh.inertia[1, 1]:.4g}"),
    }
    return "\n".join(parts) + "\n", summary


def build_asset_from_spec(spec: RobotSpec, out_dir: Path, clear_usd: bool = True) -> tuple[RobotSpec, dict]:
    """Build raw URDF -> post-processed `robot.urdf` + `robot_meta.yaml` + `robot_spec.yaml` in `out_dir`."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_urdf = out_dir / "robot_raw.urdf"
    urdf_xml, summary = build_raw_urdf_from_spec(spec)
    raw_urdf.write_text(urdf_xml)

    cfg = copy.deepcopy(load_cfg())
    cfg["wheel"]["radius"] = spec.wheel_radius
    cfg["wheel"]["width"] = spec.wheel_width
    cfg["wheel"]["tread"] = spec.tread
    cfg["robot"]["bumper"] = {
        "length": spec.bumper_length_x,
        "width": spec.bumper_width_y,
        "height": spec.bumper_height,
        "z_bottom": spec.bumper_z_bottom,
    }
    meta = process(raw_urdf, out_dir, cfg)
    raw_urdf.unlink(missing_ok=True)
    meta["com_z"] = summary["com_z_m"]
    meta["imu_xyz"] = list(spec.imu_xyz)
    meta["wheel_spin_inertia"] = summary["wheel_spin_inertia"]
    with open(out_dir / "robot_meta.yaml", "w") as f:
        f.write("# generated by frc_swerve/robot/builder.py - do not edit\n")
        yaml.safe_dump(meta, f, sort_keys=False)

    built_spec = copy.deepcopy(spec)
    built_spec.mass = float(meta["total_mass"])
    built_spec.com_xyz = [spec.com_xyz[0], spec.com_xyz[1], summary["com_z_m"]]
    built_spec.spawn_height = float(meta["spawn_height"])
    built_spec.base_link = str(meta["base_link"])
    try:
        built_spec.urdf_path = str((out_dir / "robot.urdf").relative_to(REPO))
    except ValueError:
        built_spec.urdf_path = str(out_dir / "robot.urdf")
    with open(out_dir / "robot_spec.yaml", "w") as f:
        yaml.safe_dump(built_spec.to_dict(), f, sort_keys=False)
    if clear_usd:
        shutil.rmtree(out_dir / "usd", ignore_errors=True)
    return built_spec, meta


def ensure_spec_asset(spec: RobotSpec, cache_root: Path | None = None) -> RobotSpec:
    """Ensure `spec` has a post-processed URDF on disk; build it into `assets/presets/<name>` if missing."""
    if spec.urdf_path:
        p = Path(spec.urdf_path) if Path(spec.urdf_path).is_absolute() else (REPO / spec.urdf_path)
        meta_p = p.parent / "robot_meta.yaml"
        if p.exists() and meta_p.exists():
            meta = yaml.safe_load(meta_p.read_text())
            out = copy.deepcopy(spec)
            out.spawn_height = float(meta["spawn_height"])
            out.mass = float(meta["total_mass"])
            out.base_link = str(meta["base_link"])
            return out
    root = cache_root or (REPO / "assets" / "presets")
    out_dir = root / spec.name
    urdf_p = out_dir / "robot.urdf"
    spec_p = out_dir / "robot_spec.yaml"
    if urdf_p.exists() and spec_p.exists():
        cached = RobotSpec.from_dict(yaml.safe_load(spec_p.read_text()))
        # Rebuild only if geometric or inertial parameters changed
        if (abs(cached.wheel_radius - spec.wheel_radius) < 1e-6
                and abs(cached.bumper_z_bottom - spec.bumper_z_bottom) < 1e-6
                and abs(cached.bumper_thickness - spec.bumper_thickness) < 1e-6
                and abs(cached.frame_length_x - spec.frame_length_x) < 1e-6
                and abs(cached.frame_width_y - spec.frame_width_y) < 1e-6
                and abs(cached.mass - spec.mass) < 0.05
                and abs(cached.ballast_z - spec.ballast_z) < 1e-5
                and np.allclose(cached.module_pos, spec.module_pos, atol=1e-5)):
            out = copy.deepcopy(spec)
            out.urdf_path = cached.urdf_path
            out.spawn_height = cached.spawn_height
            out.mass = cached.mass
            out.com_xyz = cached.com_xyz
            return out
    built, _ = build_asset_from_spec(spec, out_dir, clear_usd=True)
    return built


def build_robot_bank(bank_dir: Path, n_variants: int = 16, seed: int = 0) -> list[RobotSpec]:
    """Generate `n_variants` Sobol-sampled robot assets in `bank_dir/variant_XX` + `bank_manifest.yaml`."""
    bank_dir = bank_dir.resolve()
    bank_dir.mkdir(parents=True, exist_ok=True)
    specs = sample_robot_specs(n_variants, seed=seed)
    built: list[RobotSpec] = []
    for sp in specs:
        vdir = bank_dir / sp.name
        bsp, _ = build_asset_from_spec(sp, vdir, clear_usd=True)
        built.append(bsp)
    manifest = {
        "n_variants": len(built),
        "seed": seed,
        "variants": [sp.name for sp in built],
    }
    (bank_dir / "bank_manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    return built


def load_robot_bank(bank_dir: Path) -> list[RobotSpec]:
    """Load all RobotSpecs from an existing `bank_dir` (building default 16-variant bank if missing)."""
    bank_dir = bank_dir if bank_dir.is_absolute() else (REPO / bank_dir)
    manifest_p = bank_dir / "bank_manifest.yaml"
    if not manifest_p.exists():
        return build_robot_bank(bank_dir, n_variants=16, seed=0)
    manifest = yaml.safe_load(manifest_p.read_text())
    specs = []
    for name in manifest["variants"]:
        sp_path = bank_dir / name / "robot_spec.yaml"
        specs.append(RobotSpec.from_dict(yaml.safe_load(sp_path.read_text())))
    return specs

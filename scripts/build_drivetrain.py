"""Build swerve drivetrain URDFs from a component spec, a named preset, or a Sobol multi-robot bank.

    python scripts/build_drivetrain.py                                   # X2St 26" @ 130 lb (legacy YAML)
    python scripts/build_drivetrain.py --preset mk4n_l3_30x24            # named COTS preset -> assets/presets/<name>
    python scripts/build_drivetrain.py --all_presets                     # build all presets in presets.yaml
    python scripts/build_drivetrain.py --bank 16 --out assets/robot_bank # 16-variant multi-robot bank
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from frc_swerve.importer.urdf_postprocess import load_cfg, process  # noqa: E402
from frc_swerve.robot.builder import Body, ALU, BALLAST, DARK, ORANGE, TREAD, build_asset_from_spec, build_robot_bank, visual_box, visual_cyl  # noqa: E402
from frc_swerve.robot.drivetrain import MotorSpec  # noqa: E402
from frc_swerve.robot.spec import IN, LB, RobotSpec  # noqa: E402

KRAKEN = ("kraken", "0.1 0.1 0.12 1")


def build(spec: dict) -> tuple[str, dict]:
    """Build raw URDF from legacy drivetrain_x2st.yaml (supports both square `size` and rectangular `length`/`width`)."""
    fr, md, mo, gr = spec["frame"], spec["module"], spec["motors"], spec["gearing"]
    lx_in = float(fr.get("length", fr.get("size", 26.0)))
    wy_in = float(fr.get("width", fr.get("size", 26.0)))
    half_x, half_y = lx_in / 2 * IN, wy_in / 2 * IN
    inset_x = float(md.get("axis_inset_x", md.get("axis_inset", 2.0)))
    inset_y = float(md.get("axis_inset_y", md.get("axis_inset", 2.0)))
    ax_off = (lx_in / 2 - inset_x) * IN
    ay_off = (wy_in / 2 - inset_y) * IN
    wheel_r = md["wheel_diameter"] / 2 * IN
    wheel_w = md["wheel_width"] * IN
    steer_z = fr["tube_bottom_z"] * IN
    wl = md["wheel"]
    wheel_lb = wl["hub_lb"] + wl["tread_lb"] + wl["extra_lb"]
    static_lb = md["mass_no_motors_lb"] - wheel_lb - md["azimuth_lb"]
    assert static_lb > 0, "module part masses exceed the module total"

    base = Body()
    visuals = []
    t = fr["tube"]
    area = 2 * (t["height"] + t["width"]) * t["wall"] - 4 * t["wall"] ** 2
    rail_len_x = max(4.0, lx_in - 2 * 4.5)
    rail_len_y = max(4.0, wy_in - 2 * 4.5)
    rail_lb_x = area * rail_len_x * 0.0975
    rail_lb_y = area * rail_len_y * 0.0975
    zc = (fr["tube_bottom_z"] + t["height"] / 2) * IN
    cx = half_x - t["width"] / 2 * IN
    cy = half_y - t["width"] / 2 * IN
    for xyz, size, rlb in (([cx, 0, zc], [t["width"] * IN, rail_len_y * IN, t["height"] * IN], rail_lb_y),
                           ([-cx, 0, zc], [t["width"] * IN, rail_len_y * IN, t["height"] * IN], rail_lb_y),
                           ([0, cy, zc], [rail_len_x * IN, t["width"] * IN, t["height"] * IN], rail_lb_x),
                           ([0, -cy, zc], [rail_len_x * IN, t["width"] * IN, t["height"] * IN], rail_lb_x)):
        base.box(rlb * LB, size, xyz)
        visuals.append(visual_box(size, xyz, ALU))

    corners = {"fl": (1, 1), "fr": (1, -1), "bl": (-1, 1), "br": (-1, -1)}
    for key, (sx, sy) in corners.items():
        ax = np.array([sx * ax_off, sy * ay_off])
        u, v = np.array([-sx, 0.0]), np.array([0.0, -sy])
        sb = md["static_box"]
        p = ax + (u + v) * 0.25 * IN
        base.box(static_lb * LB, [sb[0] * IN, sb[1] * IN, sb[2] * IN], [p[0], p[1], md["static_z"] * IN])
        visuals.append(visual_box([sb[0] * IN, sb[1] * IN, 0.25 * IN], [p[0], p[1], (md["static_z"] + sb[2] / 2) * IN], ALU))
        for name, color in (("drive", KRAKEN), ("steer", KRAKEN)):
            m = mo[name]
            xy = mo[f"{name}_xy"]
            p = ax + u * xy[0] * IN + v * xy[1] * IN
            base.cylinder(m["mass_lb"] * LB, m["diameter"] / 2 * IN, m["length"] * IN, [p[0], p[1], mo["z"] * IN])
            visuals.append(visual_cyl(m["diameter"] / 2 * IN, m["length"] * IN, [p[0], p[1], mo["z"] * IN], "0 0 0", color))

    pg = spec["pigeon"]
    base.point(pg["mass_g"] / 1000, np.array(pg["xyz"]) * IN)
    visuals.append(visual_box([0.06, 0.05, 0.02], np.array(pg["xyz"]) * IN, ORANGE))

    az_lb, n = md["azimuth_lb"], 4
    moving_lb = n * (az_lb + wheel_lb)
    ballast_lb = spec["total_mass_lb"] - base.mass / LB - moving_lb
    if ballast_lb < 0:
        raise SystemExit(f"components already weigh {base.mass / LB + moving_lb:.1f} lb > total_mass_lb")
    bl = spec["ballast"]
    bsize = np.array(bl["size"]) * IN
    base.box(ballast_lb * LB, bsize, [0, 0, bl["z"] * IN])
    visuals.append(visual_box(bsize, [0, 0, bl["z"] * IN], BALLAST))

    parts = ['<?xml version="1.0"?>', '<robot name="swerve_x2st">',
             f'<link name="chassis">{base.urdf_inertial()}{"".join(visuals)}</link>']

    for key, (sx, sy) in corners.items():
        az = Body()
        az.box(az_lb * LB, [2.6 * IN, 2.4 * IN, 2.8 * IN], [0, 0, (md["azimuth_z"] - fr["tube_bottom_z"]) * IN])
        az_vis = visual_box([2.4 * IN, 0.3 * IN, 2.2 * IN], [0, 0.9 * IN, (md["azimuth_z"] - fr["tube_bottom_z"]) * IN], DARK) \
            + visual_box([2.4 * IN, 0.3 * IN, 2.2 * IN], [0, -0.9 * IN, (md["azimuth_z"] - fr["tube_bottom_z"]) * IN], DARK)
        parts.append(f'<link name="azimuth_{key}">{az.urdf_inertial()}{az_vis}</link>')
        wh = Body()
        wh.cylinder(wl["hub_lb"] * LB, 1.55 * IN, wheel_w, [0, 0, 0], axis="y", r_in=0.4375 * IN)
        wh.cylinder(wl["tread_lb"] * LB, wheel_r, wheel_w, [0, 0, 0], axis="y", r_in=1.55 * IN)
        wh.cylinder(wl["extra_lb"] * LB, 0.8 * IN, 0.4 * IN, [0, 0, 0], axis="y", r_in=0.25 * IN)
        parts.append(f'<link name="wheel_{key}">{wh.urdf_inertial()}'
                     f'{visual_cyl(wheel_r, wheel_w, [0, 0, 0], "1.5708 0 0", TREAD)}</link>')
        drive_axis = "0 -1 0" if sy < 0 else "0 1 0"
        parts.append(
            f'<joint name="steer_{key}" type="revolute"><origin xyz="{sx * ax_off:.6g} {sy * ay_off:.6g} {steer_z:.6g}" rpy="0 0 0"/>'
            f'<parent link="chassis"/><child link="azimuth_{key}"/><axis xyz="0 0 1"/>'
            '<limit effort="1000" velocity="1000" lower="-3.14159" upper="3.14159"/></joint>'
        )
        parts.append(
            f'<joint name="drive_{key}" type="continuous"><origin xyz="0 0 {wheel_r - steer_z:.6g}" rpy="0 0 0"/>'
            f'<parent link="azimuth_{key}"/><child link="wheel_{key}"/><axis xyz="{drive_axis}"/>'
            '<limit effort="1000" velocity="1000"/></joint>'
        )
    parts.append("</robot>")

    pin, spur = gr["first_stage"]
    first = spur / pin
    drive_ratio = first * gr["bevel"]
    dm = MotorSpec.get(mo["drive"]["model"])
    drive_gear_I = gr["drive_shaft_inertia"] * gr["bevel"] ** 2 + gr["drive_pinion_inertia"] * drive_ratio**2
    report = {
        "total_mass_lb": round((base.mass + n * (az.mass + wh.mass)) / LB, 3),
        "ballast_lb": round(ballast_lb, 2),
        "components_lb": round(spec["total_mass_lb"] - ballast_lb, 2),
        "com_height_in": round(float(base.com[2] / IN), 2),
        "chassis_yaw_inertia": round(float(base.inertia[2, 2]), 4),
        "wheel_spin_inertia": float(f"{wh.inertia[1, 1]:.4g}"),
        "module_xy_in": [round(ax_off / IN, 3), round(ay_off / IN, 3)],
        "wheel_radius_m": round(wheel_r, 5),
        "wheel_width_m": round(wheel_w, 5),
        "drive_ratio": round(drive_ratio, 4),
        "couple_ratio": round(first, 4),
        "steer_ratio": gr["steer_ratio"],
        "drive_gear_inertia": float(f"{drive_gear_I:.3g}"),
        "steer_gear_inertia": gr["steer_gear_inertia"],
        "free_speed_ft_s": round(dm.free_speed / 60 / drive_ratio * 2 * np.pi * wheel_r / 0.3048, 2),
    }
    return "\n".join(parts) + "\n", report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path, nargs="?", default=REPO / "frc_swerve/config/drivetrain_x2st.yaml")
    ap.add_argument("--preset", type=str, default=None, help="build a named preset from frc_swerve/config/presets.yaml")
    ap.add_argument("--all_presets", action="store_true", help="build all presets in frc_swerve/config/presets.yaml")
    ap.add_argument("--bank", type=int, default=None, help="build a Sobol bank of N heterogeneous robot variants")
    ap.add_argument("--seed", type=int, default=0, help="seed for --bank Sobol sampling")
    ap.add_argument("--bumper_z_bottom", type=float, default=None,
                    help="[in] override the bumper collider's ground clearance")
    ap.add_argument("--out", type=Path, default=None,
                    help="asset output dir (default depends on mode)")
    args = ap.parse_args()

    if args.bank is not None:
        out = args.out or (REPO / "assets" / "robot_bank")
        specs = build_robot_bank(out, n_variants=args.bank, seed=args.seed)
        print(f"[bank] built {len(specs)} heterogeneous robot variants in {out}:")
        for s in specs:
            lx, wy = s.frame_length_x / IN, s.frame_width_y / IN
            wd, bz = 2 * s.wheel_radius / IN, s.bumper_z_bottom / IN
            print(f"  {s.name}: {lx:.1f}x{wy:.1f} in, wheel {wd:.2f} in, bumper_z {bz:.2f} in, "
                  f"{s.mass / LB:.0f} lb, {s.drive_motor} {s.drive_ratio:.2f}:1 (couple {s.couple_ratio:+.2f})")
        return

    if args.all_presets:
        presets = yaml.safe_load((REPO / "frc_swerve/config/presets.yaml").read_text())
        root = args.out or (REPO / "assets" / "presets")
        for name in presets:
            sp = RobotSpec.from_preset(name)
            built, meta = build_asset_from_spec(sp, root / name)
            print(f"[preset] {name:<26} -> {built.urdf_path} ({meta['total_mass'] / LB:.1f} lb, "
                  f"wheel {2 * built.wheel_radius / IN:.2f} in, bumper_z {built.bumper_z_bottom / IN:.2f} in)")
        return

    if args.preset is not None:
        sp = RobotSpec.from_preset(args.preset)
        if args.bumper_z_bottom is not None:
            sp.bumper_z_bottom = args.bumper_z_bottom * IN
        out = args.out or (REPO / "assets" / "presets" / sp.name)
        built, meta = build_asset_from_spec(sp, out)
        print(f"[preset] {built.name} -> {out / 'robot.urdf'} ({meta['total_mass']:.2f} kg = {meta['total_mass'] / LB:.1f} lb)")
        return

    spec = yaml.safe_load(args.spec.read_text())
    urdf, report = build(spec)
    raw = REPO / "onshape" / args.spec.stem / "robot_raw.urdf"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(urdf)
    print(f"wrote {raw}")
    for k, v in report.items():
        print(f"  {k}: {v}")

    cfg = load_cfg()
    if args.bumper_z_bottom is not None:
        cfg["robot"]["bumper"]["z_bottom"] = args.bumper_z_bottom * IN
    checks = {
        "wheel.radius": (cfg["wheel"]["radius"], report["wheel_radius_m"]),
        "drive.ratio": (cfg["drive"]["ratio"], report["drive_ratio"]),
        "drive.couple_ratio": (cfg["drive"]["couple_ratio"], report["couple_ratio"]),
        "steer.ratio": (cfg["steer"]["ratio"], report["steer_ratio"]),
        "drive.motor": (cfg["drive"]["motor"], spec["motors"]["drive"]["model"]),
        "steer.motor": (cfg["steer"]["motor"], spec["motors"]["steer"]["model"]),
        "drive.gear_inertia": (cfg["drive"]["gear_inertia"], report["drive_gear_inertia"]),
        "steer.gear_inertia": (cfg["steer"]["gear_inertia"], report["steer_gear_inertia"]),
    }
    bad = {k: v for k, v in checks.items() if (v[0] != v[1] if isinstance(v[0], str) else abs(v[0] - v[1]) > 1e-3 * abs(v[1]) + 1e-9)}
    for k, (have, want) in bad.items():
        print(f"  MISMATCH robot.yaml {k}: {have} (spec says {want})")

    out = args.out.resolve() if args.out else (REPO / cfg["robot"]["urdf"]).parent
    meta = process(raw, out, cfg)
    print(f"post-processed -> {out / 'robot.urdf'} ({meta['total_mass']:.2f} kg = {meta['total_mass'] / LB:.1f} lb)")
    for w in meta["warnings"]:
        print(f"  WARNING: {w}")
    shutil.rmtree(out / "usd", ignore_errors=True)
    if bad:
        raise SystemExit("robot.yaml disagrees with the drivetrain spec (see MISMATCH above)")


if __name__ == "__main__":
    main()

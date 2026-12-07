#!/usr/bin/env python3
"""Export a robot-bound WPILib 2027 + CTRE Phoenix 6 learned odometry bundle.

Examples:
    # From a built-in RobotSpec preset:
    python scripts/export_wpilib2027.py \\
        --estimator_dir logs/estimator/2026-12-06_22-39-26_512x2_univ_cal \\
        --preset mk4n_l3_30x24 \\
        --out_dir src/main/deploy/swerve_estimator

    # Directly from CTRE Phoenix Tuner X generated TunerConstants.java:
    python scripts/export_wpilib2027.py \\
        --estimator_dir logs/estimator/2026-12-06_22-39-26_512x2_univ_cal \\
        --tuner_constants src/main/java/frc/robot/generated/TunerConstants.java \\
        --mass_lb 134.0 --bumper_z_in 2.0 --cg_z_in 6.5 \\
        --imu_xyz_in -2.0 1.5 3.8 \\
        --out_dir src/main/deploy/swerve_estimator
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frc_swerve.deploy.export import export_deployment_bundle
from frc_swerve.deploy.tuner_parser import parse_tuner_constants
from frc_swerve.robot.spec import IN, LB, RobotSpec


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimator_dir", type=Path, required=True, help="Trained estimator checkpoint directory")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", type=str, help="Named robot preset from frc_swerve/config/presets.yaml")
    src.add_argument("--spec_yaml", type=Path, help="YAML path (preset-style or serialized RobotSpec)")
    src.add_argument("--tuner_constants", type=Path, help="Path to CTRE Phoenix Tuner X TunerConstants.java")

    ap.add_argument("--out_dir", type=Path, required=True, help="Target deploy folder (e.g. src/main/deploy/swerve_estimator)")
    ap.add_argument("--name", type=str, default=None, help="Optional override for robot spec name")
    ap.add_argument("--mass_lb", type=float, default=None, help="Total robot weight including bumpers & battery [lb]")
    ap.add_argument("--bumper_z_in", type=float, default=None, help="Ground-to-bumper-bottom clearance [in]")
    ap.add_argument("--bumper_thickness_in", type=float, default=None, help="Bumper thickness per side [in]")
    ap.add_argument("--cg_z_in", type=float, default=None, help="Center-of-gravity height above carpet [in]")
    ap.add_argument("--imu_xyz_in", type=float, nargs=3, default=None, metavar=("X_IN", "Y_IN", "Z_IN"),
                    help="Pigeon 2 offset from robot geometric center [in]")
    ap.add_argument("--frame_length_in", type=float, default=None, help="Frame X length (without bumpers) [in]")
    ap.add_argument("--frame_width_in", type=float, default=None, help="Frame Y width (without bumpers) [in]")
    ap.add_argument("--drive_motor", type=str, default=None, help="Override drive motor key from motors.yaml")
    ap.add_argument("--steer_motor", type=str, default=None, help="Override steer motor key from motors.yaml")
    ap.add_argument("--no_int8", action="store_true", help="Skip dynamic int8 ONNX export")
    ap.add_argument("--fp16", action="store_true", help="Also export fp16 ONNX graph")
    ap.add_argument("--golden_ticks", type=int, default=200, help="Number of golden verification ticks (0 to skip)")
    return ap


def resolve_spec_from_args(args: argparse.Namespace) -> RobotSpec:
    if args.tuner_constants is not None:
        spec = parse_tuner_constants(
            args.tuner_constants,
            name=args.name,
            mass_lb=args.mass_lb if args.mass_lb is not None else 130.0,
            bumper_thickness_in=args.bumper_thickness_in if args.bumper_thickness_in is not None else 3.25,
            bumper_z_in=args.bumper_z_in if args.bumper_z_in is not None else 2.25,
            cg_z_in=args.cg_z_in if args.cg_z_in is not None else 5.5,
            imu_xyz_in=args.imu_xyz_in if args.imu_xyz_in is not None else (0.0, 0.0, 3.8),
            frame_length_in=args.frame_length_in,
            frame_width_in=args.frame_width_in,
            drive_motor=args.drive_motor,
            steer_motor=args.steer_motor,
        )
        return spec

    spec = RobotSpec.from_preset(str(args.spec_yaml if args.spec_yaml is not None else args.preset))
    if args.name is not None:
        spec.name = args.name
    if args.mass_lb is not None:
        spec.mass = float(args.mass_lb * LB)
    if args.bumper_z_in is not None:
        spec.bumper_z_bottom = float(args.bumper_z_in * IN)
    if args.bumper_thickness_in is not None:
        spec.bumper_thickness = float(args.bumper_thickness_in * IN)
    if args.cg_z_in is not None:
        spec.com_xyz = [spec.com_xyz[0], spec.com_xyz[1], float(args.cg_z_in * IN)]
        spec.ballast_z = float(args.cg_z_in * IN)
    if args.imu_xyz_in is not None:
        spec.imu_xyz = [float(v) * IN for v in args.imu_xyz_in]
    if args.frame_length_in is not None:
        spec.frame_length_x = float(args.frame_length_in * IN)
    if args.frame_width_in is not None:
        spec.frame_width_y = float(args.frame_width_in * IN)
    if args.drive_motor is not None:
        spec.drive_motor = args.drive_motor
    if args.steer_motor is not None:
        spec.steer_motor = args.steer_motor
    return spec


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    spec = resolve_spec_from_args(args)
    artifacts = export_deployment_bundle(
        args.estimator_dir,
        spec,
        args.out_dir,
        export_int8=not args.no_int8,
        export_fp16=args.fp16,
        golden_ticks=args.golden_ticks,
    )
    print(f"[export_wpilib2027] Exported bound bundle for '{spec.name}' -> {args.out_dir}")
    for key, path in artifacts.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {key:<12s}: {path.name} ({size_kb:,.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

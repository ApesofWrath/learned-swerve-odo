"""Parser for CTRE Phoenix Tuner X generated ``TunerConstants.java`` files.

Extracts swerve gearing, coupling ratio, wheel radius, slip/stator current, CAN bus,
Pigeon 2 ID & mount pose, steer encoder offsets, motor types, and 4-module geometry
into a calibrated :class:`frc_swerve.robot.spec.RobotSpec`.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from pathlib import Path

from ..robot.drivetrain import load_yaml
from ..robot.spec import IN, LB, RobotSpec

_UNIT_TO_METERS = {
    "Meters": 1.0,
    "Meter": 1.0,
    "Inches": IN,
    "Inch": IN,
    "Feet": 12.0 * IN,
    "Foot": 12.0 * IN,
    "Centimeters": 0.01,
    "Centimeter": 0.01,
    "Millimeters": 0.001,
    "Millimeter": 0.001,
}

_UNIT_TO_MPS = {
    "MetersPerSecond": 1.0,
    "FeetPerSecond": 12.0 * IN,
    "InchesPerSecond": IN,
}

_UNIT_TO_RADIANS = {
    "Radians": 1.0,
    "Radian": 1.0,
    "Degrees": math.pi / 180.0,
    "Degree": math.pi / 180.0,
    "Rotations": 2.0 * math.pi,
    "Rotation": 2.0 * math.pi,
}

_UNIT_TO_AMPS = {
    "Amps": 1.0,
    "Amp": 1.0,
}

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _strip_java_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _eval_numeric_expr(expr: str) -> float:
    """Safely evaluate Java numeric constant expressions like ``50.0 / 14.0 * 17.0 / 27.0``."""
    cleaned = expr.strip()
    # Strip trailing Java float/double suffixes (e.g. 3.125f, 12.0d) when followed by non-identifier
    cleaned = re.sub(r"(\d(?:\.\d*)?(?:[eE][+-]?\d+)?)[fFdD]\b", r"\1", cleaned)
    cleaned = cleaned.replace("_", "")
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError(f"Unsupported numeric expression in TunerConstants: {expr!r}")

    return _eval(tree)


def _parse_measure_or_number(rhs: str, unit_table: dict[str, float], default_scale: float = 1.0) -> float:
    rhs = rhs.strip().rstrip(";")
    # Match Units.<Unit>.of(expr) or <Unit>.of(expr)
    m = re.search(r"(?:Units\s*\.\s*)?([A-Za-z]+)\s*\.\s*of\s*\(([^()]+|\([^()]*\))\)", rhs)
    if m:
        unit_name, inner = m.group(1), m.group(2)
        if unit_name not in unit_table:
            raise ValueError(f"Unknown unit '{unit_name}' in expression {rhs!r}")
        return _eval_numeric_expr(inner) * unit_table[unit_name]
    # Match Units.inchesToMeters(expr) / Units.degreesToRadians(expr)
    m_conv = re.search(r"Units\s*\.\s*([A-Za-z]+)\s*\(([^()]+)\)", rhs)
    if m_conv:
        fn, inner = m_conv.group(1), m_conv.group(2)
        val = _eval_numeric_expr(inner)
        conv = {
            "inchesToMeters": IN,
            "feetToMeters": 12.0 * IN,
            "degreesToRadians": math.pi / 180.0,
            "rotationsToRadians": 2.0 * math.pi,
        }
        if fn in conv:
            return val * conv[fn]
    return _eval_numeric_expr(rhs) * default_scale


def _extract_field_rhs(clean_src: str, field_name: str) -> str | None:
    pattern = rf"\b{re.escape(field_name)}\s*=\s*([^;]+);"
    m = re.search(pattern, clean_src)
    return m.group(1).strip() if m else None


def parse_tuner_constants_metadata(java_source_or_path: str | Path) -> dict:
    """Parse raw constants + hardware metadata from a ``TunerConstants.java`` file or string."""
    p = Path(java_source_or_path) if not isinstance(java_source_or_path, str) or (
        "\n" not in java_source_or_path and Path(java_source_or_path).exists()
    ) else None
    raw_src = p.read_text(encoding="utf-8") if p is not None else str(java_source_or_path)
    clean = _strip_java_comments(raw_src)

    def req(name: str) -> str:
        rhs = _extract_field_rhs(clean, name)
        if rhs is None:
            raise ValueError(f"Required constant '{name}' not found in TunerConstants.java")
        return rhs

    couple_ratio = _eval_numeric_expr(req("kCoupleRatio"))
    drive_ratio = _eval_numeric_expr(req("kDriveGearRatio"))
    steer_ratio = _eval_numeric_expr(req("kSteerGearRatio"))
    wheel_radius_m = _parse_measure_or_number(req("kWheelRadius"), _UNIT_TO_METERS, default_scale=IN)

    slip_rhs = _extract_field_rhs(clean, "kSlipCurrent")
    slip_current_a = _parse_measure_or_number(slip_rhs, _UNIT_TO_AMPS, 1.0) if slip_rhs else 80.0

    speed_rhs = _extract_field_rhs(clean, "kSpeedAt12Volts")
    speed_12v_mps = _parse_measure_or_number(speed_rhs, _UNIT_TO_MPS, 1.0) if speed_rhs else None

    pigeon_rhs = _extract_field_rhs(clean, "kPigeonId")
    pigeon_id = int(round(_eval_numeric_expr(pigeon_rhs))) if pigeon_rhs else 0

    canbus_m = re.search(r'kCANBus\s*=\s*new\s+CANBus\s*\(\s*"([^"]*)"', clean)
    if not canbus_m:
        canbus_m = re.search(r'kCANBusName\s*=\s*"([^"]*)"', clean)
    can_bus = canbus_m.group(1) if canbus_m else ""

    # Closed-loop output mode (TorqueCurrentFOC vs Voltage)
    foc = "TorqueCurrentFOC" in clean or "withEnableFOC(true)" in clean

    # Module positions & encoder offsets in order [FL, FR, BL, BR]
    corners = ("FrontLeft", "FrontRight", "BackLeft", "BackRight")
    module_pos: list[list[float]] = []
    steer_offsets_rad: list[float] = []
    for c in corners:
        x_m = _parse_measure_or_number(req(f"k{c}XPos"), _UNIT_TO_METERS, default_scale=IN)
        y_m = _parse_measure_or_number(req(f"k{c}YPos"), _UNIT_TO_METERS, default_scale=IN)
        module_pos.append([x_m, y_m])
        off_rhs = _extract_field_rhs(clean, f"k{c}EncoderOffset")
        if off_rhs is not None:
            steer_offsets_rad.append(_parse_measure_or_number(off_rhs, _UNIT_TO_RADIANS, default_scale=2.0 * math.pi))
        else:
            steer_offsets_rad.append(0.0)

    # Infer motor types from comments / TalonFXS / kSpeedAt12Volts
    src_lower = raw_src.lower()
    if "falcon" in src_lower:
        drive_motor = "falcon500_foc" if foc else "falcon500"
    else:
        # Check free speed if available: Falcon ~6380 rpm vs Kraken X60 ~5785/6065 rpm
        drive_motor = "kraken_x60_foc" if foc else "kraken_x60"
        if speed_12v_mps is not None and wheel_radius_m > 1e-4:
            free_rpm = (speed_12v_mps / wheel_radius_m) * drive_ratio * 60.0 / (2.0 * math.pi)
            if free_rpm > 6200.0 and "kraken" not in src_lower:
                drive_motor = "falcon500"

    if "x44" in src_lower or "talonfxs" in src_lower or "minion" in src_lower:
        steer_motor = "kraken_x44_foc" if foc else "kraken_x44"
    elif "falcon" in src_lower and "kraken" not in src_lower:
        steer_motor = "falcon500_foc" if foc else "falcon500"
    else:
        steer_motor = "kraken_x60_foc" if foc else "kraken_x60"

    return {
        "couple_ratio": couple_ratio,
        "drive_ratio": drive_ratio,
        "steer_ratio": steer_ratio,
        "wheel_radius_m": wheel_radius_m,
        "slip_current_a": slip_current_a,
        "speed_12v_mps": speed_12v_mps,
        "pigeon_id": pigeon_id,
        "can_bus": can_bus,
        "foc": foc,
        "module_pos": module_pos,
        "steer_zero_offset": steer_offsets_rad,
        "drive_motor": drive_motor,
        "steer_motor": steer_motor,
    }


def parse_tuner_constants(
    java_source_or_path: str | Path,
    *,
    name: str | None = None,
    mass_lb: float = 130.0,
    bumper_thickness_in: float = 3.25,
    bumper_height_in: float = 5.0,
    bumper_z_in: float = 2.25,
    cg_z_in: float = 5.5,
    imu_xyz_in: tuple[float, float, float] | list[float] = (0.0, 0.0, 3.8),
    module_inset_in: float = 2.625,
    frame_length_in: float | None = None,
    frame_width_in: float | None = None,
    drive_motor: str | None = None,
    steer_motor: str | None = None,
) -> RobotSpec:
    """Convert a Phoenix Tuner X ``TunerConstants.java`` file into a :class:`RobotSpec`.

    Physical properties not stored in ``TunerConstants.java`` (robot weight, bumper clearance,
    CG height, IMU XY/Z lever arm from robot center) accept explicit keyword overrides with
    sensible FRC competition defaults.
    """
    meta = parse_tuner_constants_metadata(java_source_or_path)
    mpos = meta["module_pos"]
    xs = [pt[0] for pt in mpos]
    ys = [pt[1] for pt in mpos]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)

    lx = frame_length_in * IN if frame_length_in is not None else span_x + 2.0 * module_inset_in * IN
    wy = frame_width_in * IN if frame_width_in is not None else span_y + 2.0 * module_inset_in * IN

    motors_db = load_yaml("motors.yaml")
    d_motor = drive_motor or meta["drive_motor"]
    s_motor = steer_motor or meta["steer_motor"]
    if d_motor not in motors_db:
        raise KeyError(f"Unknown drive_motor {d_motor!r}. Known: {sorted(motors_db)}")
    if s_motor not in motors_db:
        raise KeyError(f"Unknown steer_motor {s_motor!r}. Known: {sorted(motors_db)}")

    if name is None:
        if isinstance(java_source_or_path, Path) or ("\n" not in str(java_source_or_path) and Path(java_source_or_path).exists()):
            stem = Path(java_source_or_path).stem.lower()
            name = f"tuner_{round(lx / IN)}x{round(wy / IN)}" if stem == "tunerconstants" else stem
        else:
            name = f"tuner_{round(lx / IN)}x{round(wy / IN)}"

    stator_lim = float(min(max(meta["slip_current_a"], 40.0), 120.0))
    return RobotSpec(
        name=name,
        frame_length_x=float(lx),
        frame_width_y=float(wy),
        bumper_thickness=float(bumper_thickness_in * IN),
        bumper_height=float(bumper_height_in * IN),
        bumper_z_bottom=float(bumper_z_in * IN),
        module_pos=[[float(x), float(y)] for x, y in mpos],
        steer_zero_offset=[float(v) for v in meta["steer_zero_offset"]],
        wheel_radius=float(meta["wheel_radius_m"]),
        mass=float(mass_lb * LB),
        com_xyz=[0.0, 0.0, float(cg_z_in * IN)],
        imu_xyz=[float(imu_xyz_in[0]) * IN, float(imu_xyz_in[1]) * IN, float(imu_xyz_in[2]) * IN],
        ballast_z=float(cg_z_in * IN),
        drive_motor=d_motor,
        drive_ratio=float(meta["drive_ratio"]),
        couple_ratio=float(meta["couple_ratio"]),
        drive_stator_limit=stator_lim,
        steer_motor=s_motor,
        steer_ratio=float(meta["steer_ratio"]),
    )

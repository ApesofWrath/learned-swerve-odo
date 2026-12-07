"""Generate a placeholder swerve URDF shaped like onshape-to-robot output.

Lets the whole pipeline (post-process -> Isaac -> train) run before the Onshape SIM assembly
exists. Right-side modules use mirrored mate axes on purpose, like real CAD, to exercise the
post-processor's axis normalization.

    python scripts/make_placeholder_robot.py && python scripts/postprocess_urdf.py onshape/placeholder/robot_raw.urdf --out assets/placeholder
"""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "onshape/placeholder/robot_raw.urdf"

# 27.5" square frame, MK4i-like modules, 4" wheels
HALF = 0.2921            # module offset from center [m] (23" wheelbase / 2)
R = 0.0508
CHASSIS_MASS = 52.0      # frame + electronics + battery + bumpers [kg]
AZ_MASS, WHEEL_MASS = 1.1, 0.25
STEER_Z = 0.075          # steer joint height above base origin
WHEEL_DROP = 0.085       # wheel center below steer joint


def box_inertia(m, x, y, z):
    return m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12


def inertial(m, ixx, iyy, izz, xyz="0 0 0"):
    return (f'<inertial><origin xyz="{xyz}" rpy="0 0 0"/><mass value="{m}"/>'
            f'<inertia ixx="{ixx:.6g}" ixy="0" ixz="0" iyy="{iyy:.6g}" iyz="0" izz="{izz:.6g}"/></inertial>')


def main():
    parts = ['<?xml version="1.0"?>', '<robot name="swerve">']
    ixx, iyy, izz = box_inertia(CHASSIS_MASS, 0.7, 0.7, 0.15)
    parts.append(
        f'<link name="chassis">{inertial(CHASSIS_MASS, ixx, iyy, izz, "0 0 0.02")}'
        '<visual><origin xyz="0 0 0.05"/><geometry><box size="0.70 0.70 0.05"/></geometry></visual>'
        '<visual><origin xyz="0 0 -0.02"/><geometry><box size="0.84 0.84 0.12"/></geometry></visual>'
        '<collision><origin xyz="0 0 0.05"/><geometry><box size="0.70 0.70 0.05"/></geometry></collision>'
        '</link>'
    )
    for key, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("bl", -1, 1), ("br", -1, -1)):
        mirrored = sy < 0
        steer_axis = "0 0 -1" if key == "br" else "0 0 1"       # one module mated upside down
        drive_axis = "0 -1 0" if mirrored else "0 1 0"            # mirrored modules
        ai = box_inertia(AZ_MASS, 0.08, 0.08, 0.12)
        parts.append(
            f'<link name="azimuth_{key}">{inertial(AZ_MASS, *ai, f"0 0 {-WHEEL_DROP / 2}")}'
            f'<visual><origin xyz="0 0 {-WHEEL_DROP / 2}"/><geometry><box size="0.03 0.07 {WHEEL_DROP}"/></geometry></visual>'
            f'<collision><origin xyz="0 0 {-WHEEL_DROP / 2}"/><geometry><box size="0.03 0.07 {WHEEL_DROP}"/></geometry></collision>'
            '</link>'
        )
        wi = (WHEEL_MASS * (3 * R * R + 0.038**2) / 12, WHEEL_MASS * R * R / 2, WHEEL_MASS * (3 * R * R + 0.038**2) / 12)
        parts.append(
            f'<link name="wheel_{key}">{inertial(WHEEL_MASS, *wi)}'
            f'<visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{R}" length="0.038"/></geometry></visual>'
            f'<collision><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{R}" length="0.038"/></geometry></collision>'
            '</link>'
        )
        parts.append(
            f'<joint name="steer_{key}" type="continuous"><origin xyz="{sx * HALF} {sy * HALF} {STEER_Z}" rpy="0 0 0"/>'
            f'<parent link="chassis"/><child link="azimuth_{key}"/><axis xyz="{steer_axis}"/>'
            '<limit effort="10" velocity="10"/></joint>'
        )
        parts.append(
            f'<joint name="drive_{key}" type="continuous"><origin xyz="0 0 {-WHEEL_DROP}" rpy="0 0 0"/>'
            f'<parent link="azimuth_{key}"/><child link="wheel_{key}"/><axis xyz="{drive_axis}"/>'
            '<limit effort="10" velocity="10"/></joint>'
        )
    parts.append("</robot>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

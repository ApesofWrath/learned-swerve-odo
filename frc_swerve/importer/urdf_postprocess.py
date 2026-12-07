"""Turn the raw onshape-to-robot URDF into the sim URDF + robot_meta.yaml.

What it does (no Isaac dependency, runs anywhere):
  * finds the 4 swerve modules from the joint names in robot.yaml
  * normalizes conventions so CAD orientation does not matter:
      - steer axis -> +Z (positive = CCW seen from above)
      - drive axis sign so positive = wheel rolls "forward" along the module heading
      - steer zero offset: angle of the rolling direction at q=0 (should be ~0 if the
        SIM assembly was posed with wheels pointing forward)
  * mimic joints (Onshape gear relations between dof_ mates) -> fixed, with a warning:
    gear stages belong in the motor model, not in the articulation
  * collisions -> primitives: wheel sphere/cylinder at the wheel center, bumper box on base
  * copies meshes next to the output URDF with relative paths
  * writes robot_meta.yaml (module positions, offsets, spawn height, mass) for the env
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
UP = np.array([0.0, 0.0, 1.0])


def rpy_to_mat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def origin_tf(elem: ET.Element | None) -> np.ndarray:
    T = np.eye(4)
    if elem is None:
        return T
    T[:3, 3] = [float(v) for v in elem.get("xyz", "0 0 0").split()]
    T[:3, :3] = rpy_to_mat([float(v) for v in elem.get("rpy", "0 0 0").split()])
    return T


def vec(elem: ET.Element | None, attr: str, default: str) -> np.ndarray:
    return np.array([float(v) for v in (elem.get(attr, default) if elem is not None else default).split()])


def fmt(v) -> str:
    return " ".join(f"{float(x) + 0.0:.6g}" for x in v)


class Urdf:
    def __init__(self, path: Path):
        self.path = path
        self.tree = ET.parse(path)
        self.root = self.tree.getroot()
        self.links = {l.get("name"): l for l in self.root.findall("link")}
        self.joints = {j.get("name"): j for j in self.root.findall("joint")}
        self.parent_joint = {j.find("child").get("link"): j for j in self.joints.values()}

    @property
    def base_link(self) -> str:
        roots = [n for n in self.links if n not in self.parent_joint]
        if len(roots) != 1:
            raise RuntimeError(f"expected one root link, found {roots}")
        return roots[0]

    def link_tf(self, link: str) -> np.ndarray:
        """Pose of a link frame in the base frame at q = 0."""
        T = np.eye(4)
        while link in self.parent_joint:
            j = self.parent_joint[link]
            T = origin_tf(j.find("origin")) @ T
            link = j.find("parent").get("link")
        return T

    def joint_tf(self, name: str) -> np.ndarray:
        j = self.joints[name]
        return self.link_tf(j.find("parent").get("link")) @ origin_tf(j.find("origin"))

    def subtree_mass(self, link: str) -> float:
        m = self.mass(link)
        for j in self.joints.values():
            if j.find("parent").get("link") == link:
                m += self.subtree_mass(j.find("child").get("link"))
        return m

    def mass(self, link: str) -> float:
        m = self.links[link].find("inertial/mass")
        return float(m.get("value")) if m is not None else 0.0


def process(raw_urdf: Path, out_dir: Path, cfg: dict) -> dict:
    u = Urdf(raw_urdf)
    warnings: list[str] = []
    base = cfg["robot"].get("base_link") or u.base_link

    # -- gear relations -> fixed --------------------------------------------------------
    for j in u.joints.values():
        mimic = j.find("mimic")
        if mimic is not None:
            warnings.append(
                f"joint '{j.get('name')}' mimics '{mimic.get('joint')}' (Onshape gear relation): made FIXED."
                " Model gear stages with ratio/gear_inertia in robot.yaml instead."
            )
            j.remove(mimic)
            j.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "joint_properties"):
                for e in j.findall(tag):
                    j.remove(e)

    wheel_cfg = cfg["wheel"]
    radius = float(wheel_cfg["radius"])
    modules_meta = {}
    for key, mod in cfg["modules"].items():
        for jn in (mod["steer_joint"], mod["drive_joint"]):
            if jn not in u.joints:
                raise RuntimeError(
                    f"module '{key}': joint '{jn}' not in URDF. Joints found: {sorted(u.joints)}."
                    " Name the Onshape mates dof_<joint> (see docs/ONSHAPE_SETUP.md)."
                )
        steer, drive = u.joints[mod["steer_joint"]], u.joints[mod["drive_joint"]]
        for j in (steer, drive):
            if j.get("type") not in ("continuous", "revolute"):
                raise RuntimeError(f"joint '{j.get('name')}' is {j.get('type')}, expected continuous/revolute")
            j.set("type", "continuous")
            for lim in j.findall("limit"):
                lim.attrib.pop("lower", None)
                lim.attrib.pop("upper", None)
                lim.set("velocity", "1000")
                lim.set("effort", "1000")

        # steer axis -> +Z in base frame
        T_s = u.joint_tf(steer.get("name"))
        a_s = T_s[:3, :3] @ vec(steer.find("axis"), "xyz", "1 0 0")
        if abs(abs(a_s @ UP) - 1.0) > 0.02:
            warnings.append(f"{key}: steer axis {a_s.round(3)} is not vertical")
        if a_s @ UP < 0:
            steer.find("axis").set("xyz", fmt(-vec(steer.find("axis"), "xyz", "1 0 0")))

        # drive axis -> positive rolls forward along the module heading
        T_d = u.joint_tf(drive.get("name"))
        a_d = T_d[:3, :3] @ vec(drive.find("axis"), "xyz", "1 0 0")
        if abs(a_d @ UP) > 0.02:
            warnings.append(f"{key}: drive axis {a_d.round(3)} is not horizontal")
        roll_dir = np.cross(a_d, UP)
        steer_offset = math.atan2(roll_dir[1], roll_dir[0])
        # pick the sign that makes the offset closest to 0 (wheel "forward" = robot +X)
        if abs(steer_offset) > math.pi / 2:
            drive.find("axis").set("xyz", fmt(-vec(drive.find("axis"), "xyz", "1 0 0")))
            a_d = -a_d
            roll_dir = -roll_dir
            steer_offset = math.atan2(roll_dir[1], roll_dir[0])
        if abs(steer_offset) > math.radians(2):
            warnings.append(
                f"{key}: wheel not pointing forward at zero pose (offset {math.degrees(steer_offset):.1f} deg)."
                " Recorded as steer_zero_offset; better to pose the SIM assembly with wheels forward."
            )

        # wheel center: wheel COM projected onto the drive axis line (in base frame)
        wheel_link = drive.find("child").get("link")
        T_w = u.link_tf(wheel_link)
        inert = u.links[wheel_link].find("inertial/origin")
        com_b = (T_w @ np.append(vec(inert, "xyz", "0 0 0"), 1.0))[:3]
        p_axis = T_d[:3, 3]
        a_unit = a_d / np.linalg.norm(a_d)
        center_b = p_axis + a_unit * ((com_b - p_axis) @ a_unit)

        modules_meta[key] = {
            "steer_joint": steer.get("name"),
            "drive_joint": drive.get("name"),
            "wheel_link": wheel_link,
            "position": [round(float(T_s[0, 3]), 5), round(float(T_s[1, 3]), 5)],
            "wheel_center": [round(float(c), 5) for c in center_b],
            "steer_zero_offset": round(steer_offset, 6),
            "_wheel_center_local": (np.linalg.inv(T_w) @ np.append(center_b, 1.0))[:3],
            "_wheel_axis_local": np.linalg.inv(T_w)[:3, :3] @ a_unit,
        }

    centers = np.array([m["wheel_center"] for m in modules_meta.values()])
    if np.ptp(centers[:, 2]) > 0.003:
        warnings.append(f"wheel centers are at different heights: {centers[:, 2].round(4)}")
    floor_z = float(centers[:, 2].mean()) - radius  # floor height in base frame

    # -- collisions -----------------------------------------------------------------------
    if cfg["robot"].get("strip_collisions", True):
        for link in u.links.values():
            for c in link.findall("collision"):
                link.remove(c)
        bump = cfg["robot"]["bumper"]
        add_collision(
            u.links[base], np.array([0.0, 0.0, floor_z + bump["z_bottom"] + bump["height"] / 2]), None,
            ET.Element("box", size=fmt([bump["length"], bump["width"], bump["height"]])),
        )
    for m in modules_meta.values():
        link = u.links[m["wheel_link"]]
        for c in link.findall("collision"):
            link.remove(c)
        kind = wheel_cfg.get("collision", "sphere")
        if kind == "sphere":
            add_collision(link, m["_wheel_center_local"], None, ET.Element("sphere", radius=f"{radius:.6g}"))
        elif kind == "cylinder":
            # URDF cylinders are along local Z: rotate Z onto the wheel axis
            add_collision(link, m["_wheel_center_local"], z_to(m["_wheel_axis_local"]),
                          ET.Element("cylinder", radius=f"{radius:.6g}", length=f"{wheel_cfg['width']:.6g}"))
        # "mesh": keep whatever the raw URDF had (not recommended: faceted rolling)

    # -- meshes ---------------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    for mesh in u.root.iter("mesh"):
        fn = mesh.get("filename")
        src = resolve_mesh(fn, raw_urdf.parent)
        dst = out_dir / "meshes" / src.name
        dst.parent.mkdir(exist_ok=True)
        if src.exists():
            shutil.copy2(src, dst)
        else:
            warnings.append(f"mesh not found: {fn}")
        mesh.set("filename", f"meshes/{src.name}")

    ET.indent(u.tree, "  ")
    u.tree.write(out_dir / "robot.urdf", xml_declaration=True, encoding="utf-8")

    total_mass = u.subtree_mass(base)
    meta = {
        "base_link": base,
        "total_mass": round(total_mass, 4),
        "wheel_radius": radius,
        "spawn_height": round(-floor_z + float(cfg["robot"].get("spawn_height", 0.0)), 5),
        "modules": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in modules_meta.items()},
        "other_joints": sorted(
            n for n, j in u.joints.items()
            if j.get("type") != "fixed"
            and n not in {m[k] for m in modules_meta.values() for k in ("steer_joint", "drive_joint")}
        ),
        "warnings": warnings,
    }
    with open(out_dir / "robot_meta.yaml", "w") as f:
        f.write("# generated by frc_swerve/importer/urdf_postprocess.py - do not edit\n")
        yaml.safe_dump(meta, f, sort_keys=False)
    return meta


def add_collision(link: ET.Element, xyz, rpy, geom: ET.Element):
    col = ET.SubElement(link, "collision")
    ET.SubElement(col, "origin", xyz=fmt(xyz), rpy=fmt(rpy if rpy is not None else [0, 0, 0]))
    ET.SubElement(ET.SubElement(col, "geometry"), geom.tag, geom.attrib)


def z_to(axis: np.ndarray) -> list[float]:
    """rpy rotating local Z onto `axis`."""
    a = axis / np.linalg.norm(axis)
    pitch = math.atan2(math.hypot(a[0], a[1]), a[2])
    yaw = math.atan2(a[1], a[0])
    return [0.0, pitch, yaw]


def resolve_mesh(filename: str, base_dir: Path) -> Path:
    if filename.startswith("package://"):
        rel = filename[len("package://"):].split("/", 1)[-1]
        for cand in (base_dir / rel, base_dir / filename[len("package://"):]):
            if cand.exists():
                return cand
        return base_dir / rel
    if filename.startswith("file://"):
        return Path(filename[len("file://"):])
    p = Path(filename)
    return p if p.is_absolute() else base_dir / p


def load_cfg() -> dict:
    with open(REPO / "frc_swerve/config/robot.yaml") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_urdf", type=Path, nargs="?", default=REPO / "onshape/robot_raw.urdf")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default: dir of robot.yaml:robot.urdf)")
    args = ap.parse_args()
    cfg = load_cfg()
    out = args.out or (REPO / cfg["robot"]["urdf"]).parent
    meta = process(args.raw_urdf.resolve(), out, cfg)
    print(f"wrote {out / 'robot.urdf'}  base={meta['base_link']}  mass={meta['total_mass']:.2f} kg")
    for k, m in meta["modules"].items():
        print(f"  {k}: pos={m['position']}  steer_offset={math.degrees(m['steer_zero_offset']):+.1f} deg")
    for w in meta["warnings"]:
        print(f"  WARNING: {w}")


if __name__ == "__main__":
    main()

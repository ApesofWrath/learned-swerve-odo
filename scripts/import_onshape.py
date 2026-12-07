"""Onshape -> URDF -> sim-ready URDF, in one command.

    python scripts/import_onshape.py            # fetch from Onshape (needs onshape/.env) + post-process
    python scripts/import_onshape.py --cached   # re-run post-processing only (no API calls)

Steps: onshape-to-robot onshape/  ->  onshape/robot_raw.urdf + meshes
       urdf_postprocess            ->  assets/robot/robot.urdf + robot_meta.yaml
       clear assets/robot/usd      ->  Isaac re-converts the USD on next launch
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from frc_swerve.importer.urdf_postprocess import load_cfg, process  # noqa: E402


def load_env(path: Path):
    if not path.exists():
        sys.exit(f"{path} missing: copy onshape/.env.example and add your Onshape API keys")
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help="skip the Onshape download")
    args = ap.parse_args()
    robot_dir = REPO / "onshape"

    if not args.cached:
        load_env(robot_dir / ".env")
        exe = shutil.which("onshape-to-robot") or str(Path(sys.executable).parent / "onshape-to-robot")
        subprocess.run([exe, str(robot_dir)], check=True)

    cfg = load_cfg()
    out = (REPO / cfg["robot"]["urdf"]).parent
    meta = process(robot_dir / "robot_raw.urdf", out, cfg)
    shutil.rmtree(out / "usd", ignore_errors=True)

    print(f"\nrobot.urdf: base '{meta['base_link']}', {meta['total_mass']:.2f} kg, spawn z {meta['spawn_height']:.4f} m")
    for k, m in meta["modules"].items():
        print(f"  {k}: {m['steer_joint']}/{m['drive_joint']}  pos {m['position']}  wheel {m['wheel_link']}")
    if meta["other_joints"]:
        print(f"  other dofs (held rigid in sim): {meta['other_joints']}")
    for w in meta["warnings"]:
        print(f"  WARNING: {w}")
    if meta["total_mass"] < 20:
        print("  WARNING: total mass looks low - are materials assigned to all parts in Onshape?")


if __name__ == "__main__":
    main()

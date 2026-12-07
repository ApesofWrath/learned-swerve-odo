"""CLI shim: see frc_swerve/importer/urdf_postprocess.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frc_swerve.importer.urdf_postprocess import main  # noqa: E402

if __name__ == "__main__":
    main()

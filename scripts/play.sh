#!/usr/bin/env bash
# Play / export the trained swerve controller with IsaacLab's RSL-RL script. Extra args pass through, e.g.
#   scripts/play.sh --num_envs 16 --viz kit              (latest run; viewer)
#   scripts/play.sh --num_envs 16 --load_run <run_dir>   (headless by default in Isaac Lab 3.0; --headless also accepted)
# Writes logs/rsl_rl/frc_swerve_velocity/<run>/exported/policy.pt + policy.onnx
set -euo pipefail
cd "$(dirname "$0")/.."
source "${ISAACLAB_ENV:-$HOME/env_isaaclab}/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES
exec python "${ISAACLAB_PATH:-$HOME/IsaacLab}/scripts/reinforcement_learning/rsl_rl/play.py" \
    --task "${TASK:-FRC-Swerve-Velocity-v0}" --external_callback frc_swerve.register "$@"

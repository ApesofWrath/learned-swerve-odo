#!/usr/bin/env bash
# Train the swerve controller with IsaacLab's RSL-RL script. Extra args pass through, e.g.
#   scripts/train.sh --num_envs 4096 --max_iterations 1500
#   scripts/train.sh env.action_mode=voltage env.residual=false     (hydra overrides)
set -euo pipefail
cd "$(dirname "$0")/.."
source "${ISAACLAB_ENV:-$HOME/env_isaaclab}/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES
export HEADLESS="${HEADLESS:-1}"
exec python "${ISAACLAB_PATH:-$HOME/IsaacLab}/scripts/reinforcement_learning/rsl_rl/train.py" \
    --task "${TASK:-FRC-Swerve-Velocity-v0}" --external_callback frc_swerve.register "$@"

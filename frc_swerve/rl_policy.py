"""Load a trained RSL-RL controller for batched use inside scripts (eval, estimator data)."""

from __future__ import annotations

import importlib.metadata as metadata
from pathlib import Path

import torch


def load_runner_policy(env, agent_cfg, checkpoint: str | Path):
    """Return (policy, reset, runner). `env` is an RslRlVecEnvWrapper.

    policy(obs_tensordict) -> actions for all envs; reset(dones) clears recurrent state of finished
    episodes (no-op for MLP actors).
    """
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    def reset(dones: torch.Tensor | None = None):
        if hasattr(policy, "reset"):
            policy.reset(dones)

    return policy, reset, runner

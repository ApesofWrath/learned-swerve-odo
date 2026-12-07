import gymnasium as gym

from . import agents

gym.register(
    id="FRC-Swerve-Velocity-v0",
    entry_point=f"{__name__}.swerve_env:SwerveEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.swerve_env_cfg:SwerveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SwervePPORunnerCfg",
    },
)

gym.register(
    id="FRC-Swerve-Velocity-MLP-v0",
    entry_point=f"{__name__}.swerve_env:SwerveEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.swerve_env_cfg:SwerveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SwervePPOMLPRunnerCfg",
    },
)

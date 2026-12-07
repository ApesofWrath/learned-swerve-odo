from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlRNNModelCfg


@configclass
class SwervePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # 50 Hz control: 24 steps = 0.48 s of experience per env per iteration
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "frc_swerve_velocity"
    # asymmetric actor-critic: the actor only sees what the robot controller has
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    # GRU actor: memory for what one tick cannot show (backlash state, traction, battery, latency)
    actor = RslRlRNNModelCfg(
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
        hidden_dims=[256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.15),  # start near the tuned stack
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,  # entropy bonus inflated exploration noise on the GRU actor; keep 0.0
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,  # 50 Hz: ~2 s horizon
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SwervePPOMLPRunnerCfg(SwervePPORunnerCfg):
    """Same as SwervePPORunnerCfg with a feed-forward (MLP) actor instead of the GRU."""

    experiment_name = "frc_swerve_velocity"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3),
    )

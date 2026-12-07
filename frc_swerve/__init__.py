"""FRC swerve drive simulation, controller and estimator training for Isaac Lab."""

import os
import sys


def _zero_init_recurrent_actor():
    """Make the GRU actor's output layer start at exactly zero.

    The controller is a residual on top of the tuned classical stack: with a zero output layer,
    iteration 0 *is* the classical controller and PPO only moves away from it where that helps.
    (Default PyTorch init gives a random non-zero residual from the start.)
    """
    import torch
    from rsl_rl.models import rnn_model

    if getattr(rnn_model.RNNModel, "_frc_zero_init", False):
        return
    orig_init = rnn_model.RNNModel.__init__

    def init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        last = [m for m in self.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        # Fixed exploration noise: a learnable std drifted 0.03 -> 0.15 without an entropy bonus,
        # and noise that large costs ~35% of the reward on this drivetrain. FRC_FIXED_STD=0 to learn it.
        if os.environ.get("FRC_FIXED_STD", "1") == "1" and getattr(self, "distribution", None) is not None:
            for name in ("std_param", "log_std_param"):
                if hasattr(self.distribution, name):
                    getattr(self.distribution, name).requires_grad_(False)

    rnn_model.RNNModel.__init__ = init
    rnn_model.RNNModel._frc_zero_init = True


def register() -> list[str]:
    """`--external_callback frc_swerve.register` hook for IsaacLab's train/play scripts."""
    from . import tasks  # noqa: F401  (registers gym envs)

    _zero_init_recurrent_actor()
    return sys.argv[1:]

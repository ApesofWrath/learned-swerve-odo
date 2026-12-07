"""Pick the best checkpoint of a run by deterministic evaluation (rejects regressions after the fact).

    python scripts/select_checkpoint.py --headless --run logs/rsl_rl/frc_swerve_velocity/<run> env.action_mode=chassis \\
        env.estimator_path=<estimator>

PPO keeps whatever its last update produced, even if that is worse. This scores every saved
checkpoint (and the zero-residual classical stack) on a *selection* seed - different from the
seed eval_policy.py reports on - with the noise-free policy, and prints a ranking. Score =
lin err + 0.5 * yaw err + 0.3 * slip (lower is better).
"""

import argparse
import re
import sys
from pathlib import Path

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run", type=str, required=True)
parser.add_argument("--every", type=int, default=100, help="evaluate checkpoints whose iteration is a multiple of this")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seconds", type=float, default=8.0)
parser.add_argument("--seed", type=int, default=1234, help="selection seed (eval_policy reports on seed 7)")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def score_rollout(env, act_fn, reset_fn, seconds, seed):
    u = env.unwrapped
    torch.manual_seed(seed)
    with torch.inference_mode():
        obs, _ = env.reset()
    reset_fn(None)
    lin, yaw, slip = [], [], []
    with torch.inference_mode():
        for _ in range(int(seconds / u.step_dt)):
            obs, _, dones, _ = env.step(act_fn(obs))
            reset_fn(dones)
            v = u.robot.data.root_link_lin_vel_b.torch
            w = u.robot.data.root_link_ang_vel_b.torch[:, 2]
            lin.append(torch.linalg.norm(u.cmd[:, :2] - v[:, :2], dim=1))
            yaw.append((u.cmd[:, 2] - w).abs())
            slip.append(u.slip.mean(1))
    l, y, s = torch.stack(lin).mean().item(), torch.stack(yaw).mean().item(), torch.stack(slip).mean().item()
    return l + 0.5 * y + 0.3 * s, l, y, s


def main():
    from frc_swerve.rl_policy import load_runner_policy

    run = Path(args_cli.run)
    ckpts = sorted((int(re.search(r"model_(\d+)\.pt", p.name).group(1)), p) for p in run.glob("model_*.pt"))
    if not ckpts:
        raise SystemExit(f"no model_*.pt checkpoints found in {run}")
    last = ckpts[-1][0]
    ckpts = [(i, p) for i, p in ckpts if i % args_cli.every == 0 or i == last]
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        zeros = torch.zeros(u.num_envs, u.cfg.action_space, device=u.device)
        # build the runner before any rollout: it reads observations outside inference mode
        _, _, runner = load_runner_policy(env, agent_cfg, ckpts[0][1])
        results = [("classical", *score_rollout(env, lambda o: zeros, lambda d: None, args_cli.seconds, args_cli.seed))]
        print(f"[select] classical: score {results[0][1]:.4f} (lin {results[0][2]:.3f} yaw {results[0][3]:.3f} "
              f"slip {results[0][4]:.3f})")
        for it, path in ckpts:
            runner.load(str(path))
            pol = runner.get_inference_policy(device=u.device)

            def rst(d, pol=pol):
                if hasattr(pol, "reset"):
                    pol.reset(d)

            r = score_rollout(env, pol, rst, args_cli.seconds, args_cli.seed)
            results.append((f"model_{it}", *r))
            print(f"[select] model_{it:5d}: score {r[0]:.4f} (lin {r[1]:.3f} yaw {r[2]:.3f} slip {r[3]:.3f})")
        results.sort(key=lambda x: x[1])
        print("[select] ranking (best first): " + ", ".join(f"{n} {s:.4f}" for n, s, *_ in results[:5]))
        best = next(n for n, *_ in results if n != "classical")
        print(f"[select] BEST_CHECKPOINT {run / (best + '.pt')}")
        print(f"[select] best overall: {results[0][0]}")
        env.close()


if __name__ == "__main__":
    main()

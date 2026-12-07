"""Export a trained controller and compare it head-to-head with the classical IK controller.

    python scripts/eval_policy.py --headless --checkpoint logs/rsl_rl/frc_swerve_velocity/<run>/model_2499.pt

1. Loads the checkpoint with the RSL-RL runner and exports <run>/exported/policy.pt (TorchScript)
   and policy.onnx, then checks the TorchScript file reproduces the runner's actions.
2. Runs the classical controller (zero residual) and the policy on identical conditions: same
   env instances (same friction/mass/CoM randomization), same seed for commands, noise and latency.
"""

import argparse
import sys
import warnings
from pathlib import Path

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def rollout(env, act_fn, seconds, seed, reset_fn=lambda d: None):
    """Run all envs for `seconds` from a seeded reset; return per-sample metric tensors."""
    u = env.unwrapped
    torch.manual_seed(seed)
    with torch.inference_mode():  # env buffers become inference tensors after the first rollout
        obs, _ = env.reset()
    reset_fn(None)
    m = {k: [] for k in ("lin_err", "ang_err", "slip", "supply", "vbus_min", "cmd_speed", "reward")}
    browned = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    tipped = 0
    with torch.inference_mode():
        for _ in range(int(seconds / u.step_dt)):
            obs, rew, dones, extras = env.step(act_fn(obs))
            m["reward"].append(rew.clone())
            reset_fn(dones)
            v = u.robot.data.root_link_lin_vel_b.torch
            w = u.robot.data.root_link_ang_vel_b.torch[:, 2]
            m["lin_err"].append(torch.linalg.norm(u.cmd[:, :2] - v[:, :2], dim=1))
            m["ang_err"].append((u.cmd[:, 2] - w).abs())
            m["slip"].append(u.slip.mean(1))
            m["supply"].append(u.dt_model.total_supply.squeeze(1))
            m["vbus_min"].append(u.dt_model.v_bus.squeeze(1))
            m["cmd_speed"].append(torch.linalg.norm(u.cmd[:, :2], dim=1))
            browned |= u.dt_model.browned_out
            tipped += int(u.reset_terminated.sum())
    out = {k: torch.stack(v) for k, v in m.items()}
    out["browned"] = browned
    out["tipped"] = tipped
    return out


def summarize(name, r):
    lin, ang = r["lin_err"], r["ang_err"]
    return (f"  {name:<10} lin err {lin.mean():.3f} m/s (p95 {torch.quantile(lin.flatten()[::7], 0.95):.3f})"
            f" | yaw err {ang.mean():.3f} rad/s | slip {r['slip'].mean():.3f} m/s"
            f" | battery {r['supply'].mean():5.1f} A avg | min bus {r['vbus_min'].min():.2f} V"
            f" | brownout envs {int(r['browned'].sum())}/{r['browned'].numel()} | tipped {r['tipped']}"
            f" | training reward/env {r['reward'].sum(0).mean():.2f}")


def main():
    from frc_swerve.rl_policy import load_runner_policy

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped

        ckpt = Path(args_cli.checkpoint).resolve()
        policy, reset_policy, runner = load_runner_policy(env, agent_cfg, ckpt)
        export_dir = ckpt.parent / "exported"
        runner.export_policy_to_jit(path=str(export_dir), filename="policy.pt")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            runner.export_policy_to_onnx(path=str(export_dir), filename="policy.onnx")
        print(f"[eval] exported {export_dir}/policy.pt and policy.onnx")

        # the TorchScript file (single robot, keeps its own recurrent state) must reproduce the runner
        jit = torch.jit.load(str(export_dir / "policy.pt"), map_location=u.device).eval()
        with torch.inference_mode():
            obs, _ = env.reset()
        reset_policy(None)
        if hasattr(jit, "reset"):
            jit.reset()
        with torch.inference_mode():
            diffs = []
            for _ in range(5):  # a few ticks so the recurrent state is exercised
                a_runner = policy(obs)
                a_jit = jit(obs["policy"][:1])
                diffs.append((a_runner[:1] - a_jit).abs().max().item())
                obs, _, dones, _ = env.step(a_runner)
                reset_policy(dones)
        print(f"[eval] TorchScript vs runner over 5 ticks, max |diff| = {max(diffs):.2e} "
              f"(input: obs['policy'] {tuple(obs['policy'].shape[1:])} per robot)")

        zeros = torch.zeros(u.num_envs, u.cfg.action_space, device=u.device)
        base = rollout(env, lambda o: zeros, args_cli.seconds, args_cli.seed)
        pol = rollout(env, policy, args_cli.seconds, args_cli.seed, reset_policy)
        print(f"[eval] {u.num_envs} envs x {args_cli.seconds:.0f} s at {1 / u.step_dt:.0f} Hz, identical seeds; "
              f"mean command {base['cmd_speed'].mean():.2f} m/s (policy run {pol['cmd_speed'].mean():.2f})")
        print(summarize("classical", base))
        print(summarize("policy", pol))
        for k in ("lin_err", "ang_err", "slip"):
            b, p = base[k].mean(), pol[k].mean()
            print(f"  {k}: {100 * (p - b) / b:+.1f}%")
        env.close()


if __name__ == "__main__":
    main()

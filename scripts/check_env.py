"""Smoke test: run the classical inverse-kinematics controller (zero residual) and report.

    python scripts/check_env.py --num_envs 64 --headless
    python scripts/check_env.py --num_envs 4 --viz kit    # with the Kit viewer
"""

import argparse
import sys

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from frc_swerve.robot.drivetrain import wrap_to_pi
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--cmd", type=float, nargs=3, default=None, metavar=("VX", "VY", "W"),
                    help="hold a fixed command (field-relative unless the env drew robot-relative) instead of random ones")
parser.add_argument("--trace", action="store_true", help="print one env every 0.1 s")
parser.add_argument("--trace_env", type=int, default=0)
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        robot_src = u.cfg.robot_bank or u.cfg.robot_spec or "robot.yaml"
        print(f"[check] obs {env.observation_space}  act {env.action_space}")
        print(f"[check] robot={robot_src}, max speed {u.max_speed_b.mean().item():.2f} m/s, "
              f"max wheel {u.max_wheel_vel_b.mean().item():.1f} rad/s, mass {u.mass_nom.mean().item():.1f} kg")
        env.reset()
        if args_cli.cmd is not None:
            u.cmd_target[:] = torch.tensor(args_cli.cmd, device=u.device)
            u.cmd_timer[:] = 1e9
            u.cmd_ramped[:] = False
        E = args_cli.trace_env
        zeros = torch.zeros(env.action_space.shape, device=u.device)
        steps = int(args_cli.seconds / u.step_dt)
        stats = {"lin_err": [], "ang_err": [], "slip": [], "vbus": [], "cmd_speed": [], "util": []}
        with torch.inference_mode():
            for i in range(steps):
                _, rew, term, trunc, _ = env.step(zeros)
                v = u.robot.data.root_link_lin_vel_b.torch
                w = u.robot.data.root_link_ang_vel_b.torch[:, 2]
                stats["lin_err"].append(torch.linalg.norm(u.cmd[:, :2] - v[:, :2], dim=1))
                stats["ang_err"].append((u.cmd[:, 2] - w).abs())
                stats["slip"].append(u.slip.mean(1))
                stats["vbus"].append(u.dt_model.v_bus.squeeze(1))
                stats["cmd_speed"].append(torch.linalg.norm(u.cmd[:, :2], dim=1))
                # fraction of max wheel speed the command needs on the fastest module
                mv = u.baseline_module_vectors(u.cmd)
                need = torch.sqrt(mv[:, :4] ** 2 + mv[:, 4:] ** 2).amax(1)
                stats["util"].append(need)
                if args_cli.trace and i % 5 == 0:
                    az, _, wv = u._joint_state()
                    print(f"[trace] t={i * u.step_dt:5.2f} cmd={[round(x, 2) for x in u.cmd[E].tolist()]} "
                          f"v={[round(x, 2) for x in v[E, :2].tolist()]} w={w[E].item():5.2f} "
                          f"slip={[round(x, 2) for x in u.slip[E].tolist()]} "
                          f"azerr={[round(x, 2) for x in wrap_to_pi(u.azimuth_cmd[E] - az[E]).tolist()]} "
                          f"wv={[round(x, 1) for x in wv[E].tolist()]} wvcmd={[round(x, 1) for x in u.wheel_cmd[E].tolist()]} "
                          f"vbus={u.dt_model.v_bus[E].item():.1f} bo={int(u.dt_model.in_brownout[E].item())}")
                if i % int(1.0 / u.step_dt) == 0:
                    print(f"[check] t={i * u.step_dt:4.1f}s  |v|={torch.linalg.norm(v[:, :2], dim=1).mean():.2f}"
                          f"  lin_err={stats['lin_err'][-1].mean():.3f}  ang_err={stats['ang_err'][-1].mean():.3f}"
                          f"  slip={stats['slip'][-1].mean():.3f}  vbus_min={stats['vbus'][-1].min():.2f}"
                          f"  z={u.robot.data.root_link_pos_w.torch[:, 2].mean():.4f}  tipped={int(term.sum())}")
                    az, _, wv = u._joint_state()
                    print(f"[check]   env{E} cmd={u.cmd[E].tolist()} v={v[E, :2].tolist()} w={w[E].item():.2f}\n"
                          f"[check]   az_cmd={u.azimuth_cmd[E].tolist()}\n[check]   az    ={az[E].tolist()}\n"
                          f"[check]   wv_cmd={u.wheel_cmd[E].tolist()}\n[check]   wv    ={wv[E].tolist()}")
        s = {k: torch.stack(v) for k, v in stats.items()}
        print("[check] SUMMARY (baseline IK controller):")
        for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)):
            m = (s["util"] >= lo) & (s["util"] < hi)
            if m.any():
                print(f"  wheel-speed utilization {lo:.2f}-{hi:.2f}: {m.float().mean():5.1%} of samples, "
                      f"lin err {s['lin_err'][m].mean():.3f}, yaw err {s['ang_err'][m].mean():.3f}, "
                      f"slip {s['slip'][m].mean():.3f}")
        per_env = s["slip"].mean(0)
        q = torch.quantile(per_env, torch.tensor([0.5, 0.9, 0.99], device=per_env.device))
        print(f"  per-env mean slip: median {q[0]:.3f}, p90 {q[1]:.3f}, p99 {q[2]:.3f}, worst env "
              f"{int(per_env.argmax())} ({per_env.max():.3f})")
        print(f"  mean lin err {s['lin_err'].mean():.3f} m/s (mean cmd {s['cmd_speed'].mean():.2f} m/s)")
        print(f"  mean yaw err {s['ang_err'].mean():.3f} rad/s")
        print(f"  mean slip {s['slip'].mean():.3f} m/s, min bus {s['vbus'].min():.2f} V, "
              f"brownout envs {int(u.dt_model.browned_out.sum())}")
        env.close()


if __name__ == "__main__":
    main()

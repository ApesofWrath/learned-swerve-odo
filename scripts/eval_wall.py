"""Scripted wall-slide test: drive into a wall at an angle and keep pushing, sliding along it.

    python scripts/eval_wall.py --headless --estimators a/estimator.pt,b/estimator.pt
    python scripts/eval_wall.py --headless --estimators universal.pt env.robot_spec=mk4n_l3_30x24
    python scripts/eval_wall.py --headless --estimators universal.pt env.robot_bank=assets/robot_bank
"""

import argparse
import math
import sys

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--estimators", type=str, required=True, help="comma-separated TorchScript estimators")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--speed", type=float, nargs=2, default=(1.0, 3.0))
parser.add_argument("--angle", type=float, nargs=2, default=(15.0, 75.0), help="[deg] off perpendicular")
parser.add_argument("--gap", type=float, default=1.9, help="[m] robot center to wall face at the start")
parser.add_argument("--slide_s", type=float, default=3.5)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from frc_swerve.estimator.model import estimator_state_dim, step_estimator
    from frc_swerve.estimator.odometry import WpilibOdometry, pose_exp, wrap, yaw_of

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        import frc_swerve.tasks.field_terrain as ft

        env_cfg.field_course = True
        env_cfg.field_tiles = "walls"
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.defender = False
        env_cfg.bump_force_n = (0.0, 0.0)
        env_cfg.bump_interval_s = (1.0e+3, 1.0e+3)
        env_cfg.spawn_offset = 0.0
        env_cfg.episode_length_s = args_cli.seconds + 5.0
        env_cfg.seed = args_cli.seed
        env_cfg.baseline_discretize = True

        tile_size_x = ft.WALLS_COURSE_CFG.size[0]
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev, dt, N = u.device, u.step_dt, u.num_envs
        zeros = torch.zeros(N, u.cfg.action_space, device=dev)
        wall_x = tile_size_x / 2 - ft.FIELD["wall_thickness"] * ft.IN

        torch.manual_seed(args_cli.seed)
        with torch.inference_mode():
            env.reset()
            ids = torch.arange(N, device=dev)
            root = u.robot.data.default_root_pose.torch.clone()
            root[:, :2] = u.spawn_origins[:, :2]
            root[:, 0] += wall_x - args_cli.gap
            root[:, 2] = u.spawn_origins[:, 2] + u.spawn_heights + 0.002
            heading = torch.rand(N, device=dev) * 2 * math.pi
            root[:, 3:7] = torch.stack((torch.zeros_like(heading), torch.zeros_like(heading),
                                        torch.sin(heading / 2), torch.cos(heading / 2)), 1)
            u.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
            u.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)
            for _ in range(25):
                u.cmd_timer[:] = 1.0e9
                u.cmd_target[:] = 0.0
                env.step(zeros)

        lo, hi = args_cli.speed
        speed = lo + (hi - lo) * torch.rand(N, device=dev)
        a_lo, a_hi = args_cli.angle
        ang = torch.deg2rad(a_lo + (a_hi - a_lo) * torch.rand(N, device=dev)) * torch.sign(torch.rand(N, device=dev) - 0.5)
        cmd = torch.stack((speed * torch.cos(ang), speed * torch.sin(ang), torch.zeros_like(speed)), 1)
        view = getattr(u.robot, "root_view", None) or u.robot.root_physx_view
        mats = view.get_material_properties()
        if not isinstance(mats, torch.Tensor):
            import warp as wp
            mats = wp.to_torch(mats)
        mu = mats[:, 0, 1].to(dev)

        names = [p.strip() for p in args_cli.estimators.split(",")]
        ests = [torch.jit.load(p, map_location=dev).eval() for p in names]
        hs = [torch.zeros(N, estimator_state_dim(e), device=dev) for e in ests]

        def true_pose():
            p = u.robot.data.root_link_pos_w.torch
            return p[:, 0], p[:, 1], yaw_of(u.robot.data.root_link_quat_w.torch)

        x0, y0, yaw0 = true_pose()
        bias = u.gyro_bias[:, 2].clone()
        t_now = u._t - 1
        cr = u.dt_model.couple_t / u.dt_model.drive_ratio_t
        odo = WpilibOdometry(u.module_pos_b, u.wheel_r_est, cr, x0, y0, yaw0,
                             u.sig_drive.read(t_now)[..., 0], u.sig_cancoder.read(t_now)[..., 0])
        poses = [[x0.clone(), y0.clone()] for _ in ests]
        lyaw = yaw0.clone()
        K = len(ests) + 1
        peak = torch.zeros(K, N, device=dev)
        verr2 = torch.zeros(K, N, device=dev)
        slide_ticks = torch.zeros(N, device=dev)
        t_contact = torch.full((N,), -1.0, device=dev)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        along = torch.zeros(N, device=dev)

        with torch.inference_mode():
            for i in range(int(args_cli.seconds / dt)):
                t = (i + 1) * dt
                pushing = (t_contact < 0) | (t < t_contact + args_cli.slide_s)
                u.cmd_timer[:] = 1.0e9
                u.cmd_field_rel[:] = True
                u.cmd_ramped[:] = True
                u.cmd_accel[:] = 4.0
                u.cmd_target[:] = torch.where(pushing[:, None], cmd, torch.zeros_like(cmd))
                _, _, term, trunc, _ = env.step(zeros)
                alive &= ~(term | trunc)
                e = u.extras["estimator"]
                tx, ty, tyaw = true_pose()
                gyro = tyaw + bias * t
                t_now = u._t - 1
                sol = odo.update(gyro, u.sig_drive.read(t_now)[..., 0], u.sig_cancoder.read(t_now)[..., 0])
                v_true = u.robot.data.root_link_lin_vel_b.torch[:, :2]
                contact = u.extras["events"]["contact"]
                t_contact = torch.where((t_contact < 0) & contact, torch.full_like(t_contact, t), t_contact)
                sliding = contact & (torch.linalg.norm(v_true, dim=1) > 0.2)
                slide_ticks += sliding.float()
                along = torch.where(sliding, along + torch.linalg.norm(u.robot.data.root_link_lin_vel_w.torch[:, :2], dim=1) * dt, along)
                vs = [sol[:, :2] / dt]
                for k, est in enumerate(ests):
                    y, hs[k] = step_estimator(est, e, hs[k])
                    poses[k][0], poses[k][1] = pose_exp(
                        poses[k][0], poses[k][1], lyaw, y[:, 0] * dt, y[:, 1] * dt, wrap(gyro - lyaw)
                    )
                    vs.append(y[:, :2])
                lyaw = gyro.clone()
                xy = [(odo.x, odo.y)] + [tuple(p) for p in poses]
                for k in range(K):
                    err = torch.hypot(xy[k][0] - tx, xy[k][1] - ty)
                    peak[k] = torch.maximum(peak[k], err)
                    verr2[k] += ((vs[k] - v_true) ** 2).sum(1) * sliding.float()
            final = torch.stack([torch.hypot(xy[k][0] - tx, xy[k][1] - ty) for k in range(K)])

        hit = alive & (t_contact >= 0)
        robot_desc = u.cfg.robot_bank or u.cfg.robot_spec or "default(robot.yaml)"
        print(f"[wall] robot={robot_desc} | {int(hit.sum())}/{N} robots hit the wall (speeds {lo}-{hi} m/s, {a_lo}-{a_hi} deg off "
              f"perpendicular, random headings); sliding {(slide_ticks[hit] * dt).mean():.2f} s and "
              f"{along[hit].mean():.2f} m per robot; bumper kinetic mu {mu.min():.2f}-{mu.max():.2f}")
        labels = ["wpilib"] + [n.split("/")[-2] if "/" in n else n for n in names]
        q = torch.quantile(mu[hit], torch.tensor([1 / 3, 2 / 3], device=dev))
        groups = [("all", hit), (f"mu < {q[0]:.2f}", hit & (mu < q[0])),
                  (f"mu {q[0]:.2f}-{q[1]:.2f}", hit & (mu >= q[0]) & (mu < q[1])), (f"mu >= {q[1]:.2f}", hit & (mu >= q[1]))]
        print("[wall] final position error median / p90 [m] | velocity RMSE while sliding [m/s]")
        for gname, sel in groups:
            if sel.sum() == 0:
                continue
            row = "  ".join(f"{labels[k]} {final[k][sel].median():.3f}/{torch.quantile(final[k][sel], 0.9):.3f} | "
                            f"{(verr2[k][sel].sum() / slide_ticks[sel].sum().clamp_min(1)).sqrt():.3f}" for k in range(K))
            print(f"    {gname:<14} (n={int(sel.sum()):2d}): {row}")
        env.close()


if __name__ == "__main__":
    main()

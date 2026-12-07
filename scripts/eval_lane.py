"""Scripted obstacle-crossing test: drive over a cable protector then a 2026 BUMP and back.

    python scripts/eval_lane.py --headless --estimators a/estimator.pt,b/estimator.pt
    python scripts/eval_lane.py --headless --estimators universal.pt env.robot_spec=mk4n_l3_30x24
    python scripts/eval_lane.py --headless --estimators universal.pt env.robot_bank=assets/robot_bank
"""

import argparse
import sys

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--estimators", type=str, required=True, help="comma-separated TorchScript estimators")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--speed", type=float, nargs=2, default=(1.0, 3.0), help="[m/s] speed range across robots")
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--heading", type=float, default=None, help="[deg] fixed robot heading (default: random per robot)")
parser.add_argument("--trace", type=str, default=None, help="write a per-tick CSV for every robot")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from frc_swerve.estimator.model import estimator_state_dim, step_estimator
    from frc_swerve.estimator.odometry import WpilibOdometry, pose_exp, wrap, yaw_of
    from frc_swerve.tasks.swerve_env_cfg import field_terrain_importer

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        import frc_swerve.tasks.field_terrain as ft

        terrain_cfg = field_terrain_importer("course")
        terrain_cfg.terrain_generator.sub_terrains = {"lane": ft.FieldTileCfg(kind="lane", proportion=1.0)}
        terrain_cfg.terrain_generator.num_rows, terrain_cfg.terrain_generator.num_cols = 1, 1
        env_cfg.field_course = False  # prevent SwerveEnv.__init__ from overwriting our custom lane terrain_cfg
        env_cfg.terrain = terrain_cfg
        env_cfg.defender = False
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.bump_force_n = (0.0, 0.0)
        env_cfg.bump_interval_s = (1.0e+3, 1.0e+3)
        env_cfg.spawn_offset = 0.0
        env_cfg.episode_length_s = args_cli.seconds + 5.0
        env_cfg.seed = args_cli.seed
        env_cfg.baseline_discretize = True

        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        # Use terrain origins (single 14x14 lane tile shared by all robots; inter-env collisions are filtered)
        lane_origins = u._terrain.terrain_origins.reshape(-1, 3)[0:1].expand(u.num_envs, 3)
        dev, dt, N = u.device, u.step_dt, u.num_envs
        zeros = torch.zeros(N, u.cfg.action_space, device=dev)
        LANE = ft.LANE

        torch.manual_seed(args_cli.seed)
        with torch.inference_mode():
            env.reset()
            ids = torch.arange(N, device=dev)
            root = u.robot.data.default_root_pose.torch.clone()
            root[:, :2] = lane_origins[:, :2]
            root[:, 0] += LANE["start"]
            root[:, 2] = lane_origins[:, 2] + u.spawn_heights + 0.002
            heading = torch.rand(N, device=dev) * 2 * torch.pi
            if args_cli.heading is not None:
                heading[:] = args_cli.heading * torch.pi / 180
            root[:, 3:7] = torch.stack((torch.zeros_like(heading), torch.zeros_like(heading),
                                        torch.sin(heading / 2), torch.cos(heading / 2)), 1)
            u.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
            u.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev), env_ids=ids)
            for _ in range(25):
                u.cmd_timer[:] = 1.0e9
                u.cmd_target[:] = 0.0
                env.step(zeros)
        x_lane0 = lane_origins[:, 0]
        speed = torch.linspace(args_cli.speed[0], args_cli.speed[1], N, device=dev)[torch.randperm(N, device=dev)]
        trace = []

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
        n_obs = torch.zeros(N, device=dev)
        phase = torch.zeros(N, dtype=torch.long, device=dev)
        hold = torch.zeros(N, device=dev)
        done_at = torch.full((N,), -1.0, device=dev)
        final = torch.zeros(K, N, device=dev)
        alive = torch.ones(N, dtype=torch.bool, device=dev)

        with torch.inference_mode():
            for i in range(int(args_cli.seconds / dt)):
                xr = u.robot.data.root_link_pos_w.torch[:, 0] - x_lane0
                phase = torch.where((phase == 0) & (xr > LANE["stop"]), torch.ones_like(phase), phase)
                hold = torch.where(phase == 1, hold + dt, hold)
                phase = torch.where((phase == 1) & (hold > 0.8), torch.full_like(phase, 2), phase)
                phase = torch.where((phase == 2) & (xr < LANE["start"] + 0.6), torch.full_like(phase, 3), phase)
                vx = torch.where(phase == 0, speed, torch.where(phase == 2, -speed, torch.zeros_like(speed)))
                u.cmd_timer[:] = 1.0e9
                u.cmd_field_rel[:] = True
                u.cmd_ramped[:] = True
                u.cmd_accel[:] = 4.0
                u.cmd_target[:] = torch.stack((vx, torch.zeros_like(vx), torch.zeros_like(vx)), 1)
                _, _, term, trunc, _ = env.step(zeros)
                alive &= ~(term | trunc)
                e = u.extras["estimator"]
                tx, ty, tyaw = true_pose()
                gyro = tyaw + bias * (i + 1) * dt
                t_now = u._t - 1
                sol = odo.update(gyro, u.sig_drive.read(t_now)[..., 0], u.sig_cancoder.read(t_now)[..., 0])
                v_true = u.robot.data.root_link_lin_vel_b.torch[:, :2]
                g_proj = u.robot.data.projected_gravity_b.torch
                tilt = torch.linalg.norm(g_proj[:, :2], dim=1)
                dz = (u.robot.data.root_link_pos_w.torch[:, 2] - lane_origins[:, 2] - u.spawn_heights).abs()
                on_obs = (tilt > 0.035) | (dz > 0.005)
                n_obs += on_obs.float()
                vs = [sol[:, :2] / dt]
                row = None
                if args_cli.trace:
                    row = [torch.full((N,), (i + 1) * dt, device=dev), torch.arange(N, device=dev).float(), xr,
                           phase.float(), v_true[:, 0], v_true[:, 1], sol[:, 0] / dt, sol[:, 1] / dt,
                           torch.rad2deg(torch.atan2(g_proj[:, 0], -g_proj[:, 2])),
                           torch.rad2deg(torch.atan2(g_proj[:, 1], -g_proj[:, 2])),
                           u.robot.data.root_link_pos_w.torch[:, 2] - lane_origins[:, 2],
                           on_obs.float(), *e["target"][:, 3:7].T]
                for k, est in enumerate(ests):
                    y, hs[k] = step_estimator(est, e, hs[k])
                    if row is not None:
                        row += [y[:, 0], y[:, 1], *torch.exp(0.5 * y[:, 3:5]).T, *torch.sigmoid(y[:, 6:10]).T]
                    poses[k][0], poses[k][1] = pose_exp(
                        poses[k][0], poses[k][1], lyaw, y[:, 0] * dt, y[:, 1] * dt, wrap(gyro - lyaw)
                    )
                    vs.append(y[:, :2])
                lyaw = gyro.clone()
                if row is not None:
                    trace.append(torch.stack(row, 1).cpu())
                xy = [(odo.x, odo.y)] + [tuple(p) for p in poses]
                stopped = torch.linalg.norm(v_true, dim=1) < 0.05
                newly_done = (phase == 3) & stopped & (done_at < 0)
                done_at = torch.where(newly_done, torch.full_like(done_at, (i + 1) * dt), done_at)
                for k in range(K):
                    err = torch.hypot(xy[k][0] - tx, xy[k][1] - ty)
                    peak[k] = torch.maximum(peak[k], err)
                    final[k] = torch.where(newly_done, err, final[k])
                    verr2[k] += ((vs[k] - v_true) ** 2).sum(1) * on_obs.float()
                if bool((done_at >= 0).all()):
                    break

        for k in range(K):
            final[k] = torch.where(done_at < 0, torch.hypot(xy[k][0] - tx, xy[k][1] - ty), final[k])
        if args_cli.trace:
            import csv
            cols = ["t", "env", "x_lane", "phase", "vx_true", "vy_true", "vx_wheel", "vy_wheel", "pitch_deg", "roll_deg", "z",
                    "uneven", "slip_true_0", "slip_true_1", "slip_true_2", "slip_true_3"]
            for k in range(len(ests)):
                cols += [f"e{k}_{c}" for c in ("vx", "vy", "sx", "sy", "slip0", "slip1", "slip2", "slip3")]
            with open(args_cli.trace, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                w.writerows(torch.cat(trace).tolist())
            print(f"[lane] trace -> {args_cli.trace} ({len(trace)} ticks x {N} robots)")
        ok = alive
        robot_desc = u.cfg.robot_bank or u.cfg.robot_spec or getattr(u.cfg.robot.spawn, "asset_path", "default(robot.yaml)")
        print(f"[lane] robot: {robot_desc}")
        print(f"[lane] {int((alive & (done_at >= 0)).sum())}/{N} robots completed out-and-back (speeds {args_cli.speed[0]}-{args_cli.speed[1]} "
              f"m/s, random headings); on-obstacle time {(n_obs[ok] * dt).mean():.2f} s per robot; "
              f"stats over all {int(ok.sum())} robots without a reset")
        labels = ["wpilib"] + names
        crossed = alive & (done_at >= 0)
        groups = [("crossed and back", crossed), ("stuck on an obstacle", alive & ~crossed)]
        lo, hi = args_cli.speed
        edges = torch.linspace(lo, hi, 4, device=dev)
        for g in range(3):
            sel = crossed & (speed >= edges[g]) & (speed <= edges[g + 1])
            groups.append((f"crossed, {edges[g]:.1f}-{edges[g + 1]:.1f} m/s", sel))
        print("[lane] final position error by group: median / p90 [m] (n robots)")
        for gname, sel in groups:
            if sel.sum() == 0:
                continue
            row = "  ".join(f"{n.split('/')[-2] if '/' in n else n} {final[k][sel].median():.3f}/"
                            f"{torch.quantile(final[k][sel], 0.9):.3f}" for k, n in enumerate(labels))
            print(f"    {gname:<24} (n={int(sel.sum()):2d}): {row}")
        for k, name in enumerate(labels):
            vr = (verr2[k][ok].sum() / n_obs[ok].sum().clamp_min(1)).sqrt()
            f, p = final[k][ok], peak[k][ok]
            print(f"  {name}\n    final error {f.mean():.3f} m (p90 {torch.quantile(f, 0.9):.3f}) | peak {p.mean():.3f} m "
                  f"(p90 {torch.quantile(p, 0.9):.3f}) | velocity RMSE on obstacles {vr:.3f} m/s")
        env.close()


if __name__ == "__main__":
    main()

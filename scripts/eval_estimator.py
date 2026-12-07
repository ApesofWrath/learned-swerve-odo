"""Compare learned estimator(s) with WPILib SwerveDriveOdometry in sim (single-robot, preset, or multi-robot bank).

    python scripts/eval_estimator.py --headless --estimator logs/estimator/<run>_cal/estimator.pt
    python scripts/eval_estimator.py --headless --estimator a.pt,b.pt env.robot_spec=mk4n_l3_30x24
    python scripts/eval_estimator.py --headless --estimator universal.pt env.robot_bank=assets/robot_bank
"""

import argparse
import sys

import gymnasium as gym
import torch

import frc_swerve.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--estimator", type=str, required=True,
                    help="TorchScript estimator(s) under test (comma-separated to compare several on one rollout)")
parser.add_argument("--checkpoint", type=str, default=None, help="driving policy (default: classical stack)")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seconds", type=float, default=11.9)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

ODO_PERIOD_MS = 4  # CTRE odometry thread at 250 Hz

from frc_swerve.estimator.odometry import WpilibOdometry, pose_exp, wrap, yaw_of  # noqa: E402


def main():
    from frc_swerve.estimator.model import GYRO, GYRO_SCALE, IMU_DV, IMU_DV_SCALE, estimator_state_dim, step_estimator

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        u = env.unwrapped
        dev = u.device
        dt = u.step_dt
        sub = round(dt * 1000 / ODO_PERIOD_MS)
        if args_cli.checkpoint:
            from frc_swerve.rl_policy import load_runner_policy
            policy, reset_policy, _ = load_runner_policy(env, agent_cfg, args_cli.checkpoint)
            act = policy
            driver = "trained policy"
        else:
            zeros = torch.zeros(u.num_envs, u.cfg.action_space, device=dev)
            act, reset_policy, driver = (lambda o: zeros), (lambda d: None), "classical stack"
            u.cfg.baseline_discretize = True

        est_paths = [p.strip() for p in args_cli.estimator.split(",")]
        est_labels = [
            (f"learned({p.split('/')[-2]})" if len(est_paths) > 1 and "/" in p else ("learned" if len(est_paths) == 1 else p))
            for p in est_paths
        ]
        ests = [torch.jit.load(p, map_location=dev).eval() for p in est_paths]
        hs = [torch.zeros(u.num_envs, estimator_state_dim(e), device=dev) for e in ests]

        cf_alpha = torch.tensor([0.3, 0.6, 0.9], device=dev)
        cf_thresh = torch.tensor([0.1, 0.2, 0.4], device=dev)
        cf_params = torch.cartesian_prod(cf_alpha, cf_thresh)
        K = cf_params.shape[0]
        cf_v = torch.zeros(K, u.num_envs, 2, device=dev)
        N = u.num_envs

        def fused_az(step):
            cc = u.sig_cancoder.read(step)
            st = u.sig_steer.read(step)
            return wrap(cc[..., 0] + st[..., 1] - cc[..., 2])

        torch.manual_seed(args_cli.seed)
        with torch.inference_mode():
            obs, _ = env.reset()
        reset_policy(None)
        origin = u.spawn_origins[:, :2]

        def true_pose():
            p = u.robot.data.root_link_pos_w.torch[:, :2] - origin
            return p[:, 0], p[:, 1], yaw_of(u.robot.data.root_link_quat_w.torch)

        x0, y0, yaw0 = true_pose()
        bias = u.gyro_bias[:, 2].clone()
        t_now = u._t - 1
        dpos0 = u.sig_drive.read(t_now)[..., 0]
        cr = u.dt_model.couple_t / u.dt_model.drive_ratio_t
        odo50 = WpilibOdometry(u.module_pos_b, u.wheel_r_est, cr, x0, y0, yaw0, dpos0, u.sig_cancoder.read(t_now)[..., 0])
        odo250 = WpilibOdometry(u.module_pos_b, u.wheel_r_est, cr, x0, y0, yaw0, dpos0, fused_az(t_now))
        l_poses = [[x0.clone(), y0.clone()] for _ in ests]
        lyaw = yaw0.clone()
        cx, cy = x0.repeat(K, 1), y0.repeat(K, 1)
        cyaw = yaw0.clone()
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        prev_true_yaw = yaw0.clone()
        T = int(args_cli.seconds / dt)
        vel_err = {"wpilib50": [], **{lab: [] for lab in est_labels}}
        cf_vel_err = []
        cover = {lab: [] for lab in est_labels}
        CATS = ("startup", "contact", "uneven", "bump", "slip", "clean")
        # Accumulate per-env [N, len(CATS)] to avoid survivor-bias when dividing at the end
        budget = {"wpilib50": torch.zeros(N, len(CATS), device=dev),
                  **{lab: torch.zeros(N, len(CATS), device=dev) for lab in est_labels}}
        budget_cf = torch.zeros(K, N, len(CATS), device=dev)
        cat_time_env = torch.zeros(N, len(CATS), device=dev)
        since_bump = torch.full((N,), 1e9, device=dev)
        pos_err = {}

        with torch.inference_mode():
            for i in range(T):
                obs, _, dones, _ = env.step(act(obs))
                reset_policy(dones)
                alive &= ~dones.bool()
                e = u.extras["estimator"]
                y_ests = []
                for idx_e, est in enumerate(ests):
                    ye, hs[idx_e] = step_estimator(est, e, hs[idx_e])
                    y_ests.append(ye)

                tx, ty, tyaw = true_pose()
                t_elapsed = (i + 1) * dt
                gyro = tyaw + bias * t_elapsed
                v_true = u.robot.data.root_link_lin_vel_b.torch[:, :2]
                t_now = u._t - 1
                for k in range(sub, 0, -1):
                    s = t_now - (k - 1) * ODO_PERIOD_MS
                    frac = (sub - k + 1) / sub
                    g = prev_true_yaw + wrap(tyaw - prev_true_yaw) * frac + bias * (t_elapsed - (k - 1) * ODO_PERIOD_MS / 1000)
                    odo250.update(g, u.sig_drive.read(s)[..., 0], fused_az(s))
                sol50 = odo50.update(gyro, u.sig_drive.read(t_now)[..., 0], u.sig_cancoder.read(t_now)[..., 0])

                d_gyro = wrap(gyro - lyaw)
                for idx_e, ye in enumerate(y_ests):
                    l_poses[idx_e][0], l_poses[idx_e][1] = pose_exp(
                        l_poses[idx_e][0], l_poses[idx_e][1], lyaw, ye[:, 0] * dt, ye[:, 1] * dt, d_gyro
                    )
                lyaw = gyro.clone()

                s_all = e["sensors"]
                dv = s_all[:, IMU_DV] * IMU_DV_SCALE
                w_g = s_all[:, GYRO][:, 2] / GYRO_SCALE
                v_wheel = sol50[:, :2] / dt
                v = cf_v
                rot = torch.stack((-w_g * v[..., 1], w_g * v[..., 0]), dim=-1) * dt
                v_pred = v + dv[None] - rot
                resid = v_wheel[None] - v_pred
                slipping = torch.linalg.norm(resid, dim=-1, keepdim=True) > cf_params[:, 1, None, None]
                alpha = torch.where(slipping, torch.full_like(resid[..., :1], 0.98), cf_params[:, 0, None, None])
                cf_v = v_pred + (1 - alpha) * resid
                for k in range(K):
                    cx[k], cy[k] = pose_exp(cx[k], cy[k], cyaw, cf_v[k, :, 0] * dt, cf_v[k, :, 1] * dt, wrap(gyro - cyaw))
                cyaw = gyro.clone()
                prev_true_yaw = tyaw.clone()

                since_bump = torch.where(u._bump_left > 0, torch.zeros_like(since_bump), since_bump + dt)
                slip_any = e["target"][:, 3:7].amax(1) > 0.5
                cat = torch.full((N,), 5, dtype=torch.long, device=dev)
                cat = torch.where(slip_any, torch.full_like(cat, 4), cat)
                cat = torch.where(since_bump <= 0.2, torch.full_like(cat, 3), cat)
                ev = u.extras.get("events")
                if ev is not None:
                    cat = torch.where(ev["uneven"], torch.full_like(cat, 2), cat)
                    cat = torch.where(ev["contact"], torch.full_like(cat, 1), cat)
                if t_elapsed < 1.0:
                    cat[:] = 0
                onehot = torch.nn.functional.one_hot(cat, len(CATS)).float()
                cat_time_env += onehot * dt
                budget["wpilib50"] += torch.linalg.norm(v_wheel - v_true, dim=1)[:, None] * onehot * dt
                for lab, ye in zip(est_labels, y_ests):
                    budget[lab] += torch.linalg.norm(ye[:, :2] - v_true, dim=1)[:, None] * onehot * dt
                budget_cf += torch.linalg.norm(cf_v - v_true[None], dim=-1)[..., None] * onehot[None] * dt

                if i > 0:
                    vel_err["wpilib50"].append(((sol50[:, :2] / dt - v_true) ** 2).sum(1)[alive])
                    for lab, ye in zip(est_labels, y_ests):
                        vel_err[lab].append(((ye[:, :2] - v_true) ** 2).sum(1)[alive])
                        cover[lab].append(((ye[:, :2] - v_true).abs() < torch.exp(0.5 * ye[:, 3:5]))[alive].float())
                    cf_vel_err.append(((cf_v - v_true[None]) ** 2).sum(-1)[:, alive])

                for t_mark in (2.0, 5.0, 10.0):
                    if abs(t_elapsed - t_mark) < dt / 2:
                        snap = {
                            "wpilib50": torch.hypot(odo50.x - tx, odo50.y - ty),
                            "wpilib250": torch.hypot(odo250.x - tx, odo250.y - ty),
                        }
                        for lab, (px, py) in zip(est_labels, l_poses):
                            snap[lab] = torch.hypot(px - tx, py - ty)
                        snap["imu_cf"] = torch.hypot(cx - tx[None], cy - ty[None])
                        pos_err[t_mark] = snap

        robot_desc = u.cfg.robot_bank or u.cfg.robot_spec or "default(robot.yaml)"
        print(f"[est] robot={robot_desc} | driver={driver} | {int(alive.sum())}/{N} envs completed {args_cli.seconds:.1f} s without reset")
        best = int(pos_err[10.0]["imu_cf"][:, alive].mean(1).argmin()) if 10.0 in pos_err else 0
        a_b, t_b = cf_params[best].tolist()
        print(f"[est] IMU complementary filter: best of {K} settings alpha={a_b:.1f}, slip threshold={t_b:.2f} m/s")
        for t_mark, d in pos_err.items():
            d["imu_cf"] = d["imu_cf"][best]
            for k in list(d.keys()):
                d[k] = d[k][alive]

        for name in ["wpilib50"] + est_labels:
            rmse = torch.cat(vel_err[name]).mean().sqrt()
            print(f"  velocity RMSE (|v_xy| error) {name:<28} {rmse:.3f} m/s")
        for lab in est_labels:
            cov = torch.cat(cover[lab]).mean(0)
            print(f"  {lab} 1-sigma coverage vx {cov[0]:.2f} vy {cov[1]:.2f} (calibrated = 0.68)")
        cf_rmse = torch.cat([e[best] for e in cf_vel_err]).mean().sqrt()
        print(f"  velocity RMSE (|v_xy| error) {'imu_cf':<28} {cf_rmse:.3f} m/s")

        cat_time = cat_time_env[alive].sum(0)
        n_alive = alive.float().sum().clamp_min(1)
        print("  drift budget: integrated |velocity error| per env [m] by situation; per-second rate in ()\n"
              f"  (time share: " + ", ".join(f"{c} {100 * t / cat_time.sum().clamp_min(1e-6):.0f}%" for c, t in zip(CATS, cat_time)) + ")")
        rows_b = [("wpilib50", budget["wpilib50"][alive].sum(0))] \
            + [(lab, budget[lab][alive].sum(0)) for lab in est_labels] \
            + [("imu_cf", budget_cf[best, alive].sum(0))]
        for name, b in rows_b:
            print(f"    {name:<26} " + "  ".join(f"{c} {v / n_alive:.3f} ({v / t.clamp_min(1e-6):.3f})" for c, v, t in zip(CATS, b, cat_time))
                  + f"  total {b.sum() / n_alive:.3f}")
        print("  pose position error from reset [m]   mean / p90:")
        for t_mark, d in pos_err.items():
            row = "  ".join(f"{n} {v.mean():.3f}/{torch.quantile(v, 0.9):.3f}" for n, v in d.items())
            print(f"    t = {t_mark:4.1f} s:  {row}")
        env.close()


if __name__ == "__main__":
    main()

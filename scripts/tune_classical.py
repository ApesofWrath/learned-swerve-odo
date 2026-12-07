"""Tune the classical (WPILib + CTRE) swerve stack in this sim, then evaluate it like eval_policy.

    python scripts/tune_classical.py --headless                                     # 50 Hz robot loop
    python scripts/tune_classical.py --headless env.decimation=4 env.sim.render_interval=4   # 250 Hz (CTRE SwerveDrivetrain)

Classical stack = ChassisSpeeds.discretize -> SwerveDriveKinematics.toSwerveModuleStates ->
desaturateWheelSpeeds -> SwerveModuleState.optimize + cosine scale -> TalonFX
VelocityTorqueCurrentFOC (drive, with coupling compensation) / PositionTorqueCurrentFOC (steer,
FusedCANcoder), i.e. the env's module layer with a zero residual.

1. Grid-search drive kP and steer kP/kD (TorqueCurrentFOC units) on identical seeds.
2. Check discretize on/off at the best gains.
3. Evaluate the best stack on eval_policy's exact conditions (512 envs, 12 s, seed 7) and save
   the gains to logs/classical/<rate>hz_gains.yaml.
"""

import argparse
import copy
import itertools
import sys
from pathlib import Path

import gymnasium as gym
import torch
import yaml

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--tune_envs", type=int, default=256, help="envs used during the sweep (first N)")
parser.add_argument("--tune_seconds", type=float, default=8.0)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", type=str, default="logs/classical", help="output directory for <rate>hz_gains.yaml")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

DRIVE_KP = (5.0, 10.0, 20.0, 40.0)        # [A per rotor rot/s]
STEER_KP = (500.0, 1000.0, 2000.0)        # [A per azimuth rot]
STEER_KD = (14.0, 28.0, 56.0)             # [A per azimuth rot/s]


def rollout(env, seconds, seed, n_eval=None, gains_override=None):
    u = env.unwrapped
    torch.manual_seed(seed)
    zeros = torch.zeros(u.num_envs, u.cfg.action_space, device=u.device)
    m = {k: [] for k in ("lin_err", "ang_err", "slip", "supply", "vbus", "cmd_speed")}
    with torch.inference_mode():
        env.reset()
        if gains_override is not None:
            set_gains(u.dt_model, *gains_override)
        browned = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
        for _ in range(int(seconds / u.step_dt)):
            env.step(zeros)
            v = u.robot.data.root_link_lin_vel_b.torch
            w = u.robot.data.root_link_ang_vel_b.torch[:, 2]
            m["lin_err"].append(torch.linalg.norm(u.cmd[:, :2] - v[:, :2], dim=1))
            m["ang_err"].append((u.cmd[:, 2] - w).abs())
            m["slip"].append(u.slip.mean(1))
            m["supply"].append(u.dt_model.total_supply.squeeze(1))
            m["vbus"].append(u.dt_model.v_bus.squeeze(1))
            m["cmd_speed"].append(torch.linalg.norm(u.cmd[:, :2], dim=1))
            browned |= u.dt_model.browned_out
    n = n_eval or u.num_envs
    out = {k: torch.stack(v)[:, :n] for k, v in m.items()}
    out["browned"] = browned[:n]
    return out


def score(r):
    return (r["lin_err"].mean() + 0.5 * r["ang_err"].mean()).item()


def set_gains(dt_model, dkp, skp, skd):
    dt_model.cfg["drive"]["controller"]["torque_current"]["kp"] = dkp
    dt_model.cfg["steer"]["controller"]["torque_current"]["kp"] = skp
    dt_model.cfg["steer"]["controller"]["torque_current"]["kd"] = skd
    dt_model.gains["drive_kp_tc"][:] = dkp
    dt_model.gains["steer_kp_tc"][:] = skp
    dt_model.gains["steer_kd_tc"][:] = skd


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env_cfg.baseline_discretize = True
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        hz = round(1.0 / u.step_dt)
        dm = u.dt_model
        if not dm.current_mode:
            raise SystemExit("tune_classical.py tunes the torque_current_foc gains (robot.yaml:control_output)")
        orig_cfg = copy.deepcopy({k: dm.cfg[k]["controller"] for k in ("drive", "steer")})
        init_dkp = orig_cfg["drive"]["torque_current"]["kp"] if dm._homogeneous_cfg_gains else float(dm.gains["drive_kp_tc"][0, 0])
        init_skp = orig_cfg["steer"]["torque_current"]["kp"] if dm._homogeneous_cfg_gains else float(dm.gains["steer_kp_tc"][0, 0])
        init_skd = orig_cfg["steer"]["torque_current"]["kd"] if dm._homogeneous_cfg_gains else float(dm.gains["steer_kd_tc"][0, 0])
        print(f"[tune] classical stack at {hz} Hz; sweep {len(DRIVE_KP) * len(STEER_KP) * len(STEER_KD)} gain sets "
              f"on {args_cli.tune_envs} envs x {args_cli.tune_seconds:.0f} s")

        results = []
        for dkp, skp, skd in itertools.product(DRIVE_KP, STEER_KP, STEER_KD):
            set_gains(dm, dkp, skp, skd)
            r = rollout(env, args_cli.tune_seconds, args_cli.seed + 1000, args_cli.tune_envs, (dkp, skp, skd))
            results.append((score(r), dkp, skp, skd, r["lin_err"].mean().item(), r["ang_err"].mean().item()))
            print(f"[tune] drive kP {dkp:5.1f}  steer kP {skp:6.0f} kD {skd:5.1f}  ->  lin {results[-1][4]:.3f}  "
                  f"yaw {results[-1][5]:.3f}  score {results[-1][0]:.3f}")
        results.sort()
        best = results[0]
        print(f"[tune] best: drive kP {best[1]}, steer kP {best[2]}, kD {best[3]}  (score {best[0]:.3f}; "
              f"initial gains drive kP {init_dkp:.1f}, steer kP {init_skp:.0f} kD {init_skd:.1f})")
        set_gains(dm, *best[1:4])

        # discretize on/off at the best gains
        for disc in (True, False):
            u.cfg.baseline_discretize = disc
            r = rollout(env, args_cli.tune_seconds, args_cli.seed + 1000, args_cli.tune_envs, best[1:4])
            print(f"[tune] discretize={disc}: lin {r['lin_err'].mean():.3f}  yaw {r['ang_err'].mean():.3f}  "
                  f"score {score(r):.3f}")
        u.cfg.baseline_discretize = True

        # final: eval_policy conditions
        r = rollout(env, args_cli.seconds, args_cli.seed, gains_override=best[1:4])
        print(f"[tune] FINAL tuned classical at {hz} Hz, {u.num_envs} envs x {args_cli.seconds:.0f} s, seed "
              f"{args_cli.seed} (mean command {r['cmd_speed'].mean():.2f} m/s):")
        print(f"  classical-tuned lin err {r['lin_err'].mean():.3f} m/s | yaw err {r['ang_err'].mean():.3f} rad/s"
              f" | slip {r['slip'].mean():.3f} m/s | battery {r['supply'].mean():5.1f} A avg | min bus "
              f"{r['vbus'].min():.2f} V | brownout envs {int(r['browned'].sum())}/{r['browned'].numel()}")
        out = Path(args_cli.out)
        out.mkdir(parents=True, exist_ok=True)
        drive_tc = (
            {**orig_cfg["drive"]["torque_current"], "kp": best[1]}
            if dm._homogeneous_cfg_gains
            else {"kp": best[1], "ki": round(float(dm.gains["drive_ki_tc"][0, 0]), 4),
                  "ks": round(float(dm.gains["drive_ks_tc"][0, 0]), 4)}
        )
        steer_tc = (
            {**orig_cfg["steer"]["torque_current"], "kp": best[2], "kd": best[3]}
            if dm._homogeneous_cfg_gains
            else {"kp": best[2], "kd": best[3], "ks": round(float(dm.gains["steer_ks_tc"][0, 0]), 4)}
        )
        (out / f"{hz}hz_gains.yaml").write_text(yaml.safe_dump({
            "rate_hz": hz, "discretize": True,
            "drive_torque_current": drive_tc,
            "steer_torque_current": steer_tc,
            "eval": {"lin_err": round(r["lin_err"].mean().item(), 4), "yaw_err": round(r["ang_err"].mean().item(), 4),
                     "slip": round(r["slip"].mean().item(), 4)},
        }, sort_keys=False))
        print(f"[tune] saved {out / f'{hz}hz_gains.yaml'}")
        env.close()


if __name__ == "__main__":
    main()

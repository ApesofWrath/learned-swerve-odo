"""Recalibrate an estimator's predicted uncertainty on fresh sim data (universal or legacy, no retraining).

    python scripts/calibrate_estimator.py --headless --estimator_dir logs/estimator/<run> \\
        [env.robot_bank=assets/robot_bank] [--z_out logs/tmp/z_flat.pt] [--z_in logs/tmp/z_flat.pt]
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
import yaml

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--estimator_dir", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=600)
parser.add_argument("--seed", type=int, default=99)
parser.add_argument("--method", choices=["coverage", "rms"], default="coverage")
parser.add_argument("--z_out", type=str, default=None, help="save |z| samples here and exit (pool runs on several floors)")
parser.add_argument("--z_in", type=str, default=None, help="comma-separated --z_out files to pool with this run")
parser.add_argument("--out_dir", type=str, default=None, help="output dir (default: <estimator_dir>_cal)")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    from frc_swerve.estimator.model import (
        ACTION_DIM,
        EstimatorGRU,
        UniversalEstimatorGRU,
        export_estimator_onnx,
        step_estimator,
    )

    src = Path(args_cli.estimator_dir)
    meta = yaml.safe_load((src / "meta.yaml").read_text())
    universal = meta.get("arch", "legacy") == "universal"
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        if universal:
            model = UniversalEstimatorGRU(
                hidden_dim=meta["hidden_dim"],
                num_layers=meta.get("num_layers", 2),
                cond_dim=meta.get("cond_dim", 64),
                gru_cond_dim=meta.get("gru_cond_dim", 32),
                sensor_dim=meta["in_dim"] - ACTION_DIM,
                param_dim=meta.get("param_dim", 16),
                base=meta.get("base", "imu_cf"),
                dt=meta["control_dt"],
            ).to(dev)
        else:
            model = EstimatorGRU(
                u.module_pos, u.wheel_r, u.max_wheel_vel, u.dt_model.couple / u.dt_model.drive_ratio,
                hidden_dim=meta["hidden_dim"], num_layers=meta.get("num_layers", 1),
                sensor_dim=meta["in_dim"] - ACTION_DIM,
                base=meta.get("base", "imu_cf"), dt=meta["control_dt"],
            ).to(dev)
        missing, unexpected = model.load_state_dict(
            torch.load(src / "estimator_state_dict.pt", map_location=dev), strict=False
        )
        assert set(missing) <= {"logvar_offset"} and not unexpected, (missing, unexpected)
        model.eval()
        torch.manual_seed(args_cli.seed)
        zeros = torch.zeros(u.num_envs, u.cfg.action_space, device=dev)
        h = torch.zeros(u.num_envs, model.state_dim, device=dev)
        zabs = []
        with torch.inference_mode():
            env.reset()
            for i in range(args_cli.steps):
                _, _, term, trunc, _ = env.step(zeros)
                h = h * (~(term | trunc)).float()[:, None]
                e = u.extras["estimator"]
                y, h = step_estimator(model, e, h)
                if i >= 50:
                    z = (y[:, :3] - e["target"][:, :3]) / torch.exp(0.5 * y[:, 3:6])
                    zabs.append(z.abs().cpu())
        zabs = torch.cat(zabs)
        if args_cli.z_out:
            Path(args_cli.z_out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(zabs, args_cli.z_out)
            print(f"[cal] saved {len(zabs)} |z| samples to {args_cli.z_out}", flush=True)
            env.close()
            return
        if args_cli.z_in:
            zabs = torch.cat([zabs] + [torch.load(f) for f in args_cli.z_in.split(",")])
            print(f"[cal] pooled {len(zabs)} |z| samples", flush=True)
        rms = (zabs**2).mean(0).sqrt().to(dev)
        q68 = torch.stack([torch.quantile(zabs[::max(1, len(zabs) // 1_000_000), k], 0.6827) for k in range(3)]).to(dev)
        cov = (zabs < 1.0).float().mean(0)
        print(f"[cal] rms(error/sigma) before: vx {rms[0]:.3f} vy {rms[1]:.3f} w {rms[2]:.3f} (1.0 = calibrated)")
        print(f"[cal] 1-sigma coverage before: vx {cov[0]:.3f} vy {cov[1]:.3f} w {cov[2]:.3f} (0.683 = calibrated); "
              f"68.3% |z| quantile {q68.tolist()}")
        scale = q68 if args_cli.method == "coverage" else rms
        model.logvar_offset += 2.0 * torch.log(scale)
        env.close()

        out = Path(args_cli.out_dir) if args_cli.out_dir else (src.parent / (src.name + "_cal"))
        out.mkdir(parents=True, exist_ok=True)
        model = model.cpu().eval()
        x0, h0 = torch.zeros(1, model.in_dim), torch.zeros(1, model.state_dim)
        trace_inputs = (x0, h0, torch.zeros(1, model.param_dim)) if universal else (x0, h0)
        torch.jit.trace(model, trace_inputs).save(out / "estimator.pt")
        torch.save(model.state_dict(), out / "estimator_state_dict.pt")
        export_estimator_onnx(model, trace_inputs, out / "estimator.onnx")
        meta["calibration"] = {
            "method": args_cli.method,
            "rms_z_before": [round(float(v), 3) for v in rms],
            "coverage_before": [round(float(v), 3) for v in cov],
            "logvar_offset": [round(float(v), 4) for v in model.logvar_offset],
        }
        (out / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        print(f"[cal] saved {out}", flush=True)


if __name__ == "__main__":
    main()

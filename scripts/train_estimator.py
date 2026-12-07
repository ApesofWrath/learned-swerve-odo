"""Collect sim rollouts and train the GRU chassis-state estimator (universal multi-robot or legacy single-robot).

    # Universal multi-robot estimator across a heterogeneous robot bank:
    python scripts/train_estimator.py --headless env.robot_bank=assets/robot_bank env.spec_jitter=true --save_data logs/tmp/u_flat.pt
    python scripts/train_estimator.py --train_only --extra_data logs/tmp/u_flat.pt,logs/tmp/u_course.pt --configs 512x2 --iters 40000 --lr 3e-4

    # Single-robot legacy estimator:
    python scripts/train_estimator.py --headless --arch legacy
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
import yaml

import frc_swerve.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arch", choices=["universal", "legacy"], default="universal",
                    help="universal: physics-canonicalized + RobotSpec-conditioned estimator; legacy: single-robot EstimatorGRU")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=1200, help="control ticks to collect per env (24 s at 50 Hz)")
parser.add_argument("--checkpoint", type=str, default=None, help="RSL-RL checkpoint of the driving policy")
parser.add_argument("--action_noise", type=float, default=0.05)
parser.add_argument("--classical_frac", type=float, default=0.5,
                    help="with --checkpoint: fraction of envs driven by the classical stack (zero residual)")
parser.add_argument("--window", type=int, default=150, help="truncated BPTT window in ticks (3.0 s at 50 Hz)")
parser.add_argument("--burn_in", type=int, default=50, help="burn-in ticks before loss is scored (1.0 s at 50 Hz)")
parser.add_argument("--iters", type=int, default=4000)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=3e-4, help="Adam peak learning rate (cosine-annealed to 0 over --iters)")
parser.add_argument("--p_noise", type=float, default=0.35,
                    help="std of continuous Gaussian smoothing on normalized robot params p during universal training")
parser.add_argument("--configs", type=str, default="512x2",
                    help="comma-separated GRU sizes HIDDENxLAYERS, e.g. 256x2,512x2")
parser.add_argument("--base", choices=["imu_cf", "odometry"], default="imu_cf")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
parser.add_argument("--save_data", type=str, default=None,
                    help="save collected (X, Y, P, first) to this .pt file and exit without training")
parser.add_argument("--extra_data", type=str, default=None,
                    help="comma-separated .pt files from --save_data to train on")
parser.add_argument("--out_dir", type=str, default=None,
                    help="output dir (default: logs/estimator/<timestamp>_<tag>)")
parser.add_argument("--sequence", choices=["packed", "step"], default="packed")
parser.add_argument("--amp", choices=["none", "fp16"], default="fp16")
parser.add_argument("--tf32", action="store_true")
parser.add_argument("--train_only", action="store_true",
                    help="no simulation: train on --extra_data files only")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args
torch.backends.cudnn.allow_tf32 = args_cli.tf32


def collect(env, policy, reset_policy, steps, noise, classical_frac=0.0, universal=True):
    """-> X [T, N, in] (fp16), Y [T, N, 7] (fp32), P [T, N, 16] (fp16), first [T, N] (bool)."""
    u = env.unwrapped
    obs, _ = env.reset()
    reset_policy(None)
    X, Y, P, first = [], [], [], []
    classical = torch.arange(u.num_envs, device=u.device) < int(classical_frac * u.num_envs)
    with torch.inference_mode():
        for i in range(steps):
            act = policy(obs) if policy is not None else torch.zeros(u.num_envs, u.cfg.action_space, device=u.device)
            act = torch.where(classical[:, None], torch.zeros_like(act), act)
            if i % 25 == 0:  # noise held for 0.5 s at 50 Hz
                bias = noise * torch.randn_like(act)
            obs, _, dones, _ = env.step(act + bias)
            reset_policy(dones)
            est = u.extras["estimator"]
            # DirectRLEnv.step() runs _reset_idx BEFORE _get_observations(), so when dones[e] is True,
            # est[...] already holds tick 0 of the NEW episode -> flag `first` on THIS tick!
            step_first = torch.ones(u.num_envs, dtype=torch.bool, device=u.device) if i == 0 else dones.bool()
            if universal:
                x_t = torch.cat((est["univ_sensors"], est["univ_actions"]), dim=1)
            else:
                x_t = torch.cat((est["sensors"], est["actions"]), dim=1)
            X.append(x_t.half().cpu())
            Y.append(est["target"].float().cpu())
            P.append(est["robot_params"].half().cpu())
            first.append(step_first.cpu())
            if i % 200 == 0:
                print(f"[estimator] collected {i}/{steps} ticks", flush=True)
    return torch.stack(X), torch.stack(Y), torch.stack(P), torch.stack(first)


def run_sequence(model, X, first, P=None, h=None):
    """Stream [T, B, in] through the estimator, zeroing state at episode starts. -> [T, B, 10]."""
    T, B, _ = X.shape
    h = torch.zeros(B, model.state_dim, device=X.device) if h is None else h
    out = []
    for t in range(T):
        h = h * (~first[t]).float().unsqueeze(1)
        if P is not None:
            pt = P[t] if P.ndim == 3 else P
            y, h = model(X[t], h, pt)
        else:
            y, h = model(X[t], h)
        out.append(y)
    return torch.stack(out)


def losses(y, target):
    err = y[..., :3] - target[..., :3]
    logvar = y[..., 3:6]
    nll = 0.5 * (logvar + err**2 * torch.exp(-logvar)).mean()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(y[..., 6:10], target[..., 3:7])
    return nll + 0.2 * bce, nll, bce


def streamed_metrics(model, X_cpu, Y_cpu, P_cpu, first_cpu, geo, dev, universal: bool, chunk_envs: int = 128):
    """Stream validation/train sequences in GPU-friendly env chunks and compute metrics."""
    from frc_swerve.estimator.model import BASE_SENSOR_DIM, classical_odometry

    T, n = X_cpu.shape[0], X_cpu.shape[1]
    ys, odos = [], []
    with torch.no_grad():
        for s in range(0, n, chunk_envs):
            e = min(n, s + chunk_envs)
            xc = X_cpu[:, s:e].to(dev, dtype=torch.float32)
            fc = first_cpu[:, s:e].to(dev)
            if universal:
                pc = P_cpu[:, s:e].to(dev, dtype=torch.float32)
                yc = run_sequence(model, xc, fc, P=pc)
                odoc = model.odometry(xc)
            else:
                yc = run_sequence(model, xc, fc)
                wheel_r, max_wv, c_over_r = geo[1], geo[2], geo[3]
                odoc = classical_odometry(xc.reshape(-1, xc.shape[-1])[:, :BASE_SENSOR_DIM], model.fk_pinv,
                                          wheel_r, max_wv, c_over_r).reshape(T, e - s, 3)
            ys.append(yc.cpu())
            odos.append(odoc.cpu())
    y = torch.cat(ys, dim=1)
    odo = torch.cat(odos, dim=1)
    Y = Y_cpu.float()
    rmse_nn = ((y[..., :3] - Y[..., :3]) ** 2).mean((0, 1)).sqrt()
    rmse_odo = ((odo - Y[..., :3]) ** 2).mean((0, 1)).sqrt()
    z = (y[..., :3] - Y[..., :3]).abs() / torch.exp(0.5 * y[..., 3:6])
    p = torch.sigmoid(y[..., 6:10]) > 0.5
    sl = Y[..., 3:7] > 0.5
    slipping = sl.any(-1)
    return {
        "rmse": rmse_nn,
        "rmse_odo": rmse_odo,
        "coverage": (z < 1.0).float().mean((0, 1)),
        "nll": losses(y, Y)[1].item(),
        "prec": ((p & sl).sum() / p.sum().clamp_min(1)).item(),
        "rec": ((p & sl).sum() / sl.sum().clamp_min(1)).item(),
        "slip_frac": sl.float().mean().item(),
        "slipping_ticks": slipping.float().mean().item(),
        "rmse_slip": ((y[..., :2] - Y[..., :2])[slipping] ** 2).mean().sqrt().item() if slipping.any() else 0.0,
        "rmse_slip_odo": ((odo[..., :2] - Y[..., :2])[slipping] ** 2).mean().sqrt().item() if slipping.any() else 0.0,
    }


def train_one(X, Y, P, first, tr_ids, va_ids, geo, meta, hidden, layers, dev, universal: bool):
    from frc_swerve.estimator.model import (
        ACTION_DIM,
        EstimatorGRU,
        UniversalEstimatorGRU,
        export_estimator_onnx,
        pack_segments_cpu,
    )

    T, N, D = X.shape
    n_tr, n_val = len(tr_ids), len(va_ids)
    if universal:
        model = UniversalEstimatorGRU(
            hidden_dim=hidden, num_layers=layers, sensor_dim=D - ACTION_DIM,
            param_dim=P.shape[-1], base=args_cli.base, dt=meta["control_dt"],
        ).to(dev)
    else:
        module_pos, wheel_r, max_wv, c_over_r = geo
        model = EstimatorGRU(
            module_pos.to(dev), wheel_r, max_wv, c_over_r, hidden_dim=hidden, num_layers=layers,
            sensor_dim=D - ACTION_DIM, base=args_cli.base, dt=meta["control_dt"],
        ).to(dev)

    if args_cli.sequence == "packed":
        model.flatten_gru_weights()
        model.compile_filter()

    sub = tr_ids[::max(1, len(tr_ids) // 512)]
    x_norm = X[::13][:, sub].reshape(-1, D).to(dev, dtype=torch.float32)
    y_norm = Y[::13][:, sub].reshape(-1, Y.shape[-1]).to(dev, dtype=torch.float32)
    if universal:
        p_norm = P[::13][:, sub].reshape(-1, P.shape[-1]).to(dev, dtype=torch.float32)
        model.set_normalization(x_norm, y_norm, p_norm)
        del p_norm
    else:
        model.set_normalization(x_norm, y_norm)
    del x_norm, y_norm

    if universal:
        cond_mods = (model.robot_encoder, model.gru_cond_proj, model.film_proj)
        cond_ids = {id(p) for m in cond_mods for p in m.parameters()}
        cond_params = [p for m in cond_mods for p in m.parameters()]
        main_params = [p for p in model.parameters() if id(p) not in cond_ids]
        opt = torch.optim.AdamW([
            {"params": main_params, "weight_decay": 0.0},
            {"params": cond_params, "weight_decay": 2e-3},
        ], lr=args_cli.lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args_cli.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args_cli.iters)
    amp = args_cli.amp == "fp16" and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    W, B0 = args_cli.window, args_cli.burn_in
    tag = f"{hidden}x{layers}" + ("_univ" if universal else "")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[estimator] {tag}: {n_par / 1e3:.0f}k params; {T} ticks x {N} envs ({n_tr} train / {n_val} val), "
          f"in_dim={D}" + (f", param_dim={P.shape[-1]}" if universal else "") + f", {args_cli.iters} iters", flush=True)

    t_arange = torch.arange(W)[:, None]
    for it in range(args_cli.iters):
        envs = tr_ids[torch.randint(0, n_tr, (args_cli.batch,))]
        start = torch.randint(0, T - W + 1, (args_cli.batch,))
        idx = start[None, :] + t_arange
        fb_cpu = first[idx, envs[None, :]]
        packed_meta = None
        if args_cli.sequence == "packed":
            S, Lmax, pos_cpu, seg_cpu, len_cpu = pack_segments_cpu(fb_cpu)
            packed_meta = (S, Lmax, pos_cpu.to(dev, non_blocking=True), seg_cpu.to(dev, non_blocking=True), len_cpu)

        xb = X[idx, envs[None, :]].to(dev, dtype=torch.float32, non_blocking=True)
        yb = Y[idx, envs[None, :]].to(dev, non_blocking=True)
        fb = fb_cpu.to(dev, non_blocking=True)
        pb = P[idx, envs[None, :]].to(dev, dtype=torch.float32, non_blocking=True) if universal else None
        if pb is not None and args_cli.p_noise > 0:
            pb = pb + args_cli.p_noise * model.p_std * torch.randn(1, pb.shape[1], pb.shape[2], device=dev)

        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            if args_cli.sequence == "packed":
                y = model.forward_sequence(xb, fb, pb, packed_meta=packed_meta) if universal \
                    else model.forward_sequence(xb, fb, packed_meta=packed_meta)
            else:
                y = run_sequence(model, xb, fb, P=pb)
        loss, nll, bce = losses(y[B0:].float(), yb[B0:])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if it % 1000 == 0 or it == args_cli.iters - 1:
            print(f"[estimator] {tag} iter {it:5d} loss {loss.item():.4f} (nll {nll.item():.4f}, slip bce {bce.item():.4f})",
                  flush=True)

    model.eval()
    tr = tr_ids[:n_val]
    mv = streamed_metrics(model, X[:, va_ids], Y[:, va_ids], P[:, va_ids] if universal else None,
                          first[:, va_ids], geo, dev, universal)
    mt = streamed_metrics(model, X[:, tr], Y[:, tr], P[:, tr] if universal else None,
                          first[:, tr], geo, dev, universal)
    print(f"[estimator] ---- {tag} validation (robot-relative, streamed) ----")
    print(f"  learned  RMSE vx {mv['rmse'][0]:.4f}  vy {mv['rmse'][1]:.4f}  w {mv['rmse'][2]:.4f}   "
          f"(train envs: vx {mt['rmse'][0]:.4f}  vy {mt['rmse'][1]:.4f}  w {mt['rmse'][2]:.4f})")
    print(f"  NLL val {mv['nll']:.4f} vs train {mt['nll']:.4f}  (gap {mv['nll'] - mt['nll']:+.4f})")
    print(f"  odometry RMSE vx {mv['rmse_odo'][0]:.4f}  vy {mv['rmse_odo'][1]:.4f}  w {mv['rmse_odo'][2]:.4f}")
    print(f"  while a wheel slips ({mv['slipping_ticks']:.1%} of ticks): learned {mv['rmse_slip']:.4f} vs odometry "
          f"{mv['rmse_slip_odo']:.4f} m/s")
    print(f"  1-sigma coverage vx {mv['coverage'][0]:.2f} vy {mv['coverage'][1]:.2f} w {mv['coverage'][2]:.2f}  "
          f"(calibrated = 0.68)")
    print(f"  slip: {mv['slip_frac']:.1%} of module-ticks slipping, precision {mv['prec']:.3f}, recall {mv['rec']:.3f}")

    if args_cli.out_dir:
        out = Path(args_cli.out_dir) / tag if "," in args_cli.configs else Path(args_cli.out_dir)
    else:
        out = Path("logs/estimator") / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    x0, h0 = torch.zeros(1, model.in_dim), torch.zeros(1, model.state_dim)
    trace_inputs = (x0, h0, torch.zeros(1, model.param_dim)) if universal else (x0, h0)
    torch.jit.trace(model, trace_inputs).save(out / "estimator.pt")
    torch.save(model.state_dict(), out / "estimator_state_dict.pt")
    export_estimator_onnx(model, trace_inputs, out / "estimator.onnx")

    m = dict(meta)
    m.update({
        "arch": "universal" if universal else "legacy",
        "hidden_dim": hidden, "num_layers": layers, "params": n_par, "state_dim": model.state_dim,
        "in_dim": model.in_dim, "param_dim": int(model.param_dim) if universal else 0,
        "cond_dim": int(model.cond_dim) if universal else 0,
        "gru_cond_dim": int(model.gru_cond_dim) if universal else 0,
        "base": args_cli.base, "cf_alpha": model.cf_alpha,
        "cf_slip_threshold": model.cf_thresh, "train_ticks": int(T * n_tr),
        "iters": args_cli.iters, "lr": args_cli.lr, "amp": args_cli.amp,
        "geo": {
            "module_pos": geo[0].tolist(),
            "wheel_r": float(geo[1]),
            "max_wheel_vel": float(geo[2]),
            "couple_over_ratio": float(geo[3]),
        },
        "val_rmse": [round(float(v), 4) for v in mv["rmse"]],
        "train_rmse": [round(float(v), 4) for v in mt["rmse"]],
        "val_rmse_odometry": [round(float(v), 4) for v in mv["rmse_odo"]],
    })
    (out / "meta.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    print(f"[estimator] saved to {out}", flush=True)


def train(X, Y, P, first, geo, meta, dev, universal: bool):
    _, N, _ = X.shape
    perm = torch.randperm(N)
    n_val = max(1, N // 10)
    tr_ids, va_ids = perm[n_val:], perm[:n_val]
    for cfg in args_cli.configs.split(","):
        hidden, layers = (int(v) for v in cfg.lower().split("x"))
        train_one(X, Y, P, first, tr_ids, va_ids, geo, meta, hidden, layers, dev, universal)


def load_datasets(paths, first_part=None):
    """Concatenate saved datasets along the env axis into pinned CPU tensors (fp16 X & P, fp32 Y)."""
    parts = ([first_part] if first_part is not None else []) + paths
    shapes, metas, has_p = [], [], True
    for p in parts:
        if isinstance(p, str):
            d = torch.load(p, mmap=True)
            shapes.append((d["X"].shape, d["Y"].shape, d["P"].shape[2] if "P" in d else 0))
            metas.append(d["meta"])
            has_p = has_p and ("P" in d)
        else:
            shapes.append((p[0].shape, p[1].shape, p[2].shape[2] if p[2] is not None else 0))
            has_p = has_p and (p[2] is not None)
    T = min(sx[0] for sx, _, _ in shapes)
    N = sum(sx[1] for sx, _, _ in shapes)
    pin = torch.cuda.is_available()
    X = torch.empty((T, N, shapes[0][0][2]), dtype=torch.float16, pin_memory=pin)
    Y = torch.empty((T, N, shapes[0][1][2]), dtype=torch.float32, pin_memory=pin)
    P = torch.empty((T, N, shapes[0][2]), dtype=torch.float16, pin_memory=pin) if has_p else None
    first = torch.empty((T, N), dtype=torch.bool)
    n0 = 0
    for p, (sx, _, _) in zip(parts, shapes):
        d = torch.load(p, mmap=True) if isinstance(p, str) else {"X": p[0], "Y": p[1], "P": p[2], "first": p[3]}
        n = sx[1]
        X[:, n0:n0 + n] = d["X"][:T].half()
        Y[:, n0:n0 + n] = d["Y"][:T].float()
        if P is not None:
            P[:, n0:n0 + n] = d["P"][:T].half()
        first[:, n0:n0 + n] = d["first"][:T]
        n0 += n
        print(f"[estimator] + data {tuple(sx)} from {p if isinstance(p, str) else 'this collection'}", flush=True)
        del d
    return X, Y, P, first, metas


def train_only():
    paths = args_cli.extra_data.split(",")
    X, Y, P, first, metas = load_datasets(paths)
    d0 = torch.load(paths[0], mmap=True)
    g = d0["geo"]
    arch = metas[0].get("arch", "universal" if P is not None else "legacy")
    universal = arch == "universal"
    meta = dict(metas[0])
    meta["data_sources"] = metas
    geo = (g["module_pos"], g["wheel_r"], g["max_wheel_vel"], g["couple_over_ratio"])
    train(X, Y, P, first, geo, meta, torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), universal)


def main():
    if args_cli.train_only:
        return train_only()
    universal = args_cli.arch == "universal"
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg))
        u = env.unwrapped
        policy, reset_policy = None, (lambda d: None)
        if args_cli.checkpoint:
            from frc_swerve.rl_policy import load_runner_policy
            policy, reset_policy, _ = load_runner_policy(env, agent_cfg, args_cli.checkpoint)
        frac = args_cli.classical_frac if policy is not None else 0.0
        X, Y, P, first = collect(env, policy, reset_policy, args_cli.steps, args_cli.action_noise, frac, universal=universal)
        meta = {
            "arch": "universal" if universal else "legacy",
            "driving_policy": args_cli.checkpoint or "ik_baseline",
            "classical_frac": frac,
            "control_dt": u.step_dt,
            "env_estimator": env_cfg.estimator_path,
            "robot_bank": env_cfg.robot_bank,
            "robot_spec": env_cfg.robot_spec,
            "spec_jitter": bool(env_cfg.spec_jitter),
            "field_course": bool(getattr(env_cfg, "field_course", False)),
            "field_tiles": getattr(env_cfg, "field_tiles", "course"),
            "command_mode": getattr(env_cfg, "command_mode", "random"),
        }
        geo = (u.module_pos.clone().cpu(), u.wheel_r, u.max_wheel_vel, u.dt_model.couple / u.dt_model.drive_ratio)
        dev_str = str(u.device)
        env.close()
        torch.cuda.empty_cache()
        if args_cli.save_data:
            g = {"module_pos": geo[0], "wheel_r": geo[1], "max_wheel_vel": geo[2], "couple_over_ratio": geo[3]}
            Path(args_cli.save_data).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"X": X, "Y": Y, "P": P, "first": first, "meta": meta, "geo": g}, args_cli.save_data)
            print(f"[estimator] saved data {tuple(X.shape)} (arch={meta['arch']}) to {args_cli.save_data}", flush=True)
            return
        if args_cli.extra_data:
            X, Y, P, first, metas = load_datasets(args_cli.extra_data.split(","), first_part=(X, Y, P, first))
            meta["data_sources"] = [meta] + metas
        else:
            pin = torch.cuda.is_available()
            if pin:
                X, Y, P = X.pin_memory(), Y.pin_memory(), P.pin_memory()
        train(X, Y, P, first, geo, meta, torch.device(dev_str), universal)


if __name__ == "__main__":
    main()

"""Improve the tuned classical swerve stack with evolution strategies, accepting only improvements.

    python scripts/train_es.py --headless env.action_mode=chassis env.estimator_path=<estimator.pt>

Parameters theta (all zero = the tuned classical stack exactly):
  * 3 log-multipliers on the TalonFX gains (drive kP, steer kP, steer kD)
  * a small residual MLP: features -> chassis-mode actions (vx, vy, w correction + 4 drive FF),
    features = command, estimator velocity / uncertainty / slip, command - estimate
Each iteration:
  1. every env runs its own perturbed theta (antithetic pairs: theta +/- sigma*eps) -> one rollout
     scores the whole population; ES gradient from centered ranks; Adam proposes a candidate
  2. the candidate runs noise-free on all envs with a fixed validation seed; it is ACCEPTED only
     if its score beats the best so far, otherwise it is rejected and the step size shrinks
Score (lower is better) = lin err + 0.5 * yaw err + 0.3 * slip + 2 * brownouts per robot.
Writes logs/es/<time>/: best_theta.pt, policy.pt (TorchScript features->actions), gains.yaml, log.
"""

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
import yaml

import frc_swerve.tasks  # noqa: F401
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--iters", type=int, default=60)
parser.add_argument("--train_seconds", type=float, default=6.0)
parser.add_argument("--val_seconds", type=float, default=6.0)
parser.add_argument("--sigma", type=float, default=0.02)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--val_seed", type=int, default=4321)
parser.add_argument("--min_improvement", type=float, default=0.001,
                    help="accept a candidate only if it beats the best validation score by this much")
parser.add_argument("--eval_seed", type=int, default=7, help="final report seed (same as eval_policy.py)")
parser.add_argument("--eval_envs", type=int, default=512, help="final report uses the first N envs")
parser.add_argument("--out", type=str, default=None, help="output dir (default: logs/es/<timestamp>)")
parser.add_argument("--task", type=str, default="FRC-Swerve-Velocity-v0")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

N_FEAT, N_ACT, N_GAIN = 16, 7, 3


class Params:
    """Flat theta <-> per-env batched parameters."""

    def __init__(self, hidden):
        self.h = hidden
        self.shapes = [("gain", (N_GAIN,)), ("w1", (hidden, N_FEAT)), ("b1", (hidden,)), ("w2", (N_ACT, hidden)),
                       ("b2", (N_ACT,))]
        self.size = sum(math.prod(s) for _, s in self.shapes)

    def init(self, device):
        theta = torch.zeros(self.size, device=device)
        # hidden layer random (so gradients reach it), output layer zero -> residual starts at exactly 0
        off = N_GAIN
        w1 = torch.randn(self.h, N_FEAT, device=device) / math.sqrt(N_FEAT)
        theta[off:off + w1.numel()] = w1.flatten()
        return theta

    def unpack(self, thetas):
        """thetas [n, P] -> dict of [n, *shape]."""
        out, off = {}, 0
        for name, shape in self.shapes:
            k = math.prod(shape)
            out[name] = thetas[:, off:off + k].reshape(thetas.shape[0], *shape)
            off += k
        return out


def features(u):
    from frc_swerve.estimator.model import policy_features

    scale = torch.cat((u.max_speed_b, u.max_speed_b, u.max_omega_b), dim=1)
    est = policy_features(u.est_y, u.max_speed_b, u.max_omega_b)  # vel (3), log-std (3), slip prob (4)
    cmd = u.cmd / scale
    return torch.cat((cmd, est, cmd - est[:, :3]), dim=1)  # 16


def act(p, feat):
    h = torch.tanh(torch.einsum("nhf,nf->nh", p["w1"], feat) + p["b1"])
    return (torch.einsum("nah,nh->na", p["w2"], h) + p["b2"]).clamp(-1.0, 1.0)


def rollout(env, P, thetas, seconds, seed):
    """Run every env with its own theta; return per-env cost and metric means."""
    u = env.unwrapped
    p = P.unpack(thetas)
    for i, k in enumerate(("drive_kp", "steer_kp", "steer_kd")):
        u.dt_model.gain_scale[k][:] = torch.exp(p["gain"][:, i:i + 1])
    torch.manual_seed(seed)
    with torch.inference_mode():
        env.reset()
        n = u.num_envs
        lin = torch.zeros(n, device=u.device)
        yaw, slip, steps = torch.zeros_like(lin), torch.zeros_like(lin), 0
        supply = torch.zeros_like(lin)
        for _ in range(int(seconds / u.step_dt)):
            env.step(act(p, features(u)))
            v = u.robot.data.root_link_lin_vel_b.torch
            w = u.robot.data.root_link_ang_vel_b.torch[:, 2]
            lin += torch.linalg.norm(u.cmd[:, :2] - v[:, :2], dim=1)
            yaw += (u.cmd[:, 2] - w).abs()
            slip += u.slip.mean(1)
            supply += u.dt_model.total_supply.squeeze(1)
            steps += 1
        lin, yaw, slip, supply = lin / steps, yaw / steps, slip / steps, supply / steps
        browned = u.dt_model.browned_out.float()
    cost = lin + 0.5 * yaw + 0.3 * slip + 2.0 * browned
    return cost, {"lin": lin, "yaw": yaw, "slip": slip, "supply": supply, "browned": browned}


def centered_ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), device=x.device, dtype=x.dtype)
    return r / (len(x) - 1) - 0.5


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        if u.estimator is None or u.cfg.action_mode != "chassis" or u.cfg.action_space != N_ACT:
            raise SystemExit("train_es.py needs env.action_mode=chassis, drive_feedforward and env.estimator_path")
        if u.num_envs % 2 != 0:
            raise SystemExit("train_es.py requires an even --num_envs for antithetic pairs")
        P = Params(args_cli.hidden)
        theta = P.init(dev)
        n, half = u.num_envs, u.num_envs // 2
        out = Path(args_cli.out) if args_cli.out else (Path("logs/es") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        out.mkdir(parents=True, exist_ok=True)
        log = open(out / "log.txt", "w")

        def emit(msg):
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

        def val_score(th):
            c, m = rollout(env, P, th.expand(n, -1), args_cli.val_seconds, args_cli.val_seed)
            return c.mean().item(), {k: v.mean().item() for k, v in m.items()}

        best_score, best_m = val_score(theta)
        best = theta.clone()
        emit(f"[es] {P.size} params, population {n} ({half} antithetic pairs); start (= tuned classical) "
             f"val score {best_score:.4f} lin {best_m['lin']:.3f} yaw {best_m['yaw']:.3f} slip {best_m['slip']:.3f}")
        lr, sigma = args_cli.lr, args_cli.sigma
        m_adam, v_adam, t_adam = torch.zeros_like(theta), torch.zeros_like(theta), 0
        accepted = 0
        for it in range(args_cli.iters):
            eps = torch.randn(half, P.size, device=dev)
            thetas = torch.cat((best + sigma * eps, best - sigma * eps), 0)
            cost, _ = rollout(env, P, thetas, args_cli.train_seconds, 1000 + it)
            r = centered_ranks(cost)
            grad = ((r[:half] - r[half:])[:, None] * eps).mean(0) / sigma  # gradient of cost (rank space)
            t_adam += 1
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * grad**2
            step = lr * (m_adam / (1 - 0.9**t_adam)) / ((v_adam / (1 - 0.999**t_adam)).sqrt() + 1e-8)
            cand = best - step
            score, m = val_score(cand)
            if score < best_score - args_cli.min_improvement:
                best, best_score, best_m = cand, score, m
                accepted += 1
                verdict = "ACCEPT"
            else:
                lr *= 0.7
                verdict = "reject"
            g = torch.exp(best[:N_GAIN]).tolist()
            emit(f"[es] iter {it:3d} pop cost {cost.mean():.4f}  candidate {score:.4f} -> {verdict}  best {best_score:.4f} "
                 f"(lin {best_m['lin']:.3f} yaw {best_m['yaw']:.3f} slip {best_m['slip']:.3f})  "
                 f"gain x[{g[0]:.2f} {g[1]:.2f} {g[2]:.2f}]  lr {lr:.4f}")
            torch.save(best.cpu(), out / "best_theta.pt")
            if lr < 1e-4:
                emit("[es] step size collapsed: stopping")
                break

        # final report on eval_policy's seed and env count: classical vs ES-best
        ne = min(args_cli.eval_envs, n)
        # theta = 0: unit gains, zero output layer -> exactly the tuned classical stack
        for name, th in (("classical", torch.zeros_like(best)), ("es-best", best)):
            _, m = rollout(env, P, th.expand(n, -1), 12.0, args_cli.eval_seed)
            emit(f"  {name:<10} lin err {m['lin'][:ne].mean():.3f} m/s | yaw err {m['yaw'][:ne].mean():.3f} rad/s | slip "
                 f"{m['slip'][:ne].mean():.3f} m/s | battery {m['supply'][:ne].mean():5.1f} A avg | brownout envs "
                 f"{int(m['browned'][:ne].sum())}/{ne}")
        emit(f"[es] accepted {accepted}/{it + 1} candidates; saved {out}")

        # deployable artifacts
        p = P.unpack(best[None])
        g = torch.exp(best[:N_GAIN]).tolist()
        dm = u.dt_model
        if dm._homogeneous_cfg_gains:
            dkp0 = float(dm.cfg["drive"]["controller"]["torque_current"]["kp"])
            skp0 = float(dm.cfg["steer"]["controller"]["torque_current"]["kp"])
            skd0 = float(dm.cfg["steer"]["controller"]["torque_current"]["kd"])
        else:
            dkp0 = float(dm.gains["drive_kp_tc"][0, 0])
            skp0 = float(dm.gains["steer_kp_tc"][0, 0])
            skd0 = float(dm.gains["steer_kd_tc"][0, 0])
        gains = {"drive_kp": dkp0 * g[0], "steer_kp": skp0 * g[1], "steer_kd": skd0 * g[2]}
        (out / "gains.yaml").write_text(yaml.safe_dump({"torque_current_gains": gains, "val_score": best_score}))

        class Residual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w1, self.b1 = torch.nn.Parameter(p["w1"][0].cpu()), torch.nn.Parameter(p["b1"][0].cpu())
                self.w2, self.b2 = torch.nn.Parameter(p["w2"][0].cpu()), torch.nn.Parameter(p["b2"][0].cpu())

            def forward(self, feat):
                return (torch.tanh(feat @ self.w1.T + self.b1) @ self.w2.T + self.b2).clamp(-1.0, 1.0)

        torch.jit.script(Residual()).save(out / "policy.pt")
        log.close()
        env.close()


if __name__ == "__main__":
    main()

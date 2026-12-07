"""Time one estimator step on this CPU the way the robot loop runs it (batch 1, every 20 ms).

    python scripts/bench_estimator.py --estimator logs/estimator/<run>_cal/estimator.pt
    python scripts/bench_estimator.py --size 512x2 --arch universal
    python scripts/bench_estimator.py --onnx_only --onnx a.onnx,b.onnx
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build(size: str, arch: str = "universal"):
    import torch

    from frc_swerve.estimator.model import EstimatorGRU, UniversalEstimatorGRU

    hidden, layers = (int(v) for v in size.lower().split("x"))
    if arch == "universal":
        m = UniversalEstimatorGRU(hidden_dim=hidden, num_layers=layers).eval()
        return torch.jit.trace(m, (torch.zeros(1, m.in_dim), torch.zeros(1, m.state_dim), torch.zeros(1, m.param_dim)))
    pos = torch.tensor([[0.29, 0.29], [0.29, -0.29], [-0.29, 0.29], [-0.29, -0.29]])
    m = EstimatorGRU(pos, 0.04445, 129.8, 0.333, hidden_dim=hidden, num_layers=layers).eval()
    return torch.jit.trace(m, (torch.zeros(1, m.in_dim), torch.zeros(1, m.state_dim)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estimator", type=str, default=None, help="TorchScript estimator.pt")
    ap.add_argument("--size", type=str, default="512x2", help="HIDDENxLAYERS when no --estimator is given")
    ap.add_argument("--arch", choices=["universal", "legacy"], default="universal")
    ap.add_argument("--onnx", type=str, default=None, help="estimator.onnx, comma-separated for several")
    ap.add_argument("--onnx_only", action="store_true")
    ap.add_argument("--threads", type=str, default="1,2,4")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()

    threads = [int(t) for t in args.threads.split(",")]
    if not args.onnx_only:
        bench_torch(args, threads)
    for path in (args.onnx.split(",") if args.onnx else []):
        bench_onnx(path, threads, args.steps)


def bench_torch(args, threads):
    import torch

    from frc_swerve.estimator.model import estimator_takes_params

    model = torch.jit.load(args.estimator, map_location="cpu").eval() if args.estimator else build(args.size, args.arch)
    takes_p = estimator_takes_params(model)
    in_dim = int(model.in_dim_t) if hasattr(model, "in_dim_t") else int(model.gru.weight_ih.shape[1])
    state_dim = int(model.state_dim_t)
    p_dim = int(model.param_dim_t) if takes_p else 0
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[bench] {args.estimator or (args.size + '_' + args.arch)}: {n_par / 1e6:.2f}M params, "
          f"input {in_dim}, state {state_dim}" + (f", param {p_dim}" if takes_p else " (bound/2-input)"))
    x = torch.randn(1, in_dim)
    p = torch.randn(1, p_dim) if takes_p else None
    for nt in threads:
        torch.set_num_threads(nt)
        h = torch.zeros(1, state_dim)
        with torch.inference_mode():
            for _ in range(200):
                _, h = model(x, h, p) if takes_p else model(x, h)
            ts = []
            for _ in range(args.steps):
                t0 = time.perf_counter()
                _, h = model(x, h, p) if takes_p else model(x, h)
                ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        mean, p99 = statistics.fmean(ts), ts[int(0.99 * len(ts))]
        print(f"  torch {nt} thread(s): mean {mean:.3f} ms  p99 {p99:.3f} ms  max {ts[-1]:.3f} ms  "
              f"({100 * p99 / 20:.1f}% of a 20 ms loop at p99)")


def bench_onnx(path, threads, steps):
    import numpy as np
    import onnxruntime as ort

    for nt in threads:
        so = ort.SessionOptions()
        so.intra_op_num_threads = nt
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        shapes = {i.name: i.shape for i in sess.get_inputs()}
        xn = np.random.randn(1, shapes["x"][1]).astype(np.float32)
        hn = np.zeros((1, shapes["h_in"][1]), np.float32)
        feed = {"x": xn, "h_in": hn}
        if "p" in shapes:
            feed["p"] = np.random.randn(1, shapes["p"][1]).astype(np.float32)
        for _ in range(200):
            _, hn = sess.run(None, {**feed, "h_in": hn})
        ts = []
        for _ in range(steps):
            t0 = time.perf_counter()
            _, hn = sess.run(None, {**feed, "h_in": hn})
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        p99 = ts[int(0.99 * len(ts))]
        print(f"  onnxruntime {os.path.basename(os.path.dirname(path)) or path} ({os.path.getsize(path) / 1e6:.1f} MB), "
              f"{nt} thread(s): mean {statistics.fmean(ts):.3f} ms  p99 {p99:.3f} ms  ({100 * p99 / 20:.1f}% of 20 ms)")


if __name__ == "__main__":
    main()

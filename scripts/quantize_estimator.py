"""Export fp16 / int8w / int8 (and optionally robot-bound) estimators for SystemCore / Raspberry Pi 5.

    # Quantize universal 3-input estimator directly:
    python scripts/quantize_estimator.py --estimator_dir logs/estimator/<run>_cal

    # Analytically bind universal estimator to a specific robot preset (zero runtime conditioning cost,
    # standard 2-input `(x, h)` ABI) + quantize to fp16 / int8w / int8:
    python scripts/quantize_estimator.py --estimator_dir logs/estimator/<run>_cal --bind_spec mk4n_l3_30x24
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frc_swerve.estimator.model import ACTION_DIM, EstimatorGRU, UniversalEstimatorGRU, export_estimator_onnx  # noqa: E402
from frc_swerve.estimator.quantize import HalfWrapper, HalfWrapperUniversal, to_matmul  # noqa: E402
from frc_swerve.robot.drivetrain import MotorSpec  # noqa: E402
from frc_swerve.robot.spec import RobotSpec  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--estimator_dir", type=Path, required=True)
ap.add_argument("--bind_spec", type=str, default=None,
                help="preset name or YAML path: fold RobotSpec `p` into a 2-input BoundUniversalEstimator before quantizing")
ap.add_argument("--out_root", type=Path, default=None, help="parent directory for exported variants (default: <estimator_dir>/..)")
ap.add_argument("--data", type=str, default=None, help="optional saved dataset (.pt) for real-stream fidelity check")
ap.add_argument("--ticks", type=int, default=600)
args = ap.parse_args()


def _load_source_model(src: Path, meta: dict, data_path: str | None):
    universal = meta.get("arch", "legacy") == "universal"
    sd = torch.load(src / "estimator_state_dict.pt", map_location="cpu")
    if universal:
        m = UniversalEstimatorGRU(
            hidden_dim=meta["hidden_dim"],
            num_layers=meta.get("num_layers", 2),
            cond_dim=meta.get("cond_dim", 64),
            gru_cond_dim=meta.get("gru_cond_dim", 32),
            base=meta.get("base", "imu_cf"),
            dt=meta["control_dt"],
            sensor_dim=meta["in_dim"] - ACTION_DIM,
            param_dim=meta.get("param_dim", 16),
        )
        m.load_state_dict(sd)
        return m.eval(), True

    g = meta.get("geo")
    if g is None and data_path and Path(data_path).exists():
        g = torch.load(data_path, mmap=True)["geo"]
    if g is None:
        sp = RobotSpec.from_legacy_cfg()
        max_wv = MotorSpec.get(sp.drive_motor).free_speed_rad_s / sp.drive_ratio
        g = {"module_pos": sp.module_pos, "wheel_r": sp.wheel_radius, "max_wheel_vel": max_wv,
             "couple_over_ratio": sp.couple_over_ratio}
    m = EstimatorGRU(
        torch.as_tensor(g["module_pos"], dtype=torch.float32),
        float(g["wheel_r"]), float(g["max_wheel_vel"]), float(g["couple_over_ratio"]),
        hidden_dim=meta["hidden_dim"], num_layers=meta["num_layers"],
        base=meta["base"], dt=meta["control_dt"], sensor_dim=meta["in_dim"] - ACTION_DIM,
    )
    m.load_state_dict(sd)
    return m.eval(), False


def main():
    src = args.estimator_dir
    out_root = args.out_root or src.parent
    out_root.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((src / "meta.yaml").read_text())
    m, is_univ_3in = _load_source_model(src, meta, args.data)

    base_name = src.name
    bound_spec = None
    if args.bind_spec is not None:
        if not is_univ_3in:
            raise SystemExit("--bind_spec only applies to universal estimators")
        bound_spec = RobotSpec.from_preset(args.bind_spec)
        p_vec = bound_spec.to_param_tensor()
        m = m.bind(p_vec)
        is_univ_3in = False  # bound model is now a 2-input (x, h) model!
        base_name = f"{src.name}_bound_{bound_spec.name}"
        db = out_root / base_name
        db.mkdir(exist_ok=True)
        x0_b, h0_b = torch.zeros(1, m.in_dim), torch.zeros(1, m.state_dim)
        torch.jit.trace(m, (x0_b, h0_b)).save(db / "estimator.pt")
        torch.save(m.state_dict(), db / "estimator_state_dict.pt")
        export_estimator_onnx(m, (x0_b, h0_b), db / "estimator.onnx")
        mb = dict(meta)
        mb["bound_robot_spec"] = bound_spec.name
        mb["param_dim"] = 0
        (db / "meta.yaml").write_text(yaml.safe_dump(mb, sort_keys=False))
        print(f"[quant] wrote bound fp32 estimator -> {db}")

    x0, h0 = torch.zeros(1, m.in_dim), torch.zeros(1, m.state_dim)
    p0 = torch.zeros(1, m.param_dim) if is_univ_3in else None
    trace_inputs = (x0, h0, p0) if is_univ_3in else (x0, h0)

    out = {}
    with torch.no_grad():
        # --- int8 (dynamic activation + per-channel weight) ---
        q = to_matmul(m, "int8")
        dq = out_root / (base_name + "_int8")
        dq.mkdir(exist_ok=True)
        torch.jit.trace(q, trace_inputs).save(dq / "estimator.pt")
        f32mm = to_matmul(m, "fp32")
        tmp = dq / "estimator_fp32_matmul.onnx"
        export_estimator_onnx(f32mm, trace_inputs, tmp)
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic

        graph = onnx.load(str(tmp))
        inits = {i.name: tuple(i.dims) for i in graph.graph.initializer}
        exclude = [n.name for n in graph.graph.node if n.op_type == "MatMul"
                   and any(sorted(inits.get(i, ())) == [3, 8] for i in n.input)]
        quantize_dynamic(str(tmp), str(dq / "estimator.onnx"), weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=["MatMul"], nodes_to_exclude=exclude)

        # --- int8w (weights only) ---
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

        dw = out_root / (base_name + "_int8w")
        dw.mkdir(exist_ok=True)
        qw = to_matmul(m, "int8w")
        torch.jit.trace(qw, trace_inputs).save(dw / "estimator.pt")
        nb = MatMulNBitsQuantizer(onnx.load(str(tmp)), bits=8, block_size=32, is_symmetric=True, nodes_to_exclude=exclude)
        nb.process()
        nb.model.save_model_to_file(str(dw / "estimator.onnx"))
        tmp.unlink()
        n_q = sum(n.op_type == "MatMulInteger" for n in onnx.load(str(dq / "estimator.onnx")).graph.node)

        # --- fp16 ---
        dh = out_root / (base_name + "_fp16")
        dh.mkdir(exist_ok=True)
        fp16_dev = "cuda" if torch.cuda.is_available() else "cpu"
        wrapper_cls = HalfWrapperUniversal if is_univ_3in else HalfWrapper
        hw = wrapper_cls(to_matmul(m, "fp32")).to(fp16_dev)
        dev_inputs = tuple(t.to(fp16_dev) for t in trace_inputs)
        torch.jit.trace(hw, dev_inputs).save(dh / "estimator.pt")
        export_estimator_onnx(hw, dev_inputs, dh / "estimator.onnx")

        for dd, prec in ((dq, "int8 (weights per channel, activations dynamic per row)"), (dh, "fp16"),
                         (dw, "int8 weights only (blocks of 32, symmetric), fp32 activations")):
            mm = dict(meta)
            mm["precision"] = prec
            mm["source"] = str(src)
            if bound_spec is not None:
                mm["bound_robot_spec"] = bound_spec.name
                mm["param_dim"] = 0
            (dd / "meta.yaml").write_text(yaml.safe_dump(mm, sort_keys=False))
            shutil.copy(src / "estimator_state_dict.pt", dd / "source_fp32_state_dict.pt")

        # --- fidelity check ---
        if args.data and Path(args.data).exists():
            d = torch.load(args.data, mmap=True)
            X = d["X"][: args.ticks, 0].float()
            F = d["first"][: args.ticks, 0]
            P = d["P"][: args.ticks, 0].float() if ("P" in d and is_univ_3in) else None
        else:
            torch.manual_seed(0)
            X = m.in_mean + 0.5 * m.in_std * torch.randn(args.ticks, m.in_dim)
            F = torch.zeros(args.ticks, dtype=torch.bool)
            F[0] = True
            P = (m.p_mean + 0.5 * m.p_std * torch.randn(args.ticks, m.param_dim)) if is_univ_3in else None

        def stream(step, dev="cpu"):
            h = torch.zeros(1, m.state_dim, device=dev)
            ys = []
            for t in range(len(X)):
                if F[t]:
                    h = torch.zeros_like(h)
                if is_univ_3in:
                    y, h = step(X[t:t + 1].to(dev), h, P[t:t + 1].to(dev))
                else:
                    y, h = step(X[t:t + 1].to(dev), h)
                ys.append(y[0, :3].float().cpu())
            return torch.stack(ys)

        y_ref = stream(m)
        out["fp32 matmul rebuild"] = stream(f32mm)
        out["int8 (sim emulation)"] = stream(q)
        out["int8 weights-only (sim emulation)"] = stream(qw)
        out["fp16"] = stream(torch.jit.load(str(dh / "estimator.pt"), map_location=fp16_dev), fp16_dev)

        import onnxruntime as ort

        def run_ort(sess):
            if is_univ_3in:
                return lambda x, h, p: tuple(torch.from_numpy(v) for v in sess.run(
                    None, {"x": x.numpy(), "h_in": h.numpy(), "p": p.numpy()}
                ))
            return lambda x, h: tuple(torch.from_numpy(v) for v in sess.run(
                None, {"x": x.numpy(), "h_in": h.numpy()}
            ))

        sess = ort.InferenceSession(str(dq / "estimator.onnx"), providers=["CPUExecutionProvider"])
        out["int8 ONNX Runtime"] = stream(run_ort(sess))
        sessw = ort.InferenceSession(str(dw / "estimator.onnx"), providers=["CPUExecutionProvider"])
        out["int8 weights-only ONNX Runtime"] = stream(run_ort(sessw))

    print(f"[quant] {base_name}: int8 ONNX has {n_q} MatMulInteger nodes")
    print(f"[quant] deviation from fp32 over {len(X)} ticks:")
    for k, y in out.items():
        e = (y - y_ref)[:, :2].norm(dim=1)
        print(f"    {k:<32} max {e.max():.4f}  rms {e.pow(2).mean().sqrt():.4f} m/s  "
              f"(yaw rate max {(y - y_ref)[:, 2].abs().max():.4f})")
    e = (out["int8 ONNX Runtime"] - out["int8 (sim emulation)"])[:, :2].norm(dim=1)
    print(f"    int8 ONNX vs sim emulation:          max {e.max():.5f}  rms {e.pow(2).mean().sqrt():.5f} m/s")
    print(f"[quant] wrote {dq}, {dw} and {dh}")


if __name__ == "__main__":
    main()

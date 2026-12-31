#!/usr/bin/env python3
"""
Convert official MIT-licensed SCNet PyTorch checkpoint (starrytong/SCNet, MIT confirmed in #35)
into LiteRT `.tflite` with STRICT weight loading (`strict=True`) and mandatory PyTorch vs LiteRT
numerical parity verification!
"""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scnet_repo_dir", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_tflite", type=str, default="scnet_fp32.tflite")
    p.add_argument("--window_seconds", type=int, default=6)
    p.add_argument("--max_tol", type=float, default=1e-3)
    args = p.parse_args()

    import litert_torch
    from ai_edge_litert.interpreter import Interpreter

    sys.path.insert(0, args.scnet_repo_dir)
    from scnet.SCNet import SCNet  # noqa: E402

    model = SCNet()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    # Strip optional DataParallel "module." prefix cleanly before strict=True load
    if state and all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    # STRICT=True: never silently pass with unloaded weights!
    model.load_state_dict(state, strict=True)
    model.eval()

    rng = np.random.default_rng(42)
    x_np = rng.normal(0.0, 0.25, size=(1, 2, 44100 * args.window_seconds)).astype(np.float32)
    x_pt = torch.from_numpy(x_np)
    with torch.no_grad():
        pt_out = model(x_pt).cpu().numpy()

    edge_model = litert_torch.convert(model, (x_pt,))
    out_path = Path(args.out_tflite)
    edge_model.export(str(out_path))

    interp = Interpreter(model_path=str(out_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    interp.set_tensor(in_det["index"], x_np)
    interp.invoke()
    lt_out = interp.get_tensor(out_det["index"])

    assert lt_out.shape == pt_out.shape, f"Shape mismatch: {lt_out.shape} vs {pt_out.shape}"
    assert np.all(np.isfinite(lt_out)), "Non-finite output in SCNet LiteRT!"
    max_diff = float(np.max(np.abs(lt_out - pt_out)))
    if max_diff > args.max_tol:
        raise RuntimeError(f"SCNet PARITY FAIL: max_abs_diff={max_diff:.5f} > {args.max_tol}")

    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"[PASS] SCNet LiteRT verified: {out_path} ({out_path.stat().st_size/1e6:.2f} MB) max_diff={max_diff:.2e} sha256={h}")


if __name__ == "__main__":
    main()

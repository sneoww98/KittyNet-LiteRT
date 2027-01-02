#!/usr/bin/env python3
"""
Export KittyNet checkpoints (v1, v2_local, or v2_global) -> LiteRT (.tflite) FP32, FP16 & INT8,
verify numerical parity against PyTorch via `ai-edge-litert`, compute SHA-256,
and publish cleanly to Hugging Face without overwriting other versions.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import ModelConfig, GlobalModelConfig, WINDOW_FRAMES, N_MELS
from kittynet.model import KittyNetLite, KittyNetV2Global, count_parameters, safe_torch_load

V1_OUTPUTS = ("beat_50fps", "downbeat_50fps", "activity_5fps", "section_5fps", "boundary_5fps", "drop_5fps", "key_24", "style_128")
V2_LOCAL_OUTPUTS = V1_OUTPUTS + ("seq_1fps",)
V2_GLOBAL_OUTPUTS = ("section_5fps", "boundary_5fps", "drop_5fps", "key_24", "style_128")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tflite_parity(tflite_path: Path, pt_model, sample_inputs_np: tuple, out_names: tuple, max_tol: float) -> dict:
    from ai_edge_litert.interpreter import Interpreter

    with torch.no_grad():
        pt_outs = [o.cpu().numpy() for o in pt_model(*[torch.from_numpy(a) for a in sample_inputs_np])]

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_dets = interp.get_input_details()
    assert len(in_dets) == len(sample_inputs_np)
    used = set()
    for arr in sample_inputs_np:
        matched = None
        for idx, d in enumerate(in_dets):
            if idx not in used and tuple(d["shape"]) == tuple(arr.shape):
                matched = idx
                break
        if matched is None:
            raise RuntimeError(f"Could not match input shape {arr.shape} against {[tuple(d['shape']) for d in in_dets]}")
        used.add(matched)
        interp.set_tensor(in_dets[matched]["index"], arr)
    interp.invoke()

    out_dets = interp.get_output_details()
    assert len(out_dets) == len(pt_outs)

    diffs = {}
    for name, pt_arr, od in zip(out_names, pt_outs, out_dets):
        lt_arr = interp.get_tensor(od["index"])
        assert lt_arr.shape == pt_arr.shape, f"Shape mismatch on {name}: {lt_arr.shape} vs {pt_arr.shape}"
        assert np.all(np.isfinite(lt_arr)), f"Non-finite output on {name}!"
        diff = float(np.max(np.abs(lt_arr - pt_arr)))
        diffs[name] = diff
        if diff > max_tol:
            raise RuntimeError(f"PARITY FAIL on {tflite_path.name} [{name}]: max_abs_diff={diff:.4f} > {max_tol}")
    return diffs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--arch", type=str, default="auto", choices=("auto", "v1", "v2_local", "v2_global"))
    p.add_argument("--out_dir", type=str, default="exported_litert")
    p.add_argument("--publish_hf_repo", type=str, default="")
    args = p.parse_args()

    import litert_torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = safe_torch_load(args.ckpt, map_location="cpu")
    arch = args.arch if args.arch != "auto" else state.get("arch", "v1")

    rng = np.random.default_rng(123)
    if arch == "v2_global":
        cfg = GlobalModelConfig(**state["config"])
        model = KittyNetV2Global(cfg, export_mode=True).eval()
        model.load_state_dict(state["model"], strict=True)
        seq_np = rng.normal(0.0, 1.0, size=(1, cfg.max_seconds, cfg.in_dim)).astype(np.float32)
        vm_np = np.zeros((1, cfg.max_seconds), dtype=np.float32)
        vm_np[0, :180] = 1.0
        sample_inputs_np = (seq_np, vm_np)
        out_names = V2_GLOBAL_OUTPUTS
        prefix = "kittynet_v2_global"
    else:
        cfg = ModelConfig(**state.get("config", {}))
        model = KittyNetLite(cfg, export_mode=True).eval()
        model.load_state_dict(state["model"], strict=True)
        x_np = rng.normal(0.0, 1.0, size=(1, WINDOW_FRAMES, N_MELS)).astype(np.float32)
        sample_inputs_np = (x_np,)
        out_names = V2_LOCAL_OUTPUTS if cfg.seq_feat_dim > 0 else V1_OUTPUTS
        prefix = "kittynet_v2_local" if arch == "v2_local" else "kittynet_lite_v1"

    sample_inputs_pt = tuple(torch.from_numpy(a) for a in sample_inputs_np)
    fp32_path = out_dir / f"{prefix}_fp32.tflite"
    edge_model = litert_torch.convert(model, sample_inputs_pt)
    edge_model.export(str(fp32_path))
    diffs_fp32 = verify_tflite_parity(fp32_path, model, sample_inputs_np, out_names, max_tol=2e-3)
    print(f"[PASS] {prefix} FP32 verified ({fp32_path.stat().st_size/1e6:.2f} MB): {diffs_fp32}", flush=True)

    models_meta = [{
        "file": fp32_path.name,
        "precision": "fp32",
        "size_mb": fp32_path.stat().st_size / (1024 * 1024),
        "sha256": sha256_file(fp32_path),
        "max_abs_diff": diffs_fp32,
    }]

    for recipe, suffix, tol in [
        ("fp16", f"{prefix}_fp16.tflite", 0.15),
        ("dynamic_wi8_afp32", f"{prefix}_int8.tflite", 2.50),
    ]:
        q_dir = out_dir / f"q_{prefix}_{recipe}"
        q_dir.mkdir(exist_ok=True)
        r = subprocess.run(
            ["litert-quantizer", f"--model_file={fp32_path}", f"--recipe={recipe}", f"--output_dir={q_dir}"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"[WARN] litert-quantizer recipe={recipe} failed: {r.stderr[:300]}", flush=True)
            continue
        q_files = list(q_dir.glob("*.tflite"))
        if not q_files:
            continue
        dst = out_dir / suffix
        q_files[0].replace(dst)
        diffs = verify_tflite_parity(dst, model, sample_inputs_np, out_names, max_tol=tol)
        print(f"[PASS] {prefix} {recipe} verified ({dst.stat().st_size/1e6:.2f} MB): {diffs}", flush=True)
        models_meta.append({
            "file": dst.name,
            "precision": recipe,
            "size_mb": dst.stat().st_size / (1024 * 1024),
            "sha256": sha256_file(dst),
            "max_abs_diff": diffs,
        })

    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest = {
        "arch": arch,
        "parameters": count_parameters(model),
        "input_shapes": [list(a.shape) for a in sample_inputs_np],
        "outputs": list(out_names),
        "provenance": state.get("provenance", {}),
        "models": models_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.publish_hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=args.publish_hf_repo, repo_type="model", exist_ok=True)
        for fname in [manifest_path.name] + [m["file"] for m in models_meta if m["precision"] != "fp32"]:
            fpath = out_dir / fname
            if fpath.exists():
                api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.publish_hf_repo, repo_type="model")
        print(f"[PUBLISHED] Uploaded {prefix} artifacts to {args.publish_hf_repo}", flush=True)


if __name__ == "__main__":
    main()

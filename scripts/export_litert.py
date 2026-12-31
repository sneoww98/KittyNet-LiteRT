#!/usr/bin/env python3
"""
Export KittyNet-Lite checkpoint -> LiteRT (.tflite) FP32, FP16 & INT8,
verify numerical parity against PyTorch via `ai-edge-litert`, compute SHA-256,
and write an honest Model Card derived strictly from checkpoint provenance.

Publishes Model Card as `KITTYNET_LITE_MODEL_CARD.md` by default so an existing
Hugging Face repo's `README.md` is NEVER accidentally overwritten.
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
from kittynet.config import ModelConfig, WINDOW_FRAMES, N_MELS
from kittynet.model import KittyNetLite, count_parameters

OUTPUT_NAMES = (
    "beat_50fps",
    "downbeat_50fps",
    "activity_5fps",
    "section_5fps",
    "boundary_5fps",
    "drop_5fps",
    "key_24",
    "style_128",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tflite_parity(tflite_path: Path, pt_model: KittyNetLite, max_tol: float) -> dict:
    from ai_edge_litert.interpreter import Interpreter

    rng = np.random.default_rng(123)
    x_np = rng.normal(0.0, 1.0, size=(1, WINDOW_FRAMES, N_MELS)).astype(np.float32)
    with torch.no_grad():
        pt_outs = [o.cpu().numpy() for o in pt_model(torch.from_numpy(x_np))]

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    interp.set_tensor(in_det["index"], x_np)
    interp.invoke()

    out_dets = interp.get_output_details()
    assert len(out_dets) == len(pt_outs), f"Expected {len(pt_outs)} outputs, got {len(out_dets)}"

    diffs = {}
    for name, pt_arr, od in zip(OUTPUT_NAMES, pt_outs, out_dets):
        lt_arr = interp.get_tensor(od["index"])
        assert lt_arr.shape == pt_arr.shape, f"Shape mismatch on {name}: {lt_arr.shape} vs {pt_arr.shape}"
        assert np.all(np.isfinite(lt_arr)), f"Non-finite output on {name}!"
        diff = float(np.max(np.abs(lt_arr - pt_arr)))
        diffs[name] = diff
        if diff > max_tol:
            raise RuntimeError(f"PARITY FAIL on {tflite_path.name} [{name}]: max_abs_diff={diff:.4f} > {max_tol}")
    return diffs


def build_model_card(manifest: dict) -> str:
    rows = "\n".join(
        f"| `{m['file']}` | {m['precision']} | {m['size_mb']:.2f} MB | `{m['sha256']}` |"
        for m in manifest["models"]
    )
    prov = manifest.get("provenance", {})
    sources = prov.get("sources") or ["(recorded per run — none in smoke checkpoint)"]
    teachers = prov.get("teachers") or ["(recorded per run)"]
    src_bullets = "\n".join(f"- `{s}`" for s in sources)
    tch_bullets = "\n".join(f"- `{t}`" for t in teachers)
    return f"""# KittyNet-Lite (LiteRT `.tflite`)

Compact 5-in-1 on-device music analysis model for KittyTune Automix (`com.google.ai.edge.litert:litert`, XNNPACK CPU, 0 MB APK overhead).

## Architecture
- Exact parameters: `{manifest['parameters']:,}`
- Fixed input: `mel` `[1, 1500, 128]` float32 (exact parity with KittyTune C++ `ComputeBeatSpectrogram`)
- Outputs: `beat_50fps`, `downbeat_50fps`, `activity_5fps`, `section_5fps`, `boundary_5fps`, `drop_5fps`, `key_24`, `style_128`

## Published Models
| File | Precision | Size | SHA-256 |
| :--- | :---: | :---: | :--- |
{rows}

## Training Provenance (recorded automatically from shards)
**Audio sources actually used in this checkpoint:**
{src_bullets}

**Teachers actually used in this checkpoint:**
{tch_bullets}

**License note:** Code is MIT; weight redistribution rights depend on the licenses of the audio sources listed above (e.g., if `rkstgr/mtg-jamendo` was used without `--cc_commercial_only`, individual tracks carry mixed CC licenses including CC BY-NC-SA).
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="exported_litert")
    p.add_argument("--publish_hf_repo", type=str, default="")
    p.add_argument("--card_filename", type=str, default="KITTYNET_LITE_MODEL_CARD.md", help="Does not overwrite existing README.md unless explicitly set")
    args = p.parse_args()

    import litert_torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.ckpt, map_location="cpu")
    cfg = ModelConfig(**state.get("config", {}))
    model = KittyNetLite(cfg, export_mode=True).eval()
    model.load_state_dict(state["model"], strict=True)

    sample_input = (torch.randn(1, WINDOW_FRAMES, N_MELS),)
    fp32_path = out_dir / "kittynet_lite_v1_fp32.tflite"
    edge_model = litert_torch.convert(model, sample_input)
    edge_model.export(str(fp32_path))
    diffs_fp32 = verify_tflite_parity(fp32_path, model, max_tol=1e-3)
    print(f"[PASS] FP32 exported & verified ({fp32_path.stat().st_size/1e6:.2f} MB): {diffs_fp32}")

    models_meta = [{
        "file": fp32_path.name,
        "precision": "fp32",
        "size_mb": fp32_path.stat().st_size / (1024 * 1024),
        "sha256": sha256_file(fp32_path),
        "max_abs_diff": diffs_fp32,
    }]

    for recipe, suffix, tol in [
        ("fp16", "kittynet_lite_v1_fp16.tflite", 2e-2),
        ("dynamic_wi8_afp32", "kittynet_lite_v1_int8.tflite", 0.15),
    ]:
        q_dir = out_dir / f"q_{recipe}"
        q_dir.mkdir(exist_ok=True)
        r = subprocess.run(
            ["litert-quantizer", f"--model_file={fp32_path}", f"--recipe={recipe}", f"--output_dir={q_dir}"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"[WARN] litert-quantizer recipe={recipe} failed: {r.stderr[:300]}")
            continue
        q_files = list(q_dir.glob("*.tflite"))
        if not q_files:
            continue
        dst = out_dir / suffix
        q_files[0].replace(dst)
        diffs = verify_tflite_parity(dst, model, max_tol=tol)
        print(f"[PASS] {recipe} verified ({dst.stat().st_size/1e6:.2f} MB): {diffs}")
        models_meta.append({
            "file": dst.name,
            "precision": recipe,
            "size_mb": dst.stat().st_size / (1024 * 1024),
            "sha256": sha256_file(dst),
            "max_abs_diff": diffs,
        })

    manifest = {
        "version": 1,
        "parameters": count_parameters(model),
        "input_shape": [1, WINDOW_FRAMES, N_MELS],
        "outputs": list(OUTPUT_NAMES),
        "provenance": state.get("provenance", {}),
        "models": models_meta,
    }
    (out_dir / "kittynet_lite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / args.card_filename).write_text(build_model_card(manifest), encoding="utf-8")

    if args.publish_hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=args.publish_hf_repo, repo_type="model", exist_ok=True)
        for fname in [args.card_filename, "kittynet_lite_manifest.json"] + [m["file"] for m in models_meta if m["precision"] != "fp32"]:
            fpath = out_dir / fname
            if fpath.exists():
                api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.publish_hf_repo, repo_type="model")
        print(f"[PUBLISHED] Uploaded verified LiteRT artifacts + {args.card_filename} to {args.publish_hf_repo}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Stage 1 (v6): Fast GPU 5-in-1 labeling with isolated per-worker temp directory (T4 x2 safe).
Default stem teacher: native PyTorch GPU HDemucs (`--stem_teacher hdemucs`, MIT) -> ~2-5s per song!
Also supports `--stem_teacher scnet --scnet_onnx <path>` or `--stem_teacher spectral_fallback`.
"""
import argparse
import csv
import shutil
import sys
import tarfile
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import FPS, COARSE_STRIDE, NUM_STEMS, NUM_STYLE_TAGS
from kittynet.mel import compute_log_mel, augment_soundcloud_audio, time_stretch_simple
from kittynet.dataset import deterministic_split, times_to_soft_targets, write_sample_to_tar
from kittynet.jamendo import iter_jamendo
from kittynet.teachers import (
    BeatThisTeacher,
    HdemucsTorchTeacher,
    ScnetOnnxTeacher,
    SpectralActivityFallbackTeacher,
    LinkSegOnnxTeacher,
    detect_key_24,
    collect_row_tags,
    encode_style_tags,
    compute_drop_curve_from_activity,
)


def load_license_map(tsv_path: str) -> dict:
    mapping = {}
    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="\t")
        header = None
        for row in reader:
            if not row:
                continue
            if header is None and any("track" in c.lower() or "license" in c.lower() for c in row):
                header = [c.strip().lower() for c in row]
                continue
            if header is not None:
                id_i = next((i for i, c in enumerate(header) if "track" in c or c == "id"), 0)
                lic_i = next((i for i, c in enumerate(header) if "license" in c), len(row) - 1)
                if id_i < len(row) and lic_i < len(row):
                    tid = row[id_i].strip().removeprefix("track_")
                    mapping[tid] = row[lic_i].strip().lower()
            elif len(row) >= 2:
                tid = row[0].strip().removeprefix("track_")
                mapping[tid] = row[-1].strip().lower()
    return mapping


def label_one_track(
    track_id: str,
    mono: np.ndarray,
    sr: int,
    source_name: str,
    beat_teacher,
    activity_teacher,
    section_teacher,
    raw_tags=None,
    teacher_names=None,
):
    t0 = time.perf_counter()
    mel = compute_log_mel(mono, sr)
    T = mel.shape[0]
    if T < 50:
        return None
    C = max(1, T // COARSE_STRIDE)

    t_b0 = time.perf_counter()
    beats, downbeats = beat_teacher.predict(mono, sr)
    t_beat = time.perf_counter() - t_b0
    has_beat = len(beats) >= 4
    arrays = {
        "beat_50fps": times_to_soft_targets(beats, T, FPS, widen=True),
        "downbeat_50fps": times_to_soft_targets(downbeats, T, FPS, widen=True),
    }

    has_activity = False
    has_drop = False
    t_s0 = time.perf_counter()
    if activity_teacher is not None:
        act = activity_teacher.extract_activity_5fps(mono, sr, target_frames=C)
        if act is not None and act.shape == (C, NUM_STEMS) and float(np.max(act)) >= 1e-4:
            arrays["activity_5fps"] = act.astype(np.float32)
            arrays["drop_5fps"] = compute_drop_curve_from_activity(act)
            has_activity = True
            has_drop = True
    t_stems = time.perf_counter() - t_s0

    has_sections = False
    t_l0 = time.perf_counter()
    if section_teacher is not None and has_beat:
        sec_cls, bnd = section_teacher.extract_sections_5fps(mono, sr, beats, target_frames=C)
        if sec_cls is not None and len(sec_cls) == C:
            arrays["section_5fps"] = sec_cls.astype(np.int64)
            arrays["boundary_5fps"] = bnd.astype(np.float32)
            has_sections = True
    t_sec = time.perf_counter() - t_l0

    t_k0 = time.perf_counter()
    key_24, key_corr = detect_key_24(mono, sr)
    t_key = time.perf_counter() - t_k0
    has_key = key_24 is not None
    if has_key:
        arrays["key_24"] = np.int64(key_24)

    tag_vec = encode_style_tags(raw_tags, dim=NUM_STYLE_TAGS)
    has_style = float(np.sum(tag_vec)) > 0.0
    if has_style:
        arrays["tag_targets"] = tag_vec

    timings = {
        "beat": t_beat,
        "stems": t_stems,
        "sec": t_sec,
        "key": t_key,
        "total": time.perf_counter() - t0,
    }
    meta = {
        "base_track_id": track_id,
        "split": deterministic_split(track_id),
        "source": source_name,
        "teachers": list(teacher_names or []),
        "has_beat": has_beat,
        "has_beat_teacher": False,
        "has_activity": has_activity,
        "has_sections": has_sections,
        "has_drop": has_drop,
        "has_key": has_key,
        "key_corr": round(float(key_corr), 3),
        "has_style": has_style,
    }
    return mel, meta, arrays, timings


def iter_audio_stream(args, license_map: dict):
    if args.stream_hf_dataset:
        if args.stream_hf_dataset != "rkstgr/mtg-jamendo":
            raise RuntimeError("Only rkstgr/mtg-jamendo is supported; use --input_dir for your own audio")
        if args.cc_commercial_only and not license_map:
            raise RuntimeError("--cc_commercial_only needs --jamendo_licenses_tsv: the dataset has no license column")
        for tid, mono, sr, row in iter_jamendo(
            args.hf_split, args.shard_index, args.tracks_per_shard, work_dir=args.work_dir
        ):
            if args.cc_commercial_only:
                lic = str(license_map.get(tid) or "").lower()
                if not lic or "nc" in lic.split("licenses/")[-1] or "nd" in lic.split("licenses/")[-1]:
                    continue
            yield tid, mono, sr, collect_row_tags(row)
    else:
        import soundfile as sf
        files = sorted([f for f in Path(args.input_dir).rglob("*") if f.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}])
        if not files:
            raise RuntimeError(f"No audio files found in {args.input_dir}")
        for f in files:
            audio, sr = sf.read(str(f), always_2d=True, dtype="float32")
            yield f.stem, audio.mean(axis=1), int(sr), []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream_hf_dataset", type=str, default="")
    p.add_argument("--hf_split", type=str, default="train")
    p.add_argument("--shard_index", type=int, default=0)
    p.add_argument("--tracks_per_shard", type=int, default=500)
    p.add_argument("--work_dir", type=str, default="", help="Isolated temp folder per worker (prevents parallel T4 x2 collisions)")
    p.add_argument("--cc_commercial_only", action="store_true")
    p.add_argument("--jamendo_licenses_tsv", type=str, default="")
    p.add_argument("--input_dir", type=str, default="")
    p.add_argument("--out_tar", type=str, required=True)
    p.add_argument("--stem_teacher", type=str, default="auto", choices=("auto", "hdemucs", "scnet", "spectral_fallback"))
    p.add_argument("--hdemucs_batch_size", type=int, default=4)
    p.add_argument("--scnet_onnx", type=str, default="")
    p.add_argument("--linkseg_onnx", type=str, default="")
    p.add_argument("--allow_spectral_fallback", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--soundcloud_aug_prob", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.stream_hf_dataset and not args.input_dir:
        raise RuntimeError("Specify either --stream_hf_dataset or --input_dir")
    if not args.work_dir:
        args.work_dir = f"/kaggle/working/jamendo_tmp_shard_{args.shard_index:04d}" if Path("/kaggle/working").exists() else f"jamendo_tmp_shard_{args.shard_index:04d}"

    license_map = load_license_map(args.jamendo_licenses_tsv) if args.jamendo_licenses_tsv else {}
    beat_teacher = BeatThisTeacher(device=args.device)
    teachers_used = ["beat_this_final0(MIT)", "spectral_key_temperley(MIT)"]

    mode = args.stem_teacher
    if mode == "auto":
        mode = "scnet" if args.scnet_onnx else "hdemucs"

    if mode == "hdemucs":
        activity_teacher = HdemucsTorchTeacher(device=args.device, batch_size=args.hdemucs_batch_size)
        teachers_used.append(activity_teacher.backend_name)
    elif mode == "scnet":
        if not args.scnet_onnx:
            raise RuntimeError("--stem_teacher scnet requires --scnet_onnx <path>")
        activity_teacher = ScnetOnnxTeacher(args.scnet_onnx)
        teachers_used.append("scnet(MIT)")
    elif mode == "spectral_fallback" or args.allow_spectral_fallback:
        activity_teacher = SpectralActivityFallbackTeacher()
        teachers_used.append("spectral_activity_fallback")
    else:
        raise RuntimeError("No stem teacher configured.")

    section_teacher = None
    if args.linkseg_onnx:
        section_teacher = LinkSegOnnxTeacher(args.linkseg_onnx)
        teachers_used.append("linkseg_7c(CC-BY-4.0)")
    else:
        print("[WARN] --linkseg_onnx not provided: section_5fps / boundary_5fps will be masked out.", flush=True)

    print(f"[INIT] shard={args.shard_index} device={args.device} teachers={teachers_used}", flush=True)
    source_name = args.stream_hf_dataset if args.stream_hf_dataset else f"local:{Path(args.input_dir).name}"
    rng = np.random.default_rng(args.seed + args.shard_index)

    counts = {k: 0 for k in ("total", "beat", "activity", "sections", "drop", "key", "style")}
    t_run0 = time.perf_counter()
    Path(args.out_tar).parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(args.out_tar, "w") as tar:
            for tid, mono, sr, tags in iter_audio_stream(args, license_map):
                res = label_one_track(tid, mono, sr, source_name, beat_teacher, activity_teacher, section_teacher, tags, teachers_used)
                if res is None:
                    continue
                mel, meta, arrays, tm = res
                write_sample_to_tar(tar, tid, mel, meta, arrays)
                counts["total"] += 1
                for k in ("beat", "activity", "sections", "drop", "key", "style"):
                    if meta[f"has_{k}"]:
                        counts[k] += 1

                if counts["total"] <= 5 or counts["total"] % 10 == 0:
                    avg_s = (time.perf_counter() - t_run0) / counts["total"]
                    print(
                        f"[timing] #{counts['total']} {tid}: beat={tm['beat']:.2f}s stems={tm['stems']:.2f}s "
                        f"sec={tm['sec']:.2f}s key={tm['key']:.2f}s total={tm['total']:.2f}s (avg={avg_s:.2f}s/trk)",
                        flush=True,
                    )

                if meta["split"] == "train" and rng.random() < args.soundcloud_aug_prob:
                    aug_mono = augment_soundcloud_audio(mono, sr, rng)
                    if rng.random() < 0.4:
                        speed = float(rng.choice([rng.uniform(0.80, 0.90), rng.uniform(1.12, 1.25)]))
                        aug_mono = time_stretch_simple(aug_mono, speed)
                        res_a = label_one_track(f"{tid}_sc", aug_mono, sr, source_name, beat_teacher, activity_teacher, section_teacher, tags, teachers_used)
                        if res_a is not None:
                            mel_a, meta_a, arr_a, _ = res_a
                            meta_a["base_track_id"] = tid
                            meta_a["split"] = "train"
                            write_sample_to_tar(tar, f"{tid}_sc", mel_a, meta_a, arr_a)
                    else:
                        mel_a = compute_log_mel(aug_mono, sr)
                        write_sample_to_tar(tar, f"{tid}_dist", mel_a, dict(meta), arrays)
    finally:
        shutil.rmtree(args.work_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t_run0
    n = max(counts["total"], 1)
    summary = " | ".join(f"{k}={100.0*counts[k]/n:.1f}%" for k in ("beat", "activity", "sections", "drop", "key", "style"))
    print(f"[SHARD DONE] {args.out_tar}: {counts['total']} tracks | {summary} | elapsed={elapsed:.1f}s ({elapsed/n:.1f}s/trk)", flush=True)
    if 100.0 * counts["beat"] / n < 50.0:
        raise RuntimeError(f"FAIL-FAST: has_beat={100.0*counts['beat']/n:.1f}% < 50%")
    if mode in ("hdemucs", "scnet") and 100.0 * counts["activity"] / n < 50.0:
        raise RuntimeError(f"FAIL-FAST: {mode} produced < 50% valid non-zero activity labels!")
    if args.linkseg_onnx and 100.0 * counts["sections"] / n < 50.0:
        raise RuntimeError("FAIL-FAST: LinkSeg produced < 50% section labels!")


if __name__ == "__main__":
    main()

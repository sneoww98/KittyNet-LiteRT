#!/usr/bin/env python3
"""
Side-by-side whole-song benchmark comparing KittyNet-Lite v1 (3.06M, 30s windows)
against KittyNet v2 (~13.8M, Local + whole-song Global Transformer) on the EXACT SAME
held-out 7% test tracks!
"""
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import ModelConfig, GlobalModelConfig, WINDOW_FRAMES, MAX_GLOBAL_SECONDS
from kittynet.mel import crop_or_pad_window
from kittynet.model import KittyNetLite, KittyNetV2Global, count_parameters, safe_torch_load
from kittynet.dataset import FullTrackShardReader
from kittynet.losses import peak_pick_beats, beat_f_measure, event_f_measure, mirex_key_score, macro_f1_score


@torch.no_grad()
def predict_full_song(mel: np.ndarray, local_model: KittyNetLite, global_model, device: torch.device) -> dict:
    T = mel.shape[0]
    C = max(1, T // 10)
    n_win = max(1, math.ceil(T / float(WINDOW_FRAMES)))
    wins = np.stack([crop_or_pad_window(mel, w * WINDOW_FRAMES, WINDOW_FRAMES) for w in range(n_win)], axis=0)
    xb = torch.from_numpy(wins).to(device)
    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        out = local_model(xb)

    beat_50 = out["beat_50fps"].float().cpu().numpy().reshape(-1)[:T]
    db_50 = out["downbeat_50fps"].float().cpu().numpy().reshape(-1)[:T]
    act_5 = torch.sigmoid(out["activity_5fps"].float()).cpu().numpy().reshape(-1, 4)[:C]

    if global_model is None:
        sec_5 = out["section_5fps"].float().argmax(dim=-1).cpu().numpy().reshape(-1)[:C]
        bnd_5 = out["boundary_5fps"].float().cpu().numpy().reshape(-1)[:C]
        drp_5 = out["drop_5fps"].float().cpu().numpy().reshape(-1)[:C]
        key_24 = int(out["key_24"].float().mean(dim=0).argmax().item())
    else:
        seq_all = out["seq_1fps"].float().cpu().numpy().reshape(-1, out["seq_1fps"].shape[-1])
        L_sec = min(MAX_GLOBAL_SECONDS, max(1, (T + 49) // 50), seq_all.shape[0])
        seq_pad = np.zeros((1, MAX_GLOBAL_SECONDS, seq_all.shape[-1]), dtype=np.float32)
        seq_pad[0, :L_sec] = seq_all[:L_sec]
        vm = np.zeros((1, MAX_GLOBAL_SECONDS), dtype=np.float32)
        vm[0, :L_sec] = 1.0
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            g_out = global_model(torch.from_numpy(seq_pad).to(device), torch.from_numpy(vm).to(device))
        Lc = min(C, L_sec * 5)
        sec_5 = g_out["section_5fps"][0, :Lc].float().argmax(dim=-1).cpu().numpy()
        bnd_5 = g_out["boundary_5fps"][0, :Lc].float().cpu().numpy()
        drp_5 = g_out["drop_5fps"][0, :Lc].float().cpu().numpy()
        key_24 = int(g_out["key_24"][0].float().argmax().item())

    return {
        "beat_50": beat_50, "db_50": db_50, "act_5": act_5,
        "sec_5": sec_5, "bnd_5": bnd_5, "drp_5": drp_5, "key_24": key_24,
    }


def eval_system(reader: FullTrackShardReader, local_model, global_model, device: torch.device, max_tracks: int = 0) -> dict:
    n_eval = len(reader) if max_tracks <= 0 else min(len(reader), max_tracks)
    m = {k: [] for k in ("beat_f1", "downbeat_f1", "activity_mae", "section_acc", "section_macro_f1", "boundary_f1", "drop_f1", "key_acc", "key_mirex")}
    for i in range(n_eval):
        trk = reader.load_track(i)
        pred = predict_full_song(trk["mel"], local_model, global_model, device)
        arrs = trk["arrays"]
        meta = trk["meta"]

        if meta.get("has_beat") and "beat_50fps" in arrs:
            tb = arrs["beat_50fps"][: len(pred["beat_50"])]
            td = arrs["downbeat_50fps"][: len(pred["db_50"])]
            m["beat_f1"].append(beat_f_measure(peak_pick_beats(pred["beat_50"]), peak_pick_beats(tb - 0.5, threshold=0.2)))
            m["downbeat_f1"].append(beat_f_measure(peak_pick_beats(pred["db_50"]), peak_pick_beats(td - 0.5, threshold=0.2)))
        if meta.get("has_activity") and "activity_5fps" in arrs:
            n_a = min(len(pred["act_5"]), len(arrs["activity_5fps"]))
            m["activity_mae"].append(float(np.mean(np.abs(pred["act_5"][:n_a] - arrs["activity_5fps"][:n_a]))))
        if meta.get("has_sections") and "section_5fps" in arrs:
            n_s = min(len(pred["sec_5"]), len(arrs["section_5fps"]))
            m["section_acc"].append(float(np.mean(pred["sec_5"][:n_s] == arrs["section_5fps"][:n_s])))
            m["section_macro_f1"].append(macro_f1_score(pred["sec_5"][:n_s], arrs["section_5fps"][:n_s]))
            m["boundary_f1"].append(event_f_measure(pred["bnd_5"][:n_s], arrs["boundary_5fps"][:n_s], tol_sec=0.5, min_dist_sec=2.0))
        if meta.get("has_drop") and "drop_5fps" in arrs:
            n_d = min(len(pred["drp_5"]), len(arrs["drop_5fps"]))
            m["drop_f1"].append(event_f_measure(pred["drp_5"][:n_d], arrs["drop_5fps"][:n_d], tol_sec=1.0, min_dist_sec=3.0))
        if meta.get("has_key") and "key_24" in arrs:
            tk = int(arrs["key_24"])
            m["key_acc"].append(1.0 if pred["key_24"] == tk else 0.0)
            m["key_mirex"].append(mirex_key_score(pred["key_24"], tk))

    summary = {k: (float(np.mean(v)) if v else 0.0) for k, v in m.items()}
    summary["tracks_evaluated"] = n_eval
    summary["params"] = count_parameters(local_model) + (count_parameters(global_model) if global_model is not None else 0)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards_glob", type=str, required=True)
    p.add_argument("--v1_ckpt", type=str, required=True)
    p.add_argument("--v2_local_ckpt", type=str, required=True)
    p.add_argument("--v2_global_ckpt", type=str, required=True)
    p.add_argument("--out_json", type=str, default="comparison_v1_vs_v2.json")
    p.add_argument("--max_tracks", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = sorted(glob.glob(args.shards_glob))
    reader = FullTrackShardReader(shards, split="test")
    if len(reader) == 0:
        raise RuntimeError("No test tracks found in shards!")

    st1 = safe_torch_load(args.v1_ckpt, map_location="cpu")
    m1 = KittyNetLite(ModelConfig(**st1["config"]), export_mode=False).to(device).eval()
    m1.load_state_dict(st1["model"], strict=True)

    st2l = safe_torch_load(args.v2_local_ckpt, map_location="cpu")
    m2l = KittyNetLite(ModelConfig(**st2l["config"]), export_mode=False).to(device).eval()
    m2l.load_state_dict(st2l["model"], strict=True)

    st2g = safe_torch_load(args.v2_global_ckpt, map_location="cpu")
    m2g = KittyNetV2Global(GlobalModelConfig(**st2g["config"]), export_mode=False).to(device).eval()
    m2g.load_state_dict(st2g["model"], strict=True)

    t0 = time.time()
    r1 = eval_system(reader, m1, None, device, args.max_tracks)
    r2 = eval_system(reader, m2l, m2g, device, args.max_tracks)
    reader.close()

    rows = [
        ("Params", f"{r1['params']:,}", f"{r2['params']:,}", f"+{r2['params']-r1['params']:,}"),
        ("Beat F1 (higher=better)", f"{r1['beat_f1']:.4f}", f"{r2['beat_f1']:.4f}", f"{r2['beat_f1']-r1['beat_f1']:+.4f}"),
        ("Downbeat F1 (higher=better)", f"{r1['downbeat_f1']:.4f}", f"{r2['downbeat_f1']:.4f}", f"{r2['downbeat_f1']-r1['downbeat_f1']:+.4f}"),
        ("Activity MAE (lower=better)", f"{r1['activity_mae']:.4f}", f"{r2['activity_mae']:.4f}", f"{r2['activity_mae']-r1['activity_mae']:+.4f}"),
        ("Section Acc (higher=better)", f"{r1['section_acc']:.4f}", f"{r2['section_acc']:.4f}", f"{r2['section_acc']-r1['section_acc']:+.4f}"),
        ("Section Macro-F1", f"{r1['section_macro_f1']:.4f}", f"{r2['section_macro_f1']:.4f}", f"{r2['section_macro_f1']-r1['section_macro_f1']:+.4f}"),
        ("Boundary F1 (±0.5s)", f"{r1['boundary_f1']:.4f}", f"{r2['boundary_f1']:.4f}", f"{r2['boundary_f1']-r1['boundary_f1']:+.4f}"),
        ("Drop F1 (±1.0s)", f"{r1['drop_f1']:.4f}", f"{r2['drop_f1']:.4f}", f"{r2['drop_f1']-r1['drop_f1']:+.4f}"),
        ("Key Exact Acc", f"{r1['key_acc']:.4f}", f"{r2['key_acc']:.4f}", f"{r2['key_acc']-r1['key_acc']:+.4f}"),
        ("Key MIREX Score", f"{r1['key_mirex']:.4f}", f"{r2['key_mirex']:.4f}", f"{r2['key_mirex']-r1['key_mirex']:+.4f}"),
    ]
    print(f"\n=== WHOLE-SONG TEST COMPARISON ({r1['tracks_evaluated']} tracks, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"| {'Metric':<28s} | {'KittyNet v1':>12s} | {'KittyNet v2':>12s} | {'Delta':>10s} |", flush=True)
    print(f"|{'-'*30}|{'-'*14}|{'-'*14}|{'-'*12}|", flush=True)
    for name, a, b, d in rows:
        print(f"| {name:<28s} | {a:>12s} | {b:>12s} | {d:>10s} |", flush=True)

    Path(args.out_json).write_text(json.dumps({"v1": r1, "v2": r2}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

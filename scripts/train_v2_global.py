#!/usr/bin/env python3
"""
Stage 2B: Train KittyNetV2Global (Sonolys-v3 style whole-song Global Transformer)
on full-length tracks (up to 480s = 8 min) using frozen 1-fps embeddings from `v2_local_best.pt`.
"""
import argparse
import copy
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import (
    ModelConfig, make_v2_global_config, WINDOW_FRAMES,
    MAX_GLOBAL_SECONDS, GLOBAL_COARSE_FRAMES, NUM_STYLE_TAGS,
)
from kittynet.mel import crop_or_pad_window
from kittynet.model import KittyNetLite, KittyNetV2Global, count_parameters, safe_torch_load
from kittynet.dataset import FullTrackShardReader
from kittynet.losses import GlobalMultiTaskLoss, event_f_measure, mirex_key_score, macro_f1_score


def _autocast(device: torch.device):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))
    return torch.cuda.amp.autocast(enabled=(device.type == "cuda"))


def _make_scaler(device: torch.device):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    return torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))


@torch.no_grad()
def extract_track_seq_1fps(local_model: nn.Module, mel: np.ndarray, device: torch.device, win_batch: int = 16) -> np.ndarray:
    T = mel.shape[0]
    n_sec = min(MAX_GLOBAL_SECONDS, max(1, (T + 49) // 50))
    n_win = max(1, math.ceil((n_sec * 50) / float(WINDOW_FRAMES)))
    wins = np.stack([crop_or_pad_window(mel, w * WINDOW_FRAMES, WINDOW_FRAMES) for w in range(n_win)], axis=0)
    seq_parts = []
    for i in range(0, n_win, win_batch):
        xb = torch.from_numpy(wins[i : i + win_batch]).to(device, non_blocking=True)
        with _autocast(device):
            out = local_model(xb)
        seq_parts.append(out["seq_1fps"].float().cpu().numpy())
    seq_all = np.concatenate(seq_parts, axis=0).reshape(-1, seq_parts[0].shape[-1])
    return seq_all[:n_sec].astype(np.float16)


def extract_or_load_cache(shards: list, local_ckpt: Path, cache_path: Path, device: torch.device) -> dict:
    if cache_path.exists():
        print(f"[CACHE] Loading pre-extracted whole-song embeddings from {cache_path}", flush=True)
        return safe_torch_load(cache_path, map_location="cpu")

    t0 = time.time()
    state = safe_torch_load(local_ckpt, map_location="cpu")
    cfg = ModelConfig(**state["config"])
    assert cfg.seq_feat_dim > 0, "Local checkpoint must be v2_local (seq_feat_dim > 0)!"
    local_model = KittyNetLite(cfg, export_mode=False).to(device).eval()
    local_model.load_state_dict(state["model"], strict=True)
    if torch.cuda.device_count() > 1:
        local_model = nn.DataParallel(local_model)

    splits = {"train": [], "val": [], "test": []}
    for sp_name in ("train", "val", "test"):
        reader = FullTrackShardReader(shards, split=sp_name)
        print(f"[EXTRACT] split={sp_name}: {len(reader)} full tracks...", flush=True)
        for i in range(len(reader)):
            trk = reader.load_track(i)
            seq_fp16 = extract_track_seq_1fps(local_model, trk["mel"], device)
            n_sec = int(seq_fp16.shape[0])
            n_c = min(GLOBAL_COARSE_FRAMES, n_sec * 5)
            arrs = trk["arrays"]
            meta = trk["meta"]

            sec = arrs["section_5fps"][:n_c].astype(np.uint8) if "section_5fps" in arrs else np.zeros(n_c, dtype=np.uint8)
            bnd = arrs["boundary_5fps"][:n_c].astype(np.float16) if "boundary_5fps" in arrs else np.zeros(n_c, dtype=np.float16)
            drp = arrs["drop_5fps"][:n_c].astype(np.float16) if "drop_5fps" in arrs else np.zeros(n_c, dtype=np.float16)
            key_y = int(arrs["key_24"]) if "key_24" in arrs else 0
            tags = arrs["tag_targets"].astype(np.uint8) if "tag_targets" in arrs else np.zeros(NUM_STYLE_TAGS, dtype=np.uint8)

            splits[sp_name].append({
                "sample_id": trk["sample_id"],
                "seq_1fps": seq_fp16,
                "section_5fps": sec,
                "boundary_5fps": bnd,
                "drop_5fps": drp,
                "key_24": key_y,
                "tag_targets": tags,
                "has_sections": bool(meta.get("has_sections")),
                "has_drop": bool(meta.get("has_drop")),
                "has_key": bool(meta.get("has_key")),
                "has_style": bool(meta.get("has_style")),
            })
            if (i + 1) % 1000 == 0:
                print(f"  [{sp_name}] {i+1}/{len(reader)} ({time.time()-t0:.1f}s)", flush=True)
        reader.close()

    bundle = {"splits": splits, "provenance": {**state.get("provenance", {}), "local_epoch": state.get("epoch")}}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, cache_path)
    print(f"[EXTRACT DONE] Saved {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return bundle


class WholeSongEmbeddingDataset(Dataset):
    def __init__(self, records: list, augment: bool = False, seed: int = 42):
        self.records = records
        self.augment = augment
        self.base_seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        seq = rec["seq_1fps"].astype(np.float32)
        L = min(MAX_GLOBAL_SECONDS, seq.shape[0])
        D = seq.shape[1]

        sec_src = rec["section_5fps"]
        bnd_src = rec["boundary_5fps"].astype(np.float32)
        drp_src = rec["drop_5fps"].astype(np.float32)

        if self.augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.base_seed, self._epoch, idx]))
            seq = seq[:L] + rng.normal(0.0, 0.04, size=(L, D)).astype(np.float32)
            if L > 20 and rng.random() < 0.5:
                mask_len = int(rng.integers(2, max(3, L // 8)))
                m0 = int(rng.integers(0, L - mask_len))
                seq[m0 : m0 + mask_len] = 0.0
        else:
            seq = seq[:L]

        seq_pad = np.zeros((MAX_GLOBAL_SECONDS, D), dtype=np.float32)
        seq_pad[:L] = seq
        vm = np.zeros(MAX_GLOBAL_SECONDS, dtype=np.float32)
        vm[:L] = 1.0
        vm5 = np.zeros(GLOBAL_COARSE_FRAMES, dtype=np.float32)
        Lc = min(GLOBAL_COARSE_FRAMES, L * 5)
        vm5[:Lc] = 1.0

        sec_pad = np.zeros(GLOBAL_COARSE_FRAMES, dtype=np.int64)
        bnd_pad = np.zeros(GLOBAL_COARSE_FRAMES, dtype=np.float32)
        drp_pad = np.zeros(GLOBAL_COARSE_FRAMES, dtype=np.float32)
        for pad_arr, src_arr in ((sec_pad, sec_src), (bnd_pad, bnd_src), (drp_pad, drp_src)):
            n_s = min(Lc, len(src_arr))
            if n_s > 0:
                pad_arr[:n_s] = src_arr[:n_s]

        return {
            "seq_1fps": torch.from_numpy(seq_pad),
            "valid_mask": torch.from_numpy(vm),
            "valid_mask_5fps": torch.from_numpy(vm5),
            "section_5fps": torch.from_numpy(sec_pad),
            "boundary_5fps": torch.from_numpy(bnd_pad),
            "drop_5fps": torch.from_numpy(drp_pad),
            "key_24": torch.tensor(int(rec["key_24"]), dtype=torch.long),
            "tag_targets": torch.from_numpy(rec["tag_targets"].astype(np.float32)),
            "has_sections": torch.tensor(1.0 if rec["has_sections"] else 0.0),
            "has_drop": torch.tensor(1.0 if rec["has_drop"] else 0.0),
            "has_key": torch.tensor(1.0 if rec["has_key"] else 0.0),
            "has_style": torch.tensor(1.0 if rec["has_style"] else 0.0),
        }


@torch.no_grad()
def evaluate_global(model: nn.Module, loader: DataLoader, criterion: GlobalMultiTaskLoss, device: torch.device) -> dict:
    model.eval()
    total_loss, steps = 0.0, 0
    sec_accs, sec_f1s, bnd_f1s, drp_f1s, key_accs, key_mirexs = [], [], [], [], [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with _autocast(device):
            out = model(batch["seq_1fps"], batch["valid_mask"])
            loss, _ = criterion(out, batch)
        total_loss += float(loss.item())
        steps += 1

        vm5 = batch["valid_mask_5fps"].cpu().numpy()
        sec_p = out["section_5fps"].float().argmax(dim=-1).cpu().numpy()
        sec_t = batch["section_5fps"].cpu().numpy()
        bnd_p = out["boundary_5fps"].float().cpu().numpy()
        bnd_t = batch["boundary_5fps"].cpu().numpy()
        drp_p = out["drop_5fps"].float().cpu().numpy()
        drp_t = batch["drop_5fps"].cpu().numpy()
        key_p = out["key_24"].float().argmax(dim=-1).cpu().numpy()
        key_t = batch["key_24"].cpu().numpy()

        hs = batch["has_sections"].cpu().numpy()
        hd = batch["has_drop"].cpu().numpy()
        hk = batch["has_key"].cpu().numpy()

        for i in range(len(hs)):
            L5 = int(vm5[i].sum())
            if L5 <= 0:
                continue
            if hs[i] > 0.5:
                sec_accs.append(float(np.mean(sec_p[i, :L5] == sec_t[i, :L5])))
                sec_f1s.append(macro_f1_score(sec_p[i, :L5], sec_t[i, :L5]))
                bnd_f1s.append(event_f_measure(bnd_p[i, :L5], bnd_t[i, :L5], tol_sec=0.5, min_dist_sec=2.0))
            if hd[i] > 0.5:
                drp_f1s.append(event_f_measure(drp_p[i, :L5], drp_t[i, :L5], tol_sec=1.0, min_dist_sec=3.0))
            if hk[i] > 0.5:
                key_accs.append(1.0 if int(key_p[i]) == int(key_t[i]) else 0.0)
                key_mirexs.append(mirex_key_score(int(key_p[i]), int(key_t[i])))

    return {
        "val_loss": total_loss / max(steps, 1),
        "section_acc": float(np.mean(sec_accs)) if sec_accs else 0.0,
        "section_macro_f1": float(np.mean(sec_f1s)) if sec_f1s else 0.0,
        "boundary_f1": float(np.mean(bnd_f1s)) if bnd_f1s else 0.0,
        "drop_f1": float(np.mean(drp_f1s)) if drp_f1s else 0.0,
        "key_acc": float(np.mean(key_accs)) if key_accs else 0.0,
        "key_mirex": float(np.mean(key_mirexs)) if key_mirexs else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards_glob", type=str, required=True)
    p.add_argument("--local_ckpt", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--cache_path", type=str, default="/tmp/v2_global_embeddings.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--hf_repo", type=str, default="")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "v2_global_best.pt"
    if best_ckpt.exists() and not args.force:
        st_chk = safe_torch_load(best_ckpt, map_location="cpu")
        loc = safe_torch_load(args.local_ckpt, map_location="cpu")
        old = st_chk.get("provenance", {})
        same = (old.get("train_items") == loc.get("provenance", {}).get("train_items")
                and old.get("local_epoch") == loc.get("epoch"))
        if st_chk.get("completed") and same:
            print(f"[SKIP] {best_ckpt} already completed (best_val={st_chk.get('best_val'):.4f}); pass --force to retrain.", flush=True)
            return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = sorted(glob.glob(args.shards_glob))

    bundle = extract_or_load_cache(shards, Path(args.local_ckpt), Path(args.cache_path), device)
    splits = bundle["splits"]
    tr_ds = WholeSongEmbeddingDataset(splits["train"], augment=True)
    va_ds = WholeSongEmbeddingDataset(splits["val"], augment=False)
    te_ds = WholeSongEmbeddingDataset(splits["test"], augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    cfg = make_v2_global_config()
    model = KittyNetV2Global(cfg, export_mode=False).to(device)
    print(f"[MODEL] KittyNetV2Global exact params = {count_parameters(model):,}", flush=True)
    ema = copy.deepcopy(model).eval()
    for p_e in ema.parameters():
        p_e.requires_grad_(False)

    criterion = GlobalMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = _make_scaler(device)

    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        tr_ds.set_epoch(epoch)
        t_ep = time.time()
        model.train()
        tr_loss, steps = 0.0, 0
        for batch in tr_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                out = model(batch["seq_1fps"], batch["valid_mask"])
                loss, _ = criterion(out, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            tr_loss += float(loss.item())
            steps += 1
        scheduler.step()

        metrics = evaluate_global(ema, va_loader, criterion, device) if len(va_ds) > 0 else {
            "val_loss": tr_loss / max(steps, 1), "section_acc": 0.0, "section_macro_f1": 0.0,
            "boundary_f1": 0.0, "drop_f1": 0.0, "key_acc": 0.0, "key_mirex": 0.0,
        }
        improved = metrics["val_loss"] < best_val
        if improved:
            best_val = metrics["val_loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        mark = " *BEST*" if improved else ""
        print(
            f"[v2_global Ep {epoch}/{args.epochs}] {time.time()-t_ep:.1f}s | tr={tr_loss/max(steps,1):.4f} "
            f"| val={metrics['val_loss']:.4f} | sec={metrics['section_acc']:.3f} (mF1={metrics['section_macro_f1']:.3f}) "
            f"| bnd={metrics['boundary_f1']:.3f} | drp={metrics['drop_f1']:.3f} | key={metrics['key_acc']:.3f}{mark}",
            flush=True,
        )

    if best_state is not None:
        tmp = best_ckpt.with_suffix(".tmp")
        torch.save({
            "arch": "v2_global",
            "epoch": args.epochs,
            "completed": True,
            "best_val": best_val,
            "model": best_state,
            "config": cfg.__dict__,
            "provenance": bundle.get("provenance", {}),
        }, tmp)
        os.replace(tmp, best_ckpt)

    if args.hf_repo and os.environ.get("HF_TOKEN") and best_ckpt.exists():
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(path_or_fileobj=str(best_ckpt), path_in_repo="checkpoints/v2_global_best.pt", repo_id=args.hf_repo, repo_type="dataset")
        print(f"[UPLOADED] checkpoints/v2_global_best.pt -> {args.hf_repo}", flush=True)

    if len(te_ds) > 0 and best_ckpt.exists():
        st = safe_torch_load(best_ckpt, map_location=device)
        model.load_state_dict(st["model"])
        te_m = evaluate_global(model, te_loader, criterion, device)
        print(f"[v2_global TEST] {te_m}", flush=True)
        (out_dir / "v2_global_test_metrics.json").write_text(json.dumps(te_m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

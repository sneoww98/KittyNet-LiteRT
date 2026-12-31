#!/usr/bin/env python3
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import ModelConfig
from kittynet.model import KittyNetLite, count_parameters
from kittynet.losses import MultiTaskLoss, peak_pick_beats, beat_f_measure
from kittynet.dataset import ShardMultiTaskDataset


def evaluate(model: nn.Module, loader: DataLoader, criterion: MultiTaskLoss, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    steps = 0
    beat_f1s, db_f1s = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(batch["mel"])
                loss, _ = criterion(out, batch)
            total_loss += float(loss.item())
            steps += 1
            b_logits = out["beat_50fps"].float().cpu().numpy()
            d_logits = out["downbeat_50fps"].float().cpu().numpy()
            b_true = batch["beat_50fps"].cpu().numpy()
            d_true = batch["downbeat_50fps"].cpu().numpy()
            has_b = batch["has_beat"].cpu().numpy()
            for i in range(len(has_b)):
                if has_b[i] > 0.5:
                    p_b = peak_pick_beats(b_logits[i])
                    g_b = peak_pick_beats(b_true[i] - 0.5, threshold=0.2)
                    p_d = peak_pick_beats(d_logits[i])
                    g_d = peak_pick_beats(d_true[i] - 0.5, threshold=0.2)
                    beat_f1s.append(beat_f_measure(p_b, g_b))
                    db_f1s.append(beat_f_measure(p_d, g_d))
    return {
        "val_loss": total_loss / max(steps, 1),
        "beat_f1": float(np.mean(beat_f1s)) if beat_f1s else 0.0,
        "downbeat_f1": float(np.mean(db_f1s)) if db_f1s else 0.0,
    }


def save_checkpoint(path: Path, model: nn.Module, optimizer, scaler, epoch: int, best_val: float, cfg: ModelConfig, provenance: dict):
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    tmp = path.with_suffix(".tmp")
    torch.save({
        "epoch": epoch,
        "best_val": best_val,
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg.__dict__,
        "provenance": provenance,
    }, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards_glob", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--hf_repo", type=str, default="")
    p.add_argument("--max_minutes", type=float, default=630.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"

    shards = sorted(glob.glob(args.shards_glob))
    train_ds = ShardMultiTaskDataset(shards, split="train", synthetic_ratio=0.08)
    val_ds = ShardMultiTaskDataset(shards, split="val", synthetic_ratio=0.0)
    test_ds = ShardMultiTaskDataset(shards, split="test", synthetic_ratio=0.0)

    provenance = {
        "sources": sorted(train_ds.provenance_sources),
        "teachers": sorted(train_ds.provenance_teachers),
        "num_shards": len(shards),
        "train_items": len(train_ds.items),
        "val_items": len(val_ds.items),
        "test_items": len(test_ds.items),
    }

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    cfg = ModelConfig()
    model = KittyNetLite(cfg, export_mode=False).to(device)
    n_p = count_parameters(model)
    print(f"[MODEL] KittyNetLite exact params = {n_p:,} (~{n_p*2/1e6:.2f} MB fp16, ~{n_p/1e6:.2f} MB int8)")
    if torch.cuda.device_count() > 1:
        print(f"[GPU] Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    criterion = MultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch = 1
    best_val = float("inf")
    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location=device)
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        raw_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state.get("best_val", float("inf")))
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"[RESUME] Resumed from epoch {start_epoch - 1}, best_val={best_val:.4f}")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        train_ds.set_epoch(epoch)
        t_ep = time.time()
        model.train()
        tr_loss, steps = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(batch["mel"])
                loss, _ = criterion(out, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item())
            steps += 1
        scheduler.step()

        metrics = evaluate(model, val_loader, criterion, device) if len(val_ds) > 0 else {"val_loss": tr_loss / max(steps, 1), "beat_f1": 0.0, "downbeat_f1": 0.0}
        val_loss = metrics["val_loss"]
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            save_checkpoint(best_ckpt, model, optimizer, scaler, epoch, best_val, cfg, provenance)
        save_checkpoint(last_ckpt, model, optimizer, scaler, epoch, best_val, cfg, provenance)

        dt = time.time() - t_ep
        mark = " *BEST*" if improved else ""
        print(
            f"[Epoch {epoch}/{args.epochs} DONE] {dt:.1f}s | train={tr_loss/max(steps,1):.4f} "
            f"| val={val_loss:.4f} | beat_f1={metrics['beat_f1']:.3f} | db_f1={metrics['downbeat_f1']:.3f}{mark}",
            flush=True,
        )

        if args.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.upload_file(path_or_fileobj=str(last_ckpt), path_in_repo="checkpoints/last.pt", repo_id=args.hf_repo, repo_type="dataset")
            if improved:
                api.upload_file(path_or_fileobj=str(best_ckpt), path_in_repo="checkpoints/best.pt", repo_id=args.hf_repo, repo_type="dataset")

        if (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[TIMEOUT GUARD] Stopping cleanly at epoch {epoch} before 12h limit.")
            break

    if len(test_ds) > 0 and best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=device)
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        raw_model.load_state_dict(state["model"])
        test_m = evaluate(model, test_loader, criterion, device)
        print(f"[TEST] loss={test_m['val_loss']:.4f} beat_f1={test_m['beat_f1']:.3f} downbeat_f1={test_m['downbeat_f1']:.3f}")
        (out_dir / "test_metrics.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

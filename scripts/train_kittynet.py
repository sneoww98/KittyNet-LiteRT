#!/usr/bin/env python3
"""
Train KittyNet-Lite v1 (3.06M) OR KittyNet v2 Local (~11.4M) on pre-labeled shards.
Features: O(1) seek-based tar dataset, Warmup + Cosine LR, EMA weights, grad accumulation,
rich multi-head validation metrics, and crash-safe per-arch Hugging Face checkpointing.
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
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kittynet.config import make_v1_config, make_v2_local_config
from kittynet.model import KittyNetLite, count_parameters, safe_torch_load
from kittynet.losses import MultiTaskLoss, peak_pick_beats, beat_f_measure, mirex_key_score
from kittynet.dataset import ShardMultiTaskDataset


def _autocast(device: torch.device):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))
    return torch.cuda.amp.autocast(enabled=(device.type == "cuda"))


def _make_scaler(device: torch.device):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    return torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        raw = model.module if isinstance(model, nn.DataParallel) else model
        self.ema = copy.deepcopy(raw).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: nn.Module):
        raw = model.module if isinstance(model, nn.DataParallel) else model
        d = self.decay
        for p_ema, p in zip(self.ema.parameters(), raw.parameters()):
            p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for b_ema, b in zip(self.ema.buffers(), raw.buffers()):
            b_ema.copy_(b)


def evaluate(model: nn.Module, loader: DataLoader, criterion: MultiTaskLoss, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    steps = 0
    beat_f1s, db_f1s, act_maes, sec_accs, key_accs, key_mirexs = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with _autocast(device):
                out = model(batch["mel"])
                loss, _ = criterion(out, batch)
            total_loss += float(loss.item())
            steps += 1

            b_logits = out["beat_50fps"].float().cpu().numpy()
            d_logits = out["downbeat_50fps"].float().cpu().numpy()
            b_true = batch["beat_50fps"].cpu().numpy()
            d_true = batch["downbeat_50fps"].cpu().numpy()
            has_b = batch["has_beat"].cpu().numpy()

            act_p = torch.sigmoid(out["activity_5fps"].float()).cpu().numpy()
            act_t = batch["activity_5fps"].cpu().numpy()
            has_a = batch["has_activity"].cpu().numpy()

            sec_p = out["section_5fps"].float().argmax(dim=-1).cpu().numpy()
            sec_t = batch["section_5fps"].cpu().numpy()
            has_s = batch["has_sections"].cpu().numpy()

            key_p = out["key_24"].float().argmax(dim=-1).cpu().numpy()
            key_t = batch["key_24"].cpu().numpy()
            has_k = batch["has_key"].cpu().numpy()

            for i in range(len(has_b)):
                if has_b[i] > 0.5:
                    p_b = peak_pick_beats(b_logits[i])
                    g_b = peak_pick_beats(b_true[i] - 0.5, threshold=0.2)
                    p_d = peak_pick_beats(d_logits[i])
                    g_d = peak_pick_beats(d_true[i] - 0.5, threshold=0.2)
                    beat_f1s.append(beat_f_measure(p_b, g_b))
                    db_f1s.append(beat_f_measure(p_d, g_d))
                if has_a[i] > 0.5:
                    act_maes.append(float(np.mean(np.abs(act_p[i] - act_t[i]))))
                if has_s[i] > 0.5:
                    sec_accs.append(float(np.mean(sec_p[i] == sec_t[i])))
                if has_k[i] > 0.5:
                    key_accs.append(1.0 if int(key_p[i]) == int(key_t[i]) else 0.0)
                    key_mirexs.append(mirex_key_score(int(key_p[i]), int(key_t[i])))

    return {
        "val_loss": total_loss / max(steps, 1),
        "beat_f1": float(np.mean(beat_f1s)) if beat_f1s else 0.0,
        "downbeat_f1": float(np.mean(db_f1s)) if db_f1s else 0.0,
        "activity_mae": float(np.mean(act_maes)) if act_maes else 0.0,
        "section_acc": float(np.mean(sec_accs)) if sec_accs else 0.0,
        "key_acc": float(np.mean(key_accs)) if key_accs else 0.0,
        "key_mirex": float(np.mean(key_mirexs)) if key_mirexs else 0.0,
    }


def save_checkpoint(
    path: Path, arch: str, model: nn.Module, ema: ModelEMA, optimizer, scaler,
    epoch: int, best_val: float, cfg, provenance: dict, save_ema_as_primary: bool = False,
):
    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    tmp = path.with_suffix(".tmp")
    torch.save({
        "arch": arch,
        "epoch": epoch,
        "best_val": best_val,
        "model": ema.ema.state_dict() if save_ema_as_primary else raw_model.state_dict(),
        "ema_model": ema.ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg.__dict__,
        "provenance": provenance,
    }, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, default="v1", choices=("v1", "v2_local"))
    p.add_argument("--shards_glob", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--ema_decay", type=float, default=0.995)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--hf_repo", type=str, default="")
    p.add_argument("--max_minutes", type=float, default=600.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / f"{args.arch}_last.pt"
    best_ckpt = out_dir / f"{args.arch}_best.pt"

    shards = sorted(glob.glob(args.shards_glob))
    train_ds = ShardMultiTaskDataset(shards, split="train", synthetic_ratio=0.08)
    val_ds = ShardMultiTaskDataset(shards, split="val", synthetic_ratio=0.0)
    test_ds = ShardMultiTaskDataset(shards, split="test", synthetic_ratio=0.0)

    provenance = {
        "arch": args.arch,
        "sources": sorted(train_ds.provenance_sources),
        "teachers": sorted(train_ds.provenance_teachers),
        "num_shards": len(shards),
        "train_items": len(train_ds.items),
        "val_items": len(val_ds.items),
        "test_items": len(test_ds.items),
    }
    print(f"[DATA] shards={len(shards)} | train={len(train_ds.items)} (+{train_ds.synth_count} synth) | val={len(val_ds)} | test={len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    cfg = make_v2_local_config() if args.arch == "v2_local" else make_v1_config()
    model = KittyNetLite(cfg, export_mode=False).to(device)
    n_p = count_parameters(model)
    print(f"[MODEL] arch={args.arch} exact params = {n_p:,} (~{n_p*2/1e6:.2f} MB fp16, ~{n_p/1e6:.2f} MB int8)", flush=True)
    if torch.cuda.device_count() > 1:
        print(f"[GPU] Using DataParallel across {torch.cuda.device_count()} GPUs", flush=True)
        model = nn.DataParallel(model)

    ema = ModelEMA(model, decay=args.ema_decay)
    criterion = MultiTaskLoss(use_section_weights=True, key_label_smoothing=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = _make_scaler(device)

    def lr_lambda(ep_idx: int) -> float:
        if ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(max(1, args.warmup_epochs))
        prog = float(ep_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch = 1
    best_val = float("inf")
    if last_ckpt.exists():
        state = safe_torch_load(last_ckpt, map_location=device)
        old_n = state.get("provenance", {}).get("train_items")
        if old_n != provenance["train_items"]:
            print(f"[RESUME] {last_ckpt.name} was trained on {old_n} tracks, now {provenance['train_items']}: starting fresh", flush=True)
            state = None
    else:
        state = None
    if state is not None:
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        raw_model.load_state_dict(state["model"])
        if "ema_model" in state:
            ema.ema.load_state_dict(state["ema_model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        best_val = float(state.get("best_val", float("inf")))
        for _ in range(start_epoch - 1):
            scheduler.step()
        print(f"[RESUME] {args.arch} resumed from epoch {start_epoch - 1}, best_val={best_val:.4f}", flush=True)

    t_start = time.time()
    accum = max(1, int(args.grad_accum))
    for epoch in range(start_epoch, args.epochs + 1):
        train_ds.set_epoch(epoch)
        t_ep = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss, steps = 0.0, 0
        for step_i, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with _autocast(device):
                out = model(batch["mel"])
                loss, _ = criterion(out, batch)
                loss_scaled = loss / float(accum)
            scaler.scale(loss_scaled).backward()
            if step_i % accum == 0 or step_i == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            tr_loss += float(loss.item())
            steps += 1
        scheduler.step()

        eval_net = ema.ema.to(device)
        metrics = evaluate(eval_net, val_loader, criterion, device) if len(val_ds) > 0 else {
            "val_loss": tr_loss / max(steps, 1), "beat_f1": 0.0, "downbeat_f1": 0.0,
            "activity_mae": 0.0, "section_acc": 0.0, "key_acc": 0.0, "key_mirex": 0.0,
        }
        val_loss = metrics["val_loss"]
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            save_checkpoint(best_ckpt, args.arch, model, ema, optimizer, scaler, epoch, best_val, cfg, provenance, save_ema_as_primary=True)
        save_checkpoint(last_ckpt, args.arch, model, ema, optimizer, scaler, epoch, best_val, cfg, provenance, save_ema_as_primary=False)

        dt = time.time() - t_ep
        mark = " *BEST*" if improved else ""
        print(
            f"[{args.arch} Ep {epoch}/{args.epochs}] {dt:.1f}s | tr={tr_loss/max(steps,1):.4f} "
            f"| val={val_loss:.4f} | beat={metrics['beat_f1']:.3f} | db={metrics['downbeat_f1']:.3f} "
            f"| act_mae={metrics['activity_mae']:.3f} | sec={metrics['section_acc']:.3f} | key={metrics['key_acc']:.3f}{mark}",
            flush=True,
        )

        if args.hf_repo and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.upload_file(path_or_fileobj=str(last_ckpt), path_in_repo=f"checkpoints/{args.arch}_last.pt", repo_id=args.hf_repo, repo_type="dataset")
            if improved:
                api.upload_file(path_or_fileobj=str(best_ckpt), path_in_repo=f"checkpoints/{args.arch}_best.pt", repo_id=args.hf_repo, repo_type="dataset")

        if (time.time() - t_start) / 60.0 >= args.max_minutes:
            print(f"[TIMEOUT GUARD] {args.arch} stopping cleanly at epoch {epoch} before session limit.", flush=True)
            break

    if len(test_ds) > 0 and best_ckpt.exists():
        state = safe_torch_load(best_ckpt, map_location=device)
        raw_eval = KittyNetLite(cfg, export_mode=False).to(device)
        raw_eval.load_state_dict(state["model"])
        test_m = evaluate(raw_eval, test_loader, criterion, device)
        print(f"[{args.arch} TEST] {test_m}", flush=True)
        (out_dir / f"{args.arch}_test_metrics.json").write_text(json.dumps(test_m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

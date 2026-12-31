"""Reads rkstgr/mtg-jamendo tar by tar. Its loading script cannot stream, so we bypass `datasets`."""
import ast
import csv
import io
import os
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

REPO = "rkstgr/mtg-jamendo"
N_TARS = {"train": 200, "val": 22}
STRIDE = 20  # SHARD_INDEX s reads tars s, s+20, s+40 ... so shards never overlap


def _list(value):
    try:
        out = ast.literal_eval(value or "[]")
        return [str(v) for v in out] if isinstance(out, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return []


def read_tracks(tsv_path):
    csv.field_size_limit(sys.maxsize)
    with open(tsv_path, newline="", encoding="utf-8") as fh:
        return {int(r["id"]): {k: _list(r.get(k)) for k in ("genres", "instruments", "moods")}
                for r in csv.DictReader(fh, delimiter="\t")}


def decode(data):
    """opus bytes -> (mono float32, sample_rate). soundfile first, ffmpeg as a fallback."""
    try:
        import soundfile as sf

        audio, sr = sf.read(io.BytesIO(data), always_2d=True, dtype="float32")
        return audio.mean(axis=1), int(sr)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".opus") as f:
            f.write(data)
            f.flush()
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"],
                                 check=True, capture_output=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy(), 44100


def iter_jamendo(split, shard_index, limit, download=None, work_dir="jamendo_tmp", decoder=decode):
    """Yields (track_id, mono, sr, row). Keeps one tar on disk at a time."""
    if not 0 <= shard_index < STRIDE:
        raise ValueError(f"shard_index must be 0..{STRIDE - 1}")
    split = "val" if split.startswith("val") else "train"
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(name, folder):
            return hf_hub_download(REPO, name, repo_type="dataset", local_dir=folder)

    tracks = read_tracks(download("valid.tsv" if split == "val" else "train.tsv", work_dir))
    done, failed = 0, 0
    for tar_no in range(shard_index, N_TARS[split], STRIDE):
        if done >= limit:
            break
        path = download(f"data/{split}/{tar_no}.tar", work_dir)
        try:
            with tarfile.open(path) as tar:
                for member in tar:  # archive order, no seeking back
                    if done >= limit:
                        break
                    stem, ext = os.path.splitext(os.path.basename(member.name))
                    if not member.isfile() or ext != ".opus" or not stem.isdigit() or int(stem) not in tracks:
                        continue
                    try:
                        mono, sr = decoder(tar.extractfile(member).read())
                    except Exception as e:
                        failed += 1
                        print(f"[jamendo] cannot decode {member.name}: {e}", flush=True)
                        if done == 0 and failed >= 5:
                            raise RuntimeError("the first 5 tracks failed to decode, stopping") from e
                        continue
                    done += 1
                    print(f"[jamendo] {done}/{limit} track {stem}", flush=True)
                    yield stem, mono, sr, tracks[int(stem)]
        finally:
            os.remove(path)
    if done == 0:
        raise RuntimeError("no tracks read from mtg-jamendo")

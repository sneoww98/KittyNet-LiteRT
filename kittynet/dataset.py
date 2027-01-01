import io
import json
import tarfile
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from kittynet.config import WINDOW_FRAMES, COARSE_FRAMES, NUM_STEMS, NUM_STYLE_TAGS, FPS
from kittynet.mel import pack_mel_uint8, unpack_mel_uint8, crop_or_pad_window, compute_log_mel
from kittynet.synthetic import generate_synthetic_track


def deterministic_split(track_id: str, val_ratio: float = 0.08, test_ratio: float = 0.07) -> str:
    h = int(hashlib.sha256(track_id.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < test_ratio:
        return "test"
    if h < test_ratio + val_ratio:
        return "val"
    return "train"


def times_to_soft_targets(times_sec: np.ndarray, total_frames: int, fps: int = FPS, widen: bool = True) -> np.ndarray:
    y = np.zeros(total_frames, dtype=np.float32)
    for t in times_sec:
        k = int(round(float(t) * fps))
        if 0 <= k < total_frames:
            y[k] = 1.0
            if widen:
                if k - 1 >= 0:
                    y[k - 1] = max(y[k - 1], 0.5)
                if k + 1 < total_frames:
                    y[k + 1] = max(y[k + 1], 0.5)
    return y


def write_sample_to_tar(tar: tarfile.TarFile, sample_id: str, mel: np.ndarray, meta: dict, arrays: dict):
    q, lo, scale = pack_mel_uint8(mel)
    buf = io.BytesIO()
    np.savez_compressed(buf, mel_u8=q, mel_lo=lo, mel_scale=scale, **arrays)
    raw_npz = buf.getvalue()
    ti = tarfile.TarInfo(name=f"{sample_id}.npz")
    ti.size = len(raw_npz)
    tar.addfile(ti, io.BytesIO(raw_npz))

    raw_meta = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    tm = tarfile.TarInfo(name=f"{sample_id}.json")
    tm.size = len(raw_meta)
    tar.addfile(tm, io.BytesIO(raw_meta))


def index_tar_shards(shard_paths: list, split: str):
    """
    Scans uncompressed `.tar` shards ONCE and records exact byte offsets `(offset_data, size)`
    for O(1) seek-based reads during training (10-20x faster than reopening tarfile per sample).
    """
    items = []
    provenance_sources = set()
    provenance_teachers = set()

    for sp in sorted(shard_paths):
        sp = Path(sp)
        if not sp.exists() or sp.stat().st_size == 0:
            continue
        is_plain_tar = True
        with sp.open("rb") as fchk:
            magic = fchk.read(6)
        if magic[:2] == b"\x1f\x8b" or magic[:3] == b"BZh" or magic[:6] == b"\xfd7zXZ\x00":
            is_plain_tar = False

        with tarfile.open(sp, "r:*" if not is_plain_tar else "r:") as tar:
            metas = {}
            npzs = {}
            for m in tar.getmembers():
                if not m.isfile():
                    continue
                if m.name.endswith(".json"):
                    sid = m.name[:-5]
                    metas[sid] = json.loads(tar.extractfile(m).read().decode("utf-8"))
                elif m.name.endswith(".npz"):
                    sid = m.name[:-4]
                    npzs[sid] = (m.name, int(m.offset_data), int(m.size), is_plain_tar)
            for sid in sorted(npzs.keys()):
                meta = metas.get(sid, {})
                if meta.get("source"):
                    provenance_sources.add(str(meta["source"]))
                for t_name in meta.get("teachers", []):
                    provenance_teachers.add(str(t_name))
                base_id = str(meta.get("base_track_id", sid))
                assigned = meta.get("split") or deterministic_split(base_id)
                if split == "all" or assigned == split:
                    m_name, off, sz, plain = npzs[sid]
                    items.append({
                        "shard_path": str(sp),
                        "sample_id": sid,
                        "member_name": m_name,
                        "offset": off,
                        "size": sz,
                        "is_plain_tar": plain,
                        "meta": meta,
                    })
    return items, provenance_sources, provenance_teachers


class _FastTarReaderMixin:
    def _init_reader(self):
        self._fh_cache = {}

    def _read_npz_bytes(self, rec: dict) -> bytes:
        sp = rec["shard_path"]
        if rec["is_plain_tar"]:
            fh = self._fh_cache.get(sp)
            if fh is None:
                fh = open(sp, "rb")
                self._fh_cache[sp] = fh
            fh.seek(rec["offset"])
            return fh.read(rec["size"])
        with tarfile.open(sp, "r:*") as tar:
            return tar.extractfile(rec["member_name"]).read()

    def close(self):
        for fh in getattr(self, "_fh_cache", {}).values():
            try:
                fh.close()
            except Exception:
                pass
        self._fh_cache = {}

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_fh_cache"] = {}
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._fh_cache = {}


class ShardMultiTaskDataset(_FastTarReaderMixin, Dataset):
    def __init__(self, shard_paths: list, split: str = "train", synthetic_ratio: float = 0.08, seed: int = 42):
        self._init_reader()
        self.split = split
        self.synthetic_ratio = synthetic_ratio if split == "train" else 0.0
        self.base_seed = int(seed)
        self._epoch = 0
        self.items, self.provenance_sources, self.provenance_teachers = index_tar_shards(shard_paths, split)
        self.synth_count = int(round(len(self.items) * self.synthetic_ratio))
        if split == "train" and len(self.items) == 0:
            self.synth_count = 16

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def _sample_rng(self, index: int) -> np.random.Generator:
        wi = get_worker_info()
        worker_id = wi.id if wi is not None else 0
        ss = np.random.SeedSequence([self.base_seed, self._epoch, worker_id, int(index)])
        return np.random.default_rng(ss)

    def __len__(self) -> int:
        return len(self.items) + self.synth_count

    @staticmethod
    def _spec_augment(mel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = mel.copy()
        x *= float(rng.uniform(0.92, 1.08))
        if rng.random() < 0.5:
            f_w = int(rng.integers(4, 18))
            f0 = int(rng.integers(0, max(1, x.shape[1] - f_w)))
            x[:, f0 : f0 + f_w] = 0.0
        if rng.random() < 0.4:
            t_w = int(rng.integers(10, 45))
            t0 = int(rng.integers(0, max(1, x.shape[0] - t_w)))
            x[t0 : t0 + t_w, :] = 0.0
        return x

    def _build_synthetic_item(self, rng: np.random.Generator) -> dict:
        syn = generate_synthetic_track(rng)
        mel = compute_log_mel(syn["audio"])
        mel_w = crop_or_pad_window(mel, 0, WINDOW_FRAMES)
        beat_y = times_to_soft_targets(syn["beat_times"], WINDOW_FRAMES)
        db_y = times_to_soft_targets(syn["downbeat_times"], WINDOW_FRAMES)
        return {
            "mel": torch.from_numpy(mel_w),
            "beat_50fps": torch.from_numpy(beat_y),
            "downbeat_50fps": torch.from_numpy(db_y),
            "beat_teacher_prob": torch.from_numpy(beat_y),
            "downbeat_teacher_prob": torch.from_numpy(db_y),
            "activity_5fps": torch.from_numpy(syn["activity_5fps"]),
            "section_5fps": torch.zeros(COARSE_FRAMES, dtype=torch.long),
            "boundary_5fps": torch.zeros(COARSE_FRAMES, dtype=torch.float32),
            "drop_5fps": torch.from_numpy(syn["drop_5fps"]),
            "key_24": torch.tensor(0, dtype=torch.long),
            "tag_targets": torch.zeros(NUM_STYLE_TAGS, dtype=torch.float32),
            "has_beat": torch.tensor(1.0),
            "has_beat_teacher": torch.tensor(0.0),
            "has_activity": torch.tensor(1.0),
            "has_sections": torch.tensor(0.0),
            "has_drop": torch.tensor(1.0 if syn["has_drop"] else 0.0),
            "has_key": torch.tensor(0.0),
            "has_style": torch.tensor(0.0),
        }

    def __getitem__(self, index: int) -> dict:
        rng = self._sample_rng(index)
        if index >= len(self.items):
            return self._build_synthetic_item(rng)

        rec = self.items[index]
        meta = rec["meta"]
        raw = self._read_npz_bytes(rec)
        z = np.load(io.BytesIO(raw))
        mel = unpack_mel_uint8(z["mel_u8"], float(z["mel_lo"]), float(z["mel_scale"]))
        T = mel.shape[0]
        if T > WINDOW_FRAMES:
            start = int(rng.integers(0, T - WINDOW_FRAMES + 1)) if self.split == "train" else (T - WINDOW_FRAMES) // 2
        else:
            start = 0
        mel_w = crop_or_pad_window(mel, start, WINDOW_FRAMES)
        if self.split == "train":
            mel_w = self._spec_augment(mel_w, rng)

        def crop_1d(arr, s, length, default_val=0.0, dtype=np.float32):
            out = np.full(length, default_val, dtype=dtype)
            if arr is None or len(arr) == 0:
                return out
            src_e = min(len(arr), s + length)
            if src_e > s:
                out[: src_e - s] = arr[s:src_e]
            return out

        def crop_2d(arr, s, length, cols):
            out = np.zeros((length, cols), dtype=np.float32)
            if arr is None or len(arr) == 0:
                return out
            src_e = min(len(arr), s + length)
            if src_e > s:
                out[: src_e - s] = arr[s:src_e]
            return out

        c_start = start // 10
        beat_y = crop_1d(z["beat_50fps"] if "beat_50fps" in z else None, start, WINDOW_FRAMES)
        db_y = crop_1d(z["downbeat_50fps"] if "downbeat_50fps" in z else None, start, WINDOW_FRAMES)
        bt_p = crop_1d(z["beat_teacher_prob"] if "beat_teacher_prob" in z else None, start, WINDOW_FRAMES)
        dt_p = crop_1d(z["downbeat_teacher_prob"] if "downbeat_teacher_prob" in z else None, start, WINDOW_FRAMES)
        act_y = crop_2d(z["activity_5fps"] if "activity_5fps" in z else None, c_start, COARSE_FRAMES, NUM_STEMS)
        sec_y = crop_1d(z["section_5fps"] if "section_5fps" in z else None, c_start, COARSE_FRAMES, 0, np.int64)
        bnd_y = crop_1d(z["boundary_5fps"] if "boundary_5fps" in z else None, c_start, COARSE_FRAMES)
        drp_y = crop_1d(z["drop_5fps"] if "drop_5fps" in z else None, c_start, COARSE_FRAMES)
        key_y = int(z["key_24"]) if "key_24" in z else 0
        tags_y = z["tag_targets"].astype(np.float32) if "tag_targets" in z else np.zeros(NUM_STYLE_TAGS, dtype=np.float32)

        return {
            "mel": torch.from_numpy(mel_w),
            "beat_50fps": torch.from_numpy(beat_y),
            "downbeat_50fps": torch.from_numpy(db_y),
            "beat_teacher_prob": torch.from_numpy(bt_p),
            "downbeat_teacher_prob": torch.from_numpy(dt_p),
            "activity_5fps": torch.from_numpy(act_y),
            "section_5fps": torch.from_numpy(sec_y),
            "boundary_5fps": torch.from_numpy(bnd_y),
            "drop_5fps": torch.from_numpy(drp_y),
            "key_24": torch.tensor(key_y, dtype=torch.long),
            "tag_targets": torch.from_numpy(tags_y),
            "has_beat": torch.tensor(1.0 if meta.get("has_beat") else 0.0),
            "has_beat_teacher": torch.tensor(1.0 if meta.get("has_beat_teacher") else 0.0),
            "has_activity": torch.tensor(1.0 if meta.get("has_activity") else 0.0),
            "has_sections": torch.tensor(1.0 if meta.get("has_sections") else 0.0),
            "has_drop": torch.tensor(1.0 if meta.get("has_drop") else 0.0),
            "has_key": torch.tensor(1.0 if meta.get("has_key") else 0.0),
            "has_style": torch.tensor(1.0 if meta.get("has_style") else 0.0),
        }


class FullTrackShardReader(_FastTarReaderMixin):
    def __init__(self, shard_paths: list, split: str = "test"):
        self._init_reader()
        self.items, self.provenance_sources, self.provenance_teachers = index_tar_shards(shard_paths, split)

    def __len__(self) -> int:
        return len(self.items)

    def load_track(self, index: int) -> dict:
        rec = self.items[index]
        raw = self._read_npz_bytes(rec)
        z = np.load(io.BytesIO(raw))
        mel = unpack_mel_uint8(z["mel_u8"], float(z["mel_lo"]), float(z["mel_scale"]))
        arrays = {k: z[k] for k in z.files if k not in ("mel_u8", "mel_lo", "mel_scale")}
        return {"sample_id": rec["sample_id"], "mel": mel, "meta": rec["meta"], "arrays": arrays}

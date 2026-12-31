"""
Real 5-in-1 teacher wrappers for Stage 1 labeling on Kaggle GPU, matching KittyTune's
Android ONNX frontends byte-for-byte:
  1. BeatThisTeacher      — Beat This! final0 (MIT), dbn=False (no madmom)
  2. ScnetOnnxTeacher     — SCNet ONNX [1, 4, 2049, 476] rectangular complex STFT -> 16 planes (MIT, SCNet#35)
  3. LinkSegOnnxTeacher   — LinkSeg ONNX [N, 1, 64, 64] HTK unit-peak 64-mel patches (CC BY 4.0)
  4. detect_key_24        — Pure-math FFT-8192 Temperley key detector (MIT)
  5. encode_style_tags    — Deterministic 195-dim multi-hot encoder merging genres + instruments + moods + tags
"""
import hashlib
import math
import numpy as np
from scipy import signal

from kittynet.config import SAMPLE_RATE, NUM_STEMS, NUM_SECTIONS, NUM_STYLE_TAGS

_MAJOR_PROFILE = np.array([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400], dtype=np.float64)
_MINOR_PROFILE = np.array([.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330], dtype=np.float64)


def detect_key_24(mono: np.ndarray, sr: int = SAMPLE_RATE, min_corr: float = 0.45):
    """Tuning-compensated FFT-8192 Temperley key detector (0..11 major, 12..23 minor)."""
    x = np.asarray(mono, dtype=np.float64)
    frame = 8192
    if len(x) < frame:
        return None, 0.0
    n_frames = len(x) // frame
    stride = max(1, n_frames // 80)
    win = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(frame) / (frame - 1))
    lo_bin = max(1, int(100.0 * frame / sr))
    hi_bin = min(frame // 2 - 1, int(2000.0 * frame / sr))

    chroma = np.zeros(12, dtype=np.float64)
    tuning_re = 0.0
    tuning_im = 0.0
    peaks_per_frame = []

    for f_idx in range(0, n_frames, stride):
        seg = x[f_idx * frame : (f_idx + 1) * frame] * win
        mag = np.abs(np.fft.rfft(seg))
        loudest = float(np.max(mag[lo_bin:hi_bin])) if hi_bin > lo_bin else 0.0
        if loudest < 1e-5:
            continue
        p_list, w_list = [], []
        for b in range(lo_bin, hi_bin):
            pk = mag[b]
            if pk > mag[b - 1] and pk >= mag[b + 1] and pk > 0.02 * loudest:
                a = math.log(mag[b - 1] + 1e-9)
                bm = math.log(pk + 1e-9)
                c = math.log(mag[b + 1] + 1e-9)
                curv = a - 2.0 * bm + c
                if curv >= 0.0:
                    continue
                off = max(-0.5, min(0.5, 0.5 * (a - c) / curv))
                hz = (b + off) * sr / frame
                midi = 69.0 + 12.0 * math.log2(hz / 440.0)
                dev = midi - round(midi)
                wt = pk / loudest
                tuning_re += wt * math.cos(2.0 * math.pi * dev)
                tuning_im += wt * math.sin(2.0 * math.pi * dev)
                p_list.append(midi)
                w_list.append(wt)
        if p_list:
            peaks_per_frame.append((p_list, w_list))

    if not peaks_per_frame:
        return None, 0.0

    tuning_shift = math.atan2(tuning_im, tuning_re) / (2.0 * math.pi)
    for p_list, w_list in peaks_per_frame:
        fc = np.zeros(12, dtype=np.float64)
        for midi, wt in zip(p_list, w_list):
            pc = int(round(midi - tuning_shift)) % 12
            fc[pc] += wt
        s = float(np.sum(fc))
        if s > 1e-9:
            chroma += fc / s

    if float(np.std(chroma)) < 1e-9:
        return None, 0.0
    c_norm = (chroma - np.mean(chroma)) / np.std(chroma)

    best_key, best_corr = 0, -2.0
    for tonic in range(12):
        for is_minor, prof in ((0, _MAJOR_PROFILE), (1, _MINOR_PROFILE)):
            rolled = np.roll(prof, tonic)
            p_norm = (rolled - np.mean(rolled)) / np.std(rolled)
            corr = float(np.dot(c_norm, p_norm) / 12.0)
            if corr > best_corr:
                best_corr = corr
                best_key = tonic + (12 if is_minor else 0)

    if best_corr < min_corr:
        return None, best_corr
    return best_key, best_corr


def collect_row_tags(row: dict) -> list:
    """Collects ALL tag categories from a Jamendo/HF row (genres + instruments + moods + tags)."""
    collected = []
    for field, prefix in (
        ("genres", "genre"),
        ("genre", "genre"),
        ("instruments", "inst"),
        ("moods", "mood"),
        ("moodtheme", "mood"),
        ("tags", "tag"),
    ):
        val = row.get(field)
        if not val:
            continue
        if isinstance(val, str):
            items = [t.strip() for t in val.replace(";", ",").split(",") if t.strip()]
        else:
            items = [str(t).strip() for t in val if str(t).strip()]
        for it in items:
            norm = it.lower()
            collected.append(norm if ":" in norm or "---" in norm else f"{prefix}:{norm}")
    return collected


def encode_style_tags(tags, dim: int = NUM_STYLE_TAGS) -> np.ndarray:
    """Encodes an iterable (or comma-separated string) of tags into a stable multi-hot vector."""
    vec = np.zeros(dim, dtype=np.float32)
    if not tags:
        return vec
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.replace(";", ",").split(",") if t.strip()]
    for tag in tags:
        norm = str(tag).strip().lower()
        if not norm:
            continue
        idx = int(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8], 16) % dim
        vec[idx] = 1.0
    return vec


def compute_drop_curve_from_activity(activity_5fps: np.ndarray) -> np.ndarray:
    """Derives drop surge probability from 5 fps [vocal, bass, drums, other] activity."""
    T = len(activity_5fps)
    out = np.zeros(T, dtype=np.float32)
    if T < 30:
        return out
    rhythm = 0.55 * activity_5fps[:, 1] + 0.45 * activity_5fps[:, 2]
    win = 15  # 3.0 seconds @ 5 fps
    for t in range(win, T - win):
        before = float(np.mean(rhythm[t - win : t]))
        after = float(np.mean(rhythm[t : t + win]))
        delta = after - before
        if delta > 0.25 and after > 0.55:
            out[t] = min(1.0, (delta - 0.20) * 2.5)
    return out


class BeatThisTeacher:
    def __init__(self, device: str = "cuda"):
        from beat_this.inference import Audio2Beats
        self.model = Audio2Beats(checkpoint_path="final0", device=device, dbn=False)

    def predict(self, mono: np.ndarray, sr: int) -> tuple:
        beats, downbeats = self.model(mono, sr)
        return np.asarray(beats, dtype=np.float32), np.asarray(downbeats, dtype=np.float32)


class ScnetOnnxTeacher:
    """
    Exact match to KittyTune's `OnnxStemSeparator.kt`:
    - Resamples to 44 100 Hz, chunks up to SEGMENT_SAMPLES = 485 100 (~11.0s)
    - Zero-mean, unit-std normalization per chunk
    - Reflect-pads to PADDED_LEN = 490 496 (PAD = 2048 on left)
    - Rectangular complex STFT (N_FFT = 4096, HOP = 1024, BINS = 2049, FRAMES = 476, * 1/64)
    - Feeds 4D tensor `[1, 4, 2049, 476]` (L_re, L_im, R_re, R_im) to SCNet ONNX
    - Reads 16 output planes (`drums` 0..3, `bass` 4..7, `other` 8..11, `vocals` 12..15)
      and produces 5 fps `[vocal, bass, drums, other]` activity in [0, 1].
    - Fails closed (returns None) if output is all-zeros on non-silent audio!
    """
    TARGET_SR = 44100
    SEGMENT_SAMPLES = 485100
    N_FFT = 4096
    HOP = 1024
    PAD = N_FFT // 2
    BINS = N_FFT // 2 + 1       # 2049
    FRAMES = 476
    PADDED_LEN = (FRAMES - 1) * HOP + N_FFT  # 490496
    INV_SQRT_N = 1.0 / 64.0
    VOC_BIN_START = 16
    VOC_BIN_END = 420
    BASS_BIN_START = 2
    BASS_BIN_END = 26

    def __init__(self, onnx_path: str = "", session=None):
        if session is not None:
            self.sess = session
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_shape = list(inp.shape)
        # Validate 4D spectral shape [*, 4, 2049, 476] right at startup (fail fast!)
        if len(self.in_shape) != 4:
            raise ValueError(f"SCNet ONNX must accept 4D spectrogram [1,4,2049,476], got {self.in_shape}")
        for dim_idx, expected in ((1, 4), (2, self.BINS), (3, self.FRAMES)):
            val = self.in_shape[dim_idx]
            if isinstance(val, int) and val != expected:
                raise ValueError(f"SCNet ONNX input shape mismatch at dim {dim_idx}: got {val}, expected {expected}")

    @classmethod
    def reflect_pad(cls, src: np.ndarray) -> np.ndarray:
        """Exact match to OnnxStemSeparator.reflectPad()."""
        dst = np.zeros(cls.PADDED_LEN, dtype=np.float32)
        n = len(src)
        if n == 0:
            return dst
        last = n - 1
        left_idx = np.clip(cls.PAD - np.arange(cls.PAD), 0, last)
        dst[: cls.PAD] = src[left_idx]
        dst[cls.PAD : cls.PAD + n] = src
        right_start = cls.PAD + n
        right_len = cls.PADDED_LEN - right_start
        if right_len > 0:
            d = np.arange(1, right_len + 1)
            valid = d <= last
            dst[right_start : right_start + int(np.sum(valid))] = src[last - d[valid]]
        return dst

    @classmethod
    def compute_complex_stft(cls, padded: np.ndarray) -> tuple:
        """Exact rectangular STFT matching OnnxStemSeparator.computeComplexStft() -> (re, im) [2049, 476]."""
        strides = (padded.strides[0] * cls.HOP, padded.strides[0])
        frames = np.lib.stride_tricks.as_strided(padded, shape=(cls.FRAMES, cls.N_FFT), strides=strides)
        spec = np.fft.rfft(frames, axis=1) * cls.INV_SQRT_N  # [476, 2049]
        re = spec.real.T.astype(np.float32)                  # [2049, 476]
        im = spec.imag.T.astype(np.float32)                  # [2049, 476]
        return re, im

    def extract_activity_5fps(self, mono: np.ndarray, sr: int, target_frames: int):
        x = np.asarray(mono, dtype=np.float32)
        if len(x) < self.N_FFT or target_frames <= 0:
            return None
        if sr != self.TARGET_SR:
            g = math.gcd(int(sr), self.TARGET_SR)
            x = signal.resample_poly(x, self.TARGET_SR // g, int(sr) // g).astype(np.float32)
        if float(np.sqrt(np.mean(x ** 2))) < 1e-5:
            return None

        act = np.zeros((target_frames, NUM_STEMS), dtype=np.float32)
        counts = np.zeros(target_frames, dtype=np.float32)
        # absolute [bass, drums, total] RMS: shares alone cannot show a quiet -> loud drop
        level = np.zeros((target_frames, 3), dtype=np.float64)
        frame_sec = self.HOP / float(self.TARGET_SR)
        ran_any = False

        for s0 in range(0, len(x), self.SEGMENT_SAMPLES):
            seg = x[s0 : s0 + self.SEGMENT_SAMPLES]
            seg_len = len(seg)
            if seg_len < self.N_FFT:
                break
            mean = float(np.mean(seg))
            std = max(float(np.std(seg)), 1e-5)
            norm = ((seg - mean) / std).astype(np.float32)
            padded = self.reflect_pad(norm)
            re_l, im_l = self.compute_complex_stft(padded)
            # Mono -> duplicate L into R planes: [1, 4, 2049, 476]
            mix_spec = np.stack([re_l, im_l, re_l, im_l], axis=0)[None, :, :, :].astype(np.float32)

            out = self.sess.run(None, {self.in_name: mix_spec})[0]
            raw = np.asarray(out, dtype=np.float32).reshape(16, self.BINS, self.FRAMES)
            ran_any = True

            valid_frames = min(self.FRAMES, max(1, (seg_len + self.HOP - 1) // self.HOP))
            # Power per stem per STFT frame (average L+R planes)
            d_pwr = raw[0] ** 2 + raw[1] ** 2 + raw[2] ** 2 + raw[3] ** 2
            b_pwr = raw[4] ** 2 + raw[5] ** 2 + raw[6] ** 2 + raw[7] ** 2
            o_pwr = raw[8] ** 2 + raw[9] ** 2 + raw[10] ** 2 + raw[11] ** 2
            v_pwr = raw[12] ** 2 + raw[13] ** 2 + raw[14] ** 2 + raw[15] ** 2

            # Match OnnxStemSeparator.kt frequency bands & RMS scaling
            voc_rms = np.sqrt(np.sum(v_pwr[self.VOC_BIN_START : self.VOC_BIN_END + 1, :valid_frames], axis=0)) * std
            instr_mid_rms = np.sqrt(
                np.sum(
                    (o_pwr + d_pwr + b_pwr)[self.VOC_BIN_START : self.VOC_BIN_END + 1, :valid_frames],
                    axis=0,
                )
            ) * std
            bass_rms = np.sqrt(
                np.sum(b_pwr[self.BASS_BIN_START : self.BASS_BIN_END + 1, :valid_frames], axis=0)
            ) * std
            drums_rms = np.sqrt(np.sum(d_pwr[2:, :valid_frames], axis=0)) * std
            other_rms = np.sqrt(np.sum(o_pwr[2:, :valid_frames], axis=0)) * std
            total_rms = voc_rms + bass_rms + drums_rms + other_rms + 1e-6

            voc_floor = std * 0.03
            voc_act = np.where(voc_rms < voc_floor, 0.0, np.clip((voc_rms / (voc_rms + instr_mid_rms + 1e-6)) * 1.45, 0.0, 1.0))
            bass_act = np.clip((bass_rms / total_rms) * 1.8, 0.0, 1.0)
            drums_act = np.clip((drums_rms / total_rms) * 1.8, 0.0, 1.0)
            other_act = np.clip((other_rms / total_rms) * 1.6, 0.0, 1.0)

            seg_start_sec = s0 / float(self.TARGET_SR)
            for f in range(valid_frames):
                g_idx = int(round((seg_start_sec + f * frame_sec) * 5.0))
                if 0 <= g_idx < target_frames:
                    act[g_idx, 0] += float(voc_act[f])
                    act[g_idx, 1] += float(bass_act[f])
                    act[g_idx, 2] += float(drums_act[f])
                    act[g_idx, 3] += float(other_act[f])
                    counts[g_idx] += 1.0
                    level[g_idx] += (bass_rms[f], drums_rms[f], total_rms[f])

        if not ran_any:
            return None
        valid = counts > 0
        if not np.any(valid):
            return None
        act[valid] /= counts[valid, None]
        level[valid] /= counts[valid, None]
        # bass/drums = loudness relative to this track's loud parts (floor: 10% of the full mix)
        floor = 0.1 * np.percentile(level[valid, 2], 95)
        for col, stem in ((0, 1), (1, 2)):
            ref = max(float(np.percentile(level[valid, col], 95)), float(floor), 1e-9)
            act[:, stem] = np.clip(level[:, col] / ref, 0.0, 1.0)
        # Fail closed if SCNet produced all-zero activity on non-silent audio!
        if float(np.max(act)) < 1e-4:
            return None
        return act


class SpectralActivityFallbackTeacher:
    """Explicit multiband fallback used ONLY when --allow_spectral_fallback is passed."""
    def extract_activity_5fps(self, mono: np.ndarray, sr: int, target_frames: int) -> np.ndarray:
        x = np.asarray(mono, dtype=np.float32)
        if len(x) < 1024 or target_frames <= 0:
            return np.zeros((target_frames, NUM_STEMS), dtype=np.float32)
        sos_bass = signal.butter(2, 160.0 / (0.5 * sr), btype="low", output="sos")
        sos_voc = signal.butter(2, [300.0 / (0.5 * sr), 3400.0 / (0.5 * sr)], btype="band", output="sos")
        sos_hi = signal.butter(2, 4000.0 / (0.5 * sr), btype="high", output="sos")
        bass_sig = signal.sosfilt(sos_bass, x)
        voc_sig = signal.sosfilt(sos_voc, x)
        hi_sig = signal.sosfilt(sos_hi, x)

        act = np.zeros((target_frames, NUM_STEMS), dtype=np.float32)
        step = max(1, len(x) // target_frames)
        for i in range(target_frames):
            s0, s1 = i * step, min(len(x), (i + 1) * step)
            if s1 <= s0:
                continue
            tot = float(np.sqrt(np.mean(x[s0:s1] ** 2))) + 1e-6
            b_rms = float(np.sqrt(np.mean(bass_sig[s0:s1] ** 2)))
            v_rms = float(np.sqrt(np.mean(voc_sig[s0:s1] ** 2)))
            h_rms = float(np.sqrt(np.mean(hi_sig[s0:s1] ** 2)))
            crest = float(np.max(np.abs(x[s0:s1]))) / tot
            act[i, 0] = min(1.0, (v_rms / tot) * 1.1)
            act[i, 1] = min(1.0, b_rms * 4.5)
            act[i, 2] = min(1.0, max(0.0, (crest - 1.8) / 4.0) * min(1.0, tot * 5.0))
            act[i, 3] = min(1.0, h_rms * 5.0)
        return act


def build_linkseg_htk_mel_filterbank(
    sr: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 64,
    fmin: float = 0.0,
    fmax: float = 11025.0,
) -> np.ndarray:
    """
    Exact match (< 6e-6 float32 diff) to `MEL_OFFSETS / MEL_BINS / MEL_VALUES` in KittyTune's
    `OnnxSectionTracker.kt`: HTK mel scale, unit-peak triangular filters (area_norm=False).
    """
    m0 = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m1 = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m0, m1, n_mels + 2, dtype=np.float64)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    fft_hz = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        l, c, r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((fft_hz - l) / (c - l), (r - fft_hz) / (r - c)))
    return fb


class LinkSegOnnxTeacher:
    """
    Exact match to KittyTune's `OnnxSectionTracker.kt`:
    - 22 050 Hz mono, beat-centered 16 382-sample window with edge clamping (`coerceIn(0, lastIdx)`)
    - 64x64 HTK unit-peak power-mel patch (`10 * log10(max(power, 1e-10))`)
    - Feeds 4D tensor `[N, 1, 64, 64]` to `linkseg_7c.onnx`
    - Outputs class indices in exact `Label` order:
      (0:silence, 1:verse, 2:chorus, 3:intro, 4:outro, 5:instrumental, 6:bridge)
    """
    TARGET_SR = 22050
    HOP = 256
    N_FFT = 1024
    MEL_SIZE = 64
    WINDOW_SAMPLES = 16382
    HALF_WINDOW = WINDOW_SAMPLES // 2
    MAX_WINDOWS = 144

    def __init__(self, onnx_path: str = "", session=None):
        if session is not None:
            self.sess = session
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        out_names = [o.name.lower() for o in self.sess.get_outputs()]
        self.bound_idx = out_names.index("bound") if "bound" in out_names else 0
        self.label_idx = out_names.index("label") if "label" in out_names else (1 if self.bound_idx == 0 else 0)
        self.fb64 = build_linkseg_htk_mel_filterbank(
            sr=self.TARGET_SR, n_fft=self.N_FFT, n_mels=self.MEL_SIZE, fmin=0.0, fmax=11025.0
        )
        self.hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(self.N_FFT, dtype=np.float64) / float(self.N_FFT))

    def compute_mel_patch(self, pcm22k: np.ndarray, center_sample: int) -> np.ndarray:
        """Exact match to OnnxSectionTracker.kt lines 223-292 -> float32 [64, 64]."""
        last_idx = len(pcm22k) - 1
        idx = np.clip(np.arange(self.WINDOW_SAMPLES) + (center_sample - self.HALF_WINDOW), 0, last_idx)
        win_buf = pcm22k[idx].astype(np.float64)

        half_fft = self.N_FFT // 2
        # Reflect indices matching Kotlin lines 270-275
        out = np.zeros((self.MEL_SIZE, self.MEL_SIZE), dtype=np.float32)
        s_offsets = np.arange(self.N_FFT)
        for frame in range(self.MEL_SIZE):
            src_idx = frame * self.HOP - half_fft + s_offsets
            src_idx = np.where(src_idx < 0, -src_idx, src_idx)
            src_idx = np.where(src_idx >= self.WINDOW_SAMPLES, 2 * (self.WINDOW_SAMPLES - 1) - src_idx, src_idx)
            src_idx = np.clip(src_idx, 0, self.WINDOW_SAMPLES - 1)
            seg = win_buf[src_idx] * self.hann
            pwr = np.abs(np.fft.rfft(seg)) ** 2
            mel_p = self.fb64 @ pwr
            out[:, frame] = (10.0 * np.log10(np.maximum(mel_p, 1e-10))).astype(np.float32)
        return out

    def extract_sections_5fps(self, mono: np.ndarray, sr: int, beat_times: np.ndarray, target_frames: int):
        if len(beat_times) < 4 or target_frames <= 0:
            return None, None
        x = np.asarray(mono, dtype=np.float32)
        if len(x) == 0:
            return None, None
        if sr != self.TARGET_SR:
            g = math.gcd(int(sr), self.TARGET_SR)
            x = signal.resample_poly(x, self.TARGET_SR // g, int(sr) // g).astype(np.float32)

        stride = 1
        while (len(beat_times) - 1) // stride + 1 > self.MAX_WINDOWS:
            stride *= 2
        sel_beats = beat_times[::stride]
        n = len(sel_beats)
        if n < 4:
            return None, None

        # Exact input shape [N, 1, 64, 64] matching OnnxSectionTracker.kt line 237!
        patches = np.stack(
            [self.compute_mel_patch(x, int(math.floor(float(bt) * self.TARGET_SR))) for bt in sel_beats],
            axis=0,
        )[:, None, :, :].astype(np.float32)

        outs = self.sess.run(None, {self.in_name: patches})
        b_raw = np.asarray(outs[self.bound_idx], dtype=np.float32).reshape(-1)
        l_raw = np.asarray(outs[self.label_idx], dtype=np.float32).reshape(-1)
        if len(b_raw) < n - 1 or len(l_raw) < n * NUM_SECTIONS:
            return None, None
        bound = b_raw[: n - 1]
        logits = l_raw[: n * NUM_SECTIONS].reshape(n, NUM_SECTIONS)

        # Normalize boundary activations to [0, 1]
        if float(np.min(bound)) < -0.05:
            bound_prob = 1.0 / (1.0 + np.exp(-np.clip(bound, -20.0, 20.0)))
        else:
            bound_prob = np.clip(bound, 0.0, 1.0)

        sec_cls = np.zeros(target_frames, dtype=np.int64)
        bnd_5 = np.zeros(target_frames, dtype=np.float32)
        for i in range(n):
            t0 = int(round(float(sel_beats[i]) * 5.0))
            t1 = int(round(float(sel_beats[i + 1]) * 5.0)) if i + 1 < n else target_frames
            t0 = max(0, min(target_frames, t0))
            t1 = max(t0, min(target_frames, t1))
            if t1 > t0:
                sec_cls[t0:t1] = int(np.argmax(logits[i]))
            if i < n - 1:
                mid_sec = 0.5 * (float(sel_beats[i]) + float(sel_beats[i + 1]))
                c_mid = int(round(mid_sec * 5.0))
                p_val = float(bound_prob[i])
                if 0 <= c_mid < target_frames and p_val > 0.0:
                    bnd_5[c_mid] = max(bnd_5[c_mid], p_val)
                    if c_mid - 1 >= 0:
                        bnd_5[c_mid - 1] = max(bnd_5[c_mid - 1], 0.5 * p_val)
                    if c_mid + 1 < target_frames:
                        bnd_5[c_mid + 1] = max(bnd_5[c_mid + 1], 0.5 * p_val)
        return sec_cls, bnd_5

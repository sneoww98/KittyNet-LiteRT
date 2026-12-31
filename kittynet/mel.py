import math
import numpy as np
from scipy import signal
from kittynet.config import SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, FMIN, FMAX, WINDOW_FRAMES

_MEL_BASIS_CACHE = None
_HANN_CACHE = None
_LOG_MULTIPLIER = 1000.0
_AMPLITUDE_FLOOR = 1e-10


def _hz_to_mel_slaney(hz: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if hz >= min_log_hz:
        return min_log_mel + math.log(hz / min_log_hz) / logstep
    return hz / f_sp


def _mel_to_hz_slaney(mel: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if mel >= min_log_mel:
        return min_log_hz * math.exp(logstep * (mel - min_log_mel))
    return f_sp * mel


def mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """
    Exact match to KittyTune C++ `mel_spectrogram.cpp` & Kotlin `AutomixMelFrontend.kt`:
    - Slaney mel scale (linear below 1000 Hz, log above)
    - Triangular filters with unit peak height (NO Slaney area normalization)
    """
    global _MEL_BASIS_CACHE
    if _MEL_BASIS_CACHE is not None and sr == SAMPLE_RATE and n_fft == N_FFT and n_mels == N_MELS:
        return _MEL_BASIS_CACHE
    n_bins = n_fft // 2 + 1
    m0 = _hz_to_mel_slaney(fmin)
    m1 = _hz_to_mel_slaney(fmax)
    edges = [_mel_to_hz_slaney(m0 + (m1 - m0) * i / (n_mels + 1)) for i in range(n_mels + 2)]
    fft_hz = np.arange(n_bins, dtype=np.float64) * (float(sr) / float(n_fft))
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = edges[m], edges[m + 1], edges[m + 2]
        up = (fft_hz - left) / (center - left) if center > left else 0.0
        down = (right - fft_hz) / (right - center) if right > center else 0.0
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    if sr == SAMPLE_RATE and n_fft == N_FFT and n_mels == N_MELS:
        _MEL_BASIS_CACHE = fb
    return fb


def compute_log_mel(mono: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Exact match (max_abs_diff < 1e-6) to KittyTune C++ `ComputeBeatSpectrogram`:
    - Resamples to 22050 Hz if needed
    - Reflect padding of N_FFT/2 = 512 samples (matching C++ loop)
    - Periodic Hann window: 0.5 - 0.5 * cos(2*pi*i / N_FFT)
    - FFT magnitude normalized by 1 / sqrt(N_FFT)
    - Output: float32 [T, 128] = log1p(1000.0 * max(mel_energy, 1e-10))
    """
    x = np.asarray(mono, dtype=np.float32)
    if sr != SAMPLE_RATE and x.size > 0:
        g = math.gcd(int(sr), SAMPLE_RATE)
        x = signal.resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    pad = N_FFT // 2
    if x.size <= pad + 1:
        return np.zeros((0, N_MELS), dtype=np.float32)

    padded = np.concatenate([x[pad:0:-1], x, x[-2 : -2 - pad : -1]]).astype(np.float64)
    n_frames = (len(padded) - N_FFT) // HOP_LENGTH + 1
    if n_frames <= 0:
        return np.zeros((0, N_MELS), dtype=np.float32)

    global _HANN_CACHE
    if _HANN_CACHE is None:
        _HANN_CACHE = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(N_FFT, dtype=np.float64) / float(N_FFT))

    strides = (padded.strides[0] * HOP_LENGTH, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=(n_frames, N_FFT), strides=strides)
    mag = np.abs(np.fft.rfft(frames * _HANN_CACHE[None, :], axis=1)) / math.sqrt(float(N_FFT))
    fb = mel_filterbank()
    energy = mag @ fb.T
    return np.log1p(_LOG_MULTIPLIER * np.maximum(energy, _AMPLITUDE_FLOOR)).astype(np.float32)


def pack_mel_uint8(mel: np.ndarray) -> tuple:
    lo = float(np.min(mel))
    hi = float(np.max(mel))
    scale = max((hi - lo) / 255.0, 1e-6)
    q = np.clip(np.round((mel - lo) / scale), 0, 255).astype(np.uint8)
    return q, np.float32(lo), np.float32(scale)


def unpack_mel_uint8(q: np.ndarray, lo: float, scale: float) -> np.ndarray:
    return (q.astype(np.float32) * float(scale) + float(lo)).astype(np.float32)


def augment_soundcloud_audio(
    mono: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    prob_overdrive: float = 0.40,
    prob_bass_boost: float = 0.45,
    prob_lofi: float = 0.15,
) -> np.ndarray:
    """Phonk / hyperpop / SoundCloud mastering augmentation (preserves time alignment)."""
    x = mono.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return x
    x /= peak

    if rng.random() < prob_bass_boost:
        cutoff = float(rng.uniform(80.0, 135.0))
        sos = signal.butter(2, cutoff / (0.5 * sr), btype="low", output="sos")
        sub = signal.sosfilt(sos, x).astype(np.float32)
        gain_db = float(rng.uniform(3.0, 9.5))
        boost = (10.0 ** (gain_db / 20.0)) - 1.0
        x = x + boost * sub

    if rng.random() < prob_overdrive:
        drive = float(rng.uniform(1.8, 5.5))
        if rng.random() < 0.5:
            x = np.tanh(x * drive) / math.tanh(drive)
        else:
            x = np.clip(x * drive, -0.92, 0.92) / 0.92

    if rng.random() < prob_lofi:
        lo_hz = float(rng.uniform(180.0, 420.0))
        hi_hz = float(rng.uniform(3200.0, 6800.0))
        sos = signal.butter(2, [lo_hz / (0.5 * sr), hi_hz / (0.5 * sr)], btype="band", output="sos")
        wet = signal.sosfilt(sos, x).astype(np.float32)
        mix = float(rng.uniform(0.3, 0.7))
        x = (1.0 - mix) * x + mix * wet

    out_peak = float(np.max(np.abs(x)))
    if out_peak > 1e-5:
        x *= float(rng.uniform(0.85, 0.99)) / out_peak
    return x.astype(np.float32)


def time_stretch_simple(mono: np.ndarray, speed: float) -> np.ndarray:
    """Slowed+reverb / sped-up varispeed resampling (shifts tempo & pitch proportionally)."""
    n_out = max(1, int(round(len(mono) / speed)))
    idx = np.linspace(0.0, len(mono) - 1, n_out, dtype=np.float64)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(mono) - 1)
    frac = (idx - lo).astype(np.float32)
    return (mono[lo] * (1.0 - frac) + mono[hi] * frac).astype(np.float32)


def crop_or_pad_window(mel: np.ndarray, start_frame: int, length: int = WINDOW_FRAMES) -> np.ndarray:
    t, m = mel.shape
    end = start_frame + length
    if start_frame >= 0 and end <= t:
        return mel[start_frame:end].copy()
    out = np.zeros((length, m), dtype=np.float32)
    src_s = max(0, start_frame)
    src_e = min(t, end)
    dst_s = src_s - start_frame
    dst_e = dst_s + max(0, src_e - src_s)
    if src_e > src_s:
        out[dst_s:dst_e] = mel[src_s:src_e]
    return out

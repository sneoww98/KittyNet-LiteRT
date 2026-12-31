import math
import numpy as np
from kittynet.config import SAMPLE_RATE, WINDOW_SECONDS, COARSE_FRAMES, NUM_STEMS


def generate_synthetic_track(
    rng: np.random.Generator,
    duration_sec: float = float(WINDOW_SECONDS),
    sr: int = SAMPLE_RATE,
) -> dict:
    """
    Generates exact ground-truth synthetic beat/downbeat examples:
    - bare metronome clicks (62..184 BPM, fixes bare-click failure mode)
    - sparse clicks + kick/hat + 808 groove
    - quiet intro transitioning into distorted 808 + kick drop
    """
    n_samples = int(round(duration_sec * sr))
    bpm = float(rng.uniform(62.0, 184.0))
    beats_per_bar = 3 if rng.random() < 0.12 else 4
    period = 60.0 / bpm
    offset = float(rng.uniform(0.05, min(0.8, period)))
    mode = str(rng.choice(["bare_click", "click_groove", "intro_to_drop"], p=[0.40, 0.35, 0.25]))

    beat_times, downbeat_times = [], []
    t, idx = offset, 0
    while t < duration_sec - 0.05:
        beat_times.append(t)
        if idx % beats_per_bar == 0:
            downbeat_times.append(t)
        t += period
        idx += 1

    drums = np.zeros(n_samples, dtype=np.float32)
    bass = np.zeros(n_samples, dtype=np.float32)

    click_len = int(0.025 * sr)
    tc = np.arange(click_len, dtype=np.float32) / sr
    hi_click = (np.sin(2.0 * math.pi * rng.uniform(1400.0, 2200.0) * tc) * np.exp(-tc * 160.0)).astype(np.float32)
    lo_click = (np.sin(2.0 * math.pi * rng.uniform(700.0, 1100.0) * tc) * np.exp(-tc * 140.0)).astype(np.float32)

    kick_len = int(0.14 * sr)
    tk = np.arange(kick_len, dtype=np.float32) / sr
    f_inst = 48.0 + 110.0 * np.exp(-tk * 38.0)
    kick = (np.sin(2.0 * math.pi * np.cumsum(f_inst) / sr) * np.exp(-tk * 18.0)).astype(np.float32)

    hat_len = int(0.04 * sr)
    th = np.arange(hat_len, dtype=np.float32) / sr
    hat = (rng.standard_normal(hat_len).astype(np.float32) * np.exp(-th * 95.0) * 0.25)

    drop_bar = int(rng.integers(2, max(3, len(downbeat_times) - 2))) if len(downbeat_times) > 3 else 1
    drop_time = downbeat_times[drop_bar] if drop_bar < len(downbeat_times) else duration_sec * 0.35

    def add_at(buf, snippet, sec, gain=1.0):
        pos = int(round(sec * sr))
        if pos < 0 or pos >= n_samples:
            return
        end = min(n_samples, pos + len(snippet))
        buf[pos:end] += snippet[: end - pos] * gain

    for b_idx, bt in enumerate(beat_times):
        is_db = (b_idx % beats_per_bar == 0)
        if mode == "bare_click":
            add_at(drums, hi_click if is_db else lo_click, bt, gain=0.9 if is_db else 0.65)
        elif mode == "click_groove":
            add_at(drums, kick if is_db else lo_click, bt, gain=0.95 if is_db else 0.6)
            add_at(drums, hat, bt + 0.5 * period, gain=0.45)
            if is_db:
                b_len = min(int(period * 1.8 * sr), n_samples)
                tb = np.arange(b_len, dtype=np.float32) / sr
                f0 = float(rng.uniform(42.0, 72.0))
                sub = (np.tanh(2.5 * np.sin(2.0 * math.pi * f0 * tb)) * np.exp(-tb * 2.5)).astype(np.float32)
                add_at(bass, sub, bt, gain=0.55)
        else:
            if bt < drop_time:
                add_at(drums, hi_click if is_db else lo_click, bt, gain=0.55 if is_db else 0.4)
            else:
                add_at(drums, kick, bt, gain=1.0 if is_db else 0.85)
                add_at(drums, hat, bt + 0.5 * period, gain=0.5)
                if is_db:
                    b_len = min(int(period * 2.0 * sr), n_samples)
                    tb = np.arange(b_len, dtype=np.float32) / sr
                    f0 = float(rng.uniform(40.0, 65.0))
                    sub = (np.tanh(3.5 * np.sin(2.0 * math.pi * f0 * tb)) * np.exp(-tb * 1.8)).astype(np.float32)
                    add_at(bass, sub, bt, gain=0.75)

    mix = drums + bass
    pk = float(np.max(np.abs(mix)))
    if pk > 1e-5:
        mix = (mix / pk * 0.92).astype(np.float32)

    act = np.zeros((COARSE_FRAMES, NUM_STEMS), dtype=np.float32)
    step = n_samples // COARSE_FRAMES
    for c in range(COARSE_FRAMES):
        s0, s1 = c * step, min(n_samples, (c + 1) * step)
        act[c, 0] = 0.0
        act[c, 1] = float(np.clip(np.sqrt(np.mean(bass[s0:s1] ** 2)) * 4.0, 0.0, 1.0))
        act[c, 2] = float(np.clip(np.sqrt(np.mean(drums[s0:s1] ** 2)) * 4.0, 0.0, 1.0))
        act[c, 3] = 0.0

    drop_target = np.zeros(COARSE_FRAMES, dtype=np.float32)
    if mode == "intro_to_drop":
        dc = int(round(drop_time * 5.0))
        for k in range(max(0, dc - 2), min(COARSE_FRAMES, dc + 3)):
            drop_target[k] = math.exp(-0.5 * ((k - dc) / 1.0) ** 2)

    return {
        "audio": mix,
        "bpm": bpm,
        "beat_times": np.array(beat_times, dtype=np.float32),
        "downbeat_times": np.array(downbeat_times, dtype=np.float32),
        "activity_5fps": act,
        "drop_5fps": drop_target,
        "has_drop": mode == "intro_to_drop",
    }

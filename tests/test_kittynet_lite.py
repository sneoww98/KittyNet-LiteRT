import tempfile
import tarfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from kittynet.config import (
    ModelConfig, WINDOW_FRAMES, COARSE_FRAMES, N_MELS,
    NUM_STEMS, NUM_SECTIONS, NUM_KEYS, STYLE_DIM, SECTION_LABELS,
)
from kittynet.model import KittyNetLite, count_parameters
from kittynet.mel import compute_log_mel, pack_mel_uint8, unpack_mel_uint8, augment_soundcloud_audio, time_stretch_simple
from kittynet.synthetic import generate_synthetic_track
from kittynet.losses import MultiTaskLoss
from kittynet.dataset import deterministic_split, times_to_soft_targets, write_sample_to_tar, ShardMultiTaskDataset
from kittynet.teachers import (
    detect_key_24, collect_row_tags, encode_style_tags,
    HdemucsTorchTeacher, ScnetOnnxTeacher, LinkSegOnnxTeacher,
    build_linkseg_htk_mel_filterbank, compute_drop_curve_from_activity,
)


class _FakeIO:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeHdemucsModel(nn.Module):
    """Real PyTorch module returning [B, 4, 2, L] in HDemucs order [drums, bass, other, vocals]."""
    sources = ["drums", "bass", "other", "vocals"]

    def __init__(self, return_zeros=False):
        super().__init__()
        self.return_zeros = return_zeros
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        B, C, L = x.shape
        assert C == 2, f"Expected stereo [B,2,L], got {x.shape}"
        if self.return_zeros:
            return torch.zeros((B, 4, 2, L), dtype=x.dtype, device=x.device)
        # Scale proportionally to input so quiet intro -> loud drop dynamics are preserved!
        out = torch.zeros((B, 4, 2, L), dtype=x.dtype, device=x.device)
        out[:, 0] = x * 0.45  # drums
        out[:, 1] = x * 0.40  # bass
        out[:, 2] = x * 0.15  # other
        out[:, 3] = x * 0.10  # vocals
        return out


class _FakeScnetSession:
    def __init__(self, return_zeros=False):
        self.return_zeros = return_zeros
        self.last_input_shape = None

    def get_inputs(self):
        return [_FakeIO("mix_spec", [1, 4, 2049, 476])]

    def run(self, _out_names, feed):
        x = feed["mix_spec"]
        self.last_input_shape = x.shape
        assert x.shape == (1, 4, 2049, 476)
        if self.return_zeros:
            return [np.zeros((1, 4, 4, 2049, 476), dtype=np.float32)]
        out = np.zeros((1, 16, 2049, 476), dtype=np.float32)
        out[0, 0:4] = x[0] * 0.35
        out[0, 4:8] = x[0] * 0.30
        out[0, 8:12] = x[0] * 0.20
        out[0, 12:16] = x[0] * 0.50
        return [out]


class _FakeLinkSegSession:
    def __init__(self):
        self.last_input_shape = None

    def get_inputs(self):
        return [_FakeIO("mel", ["N", 1, 64, 64])]

    def get_outputs(self):
        return [_FakeIO("bound", ["N-1"]), _FakeIO("label", ["N", 7])]

    def run(self, _out_names, feed):
        x = feed["mel"]
        self.last_input_shape = x.shape
        n = x.shape[0]
        assert x.shape == (n, 1, 64, 64) and np.all(np.isfinite(x))
        bound = np.zeros(n - 1, dtype=np.float32)
        bound[n // 2] = 0.9
        logits = np.zeros((n, 7), dtype=np.float32)
        logits[: n // 2, 3] = 5.0
        logits[n // 2 :, 2] = 5.0
        return [bound, logits]


def test_section_labels_match_app_order():
    assert SECTION_LABELS == ("silence", "verse", "chorus", "intro", "outro", "instrumental", "bridge")


def test_model_shapes_and_exact_params():
    cfg = ModelConfig()
    m = KittyNetLite(cfg, export_mode=False)
    assert count_parameters(m) == 3_064_874

    x = torch.randn(2, WINDOW_FRAMES, N_MELS)
    out = m(x)
    assert out["beat_50fps"].shape == (2, WINDOW_FRAMES)
    assert out["activity_5fps"].shape == (2, COARSE_FRAMES, NUM_STEMS)
    assert out["section_5fps"].shape == (2, COARSE_FRAMES, NUM_SECTIONS)
    assert out["key_24"].shape == (2, NUM_KEYS)
    assert out["style_128"].shape == (2, STYLE_DIM)
    assert torch.allclose(out["style_128"].norm(dim=-1), torch.ones(2), atol=1e-4)

    m_exp = KittyNetLite(cfg, export_mode=True).eval()
    m_exp.load_state_dict(m.state_dict(), strict=True)
    with torch.no_grad():
        tup = m_exp(x[:1])
    assert isinstance(tup, tuple) and len(tup) == 8


def test_hdemucs_teacher_multichunk_drop_and_fail_closed():
    # 22 seconds @ 22 050 Hz: quiet 10s intro (amp 0.05) -> loud 12s drop (amp 0.80)
    sr = 22050
    t = np.arange(sr * 22, dtype=np.float32) / sr
    wave = np.sin(2 * np.pi * 110.0 * t).astype(np.float32)
    wave[: sr * 10] *= 0.05
    wave[sr * 10 :] *= 0.80

    fake_ok = _FakeHdemucsModel(return_zeros=False)
    teacher = HdemucsTorchTeacher(device="cpu", batch_size=2, model=fake_ok)
    act = teacher.extract_activity_5fps(wave, sr, target_frames=110)
    assert act is not None and act.shape == (110, 4)
    assert fake_ok.calls == 2  # 3 chunks (10s+10s+2s) batched at batch_size=2 -> 2 forward calls
    # Drop transition must be preserved: quiet intro bass/drums < 0.2, loud drop > 0.75
    assert float(np.mean(act[5:40, 1])) < 0.20, f"Intro bass too loud: {np.mean(act[5:40, 1])}"
    assert float(np.mean(act[60:100, 1])) > 0.75, f"Drop bass too quiet: {np.mean(act[60:100, 1])}"
    drp = compute_drop_curve_from_activity(act)
    assert float(np.max(drp[45:58])) > 0.5, f"Drop peak missed near t=10s: max={np.max(drp[45:58])}"

    # Zero output MUST fail closed
    fake_zero = _FakeHdemucsModel(return_zeros=True)
    t_zero = HdemucsTorchTeacher(device="cpu", batch_size=2, model=fake_zero)
    assert t_zero.extract_activity_5fps(wave, sr, target_frames=110) is None


def test_scnet_teacher_4d_and_zero_fail_closed():
    rng = np.random.default_rng(7)
    syn = generate_synthetic_track(rng, duration_sec=12.0)

    fake_ok = _FakeScnetSession(return_zeros=False)
    t_ok = ScnetOnnxTeacher(session=fake_ok)
    act = t_ok.extract_activity_5fps(syn["audio"], 22050, target_frames=60)
    assert fake_ok.last_input_shape == (1, 4, 2049, 476)
    assert act is not None and act.shape == (60, 4) and float(np.max(act)) > 0.1

    fake_zero = _FakeScnetSession(return_zeros=True)
    t_zero = ScnetOnnxTeacher(session=fake_zero)
    assert t_zero.extract_activity_5fps(syn["audio"], 22050, target_frames=60) is None


def test_linkseg_teacher_4d_shape_and_decoding():
    rng = np.random.default_rng(11)
    syn = generate_synthetic_track(rng, duration_sec=12.0)
    fb = build_linkseg_htk_mel_filterbank()
    assert fb.shape == (64, 513) and abs(float(np.max(fb)) - 1.0) < 0.05

    fake_ls = _FakeLinkSegSession()
    teacher = LinkSegOnnxTeacher(session=fake_ls)
    sec_cls, bnd = teacher.extract_sections_5fps(syn["audio"], 22050, syn["beat_times"], target_frames=60)
    assert fake_ls.last_input_shape[1:] == (1, 64, 64)
    assert sec_cls is not None and sec_cls.shape == (60,)
    assert int(sec_cls[5]) == 3 and int(sec_cls[-5]) == 2
    assert float(np.max(bnd)) >= 0.85


def test_jamendo_tags_and_key_detector():
    row = {"genres": ["electronic", "hiphop"], "instruments": ["synthesizer"], "moods": ["dark", "energetic"]}
    tags = collect_row_tags(row)
    assert len(tags) == 5 and "genre:electronic" in tags and "inst:synthesizer" in tags and "mood:dark" in tags
    assert encode_style_tags(tags).sum() >= 4.0

    sr = 22050
    t = np.arange(sr * 5, dtype=np.float64) / sr
    triad = (np.sin(2 * np.pi * 440.0 * t) + np.sin(2 * np.pi * 554.37 * t) + np.sin(2 * np.pi * 659.25 * t)).astype(np.float32)
    key_24, corr = detect_key_24(triad, sr)
    assert key_24 == 9 and corr > 0.6


def test_epoch_rng_and_multitask_backward():
    rng = np.random.default_rng(99)
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "shard_0000.tar"
        with tarfile.open(tar_path, "w") as tar:
            for i in range(4):
                syn = generate_synthetic_track(rng)
                mel = compute_log_mel(syn["audio"])
                T = mel.shape[0]
                meta = {
                    "base_track_id": f"trk_{i}", "split": "train", "source": "synthetic_test",
                    "teachers": ["unit_test"],
                    "has_beat": True, "has_beat_teacher": False, "has_activity": True,
                    "has_sections": False, "has_drop": syn["has_drop"], "has_key": True, "has_style": True,
                }
                arrays = {
                    "beat_50fps": times_to_soft_targets(syn["beat_times"], T),
                    "downbeat_50fps": times_to_soft_targets(syn["downbeat_times"], T),
                    "activity_5fps": syn["activity_5fps"],
                    "drop_5fps": syn["drop_5fps"],
                    "key_24": np.int64(i % 24),
                    "tag_targets": encode_style_tags(["genre:electronic"]),
                }
                write_sample_to_tar(tar, f"trk_{i}", mel, meta, arrays)

        ds = ShardMultiTaskDataset([str(tar_path)], split="train", synthetic_ratio=0.5, seed=1)
        ds.set_epoch(1); s1 = ds[4]["mel"].clone()
        ds.set_epoch(2); s2 = ds[4]["mel"].clone()
        assert not torch.allclose(s1, s2)

        batch = {k: torch.stack([ds[0][k], ds[4][k]]) for k in ds[0]}
        model = KittyNetLite(ModelConfig(), export_mode=False)
        crit = MultiTaskLoss()
        out = model(batch["mel"])
        loss, parts = crit(out, batch)
        assert torch.isfinite(loss) and loss.item() > 0.0 and parts["section"] == 0.0
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


if __name__ == "__main__":
    test_section_labels_match_app_order()
    test_model_shapes_and_exact_params()
    test_hdemucs_teacher_multichunk_drop_and_fail_closed()
    test_scnet_teacher_4d_and_zero_fail_closed()
    test_linkseg_teacher_4d_shape_and_decoding()
    test_jamendo_tags_and_key_detector()
    test_epoch_rng_and_multitask_backward()
    print("[ALL V6 UNIT TESTS PASSED]")

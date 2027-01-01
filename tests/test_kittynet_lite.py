import tempfile
import tarfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from kittynet.config import (
    make_v1_config, make_v2_local_config, make_v2_global_config,
    WINDOW_FRAMES, COARSE_FRAMES, N_MELS, MAX_GLOBAL_SECONDS, GLOBAL_COARSE_FRAMES,
    NUM_STEMS, NUM_SECTIONS, NUM_KEYS, STYLE_DIM, SECTION_LABELS,
)
from kittynet.model import KittyNetLite, KittyNetV2Global, count_parameters
from kittynet.mel import compute_log_mel
from kittynet.synthetic import generate_synthetic_track
from kittynet.losses import MultiTaskLoss, GlobalMultiTaskLoss, mirex_key_score, macro_f1_score
from kittynet.dataset import times_to_soft_targets, write_sample_to_tar, ShardMultiTaskDataset, FullTrackShardReader
from kittynet.teachers import (
    HdemucsTorchTeacher, ScnetOnnxTeacher, LinkSegOnnxTeacher,
    build_linkseg_htk_mel_filterbank, compute_drop_curve_from_activity, encode_style_tags,
)


class _FakeIO:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeHdemucsModel(nn.Module):
    sources = ["drums", "bass", "other", "vocals"]

    def __init__(self, return_zeros=False):
        super().__init__()
        self.return_zeros = return_zeros

    def forward(self, x):
        B, C, L = x.shape
        if self.return_zeros:
            return torch.zeros((B, 4, 2, L), dtype=x.dtype, device=x.device)
        out = torch.zeros((B, 4, 2, L), dtype=x.dtype, device=x.device)
        out[:, 0] = x * 0.45
        out[:, 1] = x * 0.40
        out[:, 2] = x * 0.15
        out[:, 3] = x * 0.10
        return out


class _FakeScnetSession:
    def __init__(self, return_zeros=False):
        self.return_zeros = return_zeros

    def get_inputs(self):
        return [_FakeIO("mix_spec", [1, 4, 2049, 476])]

    def run(self, _out_names, feed):
        x = feed["mix_spec"]
        if self.return_zeros:
            return [np.zeros((1, 4, 4, 2049, 476), dtype=np.float32)]
        out = np.zeros((1, 16, 2049, 476), dtype=np.float32)
        out[0, 0:4] = x[0] * 0.35
        out[0, 4:8] = x[0] * 0.30
        out[0, 8:12] = x[0] * 0.20
        out[0, 12:16] = x[0] * 0.50
        return [out]


class _FakeLinkSegSession:
    def get_inputs(self):
        return [_FakeIO("mel", ["N", 1, 64, 64])]

    def get_outputs(self):
        return [_FakeIO("bound", ["N-1"]), _FakeIO("label", ["N", 7])]

    def run(self, _out_names, feed):
        n = feed["mel"].shape[0]
        bound = np.zeros(n - 1, dtype=np.float32)
        bound[n // 2] = 0.9
        logits = np.zeros((n, 7), dtype=np.float32)
        logits[: n // 2, 3] = 5.0
        logits[n // 2 :, 2] = 5.0
        return [bound, logits]


def test_section_labels_match_app_order():
    assert SECTION_LABELS == ("silence", "verse", "chorus", "intro", "outro", "instrumental", "bridge")


def test_v1_exact_params_and_shapes():
    cfg = make_v1_config()
    m = KittyNetLite(cfg, export_mode=False).eval()
    assert count_parameters(m) == 3_064_874

    x = torch.randn(1, WINDOW_FRAMES, N_MELS)
    with torch.no_grad():
        out = m(x)
    assert out["beat_50fps"].shape == (1, WINDOW_FRAMES)
    assert out["activity_5fps"].shape == (1, COARSE_FRAMES, NUM_STEMS)
    assert out["section_5fps"].shape == (1, COARSE_FRAMES, NUM_SECTIONS)
    assert out["key_24"].shape == (1, NUM_KEYS)
    assert out["style_128"].shape == (1, STYLE_DIM)
    assert "seq_1fps" not in out

    m_exp = KittyNetLite(cfg, export_mode=True).eval()
    m_exp.load_state_dict(m.state_dict(), strict=True)
    with torch.no_grad():
        tup = m_exp(x)
    assert isinstance(tup, tuple) and len(tup) == 8


def test_v2_local_and_global_shapes_mask_and_backward():
    cfg_l = make_v2_local_config()
    ml = KittyNetLite(cfg_l, export_mode=False).eval()
    p_l = count_parameters(ml)
    assert 10_500_000 <= p_l <= 12_500_000, f"Unexpected v2_local params: {p_l}"

    x = torch.randn(1, WINDOW_FRAMES, N_MELS)
    with torch.no_grad():
        out_l = ml(x)
    assert out_l["seq_1fps"].shape == (1, 30, 166)

    ml_exp = KittyNetLite(cfg_l, export_mode=True).eval()
    ml_exp.load_state_dict(ml.state_dict(), strict=True)
    with torch.no_grad():
        tup_l = ml_exp(x)
    assert isinstance(tup_l, tuple) and len(tup_l) == 9 and tup_l[8].shape == (1, 30, 166)

    cfg_g = make_v2_global_config()
    mg = KittyNetV2Global(cfg_g, export_mode=False).eval()
    p_g = count_parameters(mg)
    assert 1_800_000 <= p_g <= 3_500_000, f"Unexpected v2_global params: {p_g}"
    print(f"[PARAMS] v1=3,064,874 | v2_local={p_l:,} | v2_global={p_g:,} | v2_total={p_l+p_g:,}")

    # Verify masked attention ignores padded tail completely
    seq_a = torch.randn(1, MAX_GLOBAL_SECONDS, 166)
    seq_b = seq_a.clone()
    seq_b[:, 60:, :] = 999.0
    vm = torch.zeros(1, MAX_GLOBAL_SECONDS)
    vm[:, :60] = 1.0
    with torch.no_grad():
        oa = mg(seq_a, vm)
        ob = mg(seq_b, vm)
    assert torch.allclose(oa["section_5fps"][:, :300], ob["section_5fps"][:, :300], atol=1e-4)
    assert torch.allclose(oa["key_24"], ob["key_24"], atol=1e-4)

    mg.train()
    crit_g = GlobalMultiTaskLoss()
    vm5 = torch.zeros(1, GLOBAL_COARSE_FRAMES)
    vm5[:, :300] = 1.0
    g_batch = {
        "valid_mask_5fps": vm5,
        "section_5fps": torch.randint(0, NUM_SECTIONS, (1, GLOBAL_COARSE_FRAMES)),
        "boundary_5fps": torch.zeros(1, GLOBAL_COARSE_FRAMES),
        "drop_5fps": torch.zeros(1, GLOBAL_COARSE_FRAMES),
        "key_24": torch.tensor([5]),
        "tag_targets": torch.zeros(1, 195),
        "has_sections": torch.tensor([1.0]),
        "has_drop": torch.tensor([1.0]),
        "has_key": torch.tensor([1.0]),
        "has_style": torch.tensor([1.0]),
    }
    loss_g, _ = crit_g(mg(seq_a, vm), g_batch)
    assert torch.isfinite(loss_g)
    loss_g.backward()

    mg_exp = KittyNetV2Global(cfg_g, export_mode=True).eval()
    mg_exp.load_state_dict(mg.state_dict(), strict=True)
    with torch.no_grad():
        tup_g = mg_exp(seq_a, vm)
    assert isinstance(tup_g, tuple) and len(tup_g) == 5 and tup_g[0].shape == (1, GLOBAL_COARSE_FRAMES, NUM_SECTIONS)


def test_hdemucs_scnet_linkseg_and_metrics():
    sr = 22050
    t = np.arange(sr * 22, dtype=np.float32) / sr
    wave = np.sin(2 * np.pi * 110.0 * t).astype(np.float32)
    wave[: sr * 10] *= 0.05
    wave[sr * 10 :] *= 0.80

    t_hd = HdemucsTorchTeacher(device="cpu", batch_size=2, model=_FakeHdemucsModel(False))
    act = t_hd.extract_activity_5fps(wave, sr, target_frames=110)
    assert act is not None and float(np.mean(act[5:40, 1])) < 0.20 and float(np.mean(act[60:100, 1])) > 0.75
    assert float(np.max(compute_drop_curve_from_activity(act)[45:58])) > 0.5
    assert HdemucsTorchTeacher(device="cpu", batch_size=2, model=_FakeHdemucsModel(True)).extract_activity_5fps(wave, sr, 110) is None

    rng = np.random.default_rng(7)
    syn = generate_synthetic_track(rng, duration_sec=12.0)
    assert ScnetOnnxTeacher(session=_FakeScnetSession(False)).extract_activity_5fps(syn["audio"], 22050, 60) is not None
    assert ScnetOnnxTeacher(session=_FakeScnetSession(True)).extract_activity_5fps(syn["audio"], 22050, 60) is None
    assert build_linkseg_htk_mel_filterbank().shape == (64, 513)
    sec_cls, bnd = LinkSegOnnxTeacher(session=_FakeLinkSegSession()).extract_sections_5fps(syn["audio"], 22050, syn["beat_times"], 60)
    assert sec_cls is not None and int(sec_cls[5]) == 3 and float(np.max(bnd)) >= 0.85

    assert mirex_key_score(0, 0) == 1.0 and mirex_key_score(7, 0) == 0.5 and mirex_key_score(21, 0) == 0.3 and mirex_key_score(12, 0) == 0.2
    assert macro_f1_score(np.array([0, 1, 2]), np.array([0, 1, 2]), 7) == 1.0


def test_fast_seek_tar_and_full_reader():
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
                    "has_sections": True, "has_drop": syn["has_drop"], "has_key": True, "has_style": True,
                }
                arrays = {
                    "beat_50fps": times_to_soft_targets(syn["beat_times"], T),
                    "downbeat_50fps": times_to_soft_targets(syn["downbeat_times"], T),
                    "activity_5fps": syn["activity_5fps"],
                    "section_5fps": np.zeros(COARSE_FRAMES, dtype=np.int64),
                    "boundary_5fps": np.zeros(COARSE_FRAMES, dtype=np.float32),
                    "drop_5fps": syn["drop_5fps"],
                    "key_24": np.int64(i % 24),
                    "tag_targets": encode_style_tags(["genre:electronic"]),
                }
                write_sample_to_tar(tar, f"trk_{i}", mel, meta, arrays)

        ds = ShardMultiTaskDataset([str(tar_path)], split="train", synthetic_ratio=0.5, seed=1)
        assert ds.items[0]["is_plain_tar"] is True and ds.items[0]["offset"] > 0
        ds.set_epoch(1); s1 = ds[4]["mel"].clone()
        ds.set_epoch(2); s2 = ds[4]["mel"].clone()
        assert not torch.allclose(s1, s2)

        batch = {k: torch.stack([ds[0][k], ds[4][k]]) for k in ds[0]}
        model = KittyNetLite(make_v1_config(), export_mode=False)
        crit = MultiTaskLoss()
        loss, _ = crit(model(batch["mel"]), batch)
        assert torch.isfinite(loss) and loss.item() > 0.0
        loss.backward()
        ds.close()

        fr = FullTrackShardReader([str(tar_path)], split="train")
        assert len(fr) == 4
        assert fr.load_track(0)["mel"].shape[1] == N_MELS
        fr.close()


if __name__ == "__main__":
    test_section_labels_match_app_order()
    test_v1_exact_params_and_shapes()
    test_v2_local_and_global_shapes_mask_and_backward()
    test_hdemucs_scnet_linkseg_and_metrics()
    test_fast_seek_tar_and_full_reader()
    print("[ALL V7 UNIT TESTS PASSED]")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_SECTION_WEIGHTS = (1.15, 0.90, 0.90, 1.25, 1.25, 1.05, 1.35)


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        beat_pos_weight: float = 12.0,
        db_pos_weight: float = 32.0,
        use_section_weights: bool = True,
        key_label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.register_buffer("beat_pw", torch.tensor([beat_pos_weight], dtype=torch.float32))
        self.register_buffer("db_pw", torch.tensor([db_pos_weight], dtype=torch.float32))
        self.register_buffer("bnd_pw", torch.tensor([14.0], dtype=torch.float32))
        self.register_buffer("drop_pw", torch.tensor([16.0], dtype=torch.float32))
        if use_section_weights:
            w = torch.tensor(_DEFAULT_SECTION_WEIGHTS, dtype=torch.float32)
            self.register_buffer("sec_w", w / w.mean())
        else:
            self.sec_w = None
        self.key_label_smoothing = float(key_label_smoothing)

    @staticmethod
    def _masked_mean(per_sample: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(self, out: dict, batch: dict) -> tuple:
        losses = {}

        m_beat = batch["has_beat"].float()
        if m_beat.sum() > 0:
            b_bce = F.binary_cross_entropy_with_logits(
                out["beat_50fps"], batch["beat_50fps"], pos_weight=self.beat_pw, reduction="none"
            ).mean(dim=1)
            d_bce = F.binary_cross_entropy_with_logits(
                out["downbeat_50fps"], batch["downbeat_50fps"], pos_weight=self.db_pw, reduction="none"
            ).mean(dim=1)
            loss_beat = self._masked_mean(b_bce, m_beat)
            loss_db = self._masked_mean(d_bce, m_beat)
            if "beat_teacher_prob" in batch and batch["has_beat_teacher"].sum() > 0:
                mt = batch["has_beat_teacher"].float()
                kd_b = F.binary_cross_entropy_with_logits(out["beat_50fps"], batch["beat_teacher_prob"], reduction="none").mean(dim=1)
                kd_d = F.binary_cross_entropy_with_logits(out["downbeat_50fps"], batch["downbeat_teacher_prob"], reduction="none").mean(dim=1)
                loss_beat = 0.65 * loss_beat + 0.35 * self._masked_mean(kd_b, mt)
                loss_db = 0.65 * loss_db + 0.35 * self._masked_mean(kd_d, mt)
            losses["beat"] = loss_beat
            losses["downbeat"] = loss_db
        else:
            z = out["beat_50fps"].sum() * 0.0
            losses["beat"] = z
            losses["downbeat"] = z

        m_act = batch["has_activity"].float()
        if m_act.sum() > 0:
            a_bce = F.binary_cross_entropy_with_logits(
                out["activity_5fps"], batch["activity_5fps"], reduction="none"
            ).mean(dim=(1, 2))
            losses["activity"] = self._masked_mean(a_bce, m_act)
        else:
            losses["activity"] = out["activity_5fps"].sum() * 0.0

        m_sec = batch["has_sections"].float()
        if m_sec.sum() > 0:
            sec_ce = F.cross_entropy(
                out["section_5fps"].transpose(1, 2),
                batch["section_5fps"].long(),
                weight=self.sec_w,
                reduction="none",
            ).mean(dim=1)
            bnd_bce = F.binary_cross_entropy_with_logits(
                out["boundary_5fps"], batch["boundary_5fps"], pos_weight=self.bnd_pw, reduction="none"
            ).mean(dim=1)
            losses["section"] = self._masked_mean(sec_ce, m_sec)
            losses["boundary"] = self._masked_mean(bnd_bce, m_sec)
        else:
            z = out["section_5fps"].sum() * 0.0
            losses["section"] = z
            losses["boundary"] = z

        m_drop = batch["has_drop"].float()
        if m_drop.sum() > 0:
            dr_bce = F.binary_cross_entropy_with_logits(
                out["drop_5fps"], batch["drop_5fps"], pos_weight=self.drop_pw, reduction="none"
            ).mean(dim=1)
            losses["drop"] = self._masked_mean(dr_bce, m_drop)
        else:
            losses["drop"] = out["drop_5fps"].sum() * 0.0

        m_key = batch["has_key"].float()
        if m_key.sum() > 0:
            k_ce = F.cross_entropy(
                out["key_24"], batch["key_24"].long(), label_smoothing=self.key_label_smoothing, reduction="none"
            )
            losses["key"] = self._masked_mean(k_ce, m_key)
        else:
            losses["key"] = out["key_24"].sum() * 0.0

        m_style = batch["has_style"].float()
        if m_style.sum() > 0:
            t_bce = F.binary_cross_entropy_with_logits(
                out["tag_logits"], batch["tag_targets"], reduction="none"
            ).mean(dim=1)
            losses["style"] = self._masked_mean(t_bce, m_style)
        else:
            losses["style"] = out["tag_logits"].sum() * 0.0

        total = (
            1.5 * losses["beat"]
            + 1.5 * losses["downbeat"]
            + 1.0 * losses["activity"]
            + 0.8 * losses["section"]
            + 0.8 * losses["boundary"]
            + 0.8 * losses["drop"]
            + 0.7 * losses["key"]
            + 0.6 * losses["style"]
        )
        return total, {k: float(v.detach().cpu()) for k, v in losses.items()}


class GlobalMultiTaskLoss(nn.Module):
    def __init__(self, key_label_smoothing: float = 0.05):
        super().__init__()
        w = torch.tensor(_DEFAULT_SECTION_WEIGHTS, dtype=torch.float32)
        self.register_buffer("sec_w", w / w.mean())
        self.register_buffer("bnd_pw", torch.tensor([14.0], dtype=torch.float32))
        self.register_buffer("drop_pw", torch.tensor([16.0], dtype=torch.float32))
        self.key_label_smoothing = float(key_label_smoothing)

    @staticmethod
    def _masked_seq_mean(frame_loss: torch.Tensor, frame_mask: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
        per_sample = (frame_loss * frame_mask).sum(dim=1) / frame_mask.sum(dim=1).clamp_min(1.0)
        return (per_sample * sample_mask).sum() / sample_mask.sum().clamp_min(1.0)

    def forward(self, out: dict, batch: dict) -> tuple:
        losses = {}
        fm = batch["valid_mask_5fps"].float()

        m_sec = batch["has_sections"].float()
        if m_sec.sum() > 0:
            sec_ce = F.cross_entropy(
                out["section_5fps"].transpose(1, 2),
                batch["section_5fps"].long(),
                weight=self.sec_w,
                reduction="none",
            )
            bnd_bce = F.binary_cross_entropy_with_logits(
                out["boundary_5fps"], batch["boundary_5fps"], pos_weight=self.bnd_pw, reduction="none"
            )
            losses["section"] = self._masked_seq_mean(sec_ce, fm, m_sec)
            losses["boundary"] = self._masked_seq_mean(bnd_bce, fm, m_sec)
        else:
            z = out["section_5fps"].sum() * 0.0
            losses["section"] = z
            losses["boundary"] = z

        m_drop = batch["has_drop"].float()
        if m_drop.sum() > 0:
            dr_bce = F.binary_cross_entropy_with_logits(
                out["drop_5fps"], batch["drop_5fps"], pos_weight=self.drop_pw, reduction="none"
            )
            losses["drop"] = self._masked_seq_mean(dr_bce, fm, m_drop)
        else:
            losses["drop"] = out["drop_5fps"].sum() * 0.0

        m_key = batch["has_key"].float()
        if m_key.sum() > 0:
            k_ce = F.cross_entropy(
                out["key_24"], batch["key_24"].long(), label_smoothing=self.key_label_smoothing, reduction="none"
            )
            losses["key"] = (k_ce * m_key).sum() / m_key.sum().clamp_min(1.0)
        else:
            losses["key"] = out["key_24"].sum() * 0.0

        m_style = batch["has_style"].float()
        if m_style.sum() > 0:
            t_bce = F.binary_cross_entropy_with_logits(
                out["tag_logits"], batch["tag_targets"], reduction="none"
            ).mean(dim=1)
            losses["style"] = (t_bce * m_style).sum() / m_style.sum().clamp_min(1.0)
        else:
            losses["style"] = out["tag_logits"].sum() * 0.0

        total = (
            1.4 * losses["section"]
            + 1.2 * losses["boundary"]
            + 1.2 * losses["drop"]
            + 1.0 * losses["key"]
            + 0.8 * losses["style"]
        )
        return total, {k: float(v.detach().cpu()) for k, v in losses.items()}


def peak_pick_beats(logits_1d: np.ndarray, fps: int = 50, threshold: float = 0.0, min_dist_sec: float = 0.24) -> np.ndarray:
    min_dist = max(1, int(round(min_dist_sec * fps)))
    n = len(logits_1d)
    peaks = []
    for i in range(1, n - 1):
        v = logits_1d[i]
        if v > threshold and v >= logits_1d[i - 1] and v >= logits_1d[i + 1]:
            if peaks and (i - peaks[-1]) < min_dist:
                if v > logits_1d[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return np.array(peaks, dtype=np.float64) / float(fps)


def beat_f_measure(pred_sec: np.ndarray, true_sec: np.ndarray, tol: float = 0.070, skip_sec: float = 5.0) -> float:
    p = pred_sec[pred_sec >= skip_sec]
    g = true_sec[true_sec >= skip_sec]
    if len(p) == 0 and len(g) == 0:
        return 1.0
    if len(p) == 0 or len(g) == 0:
        return 0.0
    used = np.zeros(len(g), dtype=bool)
    tp = 0
    for t in p:
        diffs = np.abs(g - t)
        j = int(np.argmin(diffs))
        if diffs[j] <= tol and not used[j]:
            used[j] = True
            tp += 1
    prec = tp / len(p)
    rec = tp / len(g)
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec))


def event_f_measure(pred_logits_5fps: np.ndarray, true_5fps: np.ndarray, tol_sec: float = 0.5, min_dist_sec: float = 2.0) -> float:
    p = peak_pick_beats(pred_logits_5fps, fps=5, threshold=0.0, min_dist_sec=min_dist_sec)
    g = peak_pick_beats(true_5fps - 0.5, fps=5, threshold=-0.1, min_dist_sec=min_dist_sec)
    return beat_f_measure(p, g, tol=tol_sec, skip_sec=0.0)


def mirex_key_score(pred_key: int, true_key: int) -> float:
    if pred_key == true_key:
        return 1.0
    p_tonic, p_min = pred_key % 12, pred_key // 12
    t_tonic, t_min = true_key % 12, true_key // 12
    if p_min == t_min and ((p_tonic - t_tonic) % 12 in (7, 5)):
        return 0.5
    if (p_min == 1 and t_min == 0 and (t_tonic - p_tonic) % 12 == 3) or (
        p_min == 0 and t_min == 1 and (p_tonic - t_tonic) % 12 == 3
    ):
        return 0.3
    if p_tonic == t_tonic and p_min != t_min:
        return 0.2
    return 0.0


def macro_f1_score(pred_cls: np.ndarray, true_cls: np.ndarray, num_classes: int = 7) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((pred_cls == c) & (true_cls == c)))
        fp = int(np.sum((pred_cls == c) & (true_cls != c)))
        fn = int(np.sum((pred_cls != c) & (true_cls == c)))
        if tp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def smoothed_tempo_stability(beat_times_sec: np.ndarray, group_beats: int = 4) -> float:
    if len(beat_times_sec) < group_beats * 3:
        return 0.5
    bar_spans = beat_times_sec[group_beats:] - beat_times_sec[:-group_beats]
    bar_spans = bar_spans[bar_spans > 0.2]
    if len(bar_spans) < 2:
        return 0.5
    med = float(np.median(bar_spans))
    rel_mad = float(np.median(np.abs(bar_spans - med)) / max(med, 1e-6))
    return float(np.clip(1.0 - rel_mad / 0.08, 0.0, 1.0))

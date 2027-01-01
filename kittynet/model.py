import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from kittynet.config import (
    ModelConfig,
    GlobalModelConfig,
    COARSE_STRIDE,
    NUM_STEMS,
    NUM_SECTIONS,
    NUM_KEYS,
)


def safe_torch_load(path, map_location="cpu"):
    """Compatible with PyTorch 2.6+ (weights_only=False) and older versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class BandNorm(nn.Module):
    def __init__(self, n_mels: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(n_mels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, freq_stride: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=(1, freq_stride), padding=1, groups=in_ch, bias=False
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.dw_bn(self.dw(x)))
        x = self.act(self.pw_bn(self.pw(x)))
        return x


class GatedDilatedTCNBlock(nn.Module):
    def __init__(self, dim: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=3, padding=dilation, dilation=dilation, groups=dim, bias=False
        )
        self.bn = nn.BatchNorm1d(dim)
        self.pw = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.out = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        a, b = self.pw(h).chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.drop(self.out(h))
        return x + h


class LiteTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor = None) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.drop(self.proj(ctx))

        h2 = self.norm2(x)
        h2 = self.fc2(self.drop(F.gelu(self.fc1(h2))))
        return x + self.drop(h2)


def build_sinusoidal_pos(max_len: int, dim: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(1, max_len, dim, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe


class KittyNetLite(nn.Module):
    """
    5-in-1 LiteRT-ready music analyzer.
    - v1 (default ModelConfig, seq_feat_dim=0): exact 3,064,874 params (~3.1 MB INT8 / ~6.1 MB FP16)
    - v2_local (make_v2_local_config(), seq_feat_dim=128): ~11.4M params + emits 1 fps `seq_1fps` [B, 30, 166]
      to feed the whole-song `KittyNetV2Global` transformer!
    """
    def __init__(self, cfg: ModelConfig = ModelConfig(), export_mode: bool = False):
        super().__init__()
        self.cfg = cfg
        self.export_mode = export_mode
        c1, c2, c3 = cfg.stem_channels
        assert cfg.window_frames % cfg.token_step == 0
        self.num_tokens = cfg.window_frames // cfg.token_step

        self.band_norm = BandNorm(cfg.n_mels)
        self.stem0 = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stem1 = DepthwiseSeparableConv2d(c1, c2, freq_stride=2)
        self.stem2 = DepthwiseSeparableConv2d(c2, c3, freq_stride=2)
        freq_out = cfg.n_mels // 8
        self.frame_proj = nn.Linear(c3 * freq_out, cfg.frame_dim)

        self.tcn = nn.ModuleList([
            GatedDilatedTCNBlock(cfg.frame_dim, d, cfg.dropout) for d in cfg.tcn_dilations
        ])

        self.to_tokens = nn.Linear(cfg.frame_dim * cfg.token_step, cfg.token_dim)
        self.register_buffer("pos_emb", build_sinusoidal_pos(self.num_tokens, cfg.token_dim))
        self.blocks = nn.ModuleList([
            LiteTransformerBlock(cfg.token_dim, cfg.num_heads, cfg.ffn_dim, cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.token_norm = nn.LayerNorm(cfg.token_dim)
        self.from_tokens = nn.Linear(cfg.token_dim, cfg.frame_dim * cfg.token_step)

        self.sharpen_dw = nn.Conv1d(cfg.frame_dim, cfg.frame_dim, kernel_size=7, padding=3, groups=cfg.frame_dim)
        self.sharpen_pw = nn.Linear(cfg.frame_dim, cfg.frame_dim)
        self.beat_head = nn.Linear(cfg.frame_dim, 2)

        self.coarse_pool = nn.AvgPool1d(kernel_size=COARSE_STRIDE, stride=COARSE_STRIDE)
        self.coarse_refine = nn.Sequential(
            nn.Conv1d(cfg.frame_dim, cfg.frame_dim, kernel_size=5, padding=2, groups=cfg.frame_dim),
            nn.GELU(),
            nn.Conv1d(cfg.frame_dim, cfg.frame_dim, kernel_size=1),
            nn.GELU(),
        )
        self.activity_head = nn.Linear(cfg.frame_dim, NUM_STEMS)
        self.section_head = nn.Linear(cfg.frame_dim, NUM_SECTIONS)
        self.boundary_head = nn.Linear(cfg.frame_dim, 1)
        self.drop_head = nn.Linear(cfg.frame_dim, 1)

        self.key_head = nn.Sequential(
            nn.Linear(cfg.token_dim * 2, cfg.token_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.token_dim, NUM_KEYS),
        )
        self.style_head = nn.Sequential(
            nn.Linear(cfg.token_dim * 2, cfg.token_dim),
            nn.GELU(),
            nn.Linear(cfg.token_dim, cfg.style_dim),
        )
        self.tag_classifier = nn.Linear(cfg.style_dim, cfg.num_tags)

        if cfg.seq_feat_dim > 0:
            self.seq_1fps_pool = nn.AvgPool1d(kernel_size=5, stride=5)
            self.beat_1fps_pool = nn.MaxPool1d(kernel_size=50, stride=50)
            # no learned layer here: nothing would train it. KittyNetV2Global.in_proj learns the mapping.
            assert cfg.seq_feat_dim == cfg.frame_dim + NUM_STEMS + 2
        else:
            self.seq_1fps_pool = None
            self.beat_1fps_pool = None

    def forward(self, mel: torch.Tensor):
        B, T, M = mel.shape
        x = self.band_norm(mel).unsqueeze(1)
        x = self.stem2(self.stem1(self.stem0(x)))
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1)
        f = F.gelu(self.frame_proj(x))

        ft = f.transpose(1, 2)
        for blk in self.tcn:
            ft = blk(ft)
        f = ft.transpose(1, 2)

        step = self.cfg.token_step
        S = T // step
        tok = self.to_tokens(f.reshape(B, S, -1)) + self.pos_emb[:, :S, :]
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.token_norm(tok)

        g = torch.cat([tok.mean(dim=1), tok.max(dim=1).values], dim=-1)

        f_up = self.from_tokens(tok).reshape(B, T, self.cfg.frame_dim)
        f_all = f + f_up
        f_sharp = self.sharpen_dw(f_all.transpose(1, 2)).transpose(1, 2)
        f_sharp = f_all + F.gelu(self.sharpen_pw(f_sharp))

        bd = self.beat_head(f_sharp)
        downbeat_50 = bd[:, :, 1]
        beat_50 = bd[:, :, 0] + downbeat_50

        c = self.coarse_pool(f_sharp.transpose(1, 2))
        c = (c + self.coarse_refine(c)).transpose(1, 2)
        activity_5 = self.activity_head(c)
        section_5 = self.section_head(c)
        boundary_5 = self.boundary_head(c).squeeze(-1)
        drop_5 = self.drop_head(c).squeeze(-1)

        key_24 = self.key_head(g)
        style_128 = F.normalize(self.style_head(g), p=2, dim=-1, eps=1e-6)

        seq_1fps = None
        if self.seq_1fps_pool is not None:
            c_1fps = self.seq_1fps_pool(c.transpose(1, 2)).transpose(1, 2)
            act_1fps = self.seq_1fps_pool(torch.sigmoid(activity_5).transpose(1, 2)).transpose(1, 2)
            bd_prob = torch.stack([torch.sigmoid(beat_50), torch.sigmoid(downbeat_50)], dim=1)
            bd_1fps = self.beat_1fps_pool(bd_prob).transpose(1, 2)
            seq_1fps = torch.cat([c_1fps, act_1fps, bd_1fps], dim=-1)

        if self.export_mode:
            if seq_1fps is not None:
                return (beat_50, downbeat_50, activity_5, section_5, boundary_5, drop_5, key_24, style_128, seq_1fps)
            return (beat_50, downbeat_50, activity_5, section_5, boundary_5, drop_5, key_24, style_128)

        out = {
            "beat_50fps": beat_50,
            "downbeat_50fps": downbeat_50,
            "activity_5fps": activity_5,
            "section_5fps": section_5,
            "boundary_5fps": boundary_5,
            "drop_5fps": drop_5,
            "key_24": key_24,
            "style_128": style_128,
            "tag_logits": self.tag_classifier(style_128),
        }
        if seq_1fps is not None:
            out["seq_1fps"] = seq_1fps
        return out


class KittyNetV2Global(nn.Module):
    """
    Stage-2 Whole-Song Global Transformer (Sonolys v3 style full-track context, ~2.4M params).
    Attends across the ENTIRE track (up to 480s = 8 minutes at 1 fps) in a single ~15ms LiteRT pass!
    """
    def __init__(self, cfg: GlobalModelConfig = GlobalModelConfig(), export_mode: bool = False):
        super().__init__()
        self.cfg = cfg
        self.export_mode = export_mode

        self.in_proj = nn.Linear(cfg.in_dim, cfg.d_model)
        self.in_norm = nn.LayerNorm(cfg.d_model)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.register_buffer("pos_emb", build_sinusoidal_pos(cfg.max_seconds, cfg.d_model))

        self.blocks = nn.ModuleList([
            LiteTransformerBlock(cfg.d_model, cfg.num_heads, cfg.ffn_dim, cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.out_norm = nn.LayerNorm(cfg.d_model)

        self.up_5fps = nn.Linear(cfg.d_model, cfg.d_model * 5)
        self.refine_5fps = nn.Sequential(
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=5, padding=2, groups=cfg.d_model),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=1),
            nn.GELU(),
        )
        self.section_head = nn.Linear(cfg.d_model, NUM_SECTIONS)
        self.boundary_head = nn.Linear(cfg.d_model, 1)
        self.drop_head = nn.Linear(cfg.d_model, 1)

        self.key_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, NUM_KEYS),
        )
        self.style_head = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.style_dim),
        )
        self.tag_classifier = nn.Linear(cfg.style_dim, cfg.num_tags)

    def forward(self, seq_1fps: torch.Tensor, valid_mask: torch.Tensor):
        B, S, _ = seq_1fps.shape
        vm = valid_mask.float().clamp(0.0, 1.0)
        # Keep token 0 unmasked cleanly without in-place ops (LiteRT-friendly)
        first_one = torch.zeros_like(vm)
        first_one[:, 0] = 1.0
        vm_safe = torch.maximum(vm, first_one)

        h = self.in_drop(self.in_norm(self.in_proj(seq_1fps))) + self.pos_emb[:, :S, :]
        h = h * vm.unsqueeze(-1)
        attn_bias = (1.0 - vm_safe[:, None, None, :]) * (-1e4)
        for blk in self.blocks:
            h = blk(h, attn_bias=attn_bias)
        h = self.out_norm(h)

        denom = vm_safe.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_p = (h * vm_safe.unsqueeze(-1)).sum(dim=1) / denom
        max_p = (h + (1.0 - vm_safe.unsqueeze(-1)) * (-1e4)).max(dim=1).values
        g = torch.cat([mean_p, max_p], dim=-1)

        h5 = self.up_5fps(h).reshape(B, S * 5, self.cfg.d_model)
        h5t = h5.transpose(1, 2)
        h5 = (h5t + self.refine_5fps(h5t)).transpose(1, 2)

        section_5 = self.section_head(h5)
        boundary_5 = self.boundary_head(h5).squeeze(-1)
        drop_5 = self.drop_head(h5).squeeze(-1)
        key_24 = self.key_head(g)
        style_128 = F.normalize(self.style_head(g), p=2, dim=-1, eps=1e-6)

        if self.export_mode:
            return (section_5, boundary_5, drop_5, key_24, style_128)

        return {
            "section_5fps": section_5,
            "boundary_5fps": boundary_5,
            "drop_5fps": drop_5,
            "key_24": key_24,
            "style_128": style_128,
            "tag_logits": self.tag_classifier(style_128),
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from kittynet.config import ModelConfig, COARSE_STRIDE, NUM_STEMS, NUM_SECTIONS, NUM_KEYS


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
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
    5-in-1 LiteRT-ready music analyzer (3,064,874 trainable params: ~6.13 MB FP16 / ~3.06 MB INT8 .tflite).

    Input:
      mel: [B, 1500, 128] (exact KittyTune C++ `ComputeBeatSpectrogram`, 30s @ 50 fps)

    Outputs (8-tensor tuple in export_mode, dict in training mode):
      0. beat_50fps:     [B, 1500]      (coupled beat_raw + downbeat logits)
      1. downbeat_50fps: [B, 1500]
      2. activity_5fps:  [B, 150, 4]    (vocal, bass, drums, other logits)
      3. section_5fps:   [B, 150, 7]    (silence, verse, chorus, intro, outro, instrumental, bridge)
      4. boundary_5fps:  [B, 150]
      5. drop_5fps:      [B, 150]
      6. key_24:         [B, 24]        (0..11 major, 12..23 minor)
      7. style_128:      [B, 128]       (L2-normalized embedding)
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

        if self.export_mode:
            return (beat_50, downbeat_50, activity_5, section_5, boundary_5, drop_5, key_24, style_128)

        return {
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


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

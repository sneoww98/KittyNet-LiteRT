from dataclasses import dataclass

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 441          # 20 ms @ 22050 Hz -> 50 fps
N_MELS = 128
FMIN = 30.0
FMAX = 11000.0
FPS = 50
WINDOW_SECONDS = 30
WINDOW_FRAMES = FPS * WINDOW_SECONDS  # 1500 frames (fixed static shape for LiteRT)
COARSE_STRIDE = 10                    # 50 fps -> 5 fps (150 coarse frames)
COARSE_FRAMES = WINDOW_FRAMES // COARSE_STRIDE  # 150

# V2 Global whole-song constants (1 fps tokens -> 5 fps predictions, up to 8 min = 480s)
GLOBAL_FPS = 1
MAX_GLOBAL_SECONDS = 480
GLOBAL_COARSE_FRAMES = MAX_GLOBAL_SECONDS * 5   # 2400 frames @ 5 fps
V2_SEQ_FEAT_DIM = 166                # frame_dim 160 + 4 stems + beat + downbeat, no projection

# Exact order matching KittyTune's AudioSection.Label / OnnxSectionTracker.Label
SECTION_LABELS = (
    "silence",
    "verse",
    "chorus",
    "intro",
    "outro",
    "instrumental",
    "bridge",
)
NUM_SECTIONS = len(SECTION_LABELS)
NUM_STEMS = 4   # vocal, bass, drums, other
NUM_KEYS = 24   # 0..11 major (C..B), 12..23 minor (Cm..Bm)
STYLE_DIM = 128
NUM_STYLE_TAGS = 195


@dataclass
class ModelConfig:
    n_mels: int = N_MELS
    window_frames: int = WINDOW_FRAMES
    stem_channels: tuple = (16, 32, 48)
    frame_dim: int = 96
    tcn_dilations: tuple = (1, 2, 4, 8)
    token_step: int = 4          # 1500 -> 375 tokens (16x cheaper attention)
    token_dim: int = 224
    num_layers: int = 6
    num_heads: int = 4
    ffn_dim: int = 448
    dropout: float = 0.1
    style_dim: int = STYLE_DIM
    num_tags: int = NUM_STYLE_TAGS
    seq_feat_dim: int = 0        # 0 = v1 (exact 3,064,874 params); 128 = v2_local (emits 1 fps sequence for Global)


@dataclass
class GlobalModelConfig:
    in_dim: int = V2_SEQ_FEAT_DIM
    max_seconds: int = MAX_GLOBAL_SECONDS
    d_model: int = 224
    num_layers: int = 6
    num_heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.15
    style_dim: int = STYLE_DIM
    num_tags: int = NUM_STYLE_TAGS


def make_v1_config() -> ModelConfig:
    """Exact 3,064,874-param lightweight mobile model (~3.1 MB INT8 / ~6.1 MB FP16)."""
    return ModelConfig()


def make_v2_local_config() -> ModelConfig:
    """Sonolys-v3 class local encoder (~11.4M params) + 1 fps sequence summary for whole-song Global stage."""
    return ModelConfig(
        stem_channels=(32, 64, 96),
        frame_dim=160,
        tcn_dilations=(1, 2, 4, 8, 16),
        token_step=4,
        token_dim=384,
        num_layers=8,
        num_heads=8,
        ffn_dim=768,
        dropout=0.1,
        seq_feat_dim=V2_SEQ_FEAT_DIM,
    )


def make_v2_global_config() -> GlobalModelConfig:
    """Whole-song Global Transformer (~2.4M params) attending across up to 8 minutes of track context."""
    return GlobalModelConfig()

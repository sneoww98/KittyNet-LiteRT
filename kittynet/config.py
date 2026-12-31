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

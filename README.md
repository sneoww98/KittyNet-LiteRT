# KittyNet-LiteRT v3 (5-in-1 + SCNet -> Android LiteRT)

Compact **5-in-1** music understanding model (**3,064,874** trainable params; ~6.13 MB FP16 / ~3.06 MB INT8 `.tflite`) for KittyTune's built-in **LiteRT 2.5.0** (`XNNPACK`, 0 MB APK overhead).

## Verified Parity with KittyTune Android App (v3)
- **Beat Mel Frontend (`kittynet/mel.py`):** `0.00e+00` diff vs compiled C++ `mel_spectrogram.cpp` (`Slaney` scale, periodic Hann, `1/sqrt(1024)` norm, `log1p(1000 * max(e, 1e-10))`).
- **SCNet Teacher (`ScnetOnnxTeacher`):** exact `[1, 4, 2049, 476]` rectangular complex STFT matching `OnnxStemSeparator.kt`, reads all 16 output planes, validates 4D input shape at load, and fails closed (`None`) on all-zero outputs.
- **LinkSeg Teacher (`LinkSegOnnxTeacher`):** exact `[N, 1, 64, 64]` input shape, exact `HTK` unit-peak 64-mel filterbank (`< 6e-6` diff vs `OnnxSectionTracker.kt`), edge-clamped 16 382-sample beat windows, and exact 7-class order `(silence, verse, chorus, intro, outro, instrumental, bridge)`.
- **Jamendo Loader:** pins `datasets==2.21.0` + `trust_remote_code=True`, merges all tag fields (`genres`, `instruments`, `moods`, `tags`), and fails loudly if `--cc_commercial_only` is requested without license metadata (`--jamendo_licenses_tsv`).

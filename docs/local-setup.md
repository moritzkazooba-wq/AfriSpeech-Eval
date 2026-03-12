# Local Development Setup

## System Dependencies (uv cannot install these)

### macOS
```bash
brew install ffmpeg  # GSM included; AMR-NB may not be available
# CUDA not available on macOS — CPU-only mode
```

### Ubuntu/Debian
```bash
sudo apt update && sudo apt install -y \
    ffmpeg libavcodec-extra libopencore-amrnb0 libopencore-amrwb0 libgsm1
# For CUDA: follow https://pytorch.org/get-started/locally/
```

### Docker (Recommended — Canonical Environment)
```bash
docker compose up --build  # Everything pre-configured
```

## Python Dependencies
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --all-extras
```

## If ml-extras fails (macOS, unusual CUDA)
```bash
uv sync --extra ml-core --extra api --extra vis
# Then check what's available:
uv run python -c "from afrispeech_eval.capabilities import detect_all; print(detect_all())"
```

## Verify Setup
```bash
make check  # lint + typecheck + unit tests
ffmpeg -codecs 2>/dev/null | grep -E "amr_nb|gsm"  # codec availability
```

## Noise Data for Telephony Degradation

The degradation pipeline requires noise audio files for SNR mixing.
Without them, noise mixing is skipped (logged warning) and presets
lose their noise component.

### Option A: MUSAN corpus (recommended)
```bash
# ~10GB download
wget https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf musan.tar.gz
# Use the noise/ subdirectory:
uv run python -m afrispeech_eval.degradation --input audio.wav --output out.wav \
  --level severe --noise-dir musan/noise/free-sound/
```

### Option B: DNS Challenge noise
```bash
# See https://github.com/microsoft/DNS-Challenge for download instructions
```

### Option C: Quick test (synthetic noise)
The unit tests generate synthetic white noise. For quick local testing
without downloading a corpus, the pipeline works without --noise-dir
(noise mixing is skipped with a warning).

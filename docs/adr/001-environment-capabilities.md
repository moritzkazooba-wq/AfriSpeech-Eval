# ADR-001: Environment Capabilities and Graceful Degradation

## Status

Accepted

## Context

The project depends on system-level tools (ffmpeg with specific codecs, CUDA, compiled Python extensions) that vary across development environments. macOS lacks AMR-NB codecs and CUDA. CI may lack GPU. We need a capability detection strategy that lets the project run everywhere with clear feedback about what's available.

## Decision

### ffmpeg Codec Availability

- Probe ffmpeg codec support once at module import, cache the result.
- Telephony degradation falls back gracefully:
  1. AMR-NB codec available → full GSM simulation
  2. GSM codec available → GSM-only simulation (no AMR-NB)
  3. Neither → downsample-only degradation (8kHz round-trip)
- `afrispeech_eval.capabilities` exposes `detect_all()` returning a typed dict of available features.

### CUDA Optional

- All code runs on CPU. CUDA accelerates inference but is never required.
- GPU-dependent tests gated behind `@pytest.mark.gpu`.

### Compiled Optional Dependencies

- `faster-whisper`, `bitsandbytes`, `onnxruntime` are guarded behind `try/except ImportError`.
- Import failures produce clear install hints via `structlog` warnings.

### Intron API

- Stub mode when `INTRON_API_KEY` env var is unset.
- Benchmark runner skips Intron model with a logged warning, not an error.

### Docker as Canonical Environment

- `Dockerfile` installs ffmpeg with AMR-NB and GSM codec libraries explicitly (`libopencore-amrnb0`, `libopencore-amrwb0`, `libgsm1`).
- Docker is the only environment where all codecs are guaranteed available.

### Memory Measurement

- Memory measurements are approximate under concurrency.
- Reliable measurements require semaphore exclusivity (one model loaded at a time).
- Benchmark results document this limitation.

## Consequences

- Developers on macOS get a degraded but functional experience without Docker.
- CI without GPU can still run unit and integration tests.
- Capability detection adds a small startup cost but prevents cryptic runtime errors.
- Docker requirement for full-fidelity benchmarks means contributors must have Docker installed for reproducible results.

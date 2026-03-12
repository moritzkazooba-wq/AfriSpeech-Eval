# ADR-000: Project Conventions

## Status

Accepted

## Context

Project A (AfriSpeech Eval) needs consistent conventions across all modules for package layout, dependency management, audio handling, concurrency, testing, and error handling. These decisions affect every contributor and downstream project (B and C).

## Decision

### 1. Package Layout

`src/afrispeech_eval/` is the package root. Imports follow `from afrispeech_eval.X import Y`. CLI entry points use `python -m afrispeech_eval.X`.

### 2. Package Management

uv is the project and package manager. `uv.lock` is committed to the repo for deterministic installs. System dependencies (ffmpeg, CUDA drivers) are managed by Docker or OS package managers. No Conda. No hybrid approach.

### 3. Audio Format Contract

At all module boundaries, audio is **mono float32 `torch.Tensor` at 16000 Hz in [-1.0, 1.0]**. Three functions enforce this:

- `load_audio(path) → (Tensor, int)`: load from disk
- `normalize_audio(array, source_sr) → (Tensor, int)`: convert from in-memory numpy/torch (for HuggingFace dataset arrays without temp files)
- `validate_audio(tensor, sr)`: checks contract; controlled by env var `AFRISPEECH_VALIDATE_AUDIO` (default `"1"`; set `"0"` during benchmarks)

**Why 16kHz:** All target models (Whisper, MMS, W2v-BERT, Intron) use 16kHz input. Future models needing different rates resample internally; the boundary contract stays 16kHz.

### 4. Concurrency Model

- **Synchronous** for all CPU/GPU-bound work.
- `concurrent.futures.ThreadPoolExecutor` for parallelism.
- **Async only** in `src/afrispeech_eval/api/`. Nowhere else.

### 5. WER Comparison Convention

Same backend for same-architecture comparisons (transformers for all Whisper WER). Cross-model comparisons use native backends. Throughput benchmarks report **only** latency/throughput, never WER.

### 6. Error Model

Typed exceptions from `afrispeech_eval.exceptions`. Never bare `except:`. `ModelLoadError` and `DatasetUnavailableError` carry actionable hints.

### 7. Dependency Tiers

- `[project.optional-dependencies]`: `ml-core`, `ml-extras` (Linux-gated), `api`, `vis` — feature groups for package consumers.
- `[dependency-groups]`: `dev` — testing/linting, never published.
- `ml-extras` (faster-whisper, bitsandbytes, onnxruntime) gated to Linux via environment markers. They routinely fail on macOS.

### 8. Testing Tiers

- `@pytest.mark.unit`: no network, no GPU, no real files, no optional deps
- `@pytest.mark.integration`: may use network, datasets, codecs
- `@pytest.mark.gpu`: requires CUDA
- `conftest.py` fixtures must **NEVER** import from `afrispeech_eval`

### 9. Degradation Seed Policy

`base_seed + file_index` for per-file variation. Deterministic across runs.

### 10. Spec Deviation Log

- **librosa dropped** from tech stack in favor of torchaudio (same functionality, fewer deps, native PyTorch integration). Spec §4 lists librosa.
- **TTFT measurement:** This project measures batch TTFT (time from `transcribe()` call to first output character), NOT streaming TTFT. Streaming TTFT requires a real-time pipeline (Project B with Pipecat). Spec §3.2 references streaming latency — note this distinction in benchmark results.
- **Augmentation selection:** 50% augmentation uses deterministic index modulo (`sample_index % 2 == 0`), not random selection. Produces identical augmented sets across runs. If training data has ordering bias, shuffle before augmentation. Spec §3.3 says "apply to 50% of training data."
- **Cost formula:** Spec §3.4 uses RTF-based formula. Implementation uses empirically measured `max_concurrent_streams` from throughput benchmark, which is more accurate. Reconciliation documented in `docs/cost-model.md`.
- **Load testing:** k6/locust deferred from v0.1. Throughput module uses internal ThreadPoolExecutor concurrency. API load testing is post-v0.1.

## Consequences

- Strict audio contract adds validation overhead but prevents silent data corruption across module boundaries.
- Linux-gating `ml-extras` means macOS developers cannot test faster-whisper or bitsandbytes locally; they must use Docker.
- Sync-everywhere simplifies debugging but limits API-style patterns to the `api/` package only.
- Deterministic augmentation selection sacrifices randomness for reproducibility.

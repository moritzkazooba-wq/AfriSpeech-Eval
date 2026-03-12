# AfriSpeech Eval — Project Memory

## Project Summary

ASR evaluation framework for West African languages (Hausa, Yoruba, Igbo, Twi, Pidgin).
Benchmarks 5 models × 5 languages × 4 telephony degradation levels. Includes Whisper
fine-tuning pipeline and inference economics model for 6M voice interactions/month.

## Package Manager

- **uv** is the only package manager. No Conda. No pip directly.
- Install all: `uv sync --all-extras`
- Fallback (macOS): `uv sync --extra ml-core --extra api --extra vis`
- `uv.lock` is committed for deterministic installs.
- System deps (ffmpeg, CUDA) via Docker or OS package managers.

## Package Layout

- Source root: `src/afrispeech_eval/`
- Imports: `from afrispeech_eval.X import Y`
- CLI: `python -m afrispeech_eval.X`

## Audio Contract

At all module boundaries: **mono float32 torch.Tensor at 16000 Hz in [-1.0, 1.0]**.
- `load_audio(path)` — from disk
- `normalize_audio(array, source_sr)` — from in-memory numpy/torch
- `validate_audio(tensor, sr)` — checks contract, controlled by `AFRISPEECH_VALIDATE_AUDIO`

## Concurrency

- Synchronous everywhere except `src/afrispeech_eval/api/`.
- `concurrent.futures.ThreadPoolExecutor` for parallelism.
- No async outside `api/`.

## WER Convention

- Same backend (transformers) for same-architecture WER comparisons.
- Cross-model comparisons use native backends.
- Throughput benchmarks report only latency/throughput, never WER.

## Make Commands

All targets use `uv run`:

| Command | What it does |
|---|---|
| `make install` | `uv sync --all-extras` |
| `make install-minimal` | `uv sync --extra ml-core --extra api --extra vis` |
| `make lint` | `uv run ruff check src/ tests/` |
| `make typecheck` | `uv run mypy --strict src/` |
| `make test` | `uv run pytest -m unit -v` |
| `make test-integration` | `uv run pytest -m integration -v` |
| `make test-gpu` | `uv run pytest -m gpu -v` |
| `make check` | lint + typecheck + unit tests |
| `make serve` | `uv run uvicorn afrispeech_eval.api.app:app --reload` |
| `make docker-build` | Build Docker image |
| `make docker-up` | `docker compose up --build -d` |
| `make docker-down` | `docker compose down` |
| `make schemas` | Generate JSON schemas from Pydantic models |

## Coding Rules

- Typed exceptions from `afrispeech_eval.exceptions`. Never bare `except:`.
- `ModelLoadError` and `DatasetUnavailableError` carry actionable hints.
- No async outside `api/`.
- mypy strict mode. ruff for linting.

## Testing

- `@pytest.mark.unit` — no network, no GPU, no real files, no optional deps
- `@pytest.mark.integration` — may use network, datasets, codecs
- `@pytest.mark.gpu` — requires CUDA
- `conftest.py` fixtures must **NEVER** import from `afrispeech_eval`

## Key Decisions

- See `docs/adr/` for architecture decision records
- librosa replaced by torchaudio (ADR-000 §10)
- TTFT is batch, not streaming (ADR-000 §10)
- Degradation seed: `base_seed + file_index` (ADR-000 §9)

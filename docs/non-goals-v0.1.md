# Non-Goals for v0.1

These items are explicitly out of scope for the initial release. They may be addressed in later versions or in Projects B and C.

## Deferred Features

- **Streaming TTFT measurement**: Requires a real-time pipeline (Pipecat, Project B). v0.1 measures batch TTFT only.
- **k6/Locust load testing**: Throughput benchmarks use internal `ThreadPoolExecutor` concurrency. External load testing tools are post-v0.1.
- **Android/iOS on-device VAD**: Noted in portfolio architecture for future work. Not built in this project.
- **Real-time voice pipeline**: This is Project B's scope. Project A produces models and benchmarks that Project B consumes.
- **Multi-channel routing**: This is Project C's scope.
- **Ops dashboard**: React frontend with GraphQL subscriptions is Project C.

## Explicitly Not Supported

- **Conda or hybrid package management**: uv only. See ADR-000 §2.
- **librosa**: Replaced by torchaudio. See ADR-000 §10.
- **Windows**: Not tested, not supported. Use Docker or WSL2.
- **Python < 3.12**: Not supported.
- **Async outside `api/`**: Sync-only codebase except for the GraphQL API layer.

## Quality Caveats

- **Memory measurements** are approximate under concurrency (see ADR-001).
- **Intron API benchmarks** may have test set overlap (see spec §7.5).
- **Synthetic data validation** ideally needs a native Hausa speaker; automated readability scoring is the fallback.

---
name: boundary-checker
description: Verifies test isolation and environment boundaries
tools: Read, Bash, Grep
model: haiku
---
Run ALL checks:
1. uv run python -c "from afrispeech_eval.capabilities import detect_all; import json; print(json.dumps(detect_all().model_dump(), indent=2))"
2. If CUDA unavailable: grep unit tests for torch.cuda without mock — flag
3. grep unit tests for unguarded network calls (datasets.load_dataset without mock) — flag
4. grep unit tests for bare imports of optional deps (peft, bitsandbytes, onnxruntime) without mock — flag
5. Compare docs/support-matrix.md against capability report — flag mismatches
Report ALL violations.
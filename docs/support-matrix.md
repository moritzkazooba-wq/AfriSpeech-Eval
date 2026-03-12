# Support Matrix

## Environment Support

| Feature | macOS (dev) | Ubuntu/Debian | Docker (canonical) | CI (GitHub Actions) |
|---|---|---|---|---|
| Core evaluation | Yes | Yes | Yes | Yes |
| ffmpeg (basic) | Yes (brew) | Yes (apt) | Yes | Yes |
| AMR-NB codec | No¹ | Yes | Yes | No² |
| GSM codec | Yes | Yes | Yes | Yes |
| CUDA / GPU inference | No | Yes³ | Yes³ | No⁴ |
| faster-whisper | No | Yes | Yes | No⁴ |
| bitsandbytes (INT8) | No | Yes | Yes | No⁴ |
| onnxruntime | Yes | Yes | Yes | Yes |
| Full telephony degradation | Partial⁵ | Yes | Yes | Partial⁵ |
| Throughput benchmarks | CPU only | Full | Full | No |
| GraphQL API | Yes | Yes | Yes | Yes |

### Notes

1. Homebrew ffmpeg typically lacks `libopencore-amrnb`. Degradation falls back to GSM or downsample-only.
2. CI uses Ubuntu but codec availability depends on runner image. GSM usually available; AMR-NB may not be.
3. Requires NVIDIA GPU with CUDA 12.4+ drivers installed.
4. GitHub Actions standard runners lack GPU. Self-hosted runners with GPU can run `@pytest.mark.gpu` tests.
5. Noise mixing and sample rate conversion work; AMR-NB codec simulation may be unavailable.

## Model Support

| Model | Self-hosted | API | GPU Required | Optional Dep Group |
|---|---|---|---|---|
| Whisper-small | Yes | No | No (slow on CPU) | ml-core |
| Whisper-large-v3 | Yes | No | Yes (practical) | ml-core |
| MMS-1B | Yes | No | Yes (practical) | ml-core |
| W2v-BERT 2.0 | Yes | No | Yes (practical) | ml-core |
| Intron Sahara v2 | No | Yes | N/A | (base httpx) |
| faster-whisper variants | Yes | No | No (slow on CPU) | ml-extras |

## Python Version

| Version | Status |
|---|---|
| 3.12+ | Supported |
| 3.11 | Not supported |
| 3.10 | Not supported |

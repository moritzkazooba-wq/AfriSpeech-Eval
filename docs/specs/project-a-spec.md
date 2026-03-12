# Project A: AfriSpeech Eval — ASR Benchmark, Fine-Tuning & Inference Economics

## Session Instructions

This is a self-contained project spec. For shared background (scale numbers, research findings, tech stack rationale), also include `00-PORTFOLIO-CONTEXT.md` in the session.

**When starting a new session, say:** “I’m working on Project A from this spec. [Paste this file and optionally the context doc]. I want to [specific task].”

-----

## 1. Project Summary

**What:** A reproducible ASR evaluation framework for West African languages, combined with a Whisper fine-tuning pipeline and an inference economics model that answers the production question: at 6M voice interactions/month, should you self-host ASR or use Intron Sahara v2’s API?

**Why this matters for the JD:** The role requires “experimenting with, evaluating, and integrating the latest voice and text models.” This project demonstrates the full evaluation-to-deployment pipeline: benchmark → fine-tune → quantize → cost-model → production decision.

**What makes it not a toy:** The benchmark doesn’t just measure WER on clean audio. It measures WER on telephony-degraded audio (GSM codec, background noise, packet loss), measures inference throughput per GPU (concurrent streams), and produces a cost model that maps to 10M interactions/month.

-----

## 2. Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Evaluation Pipeline                     │
│                                                         │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────────┐ │
│  │ Datasets  │→│ Degrader   │→│ ASR Model Runner     │ │
│  │ FLEURS    │  │ GSM codec  │  │ Whisper-small       │ │
│  │ CommonVoice│ │ Noise mix  │  │ MMS-1B              │ │
│  │ WAXAL     │  │ Packet loss│  │ W2v-BERT 2.0        │ │
│  └──────────┘  └───────────┘  │ Intron Sahara v2 API │ │
│                                └──────────┬───────────┘ │
│                                           │             │
│  ┌────────────────────────────────────────▼───────────┐ │
│  │              Evaluation Engine                      │ │
│  │  WER per language × model × degradation level      │ │
│  │  Throughput: concurrent streams per GPU             │ │
│  │  Latency: time-to-first-token under load           │ │
│  │  Cost: $/minute self-hosted vs API                  │ │
│  └────────────────────────────────────────────────────┘ │
│                          │                               │
│  ┌───────────────────────▼────────────────────────────┐ │
│  │           GraphQL API (Strawberry + FastAPI)         │ │
│  │  query { benchmarkResults(lang, model, degradation) }│ │
│  │  query { costModel(monthlyMinutes, gpuType) }       │ │
│  └─────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                Fine-Tuning Pipeline                      │
│                                                         │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────────┐ │
│  │ Training  │→│ Whisper    │→│ Evaluation            │ │
│  │ Data      │  │ LoRA      │  │ WER on test sets     │ │
│  │ Real+Synth│  │ Fine-tune │  │ INT8 quantization    │ │
│  │ Telephony │  │           │  │ Throughput benchmark  │ │
│  │ Augmented │  └───────────┘  └──────────────────────┘ │
│  └──────────┘                                           │
└─────────────────────────────────────────────────────────┘
```

-----

## 3. Detailed Components

### 3.1 Dataset Preparation

**Source datasets:**

- **FLEURS** (Google): Multilingual evaluation set. Hausa, Yoruba, Igbo included. ~12h per language.
- **CommonVoice** (Mozilla): Community-collected. Hausa has ~20h validated. Yoruba, Igbo smaller.
- **WAXAL** (Google, Feb 2026): 1,250h ASR across 21 African languages. Includes Hausa, Igbo, Yoruba, Twi, Pidgin. This is the most recent and comprehensive dataset.
- **AfriSpeech** (Intron-curated): Used in IJCNLP-AACL 2025 benchmark. African-accented English.

**Telephony degradation pipeline:**
Apply to all test audio to simulate real 2G/3G call conditions:

1. **GSM codec simulation:** Encode/decode through AMR-NB (4.75-12.2 kbps) using ffmpeg or pydub. This is the actual codec used on 2G voice calls in West Africa.
1. **Background noise mixing:** Mix with noise profiles (street, market, indoor crowd) at SNR levels of 5dB, 10dB, 15dB, 20dB. Source noise from MUSAN or DNS Challenge datasets.
1. **Packet loss simulation:** Drop random 20ms audio frames at rates of 1%, 3%, 5%, 10%. Simulates RTP packet loss on congested networks.
1. **Sample rate conversion:** Downsample to 8kHz (telephony standard) and back to 16kHz (ASR input). Tests model robustness to resampling artifacts.

Each test sample gets evaluated at 4 degradation levels: clean, mild (15dB SNR + 1% loss), moderate (10dB SNR + 3% loss), severe (5dB SNR + 10% loss + AMR-NB 4.75kbps).

### 3.2 ASR Model Benchmark

**Models to evaluate:**

|Model           |Source              |Size                |Why Include                                          |
|----------------|--------------------|--------------------|-----------------------------------------------------|
|Whisper-small   |OpenAI (HuggingFace)|244M params         |Mid-resource baseline; best for 50-500h data regime  |
|Whisper-large-v3|OpenAI (HuggingFace)|1.5B params         |Upper bound on accuracy                              |
|MMS-1B          |Meta (HuggingFace)  |1B params           |Most data-efficient for <50h; covers 1,100+ languages|
|W2v-BERT 2.0    |Meta (HuggingFace)  |600M params         |Strong with n-gram LM decoding                       |
|Intron Sahara v2|Intron API          |Unknown (commercial)|Production target; built for African speech          |

**Metrics per model × language × degradation level:**

- **WER** (Word Error Rate) — primary accuracy metric
- **CER** (Character Error Rate) — useful for agglutinative languages
- **RTF** (Real-Time Factor) — how fast inference runs relative to audio duration
- **TTFT** (Time To First Token) — critical for streaming latency
- **Memory footprint** — RAM/VRAM per model instance

**Throughput benchmark (self-hosted models only):**

- Run on a single NVIDIA A10G (24GB VRAM) — the standard GCP inference GPU
- Measure max concurrent streaming sessions before latency degrades past 500ms
- Test at batch sizes 1, 2, 4, 8, 16
- Report: sessions/GPU and cost/minute = (GPU $/hour) / (sessions × 60)

### 3.3 Fine-Tuning Pipeline (Whisper-Hausa)

**Training data:**

- WAXAL Hausa ASR data (~estimated 50-100h based on WAXAL distribution)
- CommonVoice Hausa (~20h validated)
- FLEURS Hausa (~12h)
- Apply telephony augmentation to 50% of training data

**Synthetic data experiment:**

- Generate Hausa sentences using Claude/GPT-4o (validate readability score >5.0/7.0)
- Synthesize speech using fine-tuned YourTTS or XTTS-v2 on BibleTTS Hausa data
- Create training sets at real:synthetic ratios of 1:0, 1:1, 1:2, 1:4
- Measure WER impact of each ratio (reproducing CLEAR Global methodology)

**Fine-tuning approaches (compare):**

1. **Full fine-tune** of Whisper-small on Hausa data
1. **LoRA fine-tune** (rank 8, 16, 32) — measure WER vs compute tradeoff
1. **LoRA + INT8 quantization** — measure WER degradation and throughput improvement

**Evaluation:**

- WER on FLEURS Hausa test set (clean + telephony-degraded)
- WER on CommonVoice Hausa test set
- Compare fine-tuned model vs base Whisper-small vs Intron Sahara v2 API
- Inference throughput benchmark on A10G (same methodology as section 3.2)

### 3.4 Inference Economics Model

This is the deliverable that makes the project production-relevant.

**Variables:**

- Monthly voice interactions: 6M (60% of 10M)
- Average audio duration: 90 seconds per interaction
- Total monthly inference minutes: 9M minutes
- Language distribution: 40% Hausa, 25% Yoruba, 15% Igbo, 10% English, 10% other

**Cost scenarios:**

|Scenario                                                       |Monthly Cost Formula                               |
|---------------------------------------------------------------|---------------------------------------------------|
|Intron Sahara v2 API                                           |9M minutes × Intron $/minute (get from API pricing)|
|Self-hosted Whisper-small (A10G)                               |(9M / (RTF × 60 × 24 × 30)) GPUs × GPU $/month     |
|Self-hosted Whisper-small INT8 (A10G)                          |Same formula with improved RTF                     |
|Hybrid: Intron for tail languages, self-hosted for Hausa/Yoruba|Weighted combination                               |

**Output:** Break-even analysis showing at what monthly volume self-hosting becomes cheaper than API, accounting for engineering overhead of model management.

### 3.5 GraphQL API

The benchmark results and cost model are served via a Strawberry GraphQL API. This is intentionally over-engineered for a benchmark project — the point is to demonstrate the JD’s GraphQL stack in context.

```python
# Schema sketch (Strawberry + FastAPI)
@strawberry.type
class BenchmarkResult:
    model: str
    language: str
    degradation: str  # clean, mild, moderate, severe
    wer: float
    cer: float
    rtf: float
    ttft_ms: float
    memory_mb: float

@strawberry.type
class CostEstimate:
    scenario: str
    monthly_minutes: int
    monthly_cost_usd: float
    cost_per_minute_usd: float
    gpus_required: Optional[int]
    break_even_vs_api: Optional[int]  # monthly minutes

@strawberry.type
class Query:
    @strawberry.field
    async def benchmark_results(
        self,
        language: Optional[str] = None,
        model: Optional[str] = None,
        degradation: Optional[str] = None,
    ) -> list[BenchmarkResult]: ...

    @strawberry.field
    async def cost_model(
        self,
        monthly_minutes: int,
        gpu_type: str = "a10g",
    ) -> list[CostEstimate]: ...
```

-----

## 4. Tech Stack

|Component       |Technology                         |Version            |
|----------------|-----------------------------------|-------------------|
|Language        |Python 3.12+                       |mypy strict        |
|ASR inference   |transformers, faster-whisper       |Latest             |
|Fine-tuning     |transformers + peft (LoRA)         |Latest             |
|Quantization    |bitsandbytes, onnxruntime          |Latest             |
|Audio processing|torchaudio, pydub, librosa         |Latest             |
|API             |FastAPI + Strawberry GraphQL       |Latest             |
|Data validation |Pydantic v2                        |Latest             |
|Evaluation      |jiwer (WER/CER computation)        |Latest             |
|Load testing    |k6 or locust (for API + throughput)|Latest             |
|Containerization|Docker                             |Multi-stage build  |
|CI              |GitHub Actions                     |mypy + ruff + tests|

-----

## 5. Deliverables

|#|Deliverable                                                     |Format                 |
|-|----------------------------------------------------------------|-----------------------|
|1|Telephony degradation pipeline                                  |Python package with CLI|
|2|Benchmark results: 5 models × 5 languages × 4 degradation levels|JSON + GraphQL API     |
|3|Fine-tuned Whisper-Hausa model (LoRA)                           |HuggingFace model card |
|4|INT8 quantized variant                                          |ONNX model             |
|5|Throughput benchmark: sessions/GPU for each model               |Report                 |
|6|Inference economics calculator                                  |Interactive via GraphQL|
|7|Synthetic data experiment results                               |Blog post / README     |
|8|Complete repo with CI, Docker, docs                             |GitHub                 |

-----

## 6. Milestones

|Week|Focus                                                         |Exit Criteria                                                    |
|----|--------------------------------------------------------------|-----------------------------------------------------------------|
|1   |Dataset collection + telephony degradation pipeline           |Can degrade any audio file at 4 levels; pipeline tested on FLEURS|
|2   |Benchmark framework + run all models on clean + degraded audio|WER table for all model × language × degradation combinations    |
|3   |Whisper-Hausa fine-tuning (full + LoRA + quantization)        |3 model variants trained; WER compared on test sets              |
|4   |Synthetic data experiment + throughput benchmark              |Synthetic data impact measured; sessions/GPU for all models      |
|5   |GraphQL API + cost model + documentation                      |API serving results; cost model produces break-even analysis     |

-----

## 7. Key Technical Decisions to Make During Implementation

1. **Intron API access:** Need to sign up for Intron Sahara v2 API. Check pricing tiers — the benchmark needs enough volume to be meaningful but not expensive. May need to request academic/evaluation access.
1. **Whisper variant selection:** The benchmark shows Whisper-small as the sweet spot for mid-resource (50-500h). But for production inference, faster-whisper (CTranslate2 backend) gives 4-8x speedup over vanilla HuggingFace — use this for throughput benchmarks.
1. **Synthetic data quality:** The CLEAR Global research showed LLMs struggle with very low-resource languages (generating wrong languages entirely). For Hausa (a relatively well-resourced African language), quality should be adequate. Validate with a native speaker if possible, or use automated readability scoring.
1. **GPU availability:** A10G is the standard on GCP (g2-standard-4 instance). For benchmarking, a single GPU is sufficient. For throughput testing, use the same instance type that would be used in production.
1. **Evaluation fairness:** Intron Sahara v2 has been trained on African speech data that may overlap with test sets. Note this caveat in results — the benchmark measures practical deployment accuracy, not controlled research accuracy.

-----

## 8. How This Connects to Projects B and C

- **Project B** will use the fine-tuned Whisper-Hausa model (or Intron API, based on the cost model) as the ASR component in the Pipecat voice pipeline.
- **Project B** will use the throughput benchmarks to size the GPU node pool in Kubernetes.
- **Project C** will use the cost-per-minute figures to build the cost tracking in the ops dashboard.
- The GraphQL schema patterns established here (Strawberry + FastAPI) carry over to Projects B and C.

-----

## 9. Research References

- Musinguzi et al. “Benchmarking ASR Models for African Languages” (arxiv 2512.10968, Dec 2025)
- Sunbird AI. “How much speech data is necessary for ASR in African languages?” (arxiv 2510.07221, Oct 2025)
- Sharma et al. “Fine-tuning Whisper Tiny for Swahili ASR” (AfricaNLP 2025)
- Gete et al. “Whispering in Amharic: Fine-tuning Whisper for Low-resource Language” (arxiv 2503.18485, Mar 2025)
- Daouad et al. “Efficient fine-tuning of Whisper for Amazigh ASR: Leveraging LoRA” (Springer, Feb 2026)
- CLEAR Global. “Toward more scalable speech technology for African languages” (Aug 2025)
- WAXAL dataset paper (arxiv 2602.02734, Feb 2026)
- Intron Sahara v2 launch (multiple sources, March 5-11, 2026)
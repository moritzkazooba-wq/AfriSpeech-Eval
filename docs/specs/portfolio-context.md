# Portfolio Context: AI Support Automation for West Africa

## Purpose of This Document

This document provides shared context for a portfolio of three technical projects. Each project has its own self-contained spec (Project A, B, C). This document should be included when starting a new session on ANY of the three projects to provide background, motivation, and shared architectural decisions.

## What This Portfolio Is For

These projects form a technical portfolio targeting an **Applied AI Scientist** role on a Support Automation product team. The role requires building AI models and agent systems that ship into real products, specifically autonomous voice and digital agents powering **10M+ customer interactions per month across West Africa**.

The JD explicitly calls out three hard constraints:

- Poor connectivity (predominantly 2G/3G)
- Low literacy (voice-first interaction required)
- Languages with little training data (Hausa, Yoruba, Igbo, Twi, Pidgin, etc.)

The portfolio must demonstrate that **latest research can be translated into POC and MVP** while credibly addressing production scale.

## Scale Numbers (Reference These Everywhere)

|Metric                           |Value                       |
|---------------------------------|----------------------------|
|Monthly interactions             |10M+                        |
|Daily interactions               |~333K                       |
|Hourly average                   |~14K                        |
|Peak hourly (3-4x multiplier)    |40-55K                      |
|Peak concurrent sessions         |700-900                     |
|Estimated voice share            |~60% (6M voice/month)       |
|Estimated daily ASR calls        |~200K                       |
|Peak concurrent ASR streams      |2-3K                        |
|Daily LLM calls (agent reasoning)|1-1.5M                      |
|Target cost per interaction      |<$0.15                      |
|Target voice-to-voice latency    |<800ms on 3G+, <1500ms on 2G|

## JD Tech Stack (Must Be Used In Projects)

|Component     |JD Technology       |How It Maps to the Architecture                                                                               |
|--------------|--------------------|--------------------------------------------------------------------------------------------------------------|
|Backend       |Python 3 + mypy     |Pipecat orchestration, agent logic, API resolvers                                                             |
|API layer     |GraphQL             |Strawberry + FastAPI; tool-use contract between agents and backends; real-time subscriptions for ops dashboard|
|Android       |Kotlin/Jetpack      |Future on-device VAD; noted in architecture, not built in portfolio                                           |
|iOS           |Swift/SwiftUI       |Same as above                                                                                                 |
|Web frontend  |TypeScript/React    |Operations dashboard with live metrics via GraphQL subscriptions                                              |
|Database      |Postgres/CockroachDB|Postgres for session state; CockroachDB for multi-region customer data                                        |
|Infrastructure|GCP/Terraform       |GKE with GPU+CPU node pools; Terraform modules for reproducible deployment                                    |
|Orchestration |Kubernetes          |Stateful Pipecat pod management; custom-metric HPA; warm pod pools                                            |

## Key Research Findings (Cite in Projects)

### ASR for African Languages

- **Benchmark (Dec 2025, arxiv 2512.10968):** Across 13 African languages, MMS and W2v-BERT are most data-efficient in very low-resource regimes (<50h), XLS-R scales best with more data (100h+), Whisper performs best in mid-resource conditions (50-500h).
- **Data scaling (Oct 2025, arxiv 2510.07221):** Practical ASR (WER <13%) achievable with 50 hours of training data for Bantu languages. Data quality (noisy ground truth) caused 38.6% of high-error cases — curation matters as much as volume.
- **LoRA fine-tuning (Feb 2026, Springer):** LoRA variants for Whisper fine-tuning on low-resource languages reduce computational demands without compromising performance.
- **Intron Sahara v2 (March 2026):** 24 African languages, 500+ African English accents, 57 total languages. Trained on 14M+ audio clips, 50K+ hours, 40K+ speakers. Outperforms GPT-4, Gemini, Whisper on African speech benchmarks. First bilingual Swahili-English ASR. First Hausa TTS model. Offline deployment via NVIDIA partnership. API integration in ~5 minutes.

### TTS for African Languages

- **WAXAL corpus (Feb 2026):** 1,250h ASR + 180h TTS data across 21 African languages. TTS data for Hausa, Igbo, Yoruba. ~16h per voice actor across 10 languages.
- **Afro-TTS (Interspeech 2024):** 86 African English accents, 1,000 personas via speaker interpolation. VITS-based model.
- **Synthetic data pipeline (CLEAR Global, Aug 2025):** LLM-generated text → fine-tuned TTS → synthetic speech → ASR training. 500h synthetic data per language. For Hausa, synthetic can partially replace real data. For low-resource languages, 1:2 to 1:4 real:synthetic ratios help.

### Voice Agent Architecture

- **Production standard:** Cascaded pipeline (STT → LLM → TTS) orchestrated by Pipecat. 500-800ms voice-to-voice round trip. Speech-to-speech models emerging but not production-ready.
- **Pipecat:** Open-source Python framework. 40+ AI service integrations. WebRTC and telephony transport. Silero VAD. Turn-taking and interruption handling. Pipecat Cloud for managed deployment.
- **Multi-agent pattern:** Orchestrator-worker accounts for ~70% of production multi-agent deployments. LangGraph for graph-based workflows with typed state channels.

### West African Infrastructure

- **Connectivity:** 600M+ in Sub-Saharan Africa remain offline. Africa has <1% of global data center capacity.
- **USSD:** Handles 70%+ of mobile money interactions in Africa. Zero data cost, works on any GSM phone. Africa’s Talking API for USSD/SMS integration.
- **Smartphones:** GSMA projects 81% penetration in Africa by 2030 (up from 51% in 2023).
- **Channel strategy:** No single channel covers every user. Voice for trust and low-literacy. WhatsApp for smartphone users. USSD for feature phones. SMS for universal reliability.

### GCP/Kubernetes for AI Agents

- **GKE Pod Snapshots:** Checkpoint and restore running pods; reduces cold-start from minutes to seconds. Critical for warm Pipecat pod pools.
- **GKE native custom metrics HPA (March 2026):** Scale on application signals (active_voice_sessions) instead of CPU. Removes dependency on external monitoring for scaling decisions.
- **GKE Buffers API:** Pre-provisioned, ready-to-use node capacity. Near-instantaneous compute availability for burst handling.
- **CockroachDB multi-region:** REGIONAL BY ROW for user data (keeps data close to users). GLOBAL tables for reference data (replicated everywhere). Follower reads for low-latency reads from nearest replica.

## Three Projects Overview

|Project                  |Focus                                             |Primary JD Signals                                                         |
|-------------------------|--------------------------------------------------|---------------------------------------------------------------------------|
|**A: AfriSpeech Eval**   |ASR evaluation + fine-tuning + inference economics|“Experiment with, evaluate, and integrate the latest voice and text models”|
|**B: Hausa Voice Swarm** |Voice agent + multi-agent orchestration at scale  |“Architect autonomous voice agents”; “Own problems end-to-end”             |
|**C: Resilient Channels**|Adaptive multi-channel routing + ops dashboard    |“Build for the hardest edge cases: poor connectivity, low literacy”        |

## How Projects Connect

```
Project A (Evaluation + ML)
    │
    ├── Produces: fine-tuned Whisper-Hausa model
    ├── Produces: inference throughput benchmarks
    ├── Produces: cost model (self-hosted vs API)
    │
    ▼
Project B (Voice Agent + Multi-Agent)
    │
    ├── Consumes: ASR model from Project A (or Intron API)
    ├── Implements: Pipecat voice pipeline
    ├── Implements: LangGraph multi-agent orchestration
    ├── Implements: GraphQL tool-use API (Strawberry)
    ├── Deploys on: GKE with Terraform
    │
    ▼
Project C (Channel Router + Ops Dashboard)
    │
    ├── Wraps: Project B voice agent as one channel
    ├── Adds: WhatsApp, USSD, SMS channels
    ├── Implements: Kafka event bus for channel events
    ├── Implements: Redis session store for cross-channel state
    ├── Implements: React ops dashboard with GraphQL subscriptions
    └── Demonstrates: Session survival under network failures
```

## Conventions Across All Projects

- **Python 3.12+**, mypy strict mode, ruff for linting
- **Async throughout** — no blocking calls on the event loop
- **Typed everything** — Pydantic models for all data structures
- **GraphQL via Strawberry** — typed schema shared between agents and frontend
- **Docker + Kubernetes** — every component containerized
- **Terraform** — all infrastructure as code
- **Load testing** — k6 or Locust for concurrent session simulation
- **Cost tracking** — every project includes a $/interaction breakdown
- **Prometheus metrics** — every service exports custom metrics
- **GitHub repo structure:**
  
  ```
  project-name/
  ├── src/                  # Application code
  ├── infrastructure/       # Terraform modules
  ├── k8s/                  # Kubernetes manifests
  ├── tests/                # Unit + integration tests
  ├── benchmarks/           # Load tests + evaluation scripts
  ├── docs/                 # Architecture decisions, cost models
  ├── pyproject.toml        # mypy strict, ruff, dependencies
  ├── Dockerfile
  ├── docker-compose.yml    # Local development
  └── README.md             # Research motivation + results
  ```

## How to Use These Specs in a New Session

Paste the relevant project spec into a new Claude session. Each spec is self-contained but references this context document for shared background. If the LLM needs more context on research findings, tech stack rationale, or scale numbers, paste this document alongside the project spec.

Start the session with: “I’m working on [Project A/B/C] from this spec. Here’s the context document and the project spec. I want to [specific task].”
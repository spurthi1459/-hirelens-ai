# HireLens AI

**A resume-grounded, voice-based AI technical interviewer with adaptive questioning and structured candidate evaluation.**

[![Live Demo](https://img.shields.io/badge/Live-Demo-2563eb)](https://hirelens-ai-1-7032.onrender.com) ![Python](https://img.shields.io/badge/Python-3.11+-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688) ![React](https://img.shields.io/badge/React-TypeScript-61DAFB) ![LiveKit](https://img.shields.io/badge/LiveKit-Voice-555555)

## Overview

HireLens AI conducts real-time technical interviews tailored to a candidate's resume and job requirements. Instead of relying on a fixed questionnaire or an unrestricted chatbot, it combines an LLM-powered voice agent with explicit interview policies, skill coverage tracking, resume retrieval and evidence-based assessment.

The project explores how to build a complete agentic AI application, from document ingestion and conversational orchestration to persistent interview sessions, evaluation reports and cloud deployment.

## Live demo

- **Application:** [Open HireLens AI](https://hirelens-ai-1-7032.onrender.com)
- **Backend API:** [Swagger documentation](https://hirelens-ai-zqyb.onrender.com/docs)
- **Service health:** [Health endpoint](https://hirelens-ai-zqyb.onrender.com/health)

Demo access requires an access code. Contact the project author for access. The backend uses Render's free tier, so the first request after inactivity may take longer than usual.

## Key features

- Real-time voice interviews with speech recognition, speech synthesis and interruption handling.
- Personalized technical questions based on resume content and job requirements.
- Adaptive follow-ups, skill coverage tracking and policy-controlled interview progression.
- Hybrid resume retrieval combining semantic similarity and keyword matching.
- Resume claim prioritization and evidence collection for assessment.
- Structured evaluation reports, transcripts and interview history.
- Interview checkpointing, session recovery and report retry mechanisms.
- JWT authentication, resource ownership checks, demo quotas and login rate limiting.

## System architecture

``` mermaid
flowchart TD
    U[Candidate] --> F[React and TypeScript frontend]
    F -->|REST API| A[FastAPI backend]
    A --> D[(Neon PostgreSQL)]
    A -->|Room token and agent dispatch| L[LiveKit Cloud]
    F <-->|Real-time audio| L
    L <--> W[HireLens voice worker]
    W --> S[Deepgram STT]
    W --> G[Gemini 2.5 Flash]
    W --> T[Deepgram TTS]
    W --> V[Silero VAD]
    W --> P[Interview policy and agent tools]
    P --> R[Hybrid resume retrieval]
    W -->|Session state and transcript| D
    A --> E[Report generation and evaluation]
    E --> D
```

The REST API manages application resources and interview lifecycle operations. LiveKit handles real-time audio and agent dispatch, while the voice worker runs the interview logic independently of the frontend and API service.

## Interview workflow

1.  Authenticate using an owner or demo access code.
2.  Provide job requirements and upload a resume.
3.  Parse and chunk the resume, identify claims and prepare retrieval data.
4.  Create an interview session and connect to a LiveKit room.
5.  Conduct a voice interview, adapting questions to job requirements, candidate responses and skill coverage.
6.  Track evidence, enforce interview limits and persist session progress.
7.  Finalize the transcript and generate a structured assessment report.
8.  Review the report and interview history.

## Technical implementation

### Agentic interview orchestration

The interviewer combines LLM reasoning and tool calling with deterministic Python policies. Interview state, skill coverage, follow-up limits and termination rules are managed by application logic rather than relying solely on prompting.

| Agent tool             | Responsibility                                             |
|------------------------|------------------------------------------------------------|
| `get_coverage_state`   | Inspect current skill coverage and interview progress      |
| `update_coverage`      | Record skill assessment and supporting evidence            |
| `search_resume`        | Retrieve relevant candidate resume content                 |
| `get_job_requirements` | Access role-specific requirements                          |
| `end_interview`        | Request interview completion subject to application policy |

The interview modules also address clarification questions, incomplete answers, skipped questions, resume claims and question recovery. These mechanisms support a more controlled conversation than a fixed question list.

### Hybrid resume retrieval

``` mermaid
flowchart LR
    A[Resume] --> B[Parsing and section-aware chunking]
    B --> C[Claim identification]
    C --> D[Keyword index]
    C --> E[FastEmbed embeddings]
    Q[Agent search query] --> D
    Q --> E
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Claim-aware ranking]
    G --> H[Relevant resume context]
```

- **Embedding model:** `BAAI/bge-small-en-v1.5` through FastEmbed (384 dimensions).
- **Keyword retrieval:** token-based matching with IDF weighting.
- **Semantic retrieval:** normalized embeddings and cosine similarity.
- **Hybrid ranking:** Reciprocal Rank Fusion (RRF), with claim prioritization.
- **Resilience:** keyword retrieval remains available when semantic retrieval fails.

The resume index is built in memory for interview use; a separate hosted vector database is not required. PostgreSQL provides persistent application storage.

### Real-time voice pipeline

``` mermaid
flowchart LR
    A[Candidate speech] --> B[LiveKit audio]
    B --> C[Deepgram Nova-3 STT]
    C --> D[Gemini 2.5 Flash]
    D <-->|Tool calls and results| E[Interview tools]
    D --> F[Deepgram Aura-2 TTS]
    F --> G[LiveKit audio response]
```

Silero voice activity detection, endpointing and interruption handling support conversational turn-taking. Technical keyterms can be supplied to speech recognition to improve recognition of relevant terminology.

### Evaluation and reporting

The reporting layer uses interview transcripts, assessment context, skill coverage and collected evidence to produce structured evaluations. Dedicated modules handle rubric definitions, evaluation, report validation, completeness checks and HTML report generation. Report retry and transcript recovery services support recovery from failures.

HireLens is an interview-assistance prototype, not a validated automated hiring decision system. Its evaluations should be reviewed by a human.

## Technology stack

| Layer               | Technologies                                                        |
|---------------------|---------------------------------------------------------------------|
| Frontend            | React, TypeScript, Vite, LiveKit client                             |
| Backend             | Python, FastAPI, Pydantic, SQLAlchemy                               |
| LLM                 | Google Gemini 2.5 Flash                                             |
| Voice               | LiveKit Agents, Deepgram Nova-3, Deepgram Aura-2 Thalia, Silero VAD |
| Retrieval           | FastEmbed, BGE embeddings, NumPy, hybrid ranking                    |
| Document processing | pypdf, resume parsing and chunking                                  |
| Database            | PostgreSQL (Neon), Alembic                                          |
| Authentication      | JWT, access-code authentication                                     |
| Testing             | pytest, pytest-asyncio                                              |
| Infrastructure      | Docker, Render, LiveKit Cloud, uv                                   |

## Security and usage controls

- Signed, expiring JWTs with owner and demo identities.
- Resource ownership checks for protected application resources.
- Login rate limiting and environment-based secret configuration.
- Configurable CORS allowlist.
- Transaction-protected global demo quota using PostgreSQL advisory locks.

| Interview limit   |      Owner |      Demo |
|-------------------|-----------:|----------:|
| Maximum duration  | 15 minutes | 5 minutes |
| Maximum questions |         12 |         6 |
| Timer warning     | 14 minutes | 4 minutes |

The configured global demo quota is 10 interviews per UTC day. These are application-level controls, not guarantees of provider billing limits.

## Repository structure

``` text
hirelens/
├── agent/          # Voice worker, tools, interview state and policies
├── api/            # FastAPI routes, authentication, services and DB models
├── ingest/         # Resume parsing, chunking, embeddings and retrieval
├── report/         # Evaluation, rubrics, validation and report generation
├── frontend/       # React + TypeScript web application
├── alembic/        # Database migrations
├── data/           # Sample job and resume data
├── tests/          # Automated tests
├── src/hirelens/   # Python package
├── Dockerfile      # Voice worker container
├── Dockerfile.api  # API container
├── .env.example    # Backend and agent configuration template
├── pyproject.toml  # Python project configuration
└── uv.lock         # Locked Python dependencies
```

## Local development

### Prerequisites

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/)
- Node.js and npm compatible with the frontend dependencies
- PostgreSQL database
- LiveKit, Google Gemini and Deepgram credentials

### 1. Clone and install

``` bash
git clone https://github.com/spurthi1459/-hirelens-ai.git
cd -hirelens-ai
uv sync --locked
```

### 2. Configure environment variables

Copy `.env.example` to `.env` in the repository root. On PowerShell:

``` powershell
Copy-Item .env.example .env
```

Populate the configuration using your own credentials. See `.env.example` for the complete template.

| Variable                                               | Purpose                                             |
|--------------------------------------------------------|-----------------------------------------------------|
| `DATABASE_URL`                                         | PostgreSQL connection URL                           |
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | LiveKit connection and authentication               |
| `GOOGLE_API_KEY`, `GEMINI_MODEL`                       | Gemini configuration                                |
| `DEEPGRAM_API_KEY`                                     | Speech service credentials                          |
| `DEEPGRAM_STT_MODEL`, `DEEPGRAM_TTS_MODEL`             | Speech model selection                              |
| `AUTH_SIGNING_SECRET`                                  | JWT signing secret (at least 32 bytes)              |
| `OWNER_ACCESS_CODE`, `DEMO_ACCESS_CODE`                | Distinct access codes (at least 16 characters each) |
| `CORS_ALLOWED_ORIGINS`                                 | Allowed frontend origins                            |

Never commit real credentials or access codes.

### 3. Initialize the database and voice assets

``` bash
uv run alembic upgrade head
uv run python agent/worker.py download-files
```

### 4. Start the backend

``` bash
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000
```

API documentation: <http://127.0.0.1:8000/docs>

### 5. Start the voice worker

In a separate terminal from the repository root:

``` bash
uv run python agent/worker.py dev
```

Use a separate LiveKit development project when testing locally to avoid dispatching interviews to an existing production worker.

### 6. Start the frontend

In another terminal:

``` powershell
cd frontend
Copy-Item .env.example .env
npm ci
npm run dev
```

Set `VITE_API_BASE_URL=http://127.0.0.1:8000` in `frontend/.env`. Open the local URL printed by Vite (normally http://localhost:5173).

## Testing

``` bash
uv run pytest tests -q
```

The test suite covers interview policies, state management, tool execution, retrieval quality, authentication, resource authorization, quotas, session recovery, transcripts and report generation. Use a dedicated test environment and non-production credentials when running tests.

During deployment preparation, a full regression run recorded **1,980 passed and 1 skipped**. A subsequent run of 17 additional resource-configuration tests also passed. These are recorded development results, not a claim of current CI status or end-to-end production coverage.

## Deployment

| Component    | Deployment platform         |
|--------------|-----------------------------|
| Web frontend | Render Static Site          |
| REST API     | Render Web Service          |
| PostgreSQL   | Neon                        |
| Voice agent  | LiveKit Cloud (India South) |

The frontend is built using Vite. The API and voice worker use separate Dockerfiles, with locked Python dependencies and non-root container users. Voice and embedding model assets are prepared during the worker image build.

Production credentials are configured through the respective cloud platforms. The frontend communicates with the API using `VITE_API_BASE_URL`, and the API restricts browser origins through its CORS configuration.

## Limitations and future improvements

- The deployed voice interview exhibited approximately 3–5 seconds of response delay in informal testing; this is not a formal latency benchmark.
- The free-tier API can experience cold starts.
- Availability depends on external speech, LLM and real-time communication services and their quotas.
- Evaluation quality depends on transcript accuracy, resume content and model behavior.
- Future work could include per-stage latency instrumentation, broader evaluation benchmarks and accessibility improvements.

## Author

**Spurthi Pattanashetti** — AI engineering and backend development portfolio project.

[GitHub profile](https://github.com/spurthi1459)

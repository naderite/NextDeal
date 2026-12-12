# NextDeal

**A local AI assistant for insurance advisors, with evidence-backed drafts and human approval before simulated dispatch.**

NextDeal brings client recommendations, contract renewals, and advisor conversations into one workspace. It combines conventional machine-learning models with a tool-calling language model: the assistant retrieves client-specific information and product sources, drafts an English response, and records its evidence for advisor review.

This repository is a research and demonstration application. Communication is simulated in a local outbox; it does not send email or complete insurance transactions.

## What you can do

- **Explore clients:** inspect portfolios, client segments, outreach-priority factors, and ranked products that exclude existing holdings.
- **Work through conversations:** create cases, generate drafts with the local assistant, inspect supporting passages and tool results, and continue with simulated client replies.
- **Review before dispatch:** edit, approve, reject, or escalate drafts. Edits create a new version and invalidate prior approval; dispatch requires approval of the active draft.
- **Manage renewals:** inspect individual contracts, payment status, guarantee suggestions, and scheduled renewal cases using a historical demo clock.
- **Inspect data quality:** validate imports, quarantine invalid batches, review potential duplicates, and retain canonical identity mappings without modifying raw extracts.
- **Review evaluation:** inspect recorded metrics, objective-level evidence, model-refresh status, and workflow activity.

The frontend provides Overview, Clients, Inbox, Renewals, Outbox, Data & quality, and Evaluation views.

## Architecture

### Assistant and retrieval

A Python **FastAPI** backend serves a **Next.js 16 / React 19** frontend. Browser requests use REST/JSON through a Next.js `/api` proxy; the UI polls cases while generation runs.

The assistant uses a single **LangGraph** workflow: context loading → tool-assisted drafting → quality assessment. Its four tools are product recommendation, product-source search, renewal actions, and workflow metrics. Tool arguments and structured quality judgments use **Pydantic** validation and JSON Schema.

Inference runs through **Ollama**, using `qwen3:4b-instruct` by default. Generation is non-streaming and serialized within the backend process. The generation loop allows four tool rounds, followed when necessary by a final drafting call; a separate call to the same model assesses the draft. Multiple requests can therefore take longer while waiting for inference.

Retrieval uses saved product-page and FAQ HTML, split into provenance-bearing chunks. The default path is custom **BM25** with English/French query expansion. Optional **Sentence Transformers multilingual-e5-small** embeddings add dense retrieval and character TF-IDF rank fusion. Embeddings are cached in NumPy files; no vector database is required. Search filters product families and client segments, and can return no evidence.

### Models and persistent state

- **scikit-learn:** logistic-regression product ranking, word/character TF-IDF intent classification with complementary rules, and KMeans client segmentation.
- **Association rules:** guarantee suggestions restricted to guarantees observed for the relevant product.
- **SQLite:** conversations, versioned drafts, decisions, simulated dispatches, renewal schedules, data-quality batches, identity reviews, and events. WAL mode, transactions, and uniqueness constraints support persistent workflow state and idempotent dispatch.
- **Local artifacts:** CSV/JSON datasets, HTML source snapshots, joblib models, NumPy embedding caches, and JSON evaluation reports.

An in-process maintenance worker checks canonical client metadata daily and prepares due renewal cases every minute. Passing data checks request a controlled model refresh: a candidate is compared against popularity on a company-grouped holdout, reloaded for verification, and atomically promoted only if the gate passes. Failed or rejected refreshes retain the previous artifact. The worker does not approve or dispatch messages.

## Run locally

### Prerequisites

- A Linux environment with Bash, Python with `venv`/`pip`, and Node.js/npm compatible with Next.js 16. The setup script uses `/usr/bin/python3`.
- [Ollama](https://ollama.com/download) installed and available on `PATH`.
- Internet access for the initial dependency and model downloads. Runtime state and generated model artifacts are created locally.

### Install and start

```bash
git clone https://github.com/naderite/NextDeal.git
cd NextDeal
./scripts/setup.sh
```

Start Ollama in another terminal if it is not already running:

```bash
ollama serve
```

Download the default instruction model, then start the application:

```bash
ollama pull qwen3:4b-instruct
./scripts/start.sh
```

- Application: **http://127.0.0.1:3000**
- API documentation: **http://127.0.0.1:8000/docs**
- Persistent database: `runtime/nextdeal.sqlite3`
- Logs: `runtime/backend.log`, `runtime/frontend.log`; `runtime/ollama.log` when the startup script starts Ollama.

Stop with **Ctrl+C**. The startup script checks the selected model and requires ports 3000 and 8000 to be free. It starts Ollama when needed and stops an Ollama process it started itself on exit. On the bundled dataset, the historical clock initially uses **2025-08-01**.

To select another installed model:

```bash
OLLAMA_MODEL=<installed-tag> ./scripts/start.sh
```

Other backend settings include `OLLAMA_URL`, `NEXTDEAL_RUNTIME`, `NEXTDEAL_DATA_DIR`, and `NEXTDEAL_MAINTENANCE=0`. A custom data directory must supply the expected dataset files; changing the path is not a general-purpose file importer. Custom dataset paths receive separate default runtime/model directories.

### Optional multilingual embeddings

Install CPU PyTorch as appropriate for your platform, then run:

```bash
.venv/bin/python -m pip install -r requirements-retrieval.txt
.venv/bin/python scripts/prepare_retrieval.py
```

This downloads and saves the encoder under `models/e5-small` and caches corpus embeddings. Without the prepared encoder, the app uses lexical retrieval. A fresh clone does not include the encoder directory.

## Tests and evaluation

Run the local verification script:

```bash
./scripts/check.sh
```

It runs the pytest workflow suite, builds the frontend, and executes the evaluation script. API tests use a temporary database and disable maintenance. Tests cover approval requirements, draft supersession, idempotent dispatch, persistence, inference failures, retrieval scope, quality gates, and identity review.

For the Playwright browser suite, first start the application against a dedicated test runtime:

```bash
NEXTDEAL_RUNTIME="$PWD/runtime/browser-tests" NEXTDEAL_MAINTENANCE=0 ./scripts/start.sh
```

Then, in another terminal:

```bash
cd frontend
npx playwright test --reporter=line
```

The browser configuration expects Google Chrome at `/usr/bin/google-chrome`. Browser tests create cases, approvals, and simulated dispatches, so their runtime should be separate from a demonstration session.

Additional validation entry points:

```bash
# Live local-model scenarios; requires Ollama and the selected model.
env -u APPIMAGE -u APPDIR -u LD_PRELOAD .venv/bin/python scripts/live_validation.py

# Execute the baseline notebooks; requires the nextdeal Jupyter kernel.
env -u APPIMAGE -u APPDIR -u LD_PRELOAD .venv/bin/python scripts/run_notebooks.py
```

Install the notebook kernel with `.venv/bin/python -m ipykernel install --user --name nextdeal --display-name NextDeal` before notebook execution.

Evaluation code includes company-grouped ranking validation, template-grouped intent validation, retrieval recall, payment-risk metrics, and human/judge agreement. Separate benchmark scripts cover external datasets including CLINC, InsuranceQA, and RAGTruth. See [external benchmark documentation](docs/EXTERNAL_BENCHMARKS.md) for inputs and commands. Benchmark-only models and optional rerankers are separate from the deployed assistant.

Reports under `reports/` record the configuration, provenance, and limitations of their runs; checked-in reports are historical evidence, not a guarantee of results on a new dataset. There is no checked-in Docker deployment or hosted CI workflow; verification is driven by the local scripts.

## Scope and limitations

- **Human review is required.** The generator and quality judge use the same local model; the judge is not independent certification. Manual drafts remain available and are explicitly labelled when live inference fails.
- **Sources are public product information.** The bundled retrieval corpus contains French public pages, not authoritative contract conditions. It cannot establish exclusions, prices, or contractual guarantees. Citation and refusal instructions in prompts do not guarantee correctness.
- **Ranking is not purchase prediction.** Product scores are relative ranking scores. Historical portfolio reconstruction does not demonstrate future conversion or business uplift; the outreach-priority score is a transparent heuristic, not a validated monetary lifetime-value estimate.
- **Payment analysis is exploratory.** The bundled historical sample is small and imbalanced, and pre-outcome feature availability is unverified. Synthetic and external proxy evaluations must be distinguished from observed insurance outcomes.
- **Data imports are separate from training.** Accepted identities are stored separately; imports do not automatically update analytical features or train models. Invalid batches are quarantined. The transient-failure option records an injected recovery scenario, not a general retry engine.
- **Workflow persistence is not graph checkpointing.** Application records survive restarts; interrupted generation is marked failed and must be retried. The backend has no durable distributed task queue or LangGraph checkpoint saver.
- **Designed for local demonstration.** The API has no authentication layer; the supplied startup script binds the application services to loopback addresses.

## Repository layout

| Path | Contents |
| --- | --- |
| `backend/` | REST API, SQLite schema, agent workflow, model tools, governance, artifact refresh |
| `frontend/` | Advisor interface, API client, Playwright browser tests |
| `src/` | Feature engineering, recommenders, segmentation, NLP, association rules |
| `data/` | Raw, processed, and synthetic datasets and source snapshots |
| `models/` | Retrieval cache and locally generated/downloaded model artifacts |
| `scripts/` | Setup, startup, verification, dataset preparation, benchmarks, reporting |
| `tests/` | Backend workflow tests |
| `notebooks/` | Analytical notebooks |
| `reports/` | Saved evaluations, predictions, and validation evidence |
| `docs/` | Demo guide, benchmark notes, implementation status, historical documentation |
| `runtime/` | Ignored local database, logs, and runtime manifests |

See the [demo guide](docs/DEMO_GUIDE.md) for walkthroughs. The [implementation plan](IMPLEMENTATION_PLAN.md) and [historical README](docs/VALIDATION1_README.md) retain the university-project context.

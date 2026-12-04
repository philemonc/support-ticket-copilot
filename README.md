# Support Ticket Copilot

**AI-assisted support-ticket triage: ML routing, retrieval-augmented generation (RAG) and local LLM summarization, deployed as Dockerized microservices.**

![Support Ticket Copilot: a triaged billing ticket with the department score chart, draft summary, matching help articles and step timeline](docs/triage.png)

A four-service Docker Compose app that prepares customer-support tickets for a human agent. For each ticket it:

1. **routes** it to one of ten departments with a TF-IDF + LinearSVC classifier (with a nearest-neighbour vote),
2. **flags** low-confidence routes for human review,
3. **retrieves** the five most relevant knowledge-base excerpts from a LanceDB vector store, and
4. **summarizes** the ticket with a local LLM (Qwen 2.5 1.5B through Ollama), as structured JSON.

Results are saved, and a web UI lets you process tickets, review and reassign routes, and inspect traces and metrics.

```
                                   ┌──► router    :8001   TF-IDF + LinearSVC + kNN classifier
browser ──► workflow :8000 (UI+API)┼──► retrieval :8002   bge-small embeddings + LanceDB
                                   └──► ollama    :8003   Qwen 2.5 1.5B Instruct (local LLM)
```

## How it works

Each ticket runs through two branches in parallel, and the results are combined into one record for a human agent:

```
ticket ─┬─► routing: classify ──► review policy ─────────────────────────┐
        └─► summarization: retrieve top-5 KB chunks ──► build prompt ──► LLM ─┴─► save record ──► UI
```

### 1. Department routing (classical ML)

| | |
| --- | --- |
| **Model** | Linear SVM (`LinearSVC`, C = 4, balanced class weights) on TF-IDF features, blended with a k-nearest-neighbour vote |
| **Features** | Word unigrams and bigrams, sublinear TF, `min_df = 2`, `max_df = 0.9`: 56,665 features |
| **kNN blend** | `score = SVM margin + 5 × vote`, where the vote comes from the 30 most similar training tickets (cosine similarity, weighted by similarity⁴). This lets a near-duplicate training ticket override the SVM when they disagree |
| **Preprocessing** | Normalizes placeholders (`<tel_num>` → `[PHONE]`, `<acc_num>` → `[ACCOUNT]`, ...), flattens JSON-formatted bodies, strips HTML tags and repairs spacing |
| **Training data** | 17,524 labelled tickets from the [customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) dataset (anonymized). The dataset is not included in this repository |
| **Classes** | 10 departments: Technical Support, Product Support, Customer Service, IT Support, Billing and Payments, Returns and Exchanges, Service Outages and Maintenance, Sales and Pre-Sales, Human Resources, General Inquiry |
| **Human review** | A ticket is flagged for review when its top class score is below 1.65, which flagged about 20% of validation tickets. Reviewers can reassign the department in the UI |
| **Library** | scikit-learn 1.9, saved with joblib |

### 2. Knowledge retrieval (vector search)

| | |
| --- | --- |
| **Embedding model** | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), quantized ONNX build ([qdrant/bge-small-en-v1.5-onnx-q](https://huggingface.co/qdrant/bge-small-en-v1.5-onnx-q)), run with FastEmbed on CPU. 384-dimensional vectors; pinned to a fixed model revision and baked into the image at build time |
| **Vector database** | LanceDB (embedded, file-based), cosine distance, top 5 results |
| **Knowledge base** | 32 support articles split by section into 134 chunks, covering products and services such as AWS management, Jira 8.20, Cisco ISR4331 routers, Samsung QN90A TVs, Canon PIXMA printers, subscriptions and account security |

### 3. Ticket summarization (RAG + local LLM)

| | |
| --- | --- |
| **LLM** | [Qwen 2.5 1.5B Instruct](https://ollama.com/library/qwen2.5), 4-bit quantized (`qwen2.5:1.5b-instruct-q4_K_M`), served locally by Ollama 0.34. No data leaves the machine |
| **Prompting** | Retrieval-augmented: the system prompt plus the 5 retrieved chunks (with article and section) and the ticket text. Excerpts are framed as reference material, never as something the customer said |
| **Structured output** | Ollama's JSON-schema mode forces `{summary, customer_request, missing_information[]}`; the response is validated again before it is saved |
| **Settings** | `temperature = 0`, `seed = 42`, `num_predict = 512` for reproducible output |

### 4. Orchestration, storage and observability

- **Workflow service (FastAPI):** validates input, runs routing and summarization concurrently, validates each service's
  response, and returns `summary_ready_for_review`, `input_rejected` or `workflow_failed`. Every outcome is saved,
  including failures.
- **Storage:** an atomic JSON record store (written to a temp file, then renamed) on a Docker volume.
- **Tracing:** every step writes structured JSONL events (start, completion, failure, latency) under one trace ID.
  Traces never contain ticket text.
- **Metrics:** per-component mean and p95 latency, workflow failure and rejection rates, and routing-review and
  reviewer-override rates, each with optional time windows.
- **Web UI:** a single page in plain HTML, CSS and JavaScript with no build step or framework: a ticket queue,
  a triage sheet per ticket (department score chart, summary, matching articles, step timeline) and an operations
  dashboard.

### Tech stack

Python 3.12 · FastAPI · Uvicorn · scikit-learn · FastEmbed (ONNX Runtime) · LanceDB · Ollama · Docker Compose
(health checks, dependency ordering, memory and CPU limits) · vanilla JavaScript

## Project layout

| Path | What it is |
| --- | --- |
| `compose.yaml` | The router, retrieval, Ollama and workflow services |
| `router/` | Routing API, classifier code and trained model (`ticket_router_model.joblib`) |
| `retrieval/` | Retrieval API, `VectorStore.py` and the prebuilt vector store (`knowledge_base_store/`) |
| `workflow/` | Workflow API, which orchestrates the other services; `web_app.py` serves the UI in `workflow/ui/` |
| `docs/` | Screenshots used in this README |

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/), or Docker Engine with the Compose plugin, running.
- About 6 GB of free memory for Docker (Ollama alone is capped at 4 GB) and about 5 GB of disk.
- An internet connection the first time, to download Python packages, the embedding model and the LLM.
- Ports **8000–8003** free.

## Quick start

All commands run from this folder (the one that contains `compose.yaml`). They work in PowerShell, macOS and Linux.

### 1. One-time setup: download the LLM into a Docker volume

Compose expects the model in an existing Docker volume named `ticket_copilot_ollama`, so that it is downloaded only once:

```bash
docker volume create ticket_copilot_ollama
docker run -d --name ollama-setup -v ticket_copilot_ollama:/root/.ollama ollama/ollama:0.34.1
docker exec ollama-setup ollama pull qwen2.5:1.5b-instruct-q4_K_M
docker rm -f ollama-setup
```

The model is about 1 GB. If `docker exec` reports that it can't connect, wait a few seconds and run it again.
Check that it worked with `docker volume ls`, which should list `ticket_copilot_ollama`.

### 2. Build and start

```bash
docker compose up --build
```

The first build takes several minutes: it installs the Python packages and bakes the embedding model into the
retrieval image. When the workflow logs `Application startup complete`, open **http://localhost:8000/**.

To run it in the background instead:

```bash
docker compose up --build -d --wait   # returns once all four services are healthy
docker compose ps                     # all four should show "healthy"
docker compose logs -f workflow       # follow the workflow's log
```

### 3. Stop

Press `Ctrl+C`, then run `docker compose down`. Saved records and traces are kept in the `ticket_copilot_records` and
`ticket_copilot_traces` volumes. Run `docker compose down -v` to delete them too. The model volume is external, so
it is never deleted by Compose.

## Using the app

Open **http://localhost:8000/**. The badge at the top of the sidebar should read **Online**.

![The new-ticket screen, with example tickets and the ticket queue on the left](docs/new-ticket.png)

- **New ticket:** paste a customer message (or load one of the examples) and select **Triage ticket**, or press
  <kbd>Ctrl</kbd> + <kbd>Enter</kbd>. The ticket number is filled in for you. On CPU the LLM step usually takes
  30–90 seconds.
- **Triage sheet:** shows the customer's message, the draft summary (with a **Copy summary** button), the matching
  help articles, and a chart of every department's score with the review line marked. A timeline shows how long
  each step took and how the routing and summary branches ran in parallel. You can confirm or change the
  department here; tickets below the review line are highlighted in amber.
- **Queue:** every ticket appears in the sidebar, including failed and rejected ones. Filter by **Needs review**,
  **Failed** or department.
- **Operations:** outcome and routing-review rates, latency per step (average and 95th percentile) over the last
  hour, the last 24 hours or all time, and a timeline for any trace ID.

## API

Everything the UI does is available over HTTP on port 8000. Interactive docs are at **http://localhost:8000/docs**.

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Liveness check |
| `POST /tickets/process` | Body `{"ticket_id": 1, "Body": "..."}`. Returns 200 on success, 422 for invalid input, 502 if a service fails |
| `GET /tickets` | Saved records; optional `?requires_routing_review=true\|false` and `?department=...` |
| `POST /tickets/{workflow_record_id}/routing-review` | Body `{"human_reviewed_route": "<department>"}` |
| `GET /ops/traces?trace_id=...` | All trace events for one workflow run, in recorded order |
| `GET /ops/metrics/{component_latency\|workflow_failure_rate\|routing_review}` | Metrics; optional `?start=` and `?end=` as UTC ISO 8601, e.g. `2026-01-01T00:00:00Z` |

Example (PowerShell users: use `curl.exe`, and put the JSON in a file passed with `-d @ticket.json`):

```bash
curl -X POST http://localhost:8000/tickets/process \
  -H "Content-Type: application/json" \
  -d '{"ticket_id": 1, "Body": "I was charged twice this month. Please refund the duplicate payment."}'
```

The router (`POST /route`, port 8001) and retrieval (`POST /search`, port 8002) services are also exposed for
debugging. The departments are: Billing and Payments, Customer Service, General Inquiry, Human Resources,
IT Support, Product Support, Returns and Exchanges, Sales and Pre-Sales, Service Outages and Maintenance, and
Technical Support.

## Privacy and security

Saved records keep the original ticket text so that a person can review it. Traces, logs, error messages and
metrics never contain ticket text. The training data was anonymized (names, emails and account numbers
appear only as placeholders such as `<name>`), and the knowledge-base articles contain no personal data.

This is a local demo with no authentication. All ports are bound to `127.0.0.1`, so only your own machine can
reach the UI, the APIs and Ollama. Add authentication and HTTPS before exposing it on a network.

## License and credits

The source code is released under the [MIT License](LICENSE).

- **Data:** the routing model (`router/ticket_router_model.joblib`) was trained on the
  [customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) dataset by Tobi Bueck, licensed
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The model is derived from that data and is
  under the same non-commercial terms. The dataset itself is not included; download it from Hugging Face.
- **Models:** [Qwen 2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0) and
  [BAAI bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) are downloaded at setup and are
  not part of this repository.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `no configuration file provided: not found` | You're in the wrong folder; `cd` into the folder that contains `compose.yaml` |
| `external volume "ticket_copilot_ollama" not found` | Do step 1 of the quick start |
| `port is already allocated` | Another container or program uses a port from 8000 to 8003. `docker ps` shows containers; stop one with `docker rm -f <name>` or `docker compose down` in its folder |
| `ollama` stays unhealthy | The model isn't in the volume. Run `docker compose up -d ollama`, then `docker compose exec ollama ollama pull qwen2.5:1.5b-instruct-q4_K_M`, then `docker compose up -d` |
| The sidebar badge shows "Offline" | The workflow is still starting. Refresh once `docker compose ps` shows it `healthy` |
| A ticket fails with `LLM output was truncated` or `Ollama unreachable` | Docker has too little memory; give it at least 6 GB in Docker Desktop settings |
| The page doesn't reflect your changes | Hard-refresh with `Ctrl+F5` (or `Cmd+Shift+R`) |

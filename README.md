# trade-llm-assistant

[![CI](https://github.com/ShahinHasanov90/trade-llm-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ShahinHasanov90/trade-llm-assistant/actions/workflows/ci.yml)

A retrieval-augmented assistant for customs brokers and importers. It answers
questions about Harmonized System (HS) classification, duty estimation, and
sanctions/compliance screening by combining a local document corpus with
pluggable LLM providers. Every answer is grounded in retrieved passages and
tool-call results, with explicit citations.

## What it does

- Takes a natural language question ("What is the duty rate for leather
  footwear from Vietnam into the EU?"), optionally with a few alternative
  phrasings.
- Retrieves the top-k passages from a local corpus of HS explanatory notes,
  FTA rule summaries, and sanctions framework documents.
- Hands the retrieved context plus a system prompt to a configured LLM
  provider.
- The provider may emit tool calls (`hs_lookup`, `duty_rate_lookup`,
  `sanctions_check`) which are resolved against local JSON fixtures.
- Final answer is post-processed so that every factual claim carries a
  citation back to either a corpus chunk or a tool-call result.

## Architecture

```
                       FastAPI (lifespan owns one httpx.AsyncClient)
                       /healthz  /readyz  POST /ask
                                   |
                                   v
 question (+ alt. queries) --> [RagPipeline] ------------------------------+
                                   |                                       |
                 retrieve()        |  search_many(): TaskGroup + Semaphore |
                                   v                                       |
                              [Searcher] -- Embedder --+                   |
                         FAISS / sklearn / numpy       |                   |
                                                       +-- HttpEmbedder ---+--> RetryingClient
                                                       |   (batches in         (timeouts, retries,
                                                       |    parallel)           backoff, Retry-After)
                                                       +-- SentenceTransformer       |
                                                       |   (encode in a thread)      v
                                                       +-- HashEmbedder        llama.cpp / embeddings
                                                           (offline, tests)    endpoints
                                   |
                                   v
                             [LlmProvider]  OpenAI (AsyncOpenAI) / Anthropic (AsyncAnthropic) /
                                   |        LocalLlama (shared RetryingClient) / Fake
                                   |
                                   +-- tool_calls --> [ToolRegistry] (one round runs concurrently,
                                   |                   each tool in a worker thread)
                                   v
                       answer + citations + tool_calls
```

| Module | Responsibility |
|---|---|
| `http_client.py` | Process-wide `httpx.AsyncClient` factory, `RetryingClient` (retry/backoff), `UpstreamError` |
| `concurrency.py` | `gather_bounded()` — `asyncio.TaskGroup` + `Semaphore`, ordered results |
| `retrieval/embeddings.py` | `Embedder` protocol; HTTP, sentence-transformers and hash backends |
| `retrieval/indexer.py`, `searcher.py` | Build/persist the index; async single and multi-query search |
| `pipeline.py` | Retrieval, prompt assembly, tool-call loop, citations |
| `factory.py` | `open_runtime()` — builds and tears down client, provider, searcher, pipeline |
| `api.py`, `cli.py` | FastAPI app (lifespan) and Click CLI (`asyncio.run`) over the same runtime |

The retrieval side is deliberately simple: `Chunker` splits markdown files
into ~400 token windows, `Indexer` embeds them and persists vectors plus
metadata (including the embedding model name), and `Searcher` loads the
index and returns top-k matches. FAISS is used when available, otherwise
`sklearn.NearestNeighbors`, otherwise brute-force numpy, so the project runs
without faiss-cpu installed.

## Async design

All I/O on the request path is async, and every network dependency goes
through a client whose lifetime is bound to the application:

- **One client per process.** The FastAPI lifespan (and the CLI's
  `asyncio.run`) opens a single `httpx.AsyncClient` via
  `factory.open_runtime()` and closes it on shutdown. Connection pools and
  TLS sessions are reused across requests instead of being rebuilt per call.
  The OpenAI and Anthropic providers use their SDKs' async clients, created
  once per process and closed in `aclose()`; those SDKs handle their own
  retries, configured from the same settings.
- **Timeouts everywhere.** Separate connect, read, write and pool timeouts
  (`TRADE_ASSISTANT_HTTP_*`), so a stuck upstream cannot hold a worker
  forever.
- **Retries only where they help.** `RetryingClient` retries transport
  errors and `429/500/502/503/504`, using exponential backoff with jitter.
  It honours `Retry-After`, capped at `backoff_max`. Other 4xx responses
  fail immediately, because retrying a bad request or bad credentials only
  adds latency. After the last attempt it raises `UpstreamError`, which the
  API maps to `502`.
- **Why `asyncio.TaskGroup`.** Fan-out work, such as embedding batches,
  alternative queries, and the tool calls of one LLM round, is structured
  concurrency. If one branch fails, the TaskGroup cancels its siblings and
  re-raises every failure as an `ExceptionGroup`. With
  `asyncio.gather(...)` the failure surfaces, but the other tasks keep
  running in the background, still holding sockets and spending API quota
  for a result nobody will read. The API flattens the group
  (`leaf_exceptions`) to choose between `502` and `500`.
- **Why a semaphore as well.** A TaskGroup alone starts all tasks at once.
  With a large corpus that means hundreds of simultaneous embedding
  requests, which mostly turns into 429s and more retries. `gather_bounded`
  takes callables rather than coroutines and creates each coroutine only
  after it acquires a semaphore slot, so `TRADE_ASSISTANT_MAX_CONCURRENCY`
  caps the in-flight requests. Results come back in input order.
- **Never block the loop.** CPU-bound or blocking work, such as
  sentence-transformers `encode`, the vector search, index file I/O and the
  synchronous tool functions, runs in `asyncio.to_thread`.

## Provider abstraction

`trade_assistant.providers.base.LlmProvider` is a `Protocol` with an async
`complete(system, messages, tools)` method returning an `LlmResponse`
pydantic model (fields: `text`, `tool_calls`, `usage`) and an async
`aclose()`. Concrete providers wrap OpenAI, Anthropic, and a local Llama
runtime (any OpenAI-compatible server such as llama.cpp). The test suite
never calls a real provider. It uses `FakeLlmProvider`, stub SDK clients,
and `httpx.MockTransport`.

## Tool calls

Three tools are registered with the pipeline. Each is a pure function over
in-repo fixtures:

- `hs_lookup(code: str)` — returns description and chapter for an HS code.
- `duty_rate_lookup(hs: str, origin: str, destination: str)` — returns
  applicable MFN duty and any FTA preferential rate.
- `sanctions_check(entity: str)` — case-insensitive match against a small
  sanctions list.

Fixtures live under `src/trade_assistant/fixtures/` and are intended as
illustrative samples only.

## Run locally

Requires Python 3.11+.

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,faiss]"          # add ",local" for sentence-transformers embeddings
```

Fully offline (fake LLM, deterministic hash embeddings, no API keys). This
mode is for trying the plumbing only; hash embeddings carry no semantics:

```
export TRADE_ASSISTANT_PROVIDER=fake TRADE_ASSISTANT_EMBED_BACKEND=hash
trade-assistant index                   # writes ./index
trade-assistant chat -q "Duty on leather footwear from VN to EU?"
uvicorn trade_assistant.api:app --port 8080
```

```
curl -s localhost:8080/readyz
curl -s -X POST localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question": "Duty on 6403.91 from VN to EU?", "queries": ["leather footwear tariff"]}'
```

With real models, for example OpenAI for both chat and embeddings:

```
export TRADE_ASSISTANT_PROVIDER=openai TRADE_ASSISTANT_EMBED_BACKEND=http OPENAI_API_KEY=...
pip install -e ".[openai,faiss]"
trade-assistant index && uvicorn trade_assistant.api:app --port 8080
```

Container (the same checks CI runs):

```
docker build -t trade-llm-assistant:dev .
scripts/smoke_container.sh trade-llm-assistant:dev
```

## Configuration

Settings are resolved via `trade_assistant.config.Settings.from_env()`.

| Variable | Default | Meaning |
|---|---|---|
| `TRADE_ASSISTANT_PROVIDER` | `fake` | `openai`, `anthropic`, `llama`, `fake` |
| `TRADE_ASSISTANT_EMBED_BACKEND` | `local` (image: `http`) | `local` (sentence-transformers), `http` (OpenAI-compatible `/v1/embeddings`), `hash` (offline) |
| `TRADE_ASSISTANT_EMBED_MODEL` | per backend | embedding model name, stored in the index metadata |
| `TRADE_ASSISTANT_EMBED_URL` | `https://api.openai.com` | base URL for the `http` backend |
| `TRADE_ASSISTANT_EMBED_API_KEY` | falls back to `OPENAI_API_KEY` | bearer token for the `http` backend |
| `TRADE_ASSISTANT_EMBED_BATCH_SIZE` | `64` | texts per embeddings request |
| `TRADE_ASSISTANT_MAX_CONCURRENCY` | `4` | semaphore size for batches, queries and tool calls |
| `TRADE_ASSISTANT_HTTP_CONNECT_TIMEOUT` / `_READ_TIMEOUT` | `5` / `60` s | httpx timeouts |
| `TRADE_ASSISTANT_HTTP_MAX_ATTEMPTS` | `4` | attempts including the first (retries = attempts − 1) |
| `TRADE_ASSISTANT_HTTP_BACKOFF_BASE` / `_MAX` | `0.5` / `8` s | exponential backoff bounds |
| `TRADE_ASSISTANT_INDEX`, `_CORPUS`, `_TOP_K`, `_MAX_CTX` | | index path, corpus dir, retrieval depth, context budget |
| `OPENAI_MODEL`, `ANTHROPIC_MODEL`, `LLAMA_BASE_URL`, `LLAMA_MODEL` | | provider settings |

API keys come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` /
`TRADE_ASSISTANT_EMBED_API_KEY`. No keys are bundled.

## Deploy to Kubernetes / OpenShift

Manifests live in `deploy/k8s` (kustomize):

```
deploy/k8s/
  base/                 Deployment, Service, HPA, PDB, ServiceAccount, ConfigMap generator
  overlays/dev/         namespace trade-assistant-dev, Ingress (nginx), offline config, 1 replica
  overlays/openshift/   namespace trade-assistant, Route (edge TLS), internal-registry image
  secret.example.yaml   placeholder only; not referenced by any kustomization
```

What the base enforces:

- **Pod security (restricted-v2 SCC compatible).** `runAsNonRoot`,
  `RuntimeDefault` seccomp, `allowPrivilegeEscalation: false`, all
  capabilities dropped, `readOnlyRootFilesystem: true` with `emptyDir`
  volumes for `/tmp` and the index. There is no `runAsUser` or `fsGroup`,
  so OpenShift can assign an arbitrary UID. The image keeps writable paths
  group-0 writable and listens on 8080.
- **Probes.** The startup and liveness probes use `/healthz` (the process
  is serving). The readiness probe uses `/readyz`, which returns `503`
  until the pipeline is built and the vector index is loaded, so a pod
  without an index receives no traffic.
- **Index.** An init container runs `trade-assistant index` into a pod-local
  `emptyDir`, and the API container mounts it read-only. Every pod start
  re-embeds the bundled corpus. That is fine for this small corpus. For a
  large one, build the index once (a Job writing to a PVC, or baked into
  the image) and mount it.
- **Availability.** 2 replicas, `maxUnavailable: 0` rolling updates, a
  topology spread across nodes, an HPA from 2 to 6 replicas on CPU, and a
  PDB with `minAvailable: 1`.
- **Config and secrets.** Settings come from a hash-suffixed ConfigMap,
  so a change rolls the pods. API keys come from the Secret
  `trade-llm-assistant-llm`, referenced as optional.

Local cluster (kind shown; offline config, no Secret needed):

```
docker build -t trade-llm-assistant:dev .
kind load docker-image trade-llm-assistant:dev
kubectl apply -k deploy/k8s/overlays/dev
kubectl -n trade-assistant-dev rollout status deploy/trade-llm-assistant
curl -s http://trade-assistant.localtest.me/readyz      # through the nginx ingress
```

OpenShift:

```
oc new-project trade-assistant
oc new-build --name trade-llm-assistant --strategy docker --binary
oc start-build trade-llm-assistant --from-dir . --follow
oc -n trade-assistant create secret generic trade-llm-assistant-llm \
  --from-literal=OPENAI_API_KEY="$OPENAI_API_KEY"
oc apply -k deploy/k8s/overlays/openshift
oc -n trade-assistant get route trade-llm-assistant
```

Render or inspect without applying: `kubectl kustomize deploy/k8s/overlays/openshift`.

## Testing & typing

```
pytest                      # unit + async + API tests, no network
pytest --cov                # with branch coverage (CI fails under 90%)
mypy                        # strict mode, configured in pyproject.toml (src/)
mypy src tests              # tests are type-checked too
ruff check src tests && ruff format --check src tests
yamllint deploy .github
```

- **Async tests** run under `pytest-asyncio` in auto mode. HTTP is mocked
  with `httpx.MockTransport`; nothing leaves the process.
- **Retry behaviour.** Exact backoff schedules for 429 and 5xx, fail-fast
  4xx, `Retry-After` handling, and transport-error retries. Tests inject a
  recording `sleep`, so they don't wait.
- **Concurrency.** The semaphore cap is checked with in-flight counters,
  result order is preserved, and sibling cancellation and `ExceptionGroup`
  propagation are covered. A thread barrier proves that tool calls in one
  round run in parallel.
- **API.** Tests use `httpx.AsyncClient` with `ASGITransport` and drive the
  lifespan explicitly. They cover `/healthz`, `/readyz`, validation,
  502/500 mapping, and a full runtime test that builds a real index and
  routes LLM calls through the shared client.
- **FAISS.** Tests that need it carry the `faiss` marker and are skipped
  automatically when `faiss-cpu` is not installed. The sklearn and numpy
  fallbacks are tested either way.
- **Manifests.** `tests/test_manifests.py` renders both overlays and
  asserts the security and OpenShift invariants and the object wiring. It
  then validates core kinds against Kubernetes schemas with
  `kubernetes-validate --strict`.
- **CI** (`.github/workflows/ci.yml`) runs ruff, mypy and pytest with
  coverage on Python 3.11 and 3.12. A separate job renders the overlays
  with `kubectl kustomize` and validates them. Another builds the image and
  runs `scripts/smoke_container.sh`, which starts the container as an
  arbitrary UID with a read-only root filesystem.

## Caveats

- Duty rates and sanctions fixtures are sample data only. Do not use the
  returned values for a real customs declaration or compliance decision.
- The assistant can misread a tariff schedule or misidentify a sanctioned
  entity. Treat every answer as a starting point for a human expert.
- Always follow citations back to primary sources (national tariff
  publications, official sanctions lists, FTA text) before acting.
- The prompt asks the model to abstain when retrieved context is thin.
  Abstention is a feature, not a bug.
- The `hash` embedding backend exists for offline smoke tests and demos;
  it does not capture meaning and should not be used for real retrieval.
- This is a portfolio/reference project; the deployment manifests are a
  hardened starting point, not a statement of production use.

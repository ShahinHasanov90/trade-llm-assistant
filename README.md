# trade-llm-assistant

A retrieval-augmented assistant for customs brokers and importers. It answers
questions about Harmonized System (HS) classification, duty estimation, and
sanctions/compliance screening by combining a local document corpus with
pluggable LLM providers. Every answer is grounded in retrieved passages and
tool-call results, with explicit citations.

## What it does

- Takes a natural language question ("What is the duty rate for leather
  footwear from Vietnam into the EU?").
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
 user question
      |
      v
 [RagPipeline] -------> [Searcher] --> local FAISS / sklearn index
      |    ^               (sentence-transformers embeddings)
      |    |
      |    +--- chunks + citations
      v
 [LlmProvider] -------> OpenAI / Anthropic / LocalLlama / Fake
      |
      +-- tool_calls --> [ToolRegistry] --> hs_lookup / duty / sanctions
      |                                         (stubs on JSON fixtures)
      v
 answer + citations + tool_calls
```

The retrieval side is deliberately simple: `Chunker` splits markdown files
into ~400 token windows, `Indexer` embeds them with a sentence-transformers
model and persists vectors, `Searcher` loads the index and returns top-k
matches. FAISS is used when available, otherwise `sklearn.NearestNeighbors`
is a drop-in fallback so the project runs without faiss-cpu installed.

## Provider abstraction

`trade_assistant.providers.base.LlmProvider` is a `Protocol` with a single
`complete(system, messages, tools)` method returning an `LlmResponse`
pydantic model (fields: `text`, `tool_calls`, `usage`). Concrete providers
wrap the OpenAI, Anthropic, and a local Llama runtime (e.g. llama.cpp
server). They are real code but are never invoked from the test suite —
tests rely on `FakeLlmProvider`, which replays a scripted sequence.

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

## Usage

Install:

```
pip install -e .
```

Build the index (once, after editing the corpus):

```
trade-assistant index
```

Chat on the CLI:

```
trade-assistant chat --provider fake
```

Run the HTTP API:

```
uvicorn trade_assistant.api:app --reload
```

Then `POST /ask` with `{"question": "..."}` and receive
`{answer, citations, tool_calls}`.

## Configuration

Settings are resolved via `trade_assistant.config.Settings`. The provider is
selected by `TRADE_ASSISTANT_PROVIDER` (`openai`, `anthropic`, `llama`,
`fake`). API keys come from standard environment variables
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`). No keys are bundled.

## Testing

```
pytest
```

Tests cover the chunker, retrieval, tool stubs, and the full pipeline
orchestration using `FakeLlmProvider`. No test hits a live network.

## Caveats

- Duty rates and sanctions fixtures are sample data only. Do not use the
  returned values for a real customs declaration or compliance decision.
- The assistant can misread a tariff schedule or misidentify a sanctioned
  entity. Treat every answer as a starting point for a human expert.
- Always follow citations back to primary sources (national tariff
  publications, official sanctions lists, FTA text) before acting.
- The prompt asks the model to abstain when retrieved context is thin.
  Abstention is a feature, not a bug.

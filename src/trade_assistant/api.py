"""FastAPI HTTP surface."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from trade_assistant.config import Settings
from trade_assistant.pipeline import AskResult, RagPipeline
from trade_assistant.providers.base import LlmProvider
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.retrieval.searcher import Searcher


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    result: AskResult


def _load_provider(settings: Settings) -> LlmProvider:
    name = settings.provider
    if name == "openai":
        from trade_assistant.providers.openai_provider import OpenAIProvider

        return OpenAIProvider(model=settings.openai_model)
    if name == "anthropic":
        from trade_assistant.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=settings.anthropic_model)
    if name == "llama":
        from trade_assistant.providers.local_llama import LocalLlamaProvider

        return LocalLlamaProvider(base_url=settings.llama_base_url, model=settings.llama_model)
    return FakeLlmProvider(responses=[])


@lru_cache(maxsize=1)
def _pipeline() -> RagPipeline:
    settings = Settings.from_env()
    provider = _load_provider(settings)
    try:
        searcher: Searcher | None = Searcher(settings.index_path)
    except FileNotFoundError:
        searcher = None
    return RagPipeline(
        provider=provider,
        searcher=searcher,
        top_k=settings.top_k,
        max_context_chars=settings.max_context_chars,
    )


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    app = FastAPI(title="trade-llm-assistant", version="0.1.0")

    def _get_pipeline() -> RagPipeline:
        return pipeline if pipeline is not None else _pipeline()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        pl = _get_pipeline()
        if body.top_k is not None:
            pl = RagPipeline(
                provider=pl.provider,
                searcher=pl.searcher,
                registry=pl.registry,
                top_k=body.top_k,
                max_context_chars=pl.max_context_chars,
                max_tool_rounds=pl.max_tool_rounds,
                system_prompt=pl.system_prompt,
            )
        try:
            result = pl.ask(body.question)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return AskResponse(result=result)

    return app


app = create_app()

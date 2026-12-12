"""FastAPI HTTP surface."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from trade_assistant import __version__
from trade_assistant.concurrency import leaf_exceptions
from trade_assistant.config import Settings
from trade_assistant.factory import open_runtime
from trade_assistant.http_client import UpstreamError
from trade_assistant.pipeline import AskResult, RagPipeline

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    queries: list[Annotated[str, Field(min_length=1, max_length=2000)]] = Field(
        default_factory=list,
        max_length=5,
        description="Optional alternative phrasings, retrieved concurrently and merged.",
    )


class AskResponse(BaseModel):
    result: AskResult


def _status_for(exc: BaseException) -> tuple[int, str]:
    """Map pipeline failures (incl. TaskGroup exception groups) to HTTP."""
    leaves = leaf_exceptions(exc)
    upstream = [e for e in leaves if isinstance(e, UpstreamError)]
    if upstream:
        return 502, f"Upstream dependency failed: {upstream[0]}"
    return 500, "; ".join(str(e) for e in leaves) or type(exc).__name__


def _runtime_lifespan(
    settings_factory: Callable[[], Settings],
    transport: httpx.AsyncBaseTransport | None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_runtime(settings_factory(), transport=transport) as runtime:
            app.state.pipeline = runtime.pipeline
            yield
        app.state.pipeline = None

    return lifespan


def _static_lifespan(
    pipeline: RagPipeline,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = pipeline
        yield

    return lifespan


def get_pipeline(request: Request) -> RagPipeline:
    pipeline: RagPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")
    return pipeline


def create_app(
    pipeline: RagPipeline | None = None,
    settings_factory: Callable[[], Settings] = Settings.from_env,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the app.

    With ``pipeline`` given (tests), it is used as-is and its lifecycle is the
    caller's. Otherwise the lifespan creates one shared ``httpx.AsyncClient``,
    the provider and the searcher, and closes them on shutdown.
    ``transport`` is a test hook (``httpx.MockTransport``) for that client.
    """
    lifespan = (
        _static_lifespan(pipeline)
        if pipeline is not None
        else _runtime_lifespan(settings_factory, transport)
    )
    app = FastAPI(title="trade-llm-assistant", version=__version__, lifespan=lifespan)
    app.state.pipeline = None

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process is up and serving the event loop."""
        return {"status": "ok"}

    @app.get("/health", include_in_schema=False)
    async def health() -> dict[str, str]:
        """Backward-compatible alias of ``/healthz``."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        """Readiness: pipeline built and the vector index loaded."""
        pl: RagPipeline | None = getattr(request.app.state, "pipeline", None)
        checks: dict[str, Any] = {"pipeline": pl is not None}
        searcher = pl.searcher if pl is not None else None
        index_loaded = bool(getattr(searcher, "is_loaded", searcher is not None))
        checks["index_loaded"] = index_loaded
        records = getattr(searcher, "num_records", None)
        if records is not None:
            checks["index_records"] = records
        ready = bool(checks["pipeline"]) and index_loaded
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not_ready", "checks": checks},
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        body: AskRequest,
        pl: Annotated[RagPipeline, Depends(get_pipeline)],
    ) -> AskResponse:
        if body.top_k is not None:
            pl = dataclasses.replace(pl, top_k=body.top_k)
        try:
            result = await pl.ask(body.question, extra_queries=body.queries)
        except Exception as exc:
            status, detail = _status_for(exc)
            logger.exception("ask failed (%d)", status)
            raise HTTPException(status_code=status, detail=detail) from exc
        return AskResponse(result=result)

    return app


app = create_app()

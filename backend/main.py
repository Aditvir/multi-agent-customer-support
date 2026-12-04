"""
FastAPI application entrypoint.

Building the HybridRetriever is expensive (fits an embedder, indexes every knowledge base
document) and the LLM provider should be resolved once, not per-request - both are built
once here in the lifespan handler and stashed on app.state, exactly analogous to how a
connection pool is set up once rather than per-request.
"""
from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.api import admin, chat, escalations, health, metrics  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.core.llm_provider import build_resilient_provider  # noqa: E402
from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.core.request_context import RequestIDMiddleware  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.services.kb_reindex_consumer import run_kb_reindex_consumer  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("app_startup_building_retriever")
    documents = load_active_documents()
    retriever = HybridRetriever()
    retriever.build(documents)
    # Stashed separately from support_graph: the Redis-Streams re-index consumer below
    # rebuilds this same instance in place on a knowledge-base change (backend/services/
    # kb_reindex_consumer.py), which the agent graph's retrieval node (a closure over this
    # object, see backend/agents/retrieval_agent.py) then picks up automatically - no graph
    # rebuild or server restart needed.
    app.state.retriever = retriever

    llm_provider = build_resilient_provider()
    app.state.llm_provider = llm_provider  # /api/health reads its last-call status
    logger.info("app_startup_llm_provider_selected", provider=llm_provider.name)

    app.state.support_graph = build_support_graph(retriever, llm_provider)

    stop_event = asyncio.Event()
    consumer_task = asyncio.create_task(run_kb_reindex_consumer(retriever, stop_event))
    logger.info("app_startup_complete")
    yield
    # Deliberately NOT consumer_task.cancel(): if the consumer is mid-rebuild inside
    # asyncio.to_thread(retriever.build, ...), cancelling the asyncio Task only stops
    # awaiting it - the underlying OS thread keeps running regardless, racing the next
    # retriever build to use the shared embedding-provider singleton (backend/retrieval/
    # embeddings.py) with no synchronization at the time this was found. Setting stop_event
    # and awaiting the task uncancelled lets any in-flight rebuild finish for real before the
    # loop re-checks the flag and exits - the worst case is waiting out one KB_... BLOCK_MS
    # poll interval, not an orphaned background thread. See docs/DECISIONS.md.
    stop_event.set()
    await consumer_task
    logger.info("app_shutdown")


app = FastAPI(
    title="Agentic Customer Support System",
    description="Multi-agent customer support prototype (see docs/ARCHITECTURE.md)",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    # Added after CORSMiddleware below, which makes it the OUTERMOST layer (Starlette runs
    # middleware in reverse add order) - every request gets a correlation id bound before
    # anything else runs, so nothing downstream can log without it.
    RequestIDMiddleware,
)

app.add_middleware(
    CORSMiddleware,
    # Defaults to "*" so the existing demo UI (frontend/index.html) keeps working
    # unmodified - set CORS_ALLOWED_ORIGINS to a comma-separated allowlist (Section 5.4
    # security hardening) for any deployment beyond the local demo.
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(metrics.router)
app.include_router(admin.router)
app.include_router(escalations.router)

# The demo pages, served from the same origin as the API so a deployed copy needs only one URL
# (both pages already use relative URLs when not opened as a file). Missing files return 404.
_FRONTEND = PROJECT_ROOT / "frontend"


@app.get("/", include_in_schema=False)
def demo_page():
    page = _FRONTEND / "index.html"
    return FileResponse(page) if page.exists() else JSONResponse({"detail": "frontend not bundled"}, status_code=404)


@app.get("/console", include_in_schema=False)
def agent_console_page():
    page = _FRONTEND / "agent_console.html"
    return FileResponse(page) if page.exists() else JSONResponse({"detail": "frontend not bundled"}, status_code=404)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """NFR-9: 'The system shall tolerate failures without complete shutdown'. An unhandled
    exception anywhere in the pipeline (a DB outage, a bug in a node, anything) returns a
    structured, honest error instead of a raw traceback or an opaque 'Internal Server
    Error' - the customer-facing message admits something went wrong rather than pretending
    otherwise, and the full exception is still logged server-side for debugging."""
    logger.error("unhandled_exception", path=str(request.url.path), exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_error",
            "message": (
                "Something went wrong processing your request. This has been logged - "
                "please try again, or contact support if the issue persists."
            ),
        },
    )

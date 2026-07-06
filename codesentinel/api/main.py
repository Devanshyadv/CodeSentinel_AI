"""
FastAPI application factory for CodeSentinel.

Run with:
    uvicorn codesentinel.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from codesentinel.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hooks."""
    logger.info("CodeSentinel API starting up...")
    yield
    logger.info("CodeSentinel API shutting down.")


app = FastAPI(
    title="CodeSentinel API",
    description="Multi-agent AI code review system — submit GitHub repos for autonomous analysis.",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow Streamlit (port 8501) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="")


if __name__ == "__main__":
    import uvicorn
    from codesentinel.config import settings

    uvicorn.run(
        "codesentinel.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
        log_level=settings.LOG_LEVEL.lower(),
    )

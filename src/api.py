"""FastAPI service: /ask (JSON), /health, and a small demo page at /."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from src.pipeline import RagPipeline
from src.schemas import AskRequest, AskResponse

STATIC = Path(__file__).parent / "static"
INDEX_DIR = Path(os.environ.get("INDEX_DIR", Path(__file__).resolve().parent.parent / "data" / "index" / "c800"))
TOP_K = int(os.environ.get("TOP_K", 5))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the index and embedding model once at startup, not per request.
    if getattr(app.state, "pipeline", None) is None:
        app.state.pipeline = RagPipeline.load(INDEX_DIR, k=TOP_K)
    yield


app = FastAPI(title="Investor Education RAG", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "chunks": request.app.state.pipeline.n_chunks}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request):
    return request.app.state.pipeline.answer(req.question)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")
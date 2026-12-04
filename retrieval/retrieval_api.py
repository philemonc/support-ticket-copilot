"""HTTP API for the knowledge-base retrieval service.

Run: uvicorn retrieval_api:app --host 0.0.0.0 --port 8000

GET  /health  -> 200 {"status": "ok", "top_k": 5} once the vector store is open
POST /search  -> RetrievalService.retrieve_evidence(request body):
                 200 {"evidence": [...], "top_k": 5} | 400 invalid JSON | 422 RetrievalRequestError
                 | 500 RetrievalServiceError
Errors are {"error_type": ..., "error": ...}; messages never contain the query or retrieved content.
"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from retrieval_service import RetrievalRequestError, RetrievalService, RetrievalServiceError

service: RetrievalService


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = RetrievalService()  # open the persisted store once; if it fails, the container does not start
    yield


app = FastAPI(title="Knowledge-base retrieval service", lifespan=lifespan)


def error(status: int, error_type: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error_type": error_type, "error": message})


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "top_k": service.top_k}


@app.post("/search")
async def search(request: Request):
    # Read the raw body so retrieve_evidence validates every request.
    try:
        payload = json.loads(await request.body())
    except ValueError:
        return error(400, "InvalidJSON", "request body must be valid JSON")
    try:
        return await run_in_threadpool(service.retrieve_evidence, payload)
    except RetrievalRequestError as exc:
        return error(422, type(exc).__name__, str(exc))
    except RetrievalServiceError as exc:
        return error(500, type(exc).__name__, str(exc))

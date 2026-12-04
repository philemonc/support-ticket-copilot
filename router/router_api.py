"""HTTP API for the ticket routing service.

Run: uvicorn router_api:app --host 0.0.0.0 --port 8000

GET  /health  -> 200 {"status": "ok", "model": "ticket_router_model.joblib"} once the classifier is loaded
POST /route   -> RoutingService.route_ticket(request body):
                 200 routing response | 400 invalid JSON | 422 RoutingRequestError | 500 RoutingServiceError
Errors are {"error_type": ..., "error": ...}; messages never contain ticket text.
"""

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from routing_service import RoutingRequestError, RoutingService, RoutingServiceError

service: RoutingService


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = RoutingService()  # load the classifier once; if loading fails, the container does not start
    yield


app = FastAPI(title="Ticket routing service", lifespan=lifespan)


def error(status: int, error_type: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error_type": error_type, "error": message})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": service.model_path.name}


@app.post("/route")
async def route(request: Request):
    # Read the raw body so route_ticket validates every request.
    try:
        payload = json.loads(await request.body())
    except ValueError:
        return error(400, "InvalidJSON", "request body must be valid JSON")
    try:
        return await run_in_threadpool(service.route_ticket, payload)
    except RoutingRequestError as exc:
        return error(422, type(exc).__name__, str(exc))
    except RoutingServiceError as exc:
        return error(500, type(exc).__name__, str(exc))

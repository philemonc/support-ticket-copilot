# Workflow API. Run: uvicorn workflow_api:app --host 0.0.0.0 --port 8000
# Needs ROUTER_URL, RETRIEVAL_URL, OLLAMA_URL. Errors come back as {"error": "..."}.

import json
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import monitoring
from workflow import DEPARTMENTS, INPUT_REJECTED, SUCCESS, TicketWorkflow

CODES = {SUCCESS: 200, INPUT_REJECTED: 422}  # anything else (workflow_failed) -> 502
wf: TicketWorkflow


@asynccontextmanager
async def lifespan(app):
    global wf
    wf = TicketWorkflow()
    yield
    wf.close()


app = FastAPI(title="Support Ticket Copilot API", lifespan=lifespan)


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


@app.exception_handler(ApiError)
async def api_error(req, e):
    return JSONResponse(status_code=e.code, content={"error": str(e)})


async def read_json(req):
    try:
        return json.loads(await req.body())
    except ValueError:
        return None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tickets/process")
async def process_ticket(req: Request):
    res = await run_in_threadpool(wf.process_ticket, await read_json(req))
    return JSONResponse(status_code=CODES.get(res["terminal_status"], 502), content=res)


# Saved records and human routing review

@app.get("/tickets")
def list_tickets(requires_routing_review: str | None = None, department: str | None = None):
    recs = wf.record_store.list_records()
    if requires_routing_review is not None:
        flag = requires_routing_review.lower()
        if flag not in ("true", "false"):
            raise ApiError(422, "requires_routing_review must be true or false")
        recs = [r for r in recs if r["requires_routing_review"] is (flag == "true")]
    if department is not None:
        if department not in DEPARTMENTS:
            raise ApiError(422, "department must be one of the allowed departments")
        # human route wins over the model's
        recs = [r for r in recs if (r["human_reviewed_route"] or r["recommended_department"]) == department]
    return recs


@app.post("/tickets/{workflow_record_id}/routing-review")
async def routing_review(workflow_record_id: str, req: Request):
    # validate everything first so a bad request never touches the record
    try:
        UUID(workflow_record_id)
    except ValueError:
        raise ApiError(422, "workflow_record_id must be a UUID")
    body = await read_json(req)
    if not isinstance(body, dict) or set(body) != {"human_reviewed_route"}:
        raise ApiError(422, 'request body must be exactly {"human_reviewed_route": "<department>"}')
    route = body["human_reviewed_route"]
    if route not in DEPARTMENTS:
        raise ApiError(422, "human_reviewed_route must be one of the allowed departments")
    try:
        rec = wf.record_store.get_record(workflow_record_id)
    except KeyError:
        raise ApiError(404, "workflow record not found")
    if rec["terminal_status"] != SUCCESS:
        raise ApiError(409, "failed and rejected tickets cannot have a human route applied")
    return wf.record_store.update_routing_review(workflow_record_id, route)


# Operations: traces and metrics

def bounds(start, end):
    try:
        start, end = (None if v is None else monitoring.parse_utc(v) for v in (start, end))
    except ValueError:
        raise ApiError(422, "start and end must be UTC ISO 8601 timestamps, e.g. 2026-09-30T12:34:56.789Z")
    if start and end and start > end:
        raise ApiError(422, "start must not be after end")
    return start, end


def events(start, end):
    return monitoring.window_events(wf.trace_logger.read_all(), *bounds(start, end))


@app.get("/ops/traces")
def get_traces(trace_id: str | None = None, start: str | None = None, end: str | None = None):
    if trace_id is not None:
        return wf.trace_logger.read_trace(trace_id)
    return events(start, end)  # no trace_id: all events


@app.get("/ops/metrics/component_latency")
def component_latency(start: str | None = None, end: str | None = None):
    return {"metric": "component_latency", "start": start, "end": end,
            "value": monitoring.component_latency(events(start, end))}


@app.get("/ops/metrics/workflow_failure_rate")
def workflow_failure_rate(start: str | None = None, end: str | None = None):
    return {"metric": "workflow_failure_rate", "start": start, "end": end,
            "value": monitoring.workflow_failure_rate(events(start, end))}


@app.get("/ops/metrics/routing_review")
def routing_review_metric(start: str | None = None, end: str | None = None):
    recs = monitoring.window_results(wf.record_store.list_records(), wf.trace_logger.read_all(),
                                     *bounds(start, end))
    return {"metric": "routing_review", "start": start, "end": end, "value": monitoring.routing_review(recs)}


@app.get("/ops/metrics/{name}")
def unknown_metric(name: str):
    raise ApiError(404, "unknown metric; available: component_latency, workflow_failure_rate, routing_review")

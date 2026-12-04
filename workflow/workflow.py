# Ticket workflow: routing + review policy in parallel with retrieval + LLM summary,
# then the result is saved and every step is traced for the metrics.

import json
import math
import numbers
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from llm_service import LLMClient, LLMRequestError, LLMServiceError
from monitoring import MonitoringTraceLogger
from routing_review_policy import POLICY_NAME, requires_routing_review
from service_clients import (RetrievalClient, RetrievalRequestError, RetrievalServiceError, RoutingClient,
                             RoutingRequestError, RoutingServiceError)
from workflow_record_store import WorkflowRecordStore

HERE = Path(__file__).resolve().parent
SUCCESS, INPUT_REJECTED, WORKFLOW_FAILED = "summary_ready_for_review", "input_rejected", "workflow_failed"
DEFAULT_LOG_PATH = Path(os.environ.get("TRACE_LOG_PATH", "/app/traces/traces.jsonl"))
DEFAULT_RECORD_PATH = Path(os.environ.get("RECORD_STORE_PATH", "/app/data/workflow_records.json"))
DEPARTMENTS = (
    "Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
    "Product Support", "Returns and Exchanges", "Sales and Pre-Sales",
    "Service Outages and Maintenance", "Technical Support",
)

# LLM model, generation settings and summary schema
MODEL = "qwen2.5:1.5b-instruct-q4_K_M"
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 512}
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}, "customer_request": {"type": "string"},
                   "missing_information": {"type": "array", "items": {"type": "string"}}},
    "required": ["summary", "customer_request", "missing_information"],
    "additionalProperties": False,
}

# RAG system prompt
RAG_PROMPT_PATH = HERE / "rag_prompt.txt"


class WorkflowStepError(RuntimeError):
    pass


SAFE_ERRORS = (RoutingRequestError, RoutingServiceError, RetrievalRequestError, RetrievalServiceError,
               LLMRequestError, LLMServiceError, WorkflowStepError)


def safe_message(error):
    # only our own messages are known to be free of ticket text
    return str(error) if isinstance(error, SAFE_ERRORS) else f"unexpected {type(error).__name__}"


def required_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"environment variable {name} must be set to the service URL")
    return value


def elapsed_ms(started):
    return round((perf_counter() - started) * 1000, 3)


def is_finite_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def valid_ticket_id(value):
    return type(value) is int and value > 0  # excludes bool


def build_messages(system_prompt, body, evidence):
    blocks = []
    for record in evidence:
        meta = record["metadata"]
        if not all(isinstance(meta.get(k), str) for k in ("article_id", "title", "section_heading")):
            raise WorkflowStepError(f"evidence {record['chunk_id']} lacks article_id, title or section_heading")
        blocks.append(f"[{record['rank']}] Article {meta['article_id']}: {meta['title']} "
                      f"(section: {meta['section_heading']})\n{record['content']}")
    user = (f"<knowledge_base_context>\n" + "\n\n".join(blocks) + "\n</knowledge_base_context>\n\n"
            f"<ticket_body>\n{body}\n</ticket_body>")
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


# response checks return (value, trace fields)

def check_routing(response):
    if not isinstance(response, dict):
        raise WorkflowStepError("routing response is not an object")
    department, scores = response.get("recommended_department"), response.get("class_scores")
    if department not in DEPARTMENTS:
        raise WorkflowStepError("routing returned a department that is not allowed")
    if not isinstance(scores, dict) or set(scores) != set(DEPARTMENTS):
        raise WorkflowStepError("class_scores must contain exactly the ten departments")
    if not all(is_finite_number(s) for s in scores.values()):
        raise WorkflowStepError("class_scores must be finite numbers")
    if scores[department] != max(scores.values()):
        raise WorkflowStepError("recommended_department is not the highest-scoring department")
    routing = {"recommended_department": department, "class_scores": dict(scores)}
    return routing, {"recommended_department": department}


def check_retrieval(response):
    evidence = response.get("evidence") if isinstance(response, dict) else None
    if not isinstance(evidence, list) or not evidence:
        raise WorkflowStepError("retrieval returned no evidence")
    fields = {"rank", "chunk_id", "distance", "content", "metadata"}
    for rank, record in enumerate(evidence, 1):
        if (not isinstance(record, dict) or not fields <= set(record) or record["rank"] != rank
                or not isinstance(record["chunk_id"], str) or not record["chunk_id"]
                or not is_finite_number(record["distance"]) or not isinstance(record["content"], str)
                or not isinstance(record["metadata"], dict)):
            raise WorkflowStepError(f"evidence record {rank} breaks the retrieval contract")
    distances = [r["distance"] for r in evidence]
    if distances != sorted(distances):
        raise WorkflowStepError("evidence is not ordered by distance")
    return evidence, {"retrieved_chunk_ids": [r["chunk_id"] for r in evidence]}


def check_llm(response):
    if not isinstance(response, dict) or not isinstance(response.get("content"), str):
        raise WorkflowStepError("LLM response has no content")
    if response.get("done_reason") == "length":
        raise WorkflowStepError("LLM output was truncated at num_predict")
    try:
        summary = json.loads(response["content"])
    except json.JSONDecodeError as error:
        raise WorkflowStepError("ticket summary is not valid JSON") from error
    if not isinstance(summary, dict) or set(summary) != {"summary", "customer_request", "missing_information"}:
        raise WorkflowStepError("ticket summary must have exactly summary, customer_request, missing_information")
    for key in ("summary", "customer_request"):
        if not isinstance(summary[key], str) or not summary[key].strip():
            raise WorkflowStepError(f"ticket summary {key} must be a non-empty string")
    missing = summary["missing_information"]
    if not isinstance(missing, list) or not all(isinstance(x, str) for x in missing):
        raise WorkflowStepError("ticket summary missing_information must be a list of strings")
    return summary, {"model": response.get("model"), "done_reason": response.get("done_reason"),
                     "prompt_eval_count": response.get("prompt_eval_count"),
                     "eval_count": response.get("eval_count")}


class TicketWorkflow:
    def __init__(self, routing_service=None, retrieval_service=None, llm_client=None,
                 log_path=DEFAULT_LOG_PATH, rag_prompt_path=RAG_PROMPT_PATH, record_store=None):
        self.routing = routing_service or RoutingClient(required_env("ROUTER_URL"))
        self.retrieval = retrieval_service or RetrievalClient(required_env("RETRIEVAL_URL"))
        self.llm = llm_client or LLMClient(required_env("OLLAMA_URL"))
        self.rag_prompt = Path(rag_prompt_path).read_text(encoding="utf-8")
        if not self.rag_prompt.strip():
            raise ValueError("the RAG prompt file is empty")
        self.trace_logger = MonitoringTraceLogger(log_path)
        self.record_store = record_store or WorkflowRecordStore(DEFAULT_RECORD_PATH)

    def close(self):
        self.trace_logger.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process_ticket(self, request):
        started = perf_counter()
        workflow_record_id = str(uuid4())  # always generated; never taken from the request
        trace_id = self.trace_logger.generate_trace_id()
        raw_id = request.get("ticket_id") if isinstance(request, dict) else None
        ticket_id = raw_id if valid_ticket_id(raw_id) else None
        log = partial(self.trace_logger.record, trace_id,
                      workflow_record_id=workflow_record_id, ticket_id=ticket_id)
        finish = partial(self._finish, log, started, ticket_id, workflow_record_id, trace_id)
        log(component="workflow", event="started")

        problems = self._validate_request(request)
        if problems:  # no service is called
            return finish(INPUT_REJECTED, error="; ".join(problems))

        body = request["Body"]
        try:
            # run both paths in parallel
            with ThreadPoolExecutor(max_workers=2) as executor:
                paths = {"routing": executor.submit(self._routing_path, log, body),
                         "summarization": executor.submit(self._summary_path, log, body)}
            errors = [f"{name} failed: {safe_message(f.exception())}" for name, f in paths.items()
                      if f.exception() is not None]
            if errors:
                return finish(WORKFLOW_FAILED, error="; ".join(errors))
            routing, review_flag = paths["routing"].result()
            evidence, summary = paths["summarization"].result()
        except Exception as error:  # any other workflow operation
            return finish(WORKFLOW_FAILED, error=f"workflow failed: {safe_message(error)}")

        return finish(SUCCESS, package={
            "recommended_department": routing["recommended_department"],
            "class_scores": routing["class_scores"],
            "requires_routing_review": review_flag,
            "ticket_body": body,
            "ticket_summary": summary,
            "retrieved_evidence": evidence,
        })

    @staticmethod
    def _validate_request(request):
        if not isinstance(request, dict):
            return ["request must be an object"]
        problems = []
        if not valid_ticket_id(request.get("ticket_id")):
            problems.append("ticket_id must be a positive integer")
        body = request.get("Body")
        if not isinstance(body, str) or not body.strip():
            problems.append("Body must be a string with at least one non-whitespace character")
        return problems

    def _routing_path(self, log, body):
        routing = self._step(log, "routing", lambda: self.routing.route_ticket({"body": body}), check_routing)
        # routing-review policy step
        scores = routing["class_scores"]
        review_flag = self._step(log, "routing_review", lambda: requires_routing_review(scores),
                                 lambda flag: (flag, {"policy": POLICY_NAME, "requires_routing_review": flag,
                                                      "top_score": round(max(scores.values()), 4)}))
        return routing, review_flag

    def _summary_path(self, log, body):
        evidence = self._step(log, "retrieval",
                              lambda: self.retrieval.retrieve_evidence({"query": body}), check_retrieval)
        messages = self._step(log, "prompt", lambda: build_messages(self.rag_prompt, body, evidence),
                              lambda m: (m, {"evidence_count": len(evidence)}))
        summary = self._step(log, "llm", lambda: self.llm.call_llm(
            {"model": MODEL, "messages": messages, "options": OPTIONS, "format": SUMMARY_SCHEMA}), check_llm)
        return evidence, summary

    @staticmethod
    def _step(log, component, call, check):
        log(component=component, event="started")
        started, stage = perf_counter(), "call"
        try:
            response = call()
            stage = "response_validation"
            value, fields = check(response)
        except Exception as error:
            log(component=component, event="failed", elapsed_ms=elapsed_ms(started),
                failure_stage=stage, error_type=type(error).__name__, error=safe_message(error))
            raise
        log(component=component, event="completed", elapsed_ms=elapsed_ms(started), **fields)
        return value

    def _finish(self, log, started, ticket_id, workflow_record_id, trace_id, status, error=None, package=None):
        result = self._result(ticket_id, workflow_record_id, trace_id, status, error, package)
        try:
            self._step(log, "record_store", lambda: self.record_store.save_record(result), lambda saved: (saved, {}))
        except Exception as save_error:  # not saved -> not a success
            result = self._result(ticket_id, workflow_record_id, trace_id, WORKFLOW_FAILED,
                                  f"saving the workflow result failed: {safe_message(save_error)}")
        log(component="workflow", event="completed", terminal_status=result["terminal_status"],
            elapsed_ms=elapsed_ms(started), error=result["error"])
        return result

    @staticmethod
    def _result(ticket_id, workflow_record_id, trace_id, status, error=None, package=None):
        package = package if status == SUCCESS else {}
        return {
            "ticket_id": ticket_id,
            "workflow_record_id": workflow_record_id,
            "terminal_status": status,
            "recommended_department": package.get("recommended_department"),
            "class_scores": package.get("class_scores"),
            "requires_routing_review": package.get("requires_routing_review", False),
            "human_reviewed_route": None,
            "ticket_body": package.get("ticket_body"),
            "ticket_summary": package.get("ticket_summary"),
            "retrieved_evidence": package.get("retrieved_evidence", []),
            "trace_id": trace_id,
            "error": None if status == SUCCESS else error,
        }

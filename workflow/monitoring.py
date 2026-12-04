# Monitoring: trace reading, time windows and the three operational metrics.
# Windows are inclusive UTC bounds. Events use their own timestamp; results use their workflow "started" event.

import json
import math
from collections import Counter
from datetime import datetime, timedelta

from trace_logger import TraceLogger

OK, REJECTED, FAILED = "summary_ready_for_review", "input_rejected", "workflow_failed"
TIMED = {"routing", "routing_review", "retrieval", "prompt", "llm", "record_store", "workflow"}


class MonitoringTraceLogger(TraceLogger):
    def read_all(self):
        self._ensure_open()
        self._handler.flush()
        with self.log_path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def parse_utc(ts):
    t = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    if t.utcoffset() != timedelta(0):
        raise ValueError("timestamp must be UTC")
    return t


def in_window(ts, start, end):
    t = parse_utc(ts)
    return (start is None or t >= start) and (end is None or t <= end)


def window_events(events, start, end):
    return [e for e in events if e.get("timestamp") and in_window(e["timestamp"], start, end)]


def window_results(records, events, start, end):
    if start is None and end is None:
        return records
    started = {e["trace_id"]: e["timestamp"] for e in events
               if e.get("component") == "workflow" and e.get("event") == "started"}
    return [r for r in records if r.get("trace_id") in started and in_window(started[r["trace_id"]], start, end)]


def ratio(a, b):
    return round(a / b, 4) if b else None


def component_latency(events):
    # workflow time only counts successful runs
    ms = {}
    for e in events:
        c = e.get("component")
        if e.get("event") == "completed" and c in TIMED and (c != "workflow" or e.get("terminal_status") == OK):
            ms.setdefault(c, []).append(float(e["elapsed_ms"]))
    return {c: {"count": len(v), "mean_ms": round(sum(v) / len(v), 3),
                "p95_ms": round(sorted(v)[math.ceil(0.95 * len(v)) - 1], 3)}  # nearest-rank p95
            for c, v in ms.items()}


def workflow_failure_rate(events):
    st = Counter(e.get("terminal_status") for e in events
                 if e.get("component") == "workflow" and e.get("event") == "completed")
    fails = Counter(e["component"] for e in events if e.get("event") == "failed")
    n = st.total()
    return {"workflows": n, "succeeded": st[OK], "failed": st[FAILED], "rejected": st[REJECTED],
            "failure_rate": ratio(st[FAILED], st[OK] + st[FAILED]), "rejection_rate": ratio(st[REJECTED], n),
            "failed_events_by_component": dict(sorted(fails.items()))}


def routing_review(records):
    ok = [r for r in records if r.get("terminal_status") == OK]
    pending = sum(r.get("requires_routing_review") is True for r in ok)
    done = [r for r in ok if r.get("human_reviewed_route") is not None]
    changed = sum(r["human_reviewed_route"] != r.get("recommended_department") for r in done)
    return {"successful_tickets": len(ok), "pending_review": pending, "human_reviewed": len(done),
            "review_rate": ratio(pending + len(done), len(ok)),
            "route_changed_by_reviewer": changed, "override_rate": ratio(changed, len(done))}

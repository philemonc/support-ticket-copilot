"use strict";

/* Support Ticket Copilot UI: a queue of triaged tickets, a triage sheet per ticket and an operations view.
   All text from the API is inserted with textContent (via h()), never as HTML. */

const DEPARTMENTS = [
  "Technical Support", "Product Support", "Customer Service", "IT Support", "Billing and Payments",
  "Returns and Exchanges", "Service Outages and Maintenance", "Sales and Pre-Sales", "Human Resources",
  "General Inquiry",
];
const REVIEW_THRESHOLD = 1.65; // must match routing_review_policy.py
const STATUS = { ok: "summary_ready_for_review", rejected: "input_rejected", failed: "workflow_failed" };

const STEP_NAMES = {
  routing: "Department classifier",
  routing_review: "Review check",
  retrieval: "Knowledge search",
  prompt: "Prompt assembly",
  llm: "LLM summary",
  record_store: "Save record",
  workflow: "Whole ticket",
};
const TIMELINE_GROUPS = [
  ["Routing branch", ["routing", "routing_review"]],
  ["Summary branch", ["retrieval", "prompt", "llm"]],
  ["Finish", ["record_store"]],
];

const SAMPLES = [
  ["Double charge", "Hello,\n\nMy card statement shows two payments of $49 for this month's subscription, both on the 3rd. I only have one account. Could you refund the duplicate payment and confirm it won't happen again next month?\n\nThanks"],
  ["VPN keeps dropping", "Since this morning's update the office VPN disconnects every 10–15 minutes on all of our laptops. Reconnecting works for a while, then it drops again. This is blocking the finance team from reaching the accounting server. Is there a known issue or a setting we should change?"],
  ["Return a TV", "I bought a 65-inch QN90A three weeks ago and there's a vertical line of dead pixels on the left side. I still have the box. How do I return or exchange it, and do I need to pay for the shipping?"],
  ["New hire access", "We have a new employee starting Monday in the support team. Who should I contact to set up her laptop, email and access to the ticketing system before her first day?"],
];

const state = {
  records: [],
  filter: "all",
  department: "",
  selectedId: null,
  windowHours: "",
};

/* ---------- small helpers ---------- */

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = String(value);
    else if (key === "style") Object.assign(node.style, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const $ = (selector) => document.querySelector(selector);

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: options.body ? { "Content-Type": "application/json" } : undefined,
  });
  let data = null;
  try { data = await response.json(); } catch { /* empty or non-JSON body */ }
  return { ok: response.ok, status: response.status, data };
}

function errorText(result, fallback) {
  return (result.data && (result.data.error || result.data.detail)) || fallback;
}

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 2600);
}

function ms(value) {
  if (value === undefined || value === null) return "–";
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
}

function percent(value) {
  return value === null || value === undefined ? "–" : `${Math.round(value * 1000) / 10}%`;
}

function effectiveDepartment(record) {
  return record.human_reviewed_route || record.recommended_department;
}

function statusOf(record) {
  if (record.terminal_status === STATUS.failed) return { label: "Failed", cls: "status-fail" };
  if (record.terminal_status === STATUS.rejected) return { label: "Rejected", cls: "status-fail" };
  if (record.human_reviewed_route) return { label: "Reviewed", cls: "status-reviewed" };
  if (record.requires_routing_review) return { label: "Needs routing review", cls: "status-review" };
  return { label: "Ready", cls: "status-ok" };
}

/* ---------- views ---------- */

function showView(name) {
  for (const view of ["new", "ticket", "ops"]) $(`#view-${view}`).hidden = view !== name;
  $("#open-ops").setAttribute("aria-current", name === "ops" ? "true" : "false");
  if (name !== "ticket") state.selectedId = null;
  renderQueue();
  $("#main").focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

/* ---------- queue ---------- */

async function loadRecords() {
  const result = await api("/tickets");
  if (result.ok && Array.isArray(result.data)) state.records = result.data;
  renderQueue();
  suggestTicketId();
}

function visibleRecords() {
  return state.records.slice().reverse().filter((record) => {
    if (state.filter === "review" && !(record.terminal_status === STATUS.ok && record.requires_routing_review)) return false;
    if (state.filter === "problem" && record.terminal_status === STATUS.ok) return false;
    if (state.department && effectiveDepartment(record) !== state.department) return false;
    return true;
  });
}

function renderQueue() {
  const list = $("#queue");
  const records = visibleRecords();
  list.replaceChildren();
  if (!records.length) {
    const message = state.records.length ? "No tickets match these filters." : "Triaged tickets appear here.";
    list.append(h("li", { class: "queue-empty", text: message }));
    return;
  }
  for (const record of records) {
    const failed = record.terminal_status !== STATUS.ok;
    const flagged = !failed && record.requires_routing_review;
    const snippet = record.ticket_summary?.summary || record.ticket_body || record.error || "";
    list.append(h("li", {},
      h("button", {
        type: "button", class: "queue-item",
        "aria-current": record.workflow_record_id === state.selectedId ? "true" : "false",
        onclick: () => openTicket(record.workflow_record_id),
      },
        h("span", { class: "queue-num", text: `#${record.ticket_id}` }),
        h("span", { class: "queue-dept" },
          failed ? h("span", { class: "queue-fail", text: statusOf(record).label })
            : effectiveDepartment(record),
          flagged ? h("span", { class: "queue-flag", text: "  needs review" }) : null),
        h("span", { class: "queue-snippet", text: snippet.replace(/\s+/g, " ") }),
      )));
  }
}

function suggestTicketId() {
  const input = $("#ticket-id");
  if (input.value) return;
  const highest = state.records.reduce((max, r) => Math.max(max, Number(r.ticket_id) || 0), 0);
  input.value = highest + 1;
}

/* ---------- new ticket ---------- */

function setupComposer() {
  const samples = $("#samples");
  for (const [label, text] of SAMPLES) {
    samples.append(h("button", {
      type: "button", class: "sample", text: label,
      onclick: () => { $("#ticket-body").value = text; $("#ticket-body").focus(); },
    }));
  }
  $("#ticket-form").addEventListener("submit", (event) => { event.preventDefault(); submitTicket(); });
  $("#ticket-body").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); submitTicket(); }
  });
}

function formError(message) {
  const el = $("#form-error");
  el.textContent = message || "";
  el.hidden = !message;
}

async function submitTicket() {
  const button = $("#submit");
  if (button.disabled) return;
  const id = Number($("#ticket-id").value);
  const body = $("#ticket-body").value;
  if (!Number.isInteger(id) || id < 1) return formError("Enter a ticket number that's a whole number above 0.");
  if (!body.trim()) return formError("Paste the customer's message to triage it.");
  formError("");

  button.disabled = true;
  const progress = $("#progress");
  const started = Date.now();
  const tick = () => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    progress.textContent = seconds < 3 ? "Routing and searching the knowledge base…"
      : `Writing the summary with the local LLM… ${seconds} s`;
  };
  tick();
  progress.hidden = false;
  const timer = setInterval(tick, 1000);

  try {
    const result = await api("/tickets/process", { method: "POST", body: JSON.stringify({ ticket_id: id, Body: body }) });
    const record = result.data;
    if (!record || !record.workflow_record_id) {
      formError(errorText(result, `The workflow service answered with HTTP ${result.status}. Check that it's running.`));
      return;
    }
    await loadRecords();
    if (record.terminal_status === STATUS.rejected) {
      formError(`The ticket was rejected: ${record.error}`);
      return;
    }
    $("#ticket-body").value = "";
    $("#ticket-id").value = "";
    suggestTicketId();
    openTicket(record.workflow_record_id, { fresh: true });
  } catch {
    formError("Couldn't reach the workflow service. Check that the containers are running, then try again.");
  } finally {
    clearInterval(timer);
    progress.hidden = true;
    button.disabled = false;
  }
}

/* ---------- ticket sheet ---------- */

function openTicket(recordId, { fresh = false } = {}) {
  const record = state.records.find((r) => r.workflow_record_id === recordId);
  if (!record) return;
  showView("ticket");
  state.selectedId = recordId;
  renderQueue();
  renderTicket(record, fresh);
}

function renderTicket(record, fresh) {
  const view = $("#view-ticket");
  const status = statusOf(record);
  const ok = record.terminal_status === STATUS.ok;

  const head = h("header", { class: "ticket-head" },
    h("h1", { text: `Ticket ${record.ticket_id}` }),
    h("span", { class: `status ${status.cls}`, text: status.label }),
    ok ? h("button", { type: "button", class: "btn btn-small", onclick: () => copySummary(record), text: "Copy summary" }) : null,
  );

  const left = h("div", { class: "col" });
  const right = h("div", { class: "col" });

  if (!ok) {
    left.append(h("div", { class: "panel error-box" },
      h("h2", { text: record.terminal_status === STATUS.rejected ? "Why it was rejected" : "What went wrong" }),
      h("p", { text: record.error || "No error message was recorded." })));
  }
  if (record.ticket_body) left.append(customerPanel(record.ticket_body));
  if (record.ticket_summary) left.append(summaryPanel(record.ticket_summary));
  if (record.retrieved_evidence?.length) left.append(evidencePanel(record.retrieved_evidence));

  if (record.class_scores) right.append(routePanel(record));
  const timeline = h("div", { class: "panel" }, h("h2", { text: "Timeline" }), h("p", { class: "panel-note", text: "Loading…" }));
  right.append(timeline);

  view.className = fresh ? "view is-fresh" : "view";
  view.replaceChildren(head, h("div", { class: "sheet" }, left, right));
  loadTimeline(record.trace_id, timeline);
}

function customerPanel(body) {
  const letter = h("blockquote", { class: "letter", text: body });
  const panel = h("div", { class: "panel" }, h("h2", { text: "Customer wrote" }), letter);
  if (body.length > 700) {
    letter.classList.add("is-clamped");
    const toggle = h("button", {
      type: "button", class: "link-btn", text: "Show the whole message",
      onclick: () => {
        const clamped = letter.classList.toggle("is-clamped");
        toggle.textContent = clamped ? "Show the whole message" : "Show less";
      },
    });
    panel.append(toggle);
  }
  return panel;
}

function summaryPanel(summary) {
  const missing = summary.missing_information || [];
  return h("div", { class: "panel" },
    h("h2", { text: "Draft summary" }),
    h("p", { class: "summary-lead", text: summary.summary }),
    h("dl", { class: "facts" },
      h("dt", { text: "They're asking for" }),
      h("dd", { text: summary.customer_request }),
      h("dt", { text: "Still need from them" }),
      h("dd", {}, missing.length ? h("ul", {}, missing.map((item) => h("li", { text: item })))
        : h("span", { class: "none", text: "Nothing, the ticket has what's needed." })),
    ));
}

function evidencePanel(evidence) {
  return h("div", { class: "panel" },
    h("h2", { text: "Matching help articles" }),
    h("ul", { class: "matches" }, evidence.map((item) => {
      const meta = item.metadata || {};
      const similarity = Math.max(0, 1 - Number(item.distance));
      return h("li", { class: "match" },
        h("details", {},
          h("summary", {},
            h("span", { class: "match-title", text: meta.title || item.chunk_id }),
            h("span", { class: "match-meta", text: [meta.section_heading, meta.article_id].filter(Boolean).join(", ") }),
            h("span", { class: "match-score" }, h("b", { text: `${Math.round(similarity * 100)}%` }), "similar"),
          ),
          h("p", { class: "match-body", text: item.content })));
    })));
}

function routePanel(record) {
  const scores = Object.entries(record.class_scores).sort((a, b) => b[1] - a[1]);
  const top = scores[0][1];
  const needsReview = record.requires_routing_review && !record.human_reviewed_route;
  const low = Math.min(0, ...scores.map(([, v]) => v));
  const high = Math.max(REVIEW_THRESHOLD * 1.25, top);
  const x = (value) => `${((value - low) / (high - low)) * 100}%`;

  const chart = h("div", { class: "chart", role: "img",
    "aria-label": `Department scores. Highest: ${scores[0][0]} at ${top.toFixed(2)}.` });
  scores.forEach(([dept, value], index) => {
    const from = Math.min(0, value), to = Math.max(0, value);
    chart.append(h("div", { class: `bar-row${index === 0 ? " is-top" : ""}` },
      h("span", { class: "bar-label", title: dept, text: dept }),
      h("span", { class: "bar-track" },
        h("span", { class: "bar", style: { left: x(from), width: `calc(${x(to)} - ${x(from)})`, animationDelay: `${index * 30}ms` } }),
        index === 0 && low < 0 ? h("span", { class: "zero-line", style: { left: x(0) } }) : null,
        index === 0 ? h("span", { class: "threshold-line", style: { left: x(REVIEW_THRESHOLD) } }) : null),
      h("span", { class: "bar-value", text: value.toFixed(2).replace("-", "\u2212") })));
  });

  const panel = h("div", { class: `panel route${needsReview ? " is-review" : ""}` },
    h("h2", { text: record.human_reviewed_route ? "Department (set by reviewer)" : "Recommended department" }),
    h("p", { class: "route-dept", text: effectiveDepartment(record) }),
    h("p", {
      class: `route-why${needsReview ? " warn" : ""}`,
      text: record.human_reviewed_route
        ? `The classifier suggested ${record.recommended_department}.`
        : needsReview
          ? `Top score ${top.toFixed(2)} is under ${REVIEW_THRESHOLD}, so a person should confirm the department.`
          : `Top score ${top.toFixed(2)} clears the ${REVIEW_THRESHOLD} review line.`,
    }),
    chart,
    h("p", { class: "chart-legend", text: `review line (${REVIEW_THRESHOLD})` }),
  );
  if (record.terminal_status === STATUS.ok) panel.append(reassignForm(record));
  return panel;
}

function reassignForm(record) {
  const current = effectiveDepartment(record);
  const select = h("select", { id: "reassign" },
    DEPARTMENTS.map((d) => h("option", { value: d, selected: d === current, text: d })));
  const button = h("button", { type: "submit", class: "btn btn-small", text: record.requires_routing_review ? "Confirm" : "Change" });
  const syncLabel = () => {
    button.textContent = select.value === current && record.requires_routing_review ? "Confirm" : "Change";
  };
  select.addEventListener("change", syncLabel);
  return h("form", {
    class: "reassign",
    onsubmit: async (event) => {
      event.preventDefault();
      button.disabled = true;
      const result = await api(`/tickets/${record.workflow_record_id}/routing-review`, {
        method: "POST", body: JSON.stringify({ human_reviewed_route: select.value }),
      });
      button.disabled = false;
      if (!result.ok) return toast(errorText(result, "Couldn't save the department."));
      toast(`Department set to ${select.value}`);
      await loadRecords();
      openTicket(record.workflow_record_id);
    },
  },
    h("label", { for: "reassign", text: "Department for this ticket" }),
    h("div", { class: "reassign-row" }, select, button),
    record.human_reviewed_route ? h("span", { class: "reviewed-note", text: "A person has reviewed this route." }) : null,
  );
}

async function copySummary(record) {
  const s = record.ticket_summary;
  const lines = [
    `Ticket ${record.ticket_id}: ${effectiveDepartment(record)}`,
    "",
    s.summary,
    `Request: ${s.customer_request}`,
    `Missing: ${s.missing_information.length ? s.missing_information.join("; ") : "nothing"}`,
  ];
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    toast("Summary copied");
  } catch {
    toast("Your browser blocked copying. Select the text instead.");
  }
}

/* ---------- timeline ---------- */

async function loadTimeline(traceId, container) {
  const result = await api(`/ops/traces?trace_id=${encodeURIComponent(traceId)}`);
  const heading = container.querySelector("h2") || h("h2", { text: "Timeline" });
  if (!result.ok || !Array.isArray(result.data) || !result.data.length) {
    container.replaceChildren(heading, h("p", { class: "panel-note", text: "No trace events were found for this ID." }));
    return;
  }
  container.replaceChildren(heading, timelineView(result.data), h("p", { class: "trace-id" }, "Trace ", h("code", { text: traceId })));
}

function timelineView(events) {
  const time = (e) => Date.parse(e.timestamp);
  const start = Math.min(...events.map(time));
  const steps = {};
  for (const e of events) {
    const step = (steps[e.component] ||= {});
    if (e.event === "started") step.start = time(e) - start;
    else { step.elapsed = Number(e.elapsed_ms); step.failed = e.event === "failed"; step.done = true; }
  }
  const total = steps.workflow?.elapsed
    || Math.max(1, ...Object.values(steps).map((s) => (s.start || 0) + (s.elapsed || 0)));

  const wrap = h("div", { class: "timeline" });
  for (const [group, components] of TIMELINE_GROUPS) {
    const present = components.filter((c) => steps[c]);
    if (!present.length) continue;
    wrap.append(h("div", { class: "tl-group", text: group }));
    for (const component of present) {
      const s = steps[component];
      const begin = s.start || 0;
      const length = s.done ? s.elapsed : total - begin;
      wrap.append(h("div", { class: "tl-row" },
        h("span", { text: STEP_NAMES[component] || component }),
        h("span", { class: "tl-track" },
          h("span", {
            class: `tl-bar${s.failed ? " is-failed" : ""}${s.done ? "" : " is-running"}`,
            style: { left: `${(begin / total) * 100}%`, width: `${Math.max(0.6, (length / total) * 100)}%` },
            title: `${STEP_NAMES[component] || component}: ${ms(s.elapsed)}`,
          })),
        h("span", { class: "tl-ms", text: s.failed ? "failed" : s.done ? ms(s.elapsed) : "no end" })));
    }
  }
  wrap.append(h("div", { class: "tl-row" },
    h("b", { text: "Total" }), h("span"), h("b", { class: "tl-ms", text: ms(total) })));
  return wrap;
}

/* ---------- operations ---------- */

function windowQuery() {
  if (!state.windowHours) return "";
  const start = new Date(Date.now() - Number(state.windowHours) * 3600 * 1000).toISOString();
  return `?start=${encodeURIComponent(start)}`;
}

async function loadOps() {
  const body = $("#ops-body");
  body.replaceChildren(h("p", { class: "panel-note", text: "Loading metrics…" }));
  const query = windowQuery();
  const [latency, failures, review] = await Promise.all([
    api(`/ops/metrics/component_latency${query}`),
    api(`/ops/metrics/workflow_failure_rate${query}`),
    api(`/ops/metrics/routing_review${query}`),
  ]);
  if (!latency.ok || !failures.ok || !review.ok) {
    body.replaceChildren(h("div", { class: "empty" }, h("strong", { text: "Metrics aren't available." }),
      errorText(latency.ok ? (failures.ok ? review : failures) : latency, "The workflow service didn't answer.")));
    return;
  }
  const f = failures.data.value, r = review.data.value, l = latency.data.value;
  if (!f.workflows) {
    body.replaceChildren(h("div", { class: "empty" }, h("strong", { text: "No tickets in this time window." }),
      "Triage a ticket, or pick a longer window."));
    return;
  }

  const outcomes = h("div", { class: "panel" }, h("h2", { text: "Outcomes" }),
    h("div", { class: "kpis" },
      kpi(f.workflows, "tickets"),
      kpi(f.succeeded, "summarized"),
      kpi(percent(f.failure_rate), "failure rate", f.failed > 0),
      kpi(percent(f.rejection_rate), "rejected input")),
    Object.keys(f.failed_events_by_component).length
      ? h("p", { class: "panel-note", style: { marginTop: "12px" },
        text: `Failures by step: ${Object.entries(f.failed_events_by_component).map(([c, n]) => `${STEP_NAMES[c] || c} ${n}`).join(", ")}` })
      : null);

  const reviewPanel = h("div", { class: "panel" }, h("h2", { text: "Routing review" }),
    h("div", { class: "kpis" },
      kpi(percent(r.review_rate), "flagged for review"),
      kpi(r.pending_review, "waiting for a person"),
      kpi(percent(r.override_rate), "changed by reviewer")));

  const order = ["routing", "routing_review", "retrieval", "prompt", "llm", "record_store", "workflow"];
  const rows = order.filter((c) => l[c]);
  const maxP95 = Math.max(...rows.map((c) => l[c].p95_ms), 1);
  const latencyPanel = h("div", { class: "panel panel-wide" }, h("h2", { text: "Step latency" }),
    h("table", {},
      h("thead", {}, h("tr", {}, h("th", { text: "Step" }), h("th", { class: "num", text: "Runs" }),
        h("th", { class: "num", text: "Average" }), h("th", { class: "num", text: "95th percentile" }), h("th", {}))),
      h("tbody", {}, rows.map((c) => h("tr", {},
        h("td", { text: STEP_NAMES[c] || c }),
        h("td", { class: "num", text: l[c].count }),
        h("td", { class: "num", text: ms(l[c].mean_ms) }),
        h("td", { class: "num", text: ms(l[c].p95_ms) }),
        h("td", { class: "p95-cell" }, h("div", { class: "p95-bar", style: { width: `${(l[c].p95_ms / maxP95) * 100}%` } })))))));

  body.replaceChildren(h("div", { class: "ops-grid" }, outcomes, reviewPanel, latencyPanel));
}

function kpi(value, label, warn) {
  return h("div", { class: `kpi${warn ? " warn" : ""}` }, h("b", { text: value }), h("span", { text: label }));
}

async function lookupTrace(event) {
  event.preventDefault();
  const id = $("#trace-id").value.trim();
  const out = $("#trace-result");
  if (!id) { out.replaceChildren(); return; }
  const panel = h("div", { class: "panel" }, h("h2", { text: "Timeline" }), h("p", { class: "panel-note", text: "Loading…" }));
  out.replaceChildren(panel);
  await loadTimeline(id, panel);
}

/* ---------- health ---------- */

async function checkHealth() {
  const el = $("#health");
  try {
    const result = await api("/health");
    el.className = `health ${result.ok ? "is-up" : "is-down"}`;
    el.textContent = result.ok ? "Online" : "Offline";
  } catch {
    el.className = "health is-down";
    el.textContent = "Offline";
  }
}

/* ---------- wiring ---------- */

function setupSegmented(container, onChange) {
  container.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    for (const b of container.querySelectorAll("button")) b.setAttribute("aria-checked", b === button ? "true" : "false");
    onChange(button);
  });
}

function init() {
  const deptFilter = $("#department-filter");
  for (const d of DEPARTMENTS) deptFilter.append(h("option", { value: d, text: d }));
  deptFilter.addEventListener("change", () => { state.department = deptFilter.value; renderQueue(); });
  setupSegmented($(".sidebar .segmented"), (b) => { state.filter = b.dataset.filter; renderQueue(); });
  setupSegmented($("#view-ops .segmented"), (b) => { state.windowHours = b.dataset.window; loadOps(); });

  $("#new-ticket").addEventListener("click", () => { showView("new"); $("#ticket-body").focus(); });
  $("#open-ops").addEventListener("click", () => { showView("ops"); loadOps(); });
  $("#trace-form").addEventListener("submit", lookupTrace);
  setupComposer();

  checkHealth();
  setInterval(checkHealth, 15000);
  loadRecords();
}

init();

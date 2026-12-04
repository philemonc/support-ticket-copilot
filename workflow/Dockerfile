FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    TRACE_LOG_PATH=/app/traces/traces.jsonl \
    RECORD_STORE_PATH=/app/data/workflow_records.json
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Workflow, routing-review policy, record store, monitoring, HTTP clients, LLM client, tracing
# and the RAG summarization prompt.
COPY workflow_api.py workflow.py routing_review_policy.py workflow_record_store.py monitoring.py \
     service_clients.py llm_service.py trace_logger.py rag_prompt.txt ./
# Web UI under /app/ui, served by web_app.py on top of workflow_api.app.
COPY ui/index.html ui/app.js ui/styles.css ./ui/
COPY web_app.py ./
# Traces and saved results live here; Compose mounts a named volume on each directory.
RUN mkdir -p /app/traces /app/data
EXPOSE 8000
CMD ["uvicorn", "web_app:app", "--host", "0.0.0.0", "--port", "8000"]

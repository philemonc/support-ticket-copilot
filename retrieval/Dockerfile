FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/hf_home
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the pinned embedding model at build time so that it is stored in the image.
# The repository, revision and files come from VectorStore.py (single source of truth).
COPY VectorStore.py ./
RUN python -c "from huggingface_hub import snapshot_download; from VectorStore import MODEL_REPOSITORY, MODEL_REVISION, MODEL_FILES; print(snapshot_download(repo_id=MODEL_REPOSITORY, revision=MODEL_REVISION, allow_patterns=list(MODEL_FILES)))"

ENV HF_HUB_OFFLINE=1
COPY retrieval_service.py retrieval_api.py ./
COPY knowledge_base_store ./knowledge_base_store

# Fail the build unless the store opens and answers a query offline with the baked-in model.
RUN python -c "import os; from retrieval_service import RetrievalService; n = len(RetrievalService().retrieve_evidence({'query': 'build check'})['evidence']); print(n, 'records', flush=True); os._exit(0 if n == 5 else 1)"

EXPOSE 8000
CMD ["uvicorn", "retrieval_api:app", "--host", "0.0.0.0", "--port", "8000"]

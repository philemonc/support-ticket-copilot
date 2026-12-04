FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# The classifier classes must keep their top-level module paths (classifier, classifier_knn) beside the
# persisted model, because the pickled model refers to them by those names.
COPY classifier.py classifier_knn.py routing_service.py router_api.py ticket_router_model.joblib ./
EXPOSE 8000
CMD ["uvicorn", "router_api:app", "--host", "0.0.0.0", "--port", "8000"]

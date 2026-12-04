"""Retrieval service around VectorStore and the prebuilt knowledge_base_store/ folder."""

import math
import numbers
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from VectorStore import VectorStore  # noqa: E402

DEFAULT_DATABASE_PATH = HERE / "knowledge_base_store"
SELECTED_TOP_K = 5  # chosen by retrieval evaluation
RECORD_FIELDS = ("rank", "chunk_id", "distance", "content", "metadata")


class RetrievalRequestError(ValueError):
    """The request breaks the retrieval request contract."""


class RetrievalServiceError(RuntimeError):
    """The vector store failed or its output breaks the retrieval response contract."""


class RetrievalService:
    def __init__(self, database_path=DEFAULT_DATABASE_PATH, top_k=SELECTED_TOP_K):
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise RetrievalServiceError("top_k must be a positive integer")
        database_path = Path(database_path)
        if not database_path.is_dir():  # never create a new, empty store by accident
            raise RetrievalServiceError(f"vector store {database_path.name} not found")
        try:  # open the persisted store once; never rebuild it
            self.store = VectorStore(database_path)
        except Exception as error:
            raise RetrievalServiceError(f"could not open vector store ({type(error).__name__})") from error
        self.top_k = top_k

    def retrieve_evidence(self, request):
        if not isinstance(request, dict) or set(request) != {"query"}:
            raise RetrievalRequestError("request must be an object with exactly one field: query")
        query = request["query"]
        if not isinstance(query, str) or not query.strip():
            raise RetrievalRequestError("query must be a string with at least one non-whitespace character")

        try:
            records = list(self.store.query(query, top_k=self.top_k))  # unaltered query text
        except Exception as error:
            raise RetrievalServiceError(f"vector store query failed ({type(error).__name__})") from error

        if len(records) != self.top_k:
            raise RetrievalServiceError(f"expected {self.top_k} records, got {len(records)}")
        for rank, record in enumerate(records, 1):
            self._check(record, rank)
        # The records exactly as VectorStore.query() returned them, in order (not copied or converted).
        return {"evidence": records, "top_k": self.top_k}

    @staticmethod
    def _check(record, rank):
        if not isinstance(record, dict) or not set(RECORD_FIELDS) <= set(record):
            raise RetrievalServiceError(f"record {rank} lacks one of {', '.join(RECORD_FIELDS)}")
        distance = record["distance"]
        if (record["rank"] != rank or not isinstance(record["chunk_id"], str) or not record["chunk_id"]
                or not isinstance(distance, numbers.Real) or isinstance(distance, bool)
                or not math.isfinite(distance) or not isinstance(record["content"], str)
                or not isinstance(record["metadata"], dict)):
            raise RetrievalServiceError(f"record {rank} breaks the evidence record contract")

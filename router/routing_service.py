"""Routing service around the trained ticket classifier.

Uses classifier.py (TicketClassifier: TF-IDF + LinearSVC), classifier_knn.py (TicketClassifierKNN,
which adds a nearest-neighbour vote) and ticket_router_model.joblib (the trained model).
"""

import math
import numbers
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from classifier_knn import TicketClassifierKNN  # noqa: E402

DEFAULT_MODEL_PATH = HERE / "ticket_router_model.joblib"
DEPARTMENTS = (
    "Billing and Payments", "Customer Service", "General Inquiry", "Human Resources", "IT Support",
    "Product Support", "Returns and Exchanges", "Sales and Pre-Sales",
    "Service Outages and Maintenance", "Technical Support",
)


class RoutingRequestError(ValueError):
    """The request breaks the routing request contract."""


class RoutingServiceError(RuntimeError):
    """The classifier failed or its output breaks the routing response contract."""


class RoutingService:
    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        try:  # load once, reuse for every request
            self.classifier = TicketClassifierKNN.load(self.model_path)
            classes = {str(c) for c in self.classifier.model.classes_}
        except Exception as error:
            raise RoutingServiceError(
                f"could not load classifier {self.model_path.name} ({type(error).__name__})") from error
        if classes != set(DEPARTMENTS):
            raise RoutingServiceError("classifier departments differ from the allowed departments")

    def route_ticket(self, request):
        if not isinstance(request, dict) or set(request) != {"body"}:
            raise RoutingRequestError("request must be an object with exactly one field: body")
        body = request["body"]
        if not isinstance(body, str) or not body.strip():
            raise RoutingRequestError("body must be a string with at least one non-whitespace character")

        try:
            prediction = self.classifier.predict(body)  # raw Body; cleaning is inside the classifier
            label, scores = prediction["label"], prediction["scores"]
        except Exception as error:
            raise RoutingServiceError(f"classifier prediction failed ({type(error).__name__})") from error

        if not isinstance(scores, dict) or set(scores) != set(DEPARTMENTS):
            raise RoutingServiceError("class_scores must contain exactly the allowed departments")
        if not all(isinstance(s, numbers.Real) and not isinstance(s, bool) and math.isfinite(s)
                   for s in scores.values()):
            raise RoutingServiceError("class_scores must be finite numbers")
        if label not in DEPARTMENTS or scores[label] != max(scores.values()):
            raise RoutingServiceError("recommended_department must be the highest-scoring allowed department")

        return {"recommended_department": label,
                "class_scores": {d: float(s) for d, s in scores.items()},
                "model": self.model_path.name}

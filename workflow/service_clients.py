"""HTTP clients for the routing and retrieval services.

Each client exposes the same method as the service it calls (route_ticket / retrieve_evidence take and
return the same dicts), so the workflow does not depend on the transport: a POST to the service container.

HTTP outcome                         -> raised exception
422 from the service                 -> RoutingRequestError / RetrievalRequestError (contract violation)
any other non-200, bad JSON, timeout,
or connection failure                -> RoutingServiceError / RetrievalServiceError
Messages carry the service's own error text (written to contain no ticket text) or the exception type only.
"""

import requests


class RoutingRequestError(ValueError):
    """The routing service rejected the request (HTTP 422)."""


class RoutingServiceError(RuntimeError):
    """The routing service failed, was unreachable, or returned an unusable reply."""


class RetrievalRequestError(ValueError):
    """The retrieval service rejected the request (HTTP 422)."""


class RetrievalServiceError(RuntimeError):
    """The retrieval service failed, was unreachable, or returned an unusable reply."""


def _post(name, url, payload, timeout_s, request_error, service_error):
    try:
        response = requests.post(url, json=payload, timeout=timeout_s)
    except requests.Timeout as exc:
        raise service_error(f"{name} service timed out after {timeout_s} s") from exc
    except requests.RequestException as exc:
        raise service_error(f"{name} service unreachable ({type(exc).__name__})") from exc
    try:
        body = response.json()
    except ValueError as exc:
        raise service_error(f"{name} service returned HTTP {response.status_code} with a non-JSON body") from exc
    if response.status_code == 200:
        return body
    message = body.get("error") if isinstance(body, dict) else None
    detail = f": {message}" if isinstance(message, str) and message else ""
    error = request_error if response.status_code == 422 else service_error
    raise error(f"{name} service returned HTTP {response.status_code}{detail}")


class RoutingClient:
    def __init__(self, base_url, timeout_s=60):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def route_ticket(self, request):
        return _post("routing", f"{self.base_url}/route", request, self.timeout_s,
                     RoutingRequestError, RoutingServiceError)


class RetrievalClient:
    def __init__(self, base_url, timeout_s=120):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def retrieve_evidence(self, request):
        return _post("retrieval", f"{self.base_url}/search", request, self.timeout_s,
                     RetrievalRequestError, RetrievalServiceError)

"""LLM service: sends any chat prompt to the Ollama API.

Model, prompt, generation settings and output schema come with each call. In the deployment the
workflow passes the Ollama container's URL (OLLAMA_URL, e.g. http://ollama:11434).
"""

import json
import socket
import urllib.error
import urllib.request

DEFAULT_OLLAMA_URL = "http://localhost:11434"
ROLES = {"system", "user", "assistant"}
REQUEST_FIELDS = {"model", "messages", "options", "format"}


class LLMRequestError(ValueError):
    """The request breaks the LLM request contract."""


class LLMServiceError(RuntimeError):
    """Ollama failed or returned a reply that breaks the LLM response contract."""


class LLMClient:
    def __init__(self, ollama_url=DEFAULT_OLLAMA_URL, timeout_s=600):
        if not isinstance(ollama_url, str) or not ollama_url.startswith(("http://", "https://")):
            raise LLMRequestError("ollama_url must be an http(s) URL")
        if not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise LLMRequestError("timeout_s must be positive")
        self.ollama_url = ollama_url.rstrip("/")
        self.timeout_s = timeout_s

    def call_llm(self, request):
        self._validate(request)
        payload = {"model": request["model"], "messages": request["messages"], "stream": False}
        payload.update({k: request[k] for k in ("options", "format") if k in request})

        http_request = urllib.request.Request(
            f"{self.ollama_url}/api/chat", json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout_s) as response:
                reply = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise LLMServiceError(f"Ollama returned HTTP {error.code}") from error
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as error:
            raise LLMServiceError(f"Ollama unreachable ({type(error).__name__})") from error
        except ValueError as error:
            raise LLMServiceError("Ollama reply is not valid JSON") from error

        if not isinstance(reply, dict) or "error" in reply:
            raise LLMServiceError("Ollama reported an error")
        content = (reply.get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMServiceError("Ollama reply has no message content")
        return {"model": reply.get("model", request["model"]), "content": content,
                "done_reason": reply.get("done_reason"),
                "prompt_eval_count": reply.get("prompt_eval_count"),
                "eval_count": reply.get("eval_count")}

    @staticmethod
    def _validate(request):
        if not isinstance(request, dict) or not {"model", "messages"} <= set(request) <= REQUEST_FIELDS:
            raise LLMRequestError("request needs model and messages; optional: options, format")
        if not isinstance(request["model"], str) or not request["model"].strip():
            raise LLMRequestError("model must be a non-empty string")
        messages = request["messages"]
        if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] in ROLES
                and isinstance(m["content"], str) for m in messages):
            raise LLMRequestError("messages must be a non-empty list of {role, content} objects")
        if not any(m["content"].strip() for m in messages):
            raise LLMRequestError("messages must contain a non-blank prompt")
        if "options" in request and not isinstance(request["options"], dict):
            raise LLMRequestError("options must be an object")
        if "format" in request and not (request["format"] == "json" or isinstance(request["format"], dict)):
            raise LLMRequestError('format must be a JSON Schema object or "json"')

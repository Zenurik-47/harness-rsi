"""OpenAI-compatible HTTP backend (the swap point for a real model).

Config comes from configs/default.json and the API key from an environment
variable; nothing secret is stored in the repo. Endpoint: POST {base_url}/chat/completions.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .base import Backend, BackendError


class HttpBackend(Backend):
    name = "http"

    def __init__(self, base_url: str, model: str, api_key_env: str = "HARNESS_API_KEY",
                 timeout_s: int = 120, models: dict = None, base_urls: dict = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.models = dict(models or {})
        self.base_urls = {key: str(value).rstrip("/") for key, value in (base_urls or {}).items()}

    def _model(self, tool: str) -> str:
        return self.models.get(tool, self.model)

    def _base(self, tool: str) -> str:
        return self.base_urls.get(tool, self.base_url)

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise BackendError("BACKEND.NO_KEY", f"environment variable {self.api_key_env} is empty")
        return key

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        model = self._model(tool)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a careful clinical research assistant. "
                                              "Answer with the requested format only."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self._base(tool)}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._api_key()}"},
            method="POST",
        )
        start = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BackendError("BACKEND.HTTP", f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError("BACKEND.UNREACHABLE", str(exc)) from exc
        message = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
        usage = body.get("usage") or {}
        meta = self._meta(
            tool, prompt, message, "http", body.get("model", model),
            tokens_out=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=int((time.time() - start) * 1000),
        )
        meta["tokens_in"] = int(usage.get("prompt_tokens", meta["tokens_in"]) or meta["tokens_in"])
        return {"output": message, "raw": message, "meta": meta}

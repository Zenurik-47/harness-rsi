"""OpenAI-compatible HTTP backend (the swap point for a real model).

Config comes from configs/default.json and the API key from an environment
variable; nothing secret is stored in the repo. Endpoint: POST {base_url}/chat/completions.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .base import Backend, BackendError


class HttpBackend(Backend):
    name = "http"

    def __init__(self, base_url: str, model: str, api_key_env: str = "HARNESS_API_KEY",
                 timeout_s: int = 120, models: dict = None, base_urls: dict = None,
                 api_key_envs: dict = None, cache_dir: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.models = dict(models or {})
        self.base_urls = {key: str(value).rstrip("/") for key, value in (base_urls or {}).items()}
        self.api_key_envs = dict(api_key_envs or {})
        self.cache_dir = str(cache_dir or "")
        # Inherit a partial proposer route only from the same endpoint.
        for role in ("SYNTH", "T4"):
            if not (self.models.get(role) or self.base_urls.get(role)):
                continue
            base = self._base(role)
            if self.base_urls.get("PROPOSER", base) != base:
                continue
            self.models.setdefault("PROPOSER", self._model(role))
            self.base_urls.setdefault("PROPOSER", base)
            self.api_key_envs.setdefault("PROPOSER", self._key_env(role))
            break

    def _model(self, tool: str) -> str:
        return self.models.get(tool, self.model)

    def _base(self, tool: str) -> str:
        return self.base_urls.get(tool, self.base_url)

    def _is_local(self, base_url: str = None) -> bool:
        target = base_url or self.base_url
        try:
            host = (urllib.parse.urlparse(target).hostname or "").lower()
        except ValueError:
            host = ""
        return host in ("127.0.0.1", "localhost", "::1")

    def _key_env(self, tool: str = None) -> str:
        if tool is None:
            return self.api_key_env
        return self.api_key_envs.get(tool, self.api_key_env)

    def _api_key(self, tool: str = None) -> str:
        env_name = self._key_env(tool)
        key = os.environ.get(env_name, "").strip() if env_name else ""
        if not key:
            base = self._base(tool) if tool is not None else self.base_url
            # Preserve the legacy no-key probe on the discard endpoint only.
            if self._is_local(base) and base != "http://127.0.0.1:9/v1":
                return ""
            raise BackendError("BACKEND.NO_KEY", f"environment variable {env_name} is empty")
        return key

    @staticmethod
    def _previous_output(tool: str, ctx):
        if isinstance(ctx, dict):
            extra = ctx.get("extra")
        else:
            extra = getattr(ctx, "extra", None) if ctx is not None else None
        if not isinstance(extra, dict):
            return None
        for key in (f"last_{tool.lower()}", "last_output"):
            value = extra.get(key)
            if value is None or value == "":
                continue
            if isinstance(value, str):
                return value
            try:
                return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            except (TypeError, ValueError):
                return str(value)
        return None

    def _repair_feedback(self, tool: str, ctx, repair: list) -> str:
        lines = [
            "",
            "=== REPAIR REQUIRED ===",
            "Your previous output failed deterministic verification.",
            "Fix ONLY the violations listed below and return strictly the requested "
            "format with no prose or markdown fences.",
        ]
        previous = self._previous_output(tool, ctx)
        if previous:
            if len(previous) > 4000:
                previous = previous[:4000] + "\n[truncated]"
            lines += ["", "Previous defective output:", previous]
        lines += ["", "Violations to fix:"]
        budget = 2400
        for patch in repair:
            if not isinstance(patch, dict):
                continue
            rule = patch.get("rule", "")
            code = patch.get("code") or patch.get("assertion") or ""
            instruction = patch.get("instruction", "")
            message = patch.get("message", "")
            item = f"- [{rule}] {code}: {instruction}"
            if message:
                item += f" (detail: {message})"
            if len(item) > budget:
                lines.append(item[:budget] + " [truncated]")
                break
            lines.append(item)
            budget -= len(item)
        extra = ctx.get("extra") if isinstance(ctx, dict) else getattr(ctx, "extra", None)
        hints = extra.get("memory_hints") if isinstance(extra, dict) else None
        if isinstance(hints, list) and hints:
            lines += ["", "Historical verified fixes (reference only):"]
            total = 0
            for hint in hints[:3]:
                if not isinstance(hint, dict):
                    continue
                if total >= 600:
                    break
                source = hint.get("source") or "seed"
                patch_text = hint.get("patch") or hint.get("note") or ""
                item = f"- [{hint.get('id', '')}] ({source}) {patch_text}"
                remaining = 600 - total
                if len(item) > remaining:
                    item = item[:max(0, remaining - 1)] + "…"
                lines.append(item)
                total += len(item)
        lines += [
            "",
            "Return strictly the requested format (JSON / SQL / list) only, with no "
            "surrounding prose.",
        ]
        return "\n".join(lines)

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        model = self._model(tool)
        base = self._base(tool)
        user_prompt = prompt
        if repair:
            user_prompt = f"{prompt}\n{self._repair_feedback(tool, ctx, repair)}"
        temperature = 0
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a careful clinical research assistant. "
                                              "Answer with the requested format only."},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if model == "deepseek-flash" and urllib.parse.urlparse(base).hostname == "api.deepseek.com":
            # Thinking mode ignores temperature.
            payload["thinking"] = {"type": "disabled"}
        cache_path = None
        if self.cache_dir and temperature == 0:
            cache_key = hashlib.sha256(json.dumps({
                "base": base,
                "model": model,
                "messages": payload["messages"],
                "temperature": 0,
                **({"thinking": payload["thinking"]} if "thinking" in payload else {}),
            }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
            cache_path = Path(self.cache_dir) / f"{cache_key}.json"
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (not isinstance(cached, dict)
                            or not isinstance(cached.get("output"), str)
                            or not cached["output"].strip()
                            or not isinstance(cached.get("meta"), dict)):
                        raise ValueError("invalid cache entry")
                    meta = dict(cached["meta"])
                    meta["cache_hit"] = True
                    meta["latency_ms"] = 0
                    return {
                        "output": cached.get("output"),
                        "raw": cached.get("raw", ""),
                        "meta": meta,
                    }
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
        key = self._api_key(tool)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        start = time.time()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BackendError("BACKEND.HTTP", f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError("BACKEND.UNREACHABLE", f"{tool} {base}: {exc}") from exc
        except ValueError as exc:
            raise BackendError("BACKEND.BAD_RESPONSE", f"{tool}: invalid JSON") from exc
        try:
            message = body["choices"][0]["message"]["content"]
            if not isinstance(message, str) or not message.strip():
                raise ValueError("missing message content")
            usage = body.get("usage") or {}
            tokens_in = int(usage.get("prompt_tokens") or 0)
            tokens_out = int(usage.get("completion_tokens") or 0)
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
            raise BackendError("BACKEND.BAD_RESPONSE", f"{tool}: invalid chat completion ({exc})") from exc
        meta = self._meta(
            tool, user_prompt, message, "http", body.get("model") or model,
            tokens_out=tokens_out,
            latency_ms=int((time.time() - start) * 1000),
        )
        meta["tokens_in"] = tokens_in or meta["tokens_in"]
        if repair:
            meta["repair_count"] = len(repair)
            meta.setdefault("extra", {})["repair_count"] = len(repair)
        if cache_path is not None:
            meta["cache_hit"] = False
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = cache_path.with_name(
                    f"{cache_path.name}.{os.getpid()}.tmp")
                tmp_path.write_text(json.dumps({
                    "output": message,
                    "raw": message,
                    "meta": meta,
                }, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_path, cache_path)
            except OSError:
                pass
        return {"output": message, "raw": message, "meta": meta}

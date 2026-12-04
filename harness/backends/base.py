"""Backend contract: one call = one generation, with provenance metadata."""
from __future__ import annotations

from ..contracts import Meta, sha16


class BackendError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


class Backend:
    name = "base"

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        """Return {'output': Any, 'raw': str, 'meta': dict}."""
        raise NotImplementedError

    def _meta(self, tool: str, prompt: str, raw: str, source: str,
              model_version: str, tokens_out: int = 0, **extra) -> dict:
        meta = Meta(
            model_version=model_version,
            prompt_hash=sha16(prompt),
            prompt_source=source,
            tokens_in=max(1, len(prompt) // 4),
            tokens_out=tokens_out,
            latency_ms=int(extra.pop("latency_ms", 0)),
            dict_version=str(extra.pop("dict_version", "") or ""),
            extra={"tool": tool, **extra},
        )
        return meta.to_dict()

"""Four-layer memory. This module owns the episodic layer.

semantic  = knowledge/seer_vars.json (dictionary)
procedural= prompts + fixtures (checked into the repo)
working   = TaskContext for the current episode
episodic  = knowledge/memory/episodes.jsonl, recalled by token overlap
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TOKEN = re.compile(r"[a-zA-Z0-9_.]+")
STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "is", "on", "for", "with",
        "缺失", "字段", "条件", "的问题"}


def _tokens(text: str) -> set:
    return {t.lower() for t in TOKEN.findall(text or "") if t.lower() not in STOP and len(t) > 1}


class Memory:
    def __init__(self, path: str = None, seed: str = None):
        root = Path(__file__).resolve().parents[1] / "knowledge" / "memory"
        self.path = Path(path) if path else root / "episodes.jsonl"
        self.records = []
        seen = set()
        for target in (Path(seed) if seed else root / "episodes.jsonl", self.path):
            key = str(target.resolve())
            if key in seen:
                continue
            seen.add(key)
            if target.exists():
                for line in target.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def recall(self, query: str, k: int = 3) -> list:
        wanted = _tokens(query)
        if not wanted:
            return []
        scored = []
        for record in self.records:
            haystack = " ".join([
                record.get("note", ""), record.get("patch", ""),
                " ".join(record.get("failure_codes") or []),
                " ".join(record.get("fields") or []),
            ])
            score = len(wanted & _tokens(haystack))
            if score:
                scored.append((score, record))
        scored.sort(key=lambda item: (-item[0], item[1].get("id", "")))
        return [{**record, "score": score} for score, record in scored[:k]]

    def remember(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)

    def stats(self) -> dict:
        return {"episodic_records": len(self.records), "path": str(self.path)}

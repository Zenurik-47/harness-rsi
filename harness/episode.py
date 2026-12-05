"""Episode record: one run of the controller, replayable and auditable."""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Episode:
    id: str
    scenario: str
    task: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    verdicts: dict = field(default_factory=dict)
    l1_rounds: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    report: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    started_at: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "scenario": self.scenario,
            "started_at": self.started_at,
            "task": self.task,
            "results": self.results,
            "verdicts": self.verdicts,
            "l1_rounds": self.l1_rounds,
            "memory": self.memory,
            "report": self.report,
            "trace": self.trace,
        }

    def save(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{self.id}.json")
        self.report["episode_path"] = path
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=1)
        return path

    @classmethod
    def load(cls, path: str) -> "Episode":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(
            id=raw.get("id", ""),
            scenario=raw.get("scenario", ""),
            task=raw.get("task", {}),
            results=raw.get("results", {}),
            verdicts=raw.get("verdicts", {}),
            l1_rounds=raw.get("l1_rounds", []),
            memory=raw.get("memory", []),
            report=raw.get("report", {}),
            trace=raw.get("trace", []),
            started_at=raw.get("started_at", ""),
        )


def new_episode(scenario: str) -> Episode:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    return Episode(id=f"ep_{scenario}_{stamp}_{suffix}", scenario=scenario,
                   started_at=time.strftime("%Y-%m-%dT%H:%M:%S"))

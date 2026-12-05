"""Layer 1: TaskSpec — the frozen input of one episode."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    scenario: str = "S1"
    disease: str = ""
    treatments: list = field(default_factory=list)
    criteria: list = field(default_factory=list)
    question: str = ""
    references: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> "TaskSpec":
        return cls(
            scenario=raw.get("scenario", "S1"),
            disease=raw.get("disease", ""),
            treatments=list(raw.get("treatments") or []),
            criteria=list(raw.get("criteria") or []),
            question=raw.get("question", ""),
            references=list(raw.get("references") or []),
        )

    def to_dict(self) -> dict:
        return {"scenario": self.scenario, "disease": self.disease,
                "treatments": self.treatments, "criteria": self.criteria,
                "question": self.question, "references": self.references}

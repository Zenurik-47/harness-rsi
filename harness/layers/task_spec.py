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
    task_id: str = ""
    exclude_nct_ids: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> "TaskSpec":
        return cls(
            scenario=raw.get("scenario", "S1"),
            task_id=str(raw.get("task_id") or ""),
            disease=raw.get("disease", ""),
            treatments=list(raw.get("treatments") or []),
            criteria=list(raw.get("criteria") or []),
            question=raw.get("question", ""),
            references=list(raw.get("references") or []),
            exclude_nct_ids=list(raw.get("exclude_nct_ids") or []),
        )

    def to_dict(self) -> dict:
        return {"scenario": self.scenario, "task_id": self.task_id,
                "disease": self.disease,
                "treatments": self.treatments, "criteria": self.criteria,
                "question": self.question, "references": self.references,
                "exclude_nct_ids": self.exclude_nct_ids}

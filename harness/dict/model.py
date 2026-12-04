"""Variable-level data dictionary model.

One dictionary record is one queryable variable. 'name' is the publisher's
name (kept verbatim for provenance); 'sql_name' is the name T3 hands to T4 and
therefore the only name allowed in generated SQL.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Variable:
    name: str
    sql_name: str
    label: str = ""
    aliases: list = field(default_factory=list)
    dtype: str = "text"  # text | categorical | numeric | date
    unit: str = ""
    domain: dict = field(default_factory=dict)
    description: str = ""
    provenance: dict = field(default_factory=dict)
    confidence: float = 0.9

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "sql_name": self.sql_name,
            "label": self.label,
            "aliases": list(self.aliases),
            "dtype": self.dtype,
            "unit": self.unit,
            "domain": self.domain,
            "description": self.description,
            "provenance": self.provenance,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Variable":
        return cls(
            name=raw.get("name", ""),
            sql_name=raw.get("sql_name") or raw.get("name", ""),
            label=raw.get("label", ""),
            aliases=list(raw.get("aliases") or []),
            dtype=raw.get("dtype", "text"),
            unit=raw.get("unit", ""),
            domain=raw.get("domain") or {},
            description=raw.get("description", ""),
            provenance=raw.get("provenance") or {},
            confidence=float(raw.get("confidence", 0.9)),
        )

    @property
    def domain_type(self) -> str:
        return (self.domain or {}).get("type", "unknown")

    @property
    def code_values(self) -> list:
        return [str(v) for v in (self.domain or {}).get("values", [])]

    @property
    def code_ranges(self) -> list:
        return (self.domain or {}).get("ranges", [])


@dataclass
class Dictionary:
    dataset: str = "unknown"
    source: str = ""
    dict_version: str = ""
    variables: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def by_sql_name(self) -> dict:
        return {v.sql_name.lower(): v for v in self.variables}

    def find(self, name: str):
        key = (name or "").lower()
        for var in self.variables:
            if var.sql_name.lower() == key or var.name.lower() == key:
                return var
        return None

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "source": self.source,
            "dict_version": self.dict_version,
            "stats": {"variables": len(self.variables)},
            "warnings": self.warnings,
            "variables": [v.to_dict() for v in self.variables],
        }


def save_dictionary(dictionary: Dictionary, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dictionary.to_dict(), fh, ensure_ascii=False, indent=1)


def load_dictionary(path: str) -> Dictionary:
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, list):
        raw = {"variables": raw}
    return Dictionary(
        dataset=raw.get("dataset", "unknown"),
        source=raw.get("source", ""),
        dict_version=raw.get("dict_version", ""),
        variables=[Variable.from_dict(v) for v in raw.get("variables", [])],
        warnings=list(raw.get("warnings") or []),
    )

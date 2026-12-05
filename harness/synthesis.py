"""Synthesize a new target trial from arms of several registered trials.

The paper's retrieval step is not a menu of ready-made studies. It returns
records with a question and a set of treatment arms; the researcher selects
arms, including arms that never met head-to-head, and the agent turns that
selection into one new protocol. This module is the deterministic bridge
between the retrieval result and TaskSpec.
"""
from __future__ import annotations

import re

ARM_TOKEN = re.compile(r"^\s*(\d+)\s*([a-zA-Z])\s*$")


def flatten_arms(trials: list) -> list:
    """Return every arm with its parent trial attached."""
    arms = []
    for trial in trials:
        for arm in trial.get("arms") or []:
            item = dict(arm)
            item["nct_id"] = trial.get("nct_id", "")
            item["trial_title"] = trial.get("title", "")
            item["trial_question"] = trial.get("question") or trial.get("summary", "")
            arms.append(item)
    return arms


def arm_map(arms: list) -> dict:
    return {str(arm.get("id", "")).lower(): arm for arm in arms}


def parse_selection(raw: str, arms: list) -> tuple:
    """Parse '1a, 1b, 4a' into arm records; return (selected, bad_tokens)."""
    mapping = arm_map(arms)
    selected, seen, bad = [], set(), []
    for token in re.split(r"[,;\s]+", (raw or "").strip()):
        if not token:
            continue
        match = ARM_TOKEN.match(token)
        if not match:
            bad.append(token)
            continue
        key = f"{int(match.group(1))}{match.group(2).lower()}"
        if key not in mapping:
            bad.append(token)
            continue
        if key not in seen:
            seen.add(key)
            selected.append(mapping[key])
    return selected, bad


def _question(disease: str, arms: list, age_floor: int) -> str:
    names = [str(arm.get("name", "")) for arm in arms]
    if len(names) == 2:
        comparison = f"{names[0]} compared with {names[1]}"
    elif len(names) == 3:
        comparison = f"{names[0]}, {names[1]}, and {names[2]}"
    else:
        comparison = ", ".join(names[:-1]) + f", and {names[-1]}"
        comparison = f"the following strategies: {comparison}"
    return (f"Among patients aged {age_floor} years or older with {disease}, "
            f"does {comparison} improve overall survival?")


def synthesize(disease: str, arms: list) -> dict:
    """Build the design frame for a new trial from selected reference arms."""
    if len(arms) < 2:
        raise ValueError("select at least two arms")
    modalities = {str(arm.get("modality", "")) for arm in arms}
    age_floor = max(int(arm.get("age_floor", 40) or 40) for arm in arms)
    expected = 2 if age_floor >= 65 else 12
    grouped = {}
    for arm in arms:
        key = arm.get("nct_id", "")
        item = grouped.setdefault(key, {
            "nct_id": key,
            "title": arm.get("trial_title", ""),
            "question": arm.get("trial_question", ""),
            "arm_ids": [],
        })
        item["arm_ids"].append(arm.get("id", ""))
    return {
        "question": _question(disease, arms, age_floor),
        "design": (f"New target trial synthesized from {len(arms)} reference arms "
                   f"across {len(grouped)} registered trials; retrospective cohort; "
                   "24-month follow-up"),
        "outcomes": ["Overall survival", "Treatment timing"],
        "treatments": [str(arm.get("name", "")) for arm in arms],
        "age_floor": age_floor,
        "expected": expected,
        "modalities": sorted(modalities),
        "references": list(grouped.values()),
        "rationale": (
            "The selected arms come from separate records; no single record tests the "
            "full comparison, so the protocol below is a new target trial built from "
            "that evidence rather than a copy of one trial."
        ),
    }

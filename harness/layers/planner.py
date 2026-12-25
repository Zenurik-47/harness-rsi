"""Layer 2: Planner — five-step plan plus causal backtracking decisions."""
from __future__ import annotations

from .reflector import T2_CODES, effective_policy, load_routing_policy
INCLUSION_CUES = ("non-malignant", "unknown extent", "behavior code not",
                  "exclude", "excluding")
EMPTY_EXCLUSION = {"none specified", "none", "n/a"}
EXCLUSION_HEADER = "exclusion criteria:"


def plan_for(task, skip_t1: bool = False, policy: dict = None) -> list:
    steps = [
        {"step": 1, "tool": "T1", "intent": f"检索与 {task.disease} 相关的已注册试验"},
        {"step": 2, "tool": "T2", "intent": "生成十字段协议 JSON"},
        {"step": 3, "tool": "T3", "intent": "解析纳排条件并检索变量包（必须先于 T4）"},
        {"step": 4, "tool": "T4", "intent": "在变量包约束下生成队列 SQL"},
        {"step": 5, "tool": "T5", "intent": "抽取 SAP 协变量清单"},
    ]
    if skip_t1:
        return [
            {"step": index, "tool": item["tool"], "intent": item["intent"]}
            for index, item in enumerate(steps[1:], 1)
        ]
    return steps


def _has_inverted_eligibility(protocol: dict) -> bool:
    """True when exclusion-like items sit in Inclusion and Exclusion is empty."""
    text = str((protocol or {}).get("eligibility", "") or "")
    lowered = text.lower()
    index = lowered.find(EXCLUSION_HEADER)
    if index >= 0:
        inclusion = text[:index]
        exclusion = text[index + len(EXCLUSION_HEADER):]
    else:
        inclusion = text
        exclusion = ""
    cleaned = exclusion.strip().strip("*-• \t\r\n").strip().lower()
    cleaned = cleaned.rstrip(".。").strip()
    if cleaned and cleaned not in EMPTY_EXCLUSION:
        return False
    inclusion_lower = inclusion.lower()
    return any(cue in inclusion_lower for cue in INCLUSION_CUES)


def replan_for(patches: list, protocol: dict = None,
               tried_t4_codes: set = None, policy: dict = None) -> dict:
    """Route a failed verification round to T2 (protocol) or T4 (SQL)."""
    policy = effective_policy(policy) if policy is not None else load_routing_policy()
    t2_codes = set(policy.get("t2_codes") or T2_CODES)
    patches = list(patches or [])
    tried = set(tried_t4_codes or ())
    codes = {p.get("code") for p in patches if isinstance(p, dict)}
    protocol_codes = sorted(code for code in codes if code in t2_codes)
    reason = ""
    if protocol_codes:
        reason = ("protocol-level failure (" + ", ".join(protocol_codes)
                  + "); backtrack to T2 to repair the protocol")
    elif ("COHORT.NONEMPTY" in codes
          and policy.get("cohorts_backtrack_round1")
          and "COHORT.NONEMPTY" not in tried):
        reason = ("COHORT.NONEMPTY under routing policy "
                  "cohorts_backtrack_round1; backtrack to T2 to repair the protocol")
    elif "COHORT.NONEMPTY" in codes and _has_inverted_eligibility(protocol):
        reason = ("COHORT.NONEMPTY with inverted eligibility polarity; "
                  "backtrack to T2 to move exclusion items into Exclusion Criteria")
    elif "COHORT.NONEMPTY" in codes and "COHORT.NONEMPTY" in tried:
        reason = ("COHORT.NONEMPTY persisted after a T4 attempt; "
                  "backtrack to T2 to re-check eligibility polarity")
    if reason:
        return {
            "target_tool": "T2",
            "rerun_steps": ["T2", "T3", "data", "T4"],
            "reason": reason,
        }
    sql_codes = sorted(code for code in codes if code)
    reason = ("SQL-level failure (" + ", ".join(sql_codes)
              + "); repair in T4" if sql_codes else
              "no protocol-level failure detected; repair in T4")
    return {"target_tool": "T4", "rerun_steps": ["T4"], "reason": reason}

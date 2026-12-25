"""Layer 6: Reflector — L1 in-episode repair hints (bounded to 3 patches)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
ROUTING_POLICY_PATH = PROMPT_DIR / "routing_policy.json"
DEFAULT_ROUTING_POLICY = {
    "version": "h0",
    "cohorts_backtrack_round1": False,
    "t2_codes": ["SCHEMA.PROTOCOL", "FIELD.NO_EMPTY", "FOLLOWUP.COVERAGE"],
    "rule_overrides": {},
    "order_prefix": [],
}


def load_routing_policy(path=None) -> dict:
    target = Path(path) if path is not None else ROUTING_POLICY_PATH
    raw = {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        raw = {}
    return _merge_policy(DEFAULT_ROUTING_POLICY, raw)


def _merge_policy(base: dict, override: dict) -> dict:
    policy = copy.deepcopy(base or DEFAULT_ROUTING_POLICY)
    if not isinstance(override, dict):
        return policy
    for key, value in override.items():
        if key == "rule_overrides" and isinstance(value, dict):
            merged = dict(policy.get("rule_overrides") or {})
            merged.update(copy.deepcopy(value))
            policy["rule_overrides"] = merged
        else:
            policy[key] = copy.deepcopy(value)
    return policy


def effective_policy(policy: dict = None) -> dict:
    base = load_routing_policy()
    if isinstance(policy, dict):
        return _merge_policy(base, policy)
    return base


RULES = {
    "PARSE.ELLIPSIS": ("R1", "展开省略号：把 IN (...) 中的每个码值写全，或改用 BETWEEN lo AND hi。"),
    "PARSE.PROSE": ("R2", "删除自由文本注释与自然语言条件；条件只能写成 SQL 谓词，注释仅保留 -- @criterion: <ID>。"),
    "PARSE.NO_CRITERION_TAG": ("R3", "为每个 CTE 补一行注释 -- @criterion: <条件编号>，编号必须与条件清单一致。"),
    "CODE.DOMAIN": ("R4", "改用字典域内的码值（见 T3 变量包 codes 行），不要凭记忆猜编码。"),
    "CODE.VERSION_GUARD": ("R5", "码值加引号并保留前导零，例如 '020' 而不是 20。"),
    "COVERAGE.CRITERIA": ("R6", "补齐缺失条件的 CTE，删除没有条件编号的多余 CTE。"),
    "VAR.IN_T3": ("R7", "只能使用 T3 变量包中出现的列名。"),
    "SCHEMA.PROTOCOL": ("R8", "补齐协议缺失字段，保持十字段齐全。"),
    "FIELD.NO_EMPTY": ("R8", "补齐空字段：纳排两段、干预、主要终点都不能为空。"),
    "COHORT.NONEMPTY": ("R9", "队列过小：检查条件是否过严（尤其是时间窗与码值）。"),
    "COHORT.OVERINCLUSIVE": ("R9", "队列人数偏多（条件过松或遗漏排除条件），请收紧过滤条件并核对所有 EXC-* 条件。"),
    "TIME.WINDOW": ("R9", "时间窗超出字典允许范围：月份用 0-24，诊断年份在数据覆盖范围内。"),
    "FOLLOWUP.COVERAGE": ("R10", "随访时间窗超过数据集随访长度，缩短终点时间窗。"),
    "CRITERIA.CONSISTENT": ("R11", "同一列上出现互相矛盾的条件，删除冲突谓词。"),
    "V2.SQL_ERROR": ("R12", "SQL 无法在 SQLite 执行，修正语法或列名。"),
    "PARSE.FUNC_NOT_ALLOWED": ("R13", "禁止使用 CAST() 或非白名单函数，仅允许 julianday() 与 date()。"),
    "PARSE.SYNTAX": ("R14", "修正 SQL 语法错误（括号、引号、关键字与末尾分号），仅输出单条可执行 SQLite SELECT。"),
    "PARSE.STATEMENT_COUNT": ("R14", "只允许输出单条 SQL 语句，删除多余语句。"),
    "PARSE.NO_SEER_BASE": ("R15", "必须包含至少一个 CTE，且第一个 CTE 必须 FROM seer_base。"),
    "PARSE.CTE_CHAIN": ("R15", "后续每个 CTE 必须依次 FROM 上一个 CTE，形成线性过滤链。"),
    "PARSE.FINAL_SOURCE": ("R15", "最终查询必须为 SELECT * FROM <最后一个CTE>;。"),
    "PARSE.FINAL_WHERE": ("R15", "最终 SELECT 不得附加 WHERE 条件，所有过滤必须写在带标签的 CTE 内。"),
    "PARSE.CTE_LIMIT": ("R16", "CTE 数量超过 12 个上限，请合并同类条件。"),
    "CODE.SYNTAX": ("R4", "修正字面量形态（去首尾空白、禁止空串、数值列不得填非数字字符串）。"),
    "SCHEMA.COVARIATES": ("R17", "协变量必须是非空字符串列表（Python/JSON 列表，8–15 项），不含空串或非字符串。"),
    "ORDER.T3_BEFORE_T4": ("R0", "确保 T3 先于 T4 运行后再生成 SQL。"),
    "PARSE.SQL": ("R14", "修正 SQL 语法错误（括号、引号、关键字与末尾分号），仅输出单条可执行 SQLite SELECT。"),
}
ORDER = [
    "PARSE.ELLIPSIS", "PARSE.PROSE", "PARSE.NO_CRITERION_TAG", "PARSE.NO_SEER_BASE",
    "PARSE.CTE_CHAIN", "PARSE.FINAL_SOURCE", "PARSE.FINAL_WHERE", "PARSE.CTE_LIMIT",
    "PARSE.FUNC_NOT_ALLOWED", "PARSE.SYNTAX", "PARSE.STATEMENT_COUNT", "PARSE.SQL",
    "VAR.IN_T3", "CODE.VERSION_GUARD", "CODE.SYNTAX", "CODE.DOMAIN",
    "COVERAGE.CRITERIA", "SCHEMA.PROTOCOL", "FIELD.NO_EMPTY", "SCHEMA.COVARIATES",
    "COHORT.NONEMPTY", "COHORT.OVERINCLUSIVE", "TIME.WINDOW", "FOLLOWUP.COVERAGE",
    "CRITERIA.CONSISTENT", "V2.SQL_ERROR", "ORDER.T3_BEFORE_T4",
]
T2_CODES = set(DEFAULT_ROUTING_POLICY["t2_codes"])
FALLBACK = ("R0", "根据验证器失败详情定向修正违规项。")


def rule_for(code: str, policy: dict = None) -> tuple:
    policy = effective_policy(policy) if policy is not None else load_routing_policy()
    rule, instruction = RULES.get(code, FALLBACK)
    overrides = policy.get("rule_overrides") or {}
    if isinstance(overrides, dict) and code in overrides:
        override = overrides[code]
        if isinstance(override, str) and override.strip():
            instruction = override
        elif isinstance(override, dict):
            rule = str(override.get("rule") or rule)
            instruction = str(override.get("instruction") or instruction)
    return rule, instruction


def _target_tool(code: str, policy: dict = None) -> str:
    policy = effective_policy(policy) if policy is not None else load_routing_policy()
    t2_codes = set(policy.get("t2_codes") or T2_CODES)
    if code in t2_codes:
        return "T2"
    if code == "SCHEMA.COVARIATES":
        return "T5"
    return "T4"


def _evidence(finding, sub: dict = None) -> str:
    where = finding.where if isinstance(finding.where, dict) else {}
    source = dict(where)
    if isinstance(sub, dict):
        source.update({key: value for key, value in sub.items()
                       if key not in ("code", "message")})
    parts = []
    violations = source.get("violations")
    if isinstance(violations, list) and violations:
        items = []
        for item in violations[:3]:
            if not isinstance(item, dict):
                continue
            column = item.get("column", "")
            value = item.get("value", "")
            line = item.get("line")
            text = f"{column}={value!r}"
            if line not in (None, "", 0, "0"):
                text += f"@L{line}"
            items.append(text)
        if items:
            parts.append("violations: " + ", ".join(items))
    for key, label in (("missing", "missing"), ("extra", "extra"),
                       ("columns", "columns"), ("duplicate", "duplicate"),
                       ("duplicates", "duplicate"), ("empty_where", "empty_where"),
                       ("trivial", "empty_where")):
        value = source.get(key)
        if value in (None, "", [], (), set()):
            continue
        if isinstance(value, (list, tuple, set)):
            rendered = ",".join(str(item) for item in value)
        else:
            rendered = str(value)
        parts.append(f"{label}: {rendered}")
    return "; ".join(parts)


def _message(finding, sub: dict = None) -> str:
    base = ""
    if isinstance(sub, dict):
        base = str(sub.get("message") or finding.message or "")
    else:
        base = str(finding.message or "")
    evidence = _evidence(finding, sub)
    if evidence:
        return f"{base} | {evidence}" if base else evidence
    return base


def _patch_for(target: str, finding, code: str, sub: dict = None,
               policy: dict = None) -> dict:
    rule, instruction = rule_for(code, policy)
    return {
        "rule": rule,
        "target": target,
        "target_tool": _target_tool(code, policy),
        "assertion": finding.assertion,
        "code": code,
        "instruction": instruction,
        "message": _message(finding, sub),
        "fields": finding.where.get("fields") or [],
    }


def build_patches(verdicts: dict, max_patches: int = 3,
                  policy: dict = None) -> list:
    policy = effective_policy(policy) if policy is not None else load_routing_policy()
    t2_codes = set(policy.get("t2_codes") or T2_CODES)
    order_prefix = [str(code) for code in (policy.get("order_prefix") or [])]
    seen = set()
    patches = []
    for target in ("V0", "V1", "V2"):
        verdict = verdicts.get(target)
        if verdict is None:
            continue
        for finding in getattr(verdict, "failures", []):
            sub_errors = finding.where.get("sub_errors")
            if isinstance(sub_errors, list) and sub_errors:
                for sub in sub_errors:
                    if not isinstance(sub, dict):
                        continue
                    code = sub.get("code") or finding.code or finding.assertion or "UNKNOWN"
                    if code in seen:
                        continue
                    seen.add(code)
                    patches.append(_patch_for(
                        target, finding, code, sub, policy=policy))
                continue
            code = finding.code or finding.assertion or "UNKNOWN"
            if code in seen:
                continue
            seen.add(code)
            patches.append(_patch_for(target, finding, code, policy=policy))
    # Reserve the bounded repair budget for upstream failures before SQL symptoms.
    def _prefix_rank(code: str) -> int:
        return order_prefix.index(code) if code in order_prefix else len(order_prefix)

    if any(p["code"] in t2_codes for p in patches):
        patches.sort(key=lambda p: (
            p["code"] not in t2_codes,
            p["code"] != "COHORT.NONEMPTY",
            _prefix_rank(p["code"]),
        ))
    else:
        patches.sort(key=lambda p: (
            0 if p["code"] in order_prefix else 1,
            _prefix_rank(p["code"]),
            ORDER.index(p["code"]) if p["code"] in ORDER else 99,
        ))
    if len(patches) <= max_patches:
        return patches
    selected = []
    chosen = set()
    seen_rules = set()
    for index, patch in enumerate(patches):
        if len(selected) >= max_patches:
            break
        if patch["rule"] in seen_rules:
            continue
        selected.append(patch)
        chosen.add(index)
        seen_rules.add(patch["rule"])
    for index, patch in enumerate(patches):
        if len(selected) >= max_patches:
            break
        if index in chosen:
            continue
        selected.append(patch)
    return selected


def _followup_instruction(data_dict: dict = None) -> str:
    raw = (data_dict or {}).get("followup_months", 24)
    try:
        months = float(raw)
    except (TypeError, ValueError):
        months = 24.0
    if months <= 0:
        months = 24.0
    months_label = int(months) if months.is_integer() else months
    months_text = f"{months_label} months"
    days = int(round(months * 30.44))
    alternative = '（或 "2 years"）' if months == 24 else ""
    return (
        f"数据集最大随访 followup_months={months_text}（约 {days} 天，max follow-up）："
        f"将 primary_outcomes[].timeFrame 与 secondary_outcomes[].timeFrame "
        f"不得超过 {months_text}，只将超限时间窗缩短到 {months_text}{alternative}，保留较短的时间窗。"
    )


def enrich_t2_patches(patches: list, data_dict: dict = None,
                      protocol: dict = None) -> list:
    """Return a copy of patches tailored for T2 protocol repair."""
    enriched = []
    for patch in list(patches or []):
        if not isinstance(patch, dict):
            continue
        item = dict(patch)
        item["target_tool"] = "T2"
        code = item.get("code")
        if code == "FOLLOWUP.COVERAGE":
            item["instruction"] = _followup_instruction(data_dict)
        elif code == "COHORT.NONEMPTY":
            item["instruction"] = (
                "检查 eligibility 的 Inclusion/Exclusion polarity（极性）："
                "把 exclusion items（例如 non-malignant behavior、unknown extent of disease）"
                "移入 \"Exclusion Criteria:\" 段，并确保 \"Inclusion Criteria:\" "
                "段只包含 positive inclusion criteria（正向纳入标准）。"
            )
        enriched.append(item)
    return enriched

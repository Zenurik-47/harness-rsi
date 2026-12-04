"""Layer 6: Reflector — L1 in-episode repair hints (bounded to 3 patches)."""
from __future__ import annotations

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
    "TIME.WINDOW": ("R9", "时间窗超出字典允许范围：月份用 0-24，诊断年份在数据覆盖范围内。"),
    "FOLLOWUP.COVERAGE": ("R10", "随访时间窗超过数据集随访长度，缩短终点时间窗。"),
    "CRITERIA.CONSISTENT": ("R11", "同一列上出现互相矛盾的条件，删除冲突谓词。"),
    "V2.SQL_ERROR": ("R12", "SQL 无法在 SQLite 执行，修正语法或列名。"),
}
ORDER = ["PARSE.ELLIPSIS", "PARSE.PROSE", "PARSE.NO_CRITERION_TAG", "PARSE.SQL",
         "VAR.IN_T3", "CODE.VERSION_GUARD", "CODE.DOMAIN", "COVERAGE.CRITERIA",
         "SCHEMA.PROTOCOL", "FIELD.NO_EMPTY", "COHORT.NONEMPTY", "TIME.WINDOW",
         "FOLLOWUP.COVERAGE", "CRITERIA.CONSISTENT", "V2.SQL_ERROR"]


def build_patches(verdicts: dict, max_patches: int = 3) -> list:
    seen = set()
    patches = []
    for target in ("V0", "V1", "V2"):
        verdict = verdicts.get(target)
        if verdict is None:
            continue
        for finding in getattr(verdict, "failures", []):
            code = finding.code or finding.assertion
            if code in seen or code not in RULES:
                continue
            seen.add(code)
            rule, instruction = RULES[code]
            patches.append({
                "rule": rule,
                "target": target,
                "assertion": finding.assertion,
                "code": code,
                "instruction": instruction,
                "message": finding.message,
                "fields": finding.where.get("fields") or [],
            })
    patches.sort(key=lambda p: ORDER.index(p["code"]) if p["code"] in ORDER else 99)
    return patches[:max_patches]

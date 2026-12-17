"""Human-readable report for one episode (console + verify command)."""
from __future__ import annotations

from .episode import Episode
from .layers.controller import latest_result

STATUS = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "skip": "SKIP"}


def render(episode: Episode) -> str:
    raw = episode.to_dict()
    lines = [f"== {episode.scenario}  episode {episode.id} =="]
    lines.append(f"backend={raw['report'].get('backend')}  "
                 f"elapsed={raw['report'].get('elapsed_s')}s  "
                 f"tool_calls={raw['report'].get('tool_calls')}  "
                 f"repairs={raw['report'].get('repairs')}")

    results = raw.get("results", {})
    t1 = results.get("T1", {}).get("output", {})
    if t1:
        lines.append(f"T1  试验检索: {len(t1.get('trials', []))} 条  " +
                     ", ".join(t.get("nct_id", "") for t in t1.get("trials", [])))
    t2 = latest_result(results, "T2")
    if t2:
        meta = t2.get("meta", {})
        protocol = t2.get("output", {}) or {}
        lines.append(f"T2  协议: {len(protocol)} 字段  model={meta.get('model_version')}  "
                     f"prompt={meta.get('prompt_hash', '')[:12]}")
    if "T2_repair" in results:
        repair = raw["report"].get("t2_repair", {})
        lines.append(f"T2  修复: {repair.get('fields_before')} -> {repair.get('fields_after')} 字段 "
                     f"({', '.join(repair.get('patches', []))})")
    t3 = latest_result(results, "T3").get("output", {})
    if t3:
        bundle = t3.get("bundle", {})
        lines.append(f"T3  变量包: {len(bundle.get('variables', []))} 变量 / "
                     f"{bundle.get('tokens_est')} token; 条件 {len(t3.get('criteria', []))} 条")
    t4 = latest_result(results, "T4").get("output", {})
    if t4:
        lines.append(f"T4  SQL: {len(t4.get('sql', ''))} 字符")
    t5 = latest_result(results, "T5").get("output", {})
    if t5:
        lines.append(f"T5  协变量: {', '.join(t5.get('covariates') or [])}")

    lines.append("")
    lines.append("验证结果")
    for target in ("V0", "V1", "V2"):
        verdict = raw.get("verdicts", {}).get(target)
        if not verdict:
            continue
        findings = verdict.get("findings", [])
        summary = " ".join(f"{f['assertion']}:{STATUS.get(f['status'], f['status'])}" for f in findings)
        lines.append(f"  {target} [{verdict.get('status', '?').upper()}] {summary}")
        for finding in findings:
            if finding["status"] == "fail":
                lines.append(f"       - {finding['code']}: {finding['message']}")
    gate = raw.get("report", {}).get("protocol_gate")
    if gate:
        lines.append(f"  协议结构门: {gate.upper()}")

    rounds = raw.get("l1_rounds", [])
    if rounds:
        lines.append("")
        lines.append("L1 修复")
        for item in rounds:
            if "refused" in item:
                lines.append(f"  round {item['round']}: 拒绝执行（{item['refused']}）")
                continue
            if "skipped" in item:
                lines.append(f"  round {item['round']}: 操作者跳过修复（{item['skipped']}）")
                continue
            if "early_stop" in item:
                lines.append(f"  round {item['round']}: 早停（同码重复 {item['early_stop']}）")
                continue
            codes = ", ".join(p["rule"] for p in item.get("patches", []))
            tag = (" [backtrack -> T2 -> T3 -> T4]"
                   if item.get("target_tool") == "T2" else "")
            lines.append(f"  round {item['round']}{tag}: {item.get('before')} "
                         f"--{codes}--> {item.get('after')}")
            for patch in item.get("patches", []):
                lines.append(f"       {patch['rule']} {patch['code']}: {patch['instruction']}")

    memory = raw.get("memory", [])
    if memory:
        lines.append("")
        lines.append("情景记忆召回")
        for item in memory:
            lines.append(f"  [{item.get('score')}] {item.get('id')}  {item.get('patch')}")

    counts = raw.get("report", {}).get("assertion_counts", {})
    if counts:
        lines.append("")
        lines.append("断言统计: " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    layers = raw.get("report", {}).get("memory_layers", {})
    if layers:
        lines.append("记忆四层: " + " | ".join(f"{k}: {v}" for k, v in layers.items()))
    lines.append(f"episode 文件: {raw['report'].get('episode_path', '')}")
    return "\n".join(lines)


def verdict_table(episode: Episode) -> dict:
    table = {}
    for target, verdict in (episode.verdicts or {}).items():
        for finding in verdict.get("findings", []):
            table.setdefault(finding["assertion"], {})[target] = finding["status"]
    return table

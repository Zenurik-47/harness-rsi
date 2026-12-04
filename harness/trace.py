"""Step-by-step trace view: where each artifact comes from and where it goes.

This is a *reading* tool. It does not re-run the pipeline; it lays out one
recorded episode in execution order so a demo audience can follow the data.
"""
from __future__ import annotations

import json
import re

from .episode import Episode
from .report import STATUS

PROMPTS = {
    "T2": "harness/prompts/t2_protocol.txt",
    "T4": "harness/prompts/t4_sql.txt",
    "T5": "harness/prompts/t5_covariates.txt",
}


def _cut(text, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _sql_lines(sql: str, limit: int) -> list:
    lines = [line for line in str(sql).splitlines() if line.strip()]
    if len(lines) <= limit:
        return lines
    return lines[:limit] + [f"...（共 {len(lines)} 行，--full 看全文）"]


def _finding_line(finding: dict) -> str:
    status = STATUS.get(finding.get("status", ""), finding.get("status", ""))
    code = finding.get("code") or ""
    message = finding.get("message") or ""
    return f"    {status:4s} {finding.get('assertion', ''):24s} {code} {_cut(message, 100)}".rstrip()


def render_trace(episode: Episode, full: bool = False, only: str = None,
                 episode_path: str = None) -> str:
    raw = episode.to_dict()
    report = raw.get("report") or {}
    results = raw.get("results") or {}
    task = raw.get("task") or {}
    verdicts = raw.get("verdicts") or {}
    rounds = raw.get("l1_rounds") or []
    sections = []

    def add(key: str, title: str, body: list) -> None:
        sections.append((key, [f"[{len(sections)}] {title}"] + body + [""]))

    # ---------------------------------------------------------------- task
    criteria = task.get("criteria") or []
    body = [
        "  来源 fixtures/task_s1.json（demo.run_scenario 读取，demo.py:53）",
        f"  疾病 {task.get('disease')} | 干预 {' / '.join(task.get('treatments') or [])}",
        f"  纳排条件 {len(criteria)} 条（进入 T2 提示词，也被 T3 重新解析）",
    ]
    for item in criteria:
        body.append(f"    {item.get('id')}  {_cut(item.get('text', ''), 110)}")
    body.append("  去向 episode.task；T1 用 disease/treatments，T2 用全部条件")
    add("task", "冻结输入 TaskSpec", body)

    # ------------------------------------------------------------------ T1
    t1 = results.get("T1") or {}
    out1 = t1.get("output") or {}
    body = [
        "  入口 controller.py:47-52 -> tools/t1_search.py:29（无模型调用）",
        f"  输入 disease={task.get('disease')!r}, treatments={task.get('treatments')!r}, top_k=3",
        "  算法 score = 3×标题交集 + 2×干预 + 摘要 + 2×条件；按分数降序、nct_id 升序",
        f"  产物 episode.results.T1.output（{len(out1.get('trials') or [])} 条候选）",
    ]
    for trial in out1.get("trials") or []:
        body.append(f"    {trial.get('nct_id')}  score={trial.get('score')}  {trial.get('title')}")
    body.append(f"  meta model_version={t1.get('meta', {}).get('model_version')}；不写 prompt_hash")
    add("t1", "T1 试验检索（确定性）", body)

    # ------------------------------------------------------------------ T2
    t2 = results.get("T2") or {}
    out2 = t2.get("output") or {}
    meta2 = t2.get("meta") or {}
    body = [
        "  入口 controller.py:54-58 -> tools/t2_protocol.py:13（模型调用）",
        f"  提示词 {PROMPTS['T2']}，渲染 {{{{DISEASE}}}}/{{{{TREATMENTS}}}}/{{{{CRITERIA}}}}",
        f"  渲染后 prompt_hash={meta2.get('prompt_hash')}（sha256 前 16 位，可复算）",
        f"  回答 backend={report.get('backend')} model={meta2.get('model_version')} "
        f"tokens={meta2.get('tokens_in')}->{meta2.get('tokens_out')} call_index={meta2.get('extra', {}).get('call_index')}",
        f"  产物 episode.results.T2.output，{len(out2)} 个字段：{', '.join(out2.keys())}",
    ]
    if full:
        body.append("  ---- 协议 JSON（全文）----")
        body.extend("  " + line for line in json.dumps(out2, ensure_ascii=False, indent=1).splitlines())
    else:
        for key in ("question", "enrollment_count", "allocation", "masking", "handling_interim_events"):
            if key in out2:
                body.append(f"    {key} = {_cut(out2[key], 110)}")
        if out2.get("eligibility"):
            body.append(f"    eligibility = {_cut(out2['eligibility'], 160)}")
    body.append("  去向 协议结构门（下面一步）；通过后协议进入 T3/T5")
    add("t2", "T2 协议生成（模型调用）", body)

    # ---------------------------------------------------------------- gate
    body = [
        "  入口 controller.py:60-84 -> verifier/v0.py:163（run_v0 只看 protocol）",
        "  作用 T3 之前先挡一次；结构不合法就不进编码/队列",
        f"  判定 protocol_gate={report.get('protocol_gate')}",
    ]
    if "T2_repair" in results:
        repair = report.get("t2_repair") or {}
        body.append(f"  修复路径 {repair.get('fields_before')} -> {repair.get('fields_after')} 字段，"
                    f"补丁 {', '.join(repair.get('patches') or [])}；结果在 episode.results.T2_repair")
        if raw.get("memory"):
            body.append("  情景记忆命中 " + ", ".join(item.get("id", "") for item in raw["memory"]))
    else:
        body.append("  未触发修复：协议首轮通过，episode.results 里没有 T2_repair")
    add("gate", "协议结构门 V0（T2 与 T3 之间）", body)

    # ------------------------------------------------------------------ T3
    t3 = results.get("T3") or {}
    out3 = t3.get("output") or {}
    bundle = out3.get("bundle") or {}
    variables = bundle.get("variables") or []
    criteria3 = out3.get("criteria") or []
    body = [
        "  入口 controller.py:86-91 -> tools/t3_codes.py:48 -> dict/index.py build_bundle（无模型调用）",
        f"  输入 {len(criteria3)} 条条件 + 字典 {report.get('memory_layers', {}).get('semantic', '')}",
        f"  产物 episode.results.T3.output.bundle / .criteria（{len(variables)} 变量 / {bundle.get('tokens_est')} token）",
    ]
    for var in variables[:6]:
        body.append(f"    {var.get('name')}  sql={var.get('sql_name')}  条件={','.join(var.get('matched_criteria') or [])}")
    if len(variables) > 6:
        body.append(f"    ...（另有 {len(variables) - 6} 个变量）")
    if full and bundle.get("text"):
        body.append("  ---- 变量包文本（全文）----")
        body.extend("  " + line for line in str(bundle["text"]).splitlines())
    body.append("  去向 (a) dataset.build 的列白名单；(b) T4 提示词的 {{BUNDLE}}")
    add("t3", "T3 编码/变量包（确定性）", body)

    # ---------------------------------------------------------------- data
    ds = report.get("dataset") or {}
    body = [
        "  入口 controller.py:93 -> dataset.py:57（无模型调用）",
        "  输入 T3 bundle 的 sql_name（去重后补 Year_of_diagnosis）+ data_dict.json",
        f"  产物 内存 SQLite 表 seer_base：{ds.get('rows')} 行 / {ds.get('columns')} 列；"
        f"其中 {ds.get('expected')} 行金标",
        "  去向 V2 EXEC.SUCCESS / COHORT.NONEMPTY 直接查这张表；不落盘",
    ]
    add("data", "合成队列构建（确定性）", body)

    # ------------------------------------------------------------------ T4
    t4 = results.get("T4") or {}
    out4 = t4.get("output") or {}
    meta4 = t4.get("meta") or {}
    sql = out4.get("sql") or ""
    tagged = set(re.findall(r"@criterion:\s*([A-Z]+-\d+)", sql))
    missing = [c.get("id") for c in criteria3 if c.get("id") not in tagged]
    tag_note = f"（缺 {','.join(missing)}）" if missing else ""
    body = [
        "  入口 controller.py:97-102 -> tools/t4_sql.py:11（模型调用）",
        f"  提示词 {PROMPTS['T4']}，BUNDLE={bundle.get('tokens_est')} token，CRITERIA={len(criteria3)} 条",
        f"  渲染后 prompt_hash={meta4.get('prompt_hash')}  variant={meta4.get('extra', {}).get('prompt_variant')}",
        f"  回答 model={meta4.get('model_version')} tokens={meta4.get('tokens_in')}->{meta4.get('tokens_out')}",
        f"  产物 episode.results.T4.output.sql，{len(sql)} 字符 / {len(tagged)} 个 @criterion 标签{tag_note}",
        "  ---- SQL 预览 ----",
    ]
    body.extend("  " + line for line in _sql_lines(sql, 200 if full else 10))
    body.append("  去向 V0/V1/V2 三层验证；失败则由 L1 生成补丁并重新调用 T4")
    add("t4", "T4 队列 SQL 生成（模型调用）", body)

    # -------------------------------------------------------------- verify
    body = ["  入口 controller.py:104（首轮）/ :124（每轮）/ :140（终验）-> _verify :30-35"]
    body.append("  三层并行看同一份 task：V0 结构、V1 编码、V2 执行与队列语义")
    if rounds:
        before = rounds[0].get("before") or {}
        body.append("  首轮（T4 原始回答之后）: " + " / ".join(f"{k}={v}" for k, v in before.items()))
    for target in ("V0", "V1", "V2"):
        verdict = verdicts.get(target) or {}
        findings = verdict.get("findings") or []
        counts = {}
        for finding in findings:
            counts[finding.get("status")] = counts.get(finding.get("status"), 0) + 1
        body.append(f"  终验 {target} [{STATUS.get(verdict.get('status'), verdict.get('status'))}] "
                    + " ".join(f"{k}={v}" for k, v in counts.items()))
        for finding in findings:
            if finding.get("status") in ("fail", "warn"):
                body.append(_finding_line(finding))
    add("verify", "三层验证 V0/V1/V2", body)

    # ------------------------------------------------------------------ L1
    body = ["  规则表 layers/reflector.py:4-23；每轮最多 3 条、按 V0->V1->V2 排序"]
    if not rounds:
        body.append("  未触发：首轮 16 条断言全部通过")
    for item in rounds:
        if "refused" in item:
            body.append(f"  round {item.get('round')}: 拒绝执行（{item.get('refused')}）")
            continue
        if "early_stop" in item:
            body.append(f"  round {item.get('round')}: 早停（同码重复 {item.get('early_stop')}）")
            continue
        before = item.get("before") or {}
        after = item.get("after") or {}
        body.append(f"  round {item.get('round')}: " + " / ".join(f"{k}={v}" for k, v in before.items()))
        for patch in item.get("patches") or []:
            body.append(f"    {patch.get('rule')} {patch.get('code')}: {_cut(patch.get('instruction'), 100)}")
        body.append("    修复后: " + " / ".join(f"{k}={v}" for k, v in after.items()))
        if item.get("sql_preview"):
            body.append(f"    SQL 预览: {_cut(item['sql_preview'], 110)}")
    body.append("  每轮回答落在 episode.results.T4_roundN；每轮记录落在 episode.l1_rounds")
    add("l1", "L1 有界修复（<=3 轮 / 每轮 <=3 补丁）", body)

    # ------------------------------------------------------------------ T5
    t5 = results.get("T5") or {}
    out5 = t5.get("output") or {}
    meta5 = t5.get("meta") or {}
    body = [
        "  入口 controller.py:134-138 -> tools/t5_covariates.py:33（模型调用）",
        f"  提示词 {PROMPTS['T5']}，输入 question 前 160 字 + treatments + 协议 JSON 前 2400 字",
        f"  渲染后 prompt_hash={meta5.get('prompt_hash')}",
        f"  回答 model={meta5.get('model_version')} tokens={meta5.get('tokens_in')}->{meta5.get('tokens_out')}",
        f"  产物 episode.results.T5.output.covariates = {out5.get('covariates')}",
        "  去向 终验 task['covariates']，供 V0 SCHEMA.COVARIATES 检查形态",
    ]
    add("t5", "T5 统计协变量（模型调用）", body)

    # --------------------------------------------------------------- final
    counts = report.get("assertion_counts") or {}
    body = [
        "  入口 controller.py:140-157：终验 + 汇总 + 落盘",
        "  断言统计 " + "  ".join(f"{k}={v}" for k, v in counts.items())
        + f" | tool_calls={report.get('tool_calls')} repairs={report.get('repairs')}",
        f"  产物 episode 文件：{episode_path or report.get('episode_path') or '（内存对象，未记录路径）'}",
        "  内容 task / results / verdicts / l1_rounds / memory / report / trace",
        "  说明 报告里的 T4 行是最后一版 SQL；中间版在 results.T4_roundN",
    ]
    add("final", "终验、汇总与落盘", body)

    # --------------------------------------------------------------- trace
    body = ["  episode.trace 是执行时间线，seq 从 1 开始"]
    for event in raw.get("trace") or []:
        body.append(f"  {str(event.get('seq')).rjust(2)} {event.get('kind'):6s} {event.get('tool'):2s} "
                    f"{event.get('status'):4s} {event.get('detail')}")
    add("trace", "trace 时间线（现场指认用）", body)

    # ----------------------------------------------------------------- map
    body = [
        "  episode.task            -> T1 的检索词、T2 的提示词条件",
        "  results.T1.output       -> 报告 T1 行；候选试验（目前不回流到 T2）",
        "  results.T2.output       -> 协议结构门 -> T3 解析 + T5 提示词 + episode.task",
        "  results.T3.output.bundle-> dataset 列白名单 + T4 的 {{BUNDLE}}",
        "  results.T4.output.sql   -> V0/V1/V2；终验 task['t4_sql']",
        "  results.T4_roundN       -> L1 每轮修复后的 SQL（N=1,2,3）",
        "  results.T5.output       -> 终验 task['covariates']；报告 T5 行",
        "  verdicts / l1_rounds    -> 报告“验证结果”“L1 修复”两段",
        "  report / trace          -> 报告头、断言统计、episode 时间线",
    ]
    add("map", "产物索引与数据流", body)

    if only:
        wanted = only.strip().lower()
        sections = [item for item in sections if item[0] == wanted]
        if not sections:
            return f"unknown step {only!r}; choose from: " + ", ".join(key for key, _ in _all_keys())
    head = [
        f"== 全流程追踪 | {episode.scenario} | {episode.id} ==",
        f"backend={report.get('backend')}  tool_calls={report.get('tool_calls')}  "
        f"repairs={report.get('repairs')}  elapsed={report.get('elapsed_s')}s",
        "",
    ]
    return "\n".join(head + [line for _, block in sections for line in block])


def _all_keys():
    return [(key, key) for key in ("task", "t1", "t2", "gate", "t3", "data", "t4",
                                    "verify", "l1", "t5", "final", "trace", "map")]

"""Same-case A/B comparison: original paper single-pass vs verified harness.

Baseline (B0) runs T1 -> T2 -> T4 -> T5 without the T3 variable package,
protocol gate or L1 repair; T3 is then run offline only so both sides are
judged by the exact same V0/V1/V2 assertions. Harness (H1) runs the normal
controller with the T3 package, protocol gate, memory, V0-V2 checks and
bounded L1 repair.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .backends.base import BackendError
from .contracts import TaskContext, ToolError
from .dataset import build as build_dataset
from .demo import (FIXTURES, ROOT, build_backend, resolve_trials_path,
                   run_task, sequences_for)
from .dict.model import load_dictionary
from .episode import new_episode
from .layers.planner import plan_for
from .layers.task_spec import TaskSpec
from .tools import (CodeMapper, CovariateExtractor, ProtocolGenerator,
                    SqlGenerator, TrialSearch)
from .verifier.v0 import run_v0
from .verifier.v1 import run_v1
from .verifier.v2 import run_v2

BASELINE_BUNDLE_TEXT = "Table: seer_base (no T3 dictionary package injected)"
BASELINE_MODE = "B0_paper_single_pass"
HARNESS_MODE = "H1_harness_l1"


def _load_task(task_path: str = None) -> TaskSpec:
    if task_path:
        path = Path(task_path)
        if not path.is_absolute() and not path.exists():
            candidate = ROOT / path
            if candidate.exists():
                path = candidate
    else:
        path = FIXTURES / "task_s1.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TaskSpec.from_dict(raw)


def _data_dict() -> dict:
    return json.loads((ROOT / "knowledge" / "data_dict.json").read_text(encoding="utf-8"))


def _dictionary(config: dict):
    path = config.get("dict", {}).get("path", str(ROOT / "knowledge" / "seer_vars.json"))
    target = Path(path)
    if not target.is_absolute() and not target.exists():
        candidate = ROOT / target
        if candidate.exists():
            target = candidate
    return load_dictionary(str(target))


def _counts(verdicts: dict) -> dict:
    counts = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}
    for verdict in verdicts.values():
        for finding in verdict.findings:
            counts[finding.status] = counts.get(finding.status, 0) + 1
    return counts


def _verify(task: dict, ctx, prepared: dict, criteria: list, dictionary) -> dict:
    return {
        "V0": run_v0(task, ctx.trace),
        "V1": run_v1(task, ctx.bundle, criteria, dictionary),
        "V2": run_v2(task, prepared, criteria, ctx.data_dict),
    }


def _run_baseline(task_spec: TaskSpec, sequences: dict, config: dict,
                  out_dir: str, backend_name: str):
    started = time.time()
    dictionary = _dictionary(config)
    data_dict = _data_dict()
    backend = build_backend(config, backend_name, sequences)
    search_cfg = config.get("search", {})
    search_endpoint = search_cfg.get("endpoint", "")
    if backend_name == "tte" and not search_endpoint:
        search_endpoint = backend.search_endpoint
    tools = {
        "T1": TrialSearch(resolve_trials_path(config, backend_name),
                          endpoint=search_endpoint,
                          timeout_s=int(search_cfg.get("timeout_s", 30)),
                          api_key_env=search_cfg.get("api_key_env", "TTE_API_KEY"),
                          dataset=search_cfg.get("dataset", "")),
        "T2": ProtocolGenerator(backend),
        "T3": CodeMapper(dictionary, budget_tokens=int(config.get("dict", {}).get("budget_tokens", 1500))),
        "T4": SqlGenerator(backend),
        "T5": CovariateExtractor(backend),
    }
    episode = new_episode("B0")
    episode.task = task_spec.to_dict()
    ctx = TaskContext(data_dict=data_dict, out_dir=out_dir)
    episode.report["plan"] = plan_for(task_spec)
    episode.report["backend"] = backend_name
    episode.report["mode"] = BASELINE_MODE

    # T1
    result = tools["T1"].run(
        {"disease": task_spec.disease, "treatments": task_spec.treatments, "top_k": 3}, ctx)
    episode.results["T1"] = result.to_dict()
    ctx.log("tool", "T1", "ok", f"{len(result.output.get('trials', []))} trials",
            result.meta.get("latency_ms", 0))

    # T2 single pass: no protocol gate and no repair
    result = tools["T2"].run({"task": episode.task}, ctx)
    protocol = result.output
    episode.results["T2"] = result.to_dict()
    ctx.log("tool", "T2", "ok", "protocol generated", result.meta.get("latency_ms", 0))
    ctx.extra["protocol"] = protocol

    # T4 single pass without the T3 variable package
    result = tools["T4"].run({
        "bundle_text": BASELINE_BUNDLE_TEXT,
        "eligibility": protocol.get("eligibility", "") if isinstance(protocol, dict) else "",
    }, ctx)
    sql = result.output["sql"]
    episode.results["T4"] = result.to_dict()
    ctx.log("tool", "T4", "ok", f"{len(sql)} chars", result.meta.get("latency_ms", 0))

    # T5
    result = tools["T5"].run({"protocol": protocol}, ctx)
    covariates = result.output.get("covariates")
    episode.results["T5"] = result.to_dict()
    ctx.log("tool", "T5", "ok", f"{len(covariates or [])} covariates",
            result.meta.get("latency_ms", 0))

    # Offline T3 only for the shared V0-V2 evaluation inputs
    result = tools["T3"].run({"protocol": protocol}, ctx)
    criteria = result.output["criteria"]
    bundle = result.output["bundle"]
    episode.results["T3"] = result.to_dict()
    ctx.log("tool", "T3", "ok", f"{len(bundle.get('variables', []))} variables (offline)")
    prepared = build_dataset(bundle, data_dict)
    episode.report["dataset"] = {"rows": prepared["rows"], "expected": prepared["expected"],
                                 "columns": len(prepared["columns"])}

    task = {"protocol": protocol, "t4_sql": sql, "covariates": covariates}
    final = _verify(task, ctx, prepared, criteria, dictionary)
    episode.verdicts = {key: value.to_dict() for key, value in final.items()}
    counts = _counts(final)
    episode.report.update({
        "elapsed_s": round(time.time() - started, 2),
        "assertion_counts": counts,
        "tool_calls": len([e for e in ctx.trace if e["kind"] == "tool"]),
        "repairs": 0,
        "protocol_gate": "skipped",
        "memory_layers": {
            "working": "baseline single-pass context",
            "episodic": {"episodic_records": 0},
            "semantic": f"{len(dictionary.variables)} variables, {dictionary.dict_version}",
            "procedural": "prompts/ + fixtures/",
        },
    })
    episode.trace = ctx.trace
    episode.report["episode_path"] = episode.save(out_dir)
    return episode


def run_compare(config: dict, out_dir: str, backend_name: str = "scripted",
                task_path: str = None):
    """Run Baseline (B0) and Harness (H1) on the same task; return both episodes."""
    config = dict(config or {})
    dict_cfg = dict(config.get("dict") or {})
    dict_path = dict_cfg.get("path")
    if dict_path and not Path(dict_path).is_absolute() and not Path(dict_path).exists():
        candidate = ROOT / dict_path
        if candidate.exists():
            dict_cfg["path"] = str(candidate)
            config["dict"] = dict_cfg
    task_spec = _load_task(task_path)
    if backend_name == "scripted":
        full_sequences = sequences_for("S2")
        baseline_sequences = {key: values[:1] for key, values in full_sequences.items()}
    else:
        full_sequences = None
        baseline_sequences = None
    def attempt(label, runner, sequences, **kwargs):
        started = time.monotonic()
        try:
            return runner(task_spec, sequences, config, out_dir, backend_name=backend_name,
                          **kwargs)
        except (BackendError, ToolError) as exc:
            failed = new_episode(label)
            failed.task = task_spec.to_dict()
            failed.report.update({
                "backend": backend_name,
                "mode": BASELINE_MODE if label == "B0" else HARNESS_MODE,
                "error": str(exc),
                "elapsed_s": round(time.monotonic() - started, 2),
            })
            failed.save(out_dir)
            return failed

    baseline = attempt("B0", _run_baseline, baseline_sequences)
    harness = attempt("H1", run_task, full_sequences, scenario="H1")
    harness.report["mode"] = HARNESS_MODE
    harness.report["episode_path"] = harness.save(out_dir)
    return baseline, harness


def _result_for(episode, tool: str) -> dict:
    chosen = {}
    for key, value in (episode.results or {}).items():
        if key == tool or key.startswith(f"{tool}_repair") or key.startswith(f"{tool}_round"):
            chosen = value or {}
    return chosen


def _layer_pass(episode, target: str, total: int) -> str:
    verdict = (episode.verdicts or {}).get(target) or {}
    if not verdict.get("findings"):
        return "n/a"
    passed = sum(1 for f in verdict.get("findings", []) if f.get("status") == "pass")
    return f"{passed}/{total}"


def _total_pass(episode) -> int:
    counts = (episode.report or {}).get("assertion_counts") or {}
    if counts.get("pass") is not None:
        return int(counts.get("pass", 0))
    passed = 0
    for verdict in (episode.verdicts or {}).values():
        passed += sum(1 for f in verdict.get("findings", []) if f.get("status") == "pass")
    return passed


def _protocol_fields(episode) -> int:
    result = _result_for(episode, "T2")
    output = result.get("output")
    return len(output) if isinstance(output, dict) else 0


def _repairs(episode) -> int:
    report = episode.report or {}
    if report.get("repairs") is not None:
        return int(report.get("repairs", 0))
    return len([item for item in (episode.l1_rounds or []) if "patches" in item])


def _models(episode) -> dict:
    models = {}
    for tool in ("T2", "T4", "T5"):
        result = _result_for(episode, tool)
        meta = result.get("meta") or {}
        models[tool] = _cut(meta.get("model_version") or meta.get("model") or "n/a", 100)
    return models


def _failures(episode) -> list:
    failures = []
    seen = set()
    for target in ("V0", "V1", "V2"):
        verdict = (episode.verdicts or {}).get(target) or {}
        for finding in verdict.get("findings", []):
            if finding.get("status") != "fail":
                continue
            code = finding.get("code") or finding.get("assertion") or "?"
            key = (target, code)
            if key in seen:
                continue
            seen.add(key)
            failures.append((target, code, finding.get("message", "")))
    return failures


def _cut(text, limit: int = 96) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_comparison(baseline_ep, harness_ep) -> str:
    """Render a concise side-by-side table for live group-meeting projection."""
    base_report = baseline_ep.report or {}
    harness_report = harness_ep.report or {}
    base_counts = base_report.get("assertion_counts") or {}
    harness_counts = harness_report.get("assertion_counts") or {}
    base_models = _models(baseline_ep)
    harness_models = _models(harness_ep)
    base_failures = _failures(baseline_ep)
    harness_failures = _failures(harness_ep)
    base_codes = {code for _, code, _ in base_failures}
    harness_codes = {code for _, code, _ in harness_failures}
    resolved = [code for code in sorted(base_codes - harness_codes)]
    remaining = [code for code in sorted(harness_codes)]

    def total(ep):
        report = ep.report or {}
        if report.get("error") or not (report.get("assertion_counts") or ep.verdicts):
            return "n/a"
        return f"{_total_pass(ep)}/16"

    width = 78
    lines = [
        "=" * width,
        f"  Same-case A/B 对比  |  Baseline ({BASELINE_MODE})  vs  Harness ({HARNESS_MODE})",
        "=" * width,
        f"Backend: Baseline={base_report.get('backend', '?')}  |  "
        f"Harness={harness_report.get('backend', '?')}",
        "Models per tool (T2 / T4 / T5):",
    ]
    for tool in ("T2", "T4", "T5"):
        lines.append(f"  {tool}: Baseline={base_models[tool]}  |  Harness={harness_models[tool]}")

    def row(label: str, base_value, harness_value) -> str:
        if label not in ("指标", "总耗时 (s)"):
            if base_report.get("error"):
                base_value = "n/a"
            if harness_report.get("error"):
                harness_value = "n/a"
        return f"{label:<20}{str(base_value):<26}{str(harness_value):<26}"

    lines += [
        "",
        row("指标", "Baseline (B0)", "Harness (H1)"),
        "-" * width,
        row("V0 结构 (6)", _layer_pass(baseline_ep, "V0", 6),
            _layer_pass(harness_ep, "V0", 6)),
        row("V1 编码 (5)", _layer_pass(baseline_ep, "V1", 5),
            _layer_pass(harness_ep, "V1", 5)),
        row("V2 落地 (5)", _layer_pass(baseline_ep, "V2", 5),
            _layer_pass(harness_ep, "V2", 5)),
        row("总通过数 (/16)", total(baseline_ep), total(harness_ep)),
        row("协议字段数", _protocol_fields(baseline_ep), _protocol_fields(harness_ep)),
        row("L1 修复轮数", _repairs(baseline_ep), _repairs(harness_ep)),
        row("记忆召回", len(baseline_ep.memory or []), len(harness_ep.memory or [])),
        row("总耗时 (s)", f"{float(base_report.get('elapsed_s') or 0):.2f}",
            f"{float(harness_report.get('elapsed_s') or 0):.2f}"),
        "-" * width,
    ]
    lines.append("检查记录（同一断言可产生多条记录）")
    for label, report, counts in (("Baseline", base_report, base_counts),
                                  ("Harness", harness_report, harness_counts)):
        if report.get("error"):
            lines.append(f"{label} 运行中断: {_cut(report['error'], 240)}")
        else:
            lines.append(f"{label}: " + ", ".join(
                f"{key}={counts.get(key, 'n/a')}" for key in ("pass", "fail", "warn", "skip")))

    lines += ["", "Baseline 捕获的失败代码:"]
    if base_report.get("error"):
        lines.append("  n/a")
    elif base_failures:
        for target, code, message in base_failures:
            lines.append(f"  [{target}] {code}" + (f" — {_cut(message)}" if message else ""))
    else:
        lines.append("  (none)")
    if base_report.get("error") or harness_report.get("error") or harness_counts.get("skip"):
        lines.append("Harness 上已解决: n/a（验证未完成）")
    else:
        lines.append("Harness 上已解决: " + (", ".join(resolved) if resolved else "(none)"))
    if harness_report.get("error"):
        lines.append("Harness 仍存在的失败代码: n/a")
    elif remaining:
        lines.append("Harness 仍存在的失败代码:")
        for target, code, message in harness_failures:
            lines.append(f"  [{target}] {code}" + (f" — {_cut(message)}" if message else ""))
    else:
        lines.append("Harness 仍存在的失败代码: (none)")

    base_path = base_report.get("episode_path", "")
    harness_path = harness_report.get("episode_path", "")
    lines += [
        "",
        f"Saved Baseline episode: {base_path}",
        f"Saved Harness  episode: {harness_path}",
        f"Trace Baseline: python -m harness trace --episode {base_path}",
        f"Trace Harness : python -m harness trace --episode {harness_path}",
    ]
    return "\n".join(lines)

"""Layer 3: Controller — executes the plan, runs verifiers, drives L1 repairs."""
from __future__ import annotations

import copy
import re
import time
from pathlib import Path

from ..backends.base import BackendError
from ..contracts import TaskContext, ToolError, ToolResult
from ..dataset import build as build_dataset
from ..episode import new_episode
from ..memory import Memory
from ..verifier.v0 import run_v0
from ..verifier.v1 import run_v1
from ..verifier.v2 import run_v2
from .planner import plan_for, replan_for
from .reflector import (RULES, T2_CODES, build_patches, effective_policy,
                        enrich_t2_patches, rule_for)

_DIRECTIVE_RE = re.compile(r"(?:^|[\s,;，；])([+\-])\s*([A-Za-z_][A-Za-z0-9_]*)")
_ADD_WORD_RE = re.compile(
    r"(?:add|include|添加|增加|加入)\s+"
    r"(?:(?:keyword|keywords|variable|variables|column|columns|var|关键词|变量|列)\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*)", re.I)
_REMOVE_WORD_RE = re.compile(
    r"(?:remove|delete|drop|删除|移除|去掉)\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)


def _counts(verdicts: dict) -> dict:
    counts = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}
    for verdict in verdicts.values():
        for finding in verdict.findings:
            counts[finding.status] = counts.get(finding.status, 0) + 1
    return counts


def _failure_codes(verdicts: dict) -> set:
    codes = set()
    for verdict in verdicts.values():
        for finding in getattr(verdict, "failures", []):
            code = finding.code or finding.assertion
            if code:
                codes.add(code)
            for sub in (finding.where or {}).get("sub_errors") or []:
                if isinstance(sub, dict) and sub.get("code"):
                    codes.add(sub["code"])
    return codes


def _score_verdicts(verdicts: dict) -> tuple:
    counts = _counts(verdicts)
    hard_pass = 1 if counts["fail"] == 0 else 0
    return (hard_pass, -counts["fail"], counts["pass"], -counts["warn"])


def _violation_fingerprint(verdicts: dict) -> tuple:
    items = []
    for verdict in (verdicts or {}).values():
        for finding in getattr(verdict, "failures", []):
            where = finding.where if isinstance(finding.where, dict) else {}
            detail = where.get("sub_errors") or where.get("violations") or []
            count = len(detail) if isinstance(detail, (list, tuple)) else 0
            items.append((
                str(finding.assertion or ""),
                str(finding.code or ""),
                count,
                str(finding.message or "")[:60],
            ))
    return tuple(sorted(items))


def _result_tier(key: str, tool: str):
    if key == tool:
        return 0
    if key == f"{tool}_repair":
        return 1
    if key.startswith(f"{tool}_round"):
        return 2
    if key == f"{tool}_best":
        return 3
    if key.startswith(f"{tool}_human"):
        return 4
    return None


def latest_result_key(results: dict, tool: str):
    best_key = None
    best_rank = None
    for index, key in enumerate((results or {}).keys()):
        if not isinstance(key, str):
            continue
        tier = _result_tier(key, tool)
        if tier is None:
            continue
        rank = (tier, index)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_key = key
    return best_key


def latest_result(results: dict, tool: str) -> dict:
    """Pick the latest result for a tool, honoring human > best > round > repair > base."""
    key = latest_result_key(results, tool)
    if key is None:
        return {}
    return (results or {}).get(key) or {}


def _entry_tokens(entry) -> tuple:
    if not isinstance(entry, dict):
        return 0, 0
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        return 0, 0
    return int(meta.get("tokens_in") or 0), int(meta.get("tokens_out") or 0)


def _token_usage(results: dict) -> dict:
    tokens_in = 0
    tokens_out = 0
    billable_total = 0
    cache_hits = 0
    for entry in (results or {}).values():
        if not isinstance(entry, dict):
            continue
        meta = entry.get("meta")
        if not isinstance(meta, dict):
            continue
        tin = int(meta.get("tokens_in") or 0)
        tout = int(meta.get("tokens_out") or 0)
        tokens_in += tin
        tokens_out += tout
        if meta.get("cache_hit"):
            cache_hits += 1
        else:
            billable_total += tin + tout
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "total": tokens_in + tokens_out,
        "billable_total": billable_total,
        "cache_hits": cache_hits,
    }


def _error_result(tool: str, output, code: str) -> ToolResult:
    return ToolResult(
        tool=tool,
        output=output,
        meta={
            "model_version": "error",
            "prompt_hash": "",
            "prompt_source": "error",
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": 0,
            "cache_hit": False,
            "dict_version": "",
            "extra": {"error": code},
        },
        raw="",
    )


def parse_step_directives(text: str) -> tuple:
    add = []
    remove = []
    text = str(text or "")
    for match in _DIRECTIVE_RE.finditer(text):
        name = match.group(2)
        target = add if match.group(1) == "+" else remove
        if name not in target:
            target.append(name)
    for match in _ADD_WORD_RE.finditer(text):
        name = match.group(1)
        if name not in add:
            add.append(name)
    for match in _REMOVE_WORD_RE.finditer(text):
        name = match.group(1)
        if name not in remove:
            remove.append(name)
    add = [name for name in add if name not in remove]
    return add, remove


def _patch_summary(patches: list) -> str:
    parts = []
    seen = set()
    for patch in patches or []:
        if not isinstance(patch, dict):
            continue
        rule = patch.get("rule", "")
        code = patch.get("code", "")
        instruction = patch.get("instruction", "")
        text = f"{rule} {code}: {instruction}".strip()
        if text and text not in seen:
            seen.add(text)
            parts.append(text)
    return "; ".join(parts)[:600]


class Controller:
    def __init__(self, tools: dict, dictionary, data_dict: dict, memory=None,
                 out_dir: str = ".tmp/out", max_rounds: int = 3, max_patches: int = 3,
                 backend_name: str = "scripted", on_step=None,
                 inject_episodic_hints: bool = True,
                 l3_overrides: dict = None, routing_policy: dict = None):
        self.tools = tools
        self.dictionary = dictionary
        self.data_dict = data_dict or {}
        # Memory() defaults to the tracked seed, including for writes.
        if isinstance(memory, Memory):
            destination = Path(out_dir) / "episodes_memory.jsonl"
            if memory.path.resolve() != destination.resolve():
                memory = Memory(path=str(destination), seed=str(memory.path))
        self.memory = memory
        self.out_dir = out_dir
        self.max_rounds = max_rounds
        self.max_patches = max_patches
        self.backend_name = backend_name
        self.on_step = on_step
        self.inject_episodic_hints = bool(inject_episodic_hints)
        self.l3_overrides = (
            copy.deepcopy(l3_overrides) if isinstance(l3_overrides, dict) else {}
        )
        raw_policy = self.l3_overrides.get("routing_policy")
        if not isinstance(raw_policy, dict):
            raw_policy = routing_policy if isinstance(routing_policy, dict) else None
        self.routing_policy = effective_policy(raw_policy)
        self.t2_codes = set(
            self.routing_policy.get("t2_codes") or T2_CODES)
        self.l3_prompt_slots = {}
        slots = self.l3_overrides.get("prompt_slots")
        if isinstance(slots, dict):
            self.l3_prompt_slots = {
                str(key): "" if value is None else str(value)
                for key, value in slots.items()
            }
        params = self.l3_overrides.get("params")
        if isinstance(params, dict):
            if "max_l1_rounds" in params:
                try:
                    self.max_rounds = max(0, int(params["max_l1_rounds"]))
                except (TypeError, ValueError):
                    pass
            if "max_patches" in params:
                try:
                    self.max_patches = max(1, int(params["max_patches"]))
                except (TypeError, ValueError):
                    pass
            if "inject_episodic_hints" in params:
                self.inject_episodic_hints = bool(
                    params["inject_episodic_hints"])

    def _emit(self, stage: str, episode, ctx, **payload):
        if not self.on_step:
            return None
        event = {"stage": stage, "episode": episode, "ctx": ctx}
        event.update(payload)
        return self.on_step(event)

    def _apply_l3_extra(self, ctx) -> None:
        """Attach isolated per-candidate L3 overrides to ``ctx.extra``."""
        if ctx is None:
            return
        if not isinstance(getattr(ctx, "extra", None), dict):
            try:
                ctx.extra = {}
            except Exception:
                return
        if self.l3_overrides:
            ctx.extra["l3_overrides"] = copy.deepcopy(self.l3_overrides)
        if self.l3_prompt_slots:
            ctx.extra["l3_prompt_slots"] = dict(self.l3_prompt_slots)
        if self.routing_policy:
            ctx.extra["routing_policy"] = copy.deepcopy(self.routing_policy)

    # ------------------------------------------------------------------ verify
    def _verify(self, task: dict, ctx, prepared: dict, criteria: list) -> dict:
        return {
            "V0": run_v0(task, ctx.trace),
            "V1": run_v1(task, ctx.bundle, criteria, self.dictionary),
            "V2": run_v2(task, prepared, criteria, self.data_dict),
        }

    def _task_context(self, episode, trace=None) -> TaskContext:
        results = episode.results or {}
        t2_result = latest_result(results, "T2")
        protocol = t2_result.get("output")
        if not isinstance(protocol, dict):
            protocol = {}
        t3_result = latest_result(results, "T3")
        t3_output = t3_result.get("output") or {}
        bundle = t3_output.get("bundle") or {}
        criteria = t3_output.get("criteria") or []
        t4_output = latest_result(results, "T4").get("output") or {}
        t5_output = latest_result(results, "T5").get("output") or {}
        ctx = TaskContext(
            data_dict=self.data_dict,
            bundle=bundle,
            criteria=criteria,
            trace=list(episode.trace if trace is None else trace),
            out_dir=self.out_dir,
        )
        ctx.extra["protocol"] = protocol
        ctx.extra["last_t2"] = protocol
        ctx.extra["last_t4"] = t4_output.get("sql", "")
        ctx.extra["last_t5"] = t5_output
        self._apply_l3_extra(ctx)
        return ctx

    def _recall(self, query, failure_codes=None, target_tool=None, k=3):
        if self.memory is None:
            return []
        if not isinstance(self.memory, Memory):
            try:
                return self.memory.recall(
                    query, k=k, failure_codes=list(failure_codes or []),
                    target_tool=target_tool)
            except TypeError:
                return self.memory.recall(query)
        return self.memory.recall(
            query, k=k, failure_codes=list(failure_codes or []),
            target_tool=target_tool, only_fixed=True)

    @staticmethod
    def _append_memory(episode, hits: list) -> None:
        if not isinstance(episode.memory, list):
            episode.memory = []
        existing = {item.get("id") for item in episode.memory if isinstance(item, dict)}
        for hit in hits:
            if hit.get("id") not in existing:
                episode.memory.append(hit)
                existing.add(hit.get("id"))

    @staticmethod
    def _log_memory(ctx, tool: str, hits: list) -> None:
        for hit in hits:
            hint = str(hit.get("patch") or hit.get("note") or "")[:180]
            ctx.log("memory", tool, "hint", f"{hit.get('id')}: {hint}")

    def _rebuild(self, episode, patches, suffix, trace=None, memory_hints=None):
        """Stage a replacement protocol and its dependents in an isolated context."""
        ctx = self._task_context(episode, trace)
        if memory_hints is not None:
            ctx.extra["memory_hints"] = list(memory_hints)
        t2 = self.tools["T2"].run({"task": episode.task, "repair": patches}, ctx)
        gate = run_v0({"protocol": t2.output}, ctx.trace)
        if gate.failures:
            raise ToolError("T2.V0", "; ".join(f.message for f in gate.failures))
        ctx.extra.update(protocol=t2.output, last_t2=t2.output)
        ctx.log("repair", "T2", "ok", ", ".join(p["rule"] for p in patches))
        t3 = self.tools["T3"].run({"protocol": t2.output}, ctx)
        ctx.log("tool", "T3", "ok", f"{len(ctx.bundle.get('variables', []))} variables")
        prepared = build_dataset(ctx.bundle, self.data_dict)
        t4 = self.tools["T4"].run({}, ctx)
        ctx.log("tool", "T4", "ok", "fresh generation after T2 revision")
        pending = {r.tool + suffix: r.to_dict() for r in (t2, t3, t4)}
        return ctx, prepared, pending, t4.output["sql"]

    @staticmethod
    def _dataset_summary(prepared):
        return {"rows": prepared["rows"], "expected": prepared["expected"],
                "columns": len(prepared["columns"])}

    @staticmethod
    def _recall_code_set(verdicts: dict) -> set:
        codes = set()
        for verdict in (verdicts or {}).values():
            for finding in getattr(verdict, "failures", []):
                if finding.code:
                    codes.add(finding.code)
                else:
                    codes.add(finding.assertion)
                for sub in (finding.where or {}).get("sub_errors") or []:
                    if isinstance(sub, dict) and sub.get("code"):
                        codes.add(sub["code"])
        return codes

    def run(self, task_spec, scenario: str = None, t1_result=None):
        started = time.time()
        scenario = scenario or task_spec.scenario
        episode = new_episode(scenario)
        episode.task = task_spec.to_dict()
        ctx = TaskContext(data_dict=self.data_dict, out_dir=self.out_dir)
        self._apply_l3_extra(ctx)
        episode.report["plan"] = plan_for(task_spec, policy=self.routing_policy)
        episode.report["backend"] = self.backend_name
        failure_codes = set()
        fields_used = set()
        target_tools_used = set()
        applied_patches = []

        # T1 — reuse the retrieval the workspace already showed the user
        if t1_result is None:
            exclude_nct_ids = list(
                getattr(task_spec, "exclude_nct_ids", None) or [])
            result = self.tools["T1"].run(
                {"disease": task_spec.disease,
                 "treatments": task_spec.treatments,
                 "top_k": 3,
                 "exclude_nct_ids": exclude_nct_ids}, ctx)
        else:
            result = t1_result
        episode.results["T1"] = result.to_dict()
        ctx.log("tool", "T1", "ok", f"{len(result.output.get('trials', []))} trials",
                result.meta.get("latency_ms", 0))
        self._emit("t1", episode, ctx, result=result)

        # T2
        t2_error = None
        try:
            result = self.tools["T2"].run({"task": episode.task}, ctx)
            protocol = result.output
            if not isinstance(protocol, dict):
                protocol = {}
            episode.results["T2"] = result.to_dict()
            ctx.log("tool", "T2", "ok", "protocol generated", result.meta.get("latency_ms", 0))
        except ToolError as exc:
            t2_error = exc
            failure_codes.add(exc.code)
            protocol = {}
            result = _error_result("T2", {}, exc.code)
            episode.results["T2"] = result.to_dict()
            episode.report["t2_error"] = exc.code
            ctx.log("tool", "T2", "fail", exc.code)
        ctx.extra["last_t2"] = protocol
        decision = self._emit("t2", episode, ctx, result=result)
        if decision and ("override_output" in decision or decision.get("undo")):
            override = decision.get("override_output")
            if isinstance(override, dict) and override and not decision.get("undo"):
                protocol = override
            else:
                protocol = latest_result(episode.results, "T2").get("output") or protocol
            if not isinstance(protocol, dict):
                protocol = {}
            ctx.extra.update(protocol=protocol, last_t2=protocol)
        ctx.extra["protocol"] = protocol

        # structural gate before T3: a broken protocol is repaired (and recalled) here
        v0_protocol = run_v0({"protocol": protocol}, ctx.trace)
        protocol_patches = []
        t2_error_repaired = False
        if v0_protocol.status == "fail":
            failure_codes.update(_failure_codes({"V0": v0_protocol}))
            query = " ".join(f.message for f in v0_protocol.failures) + " " + " ".join(v0_protocol.codes)
            recall_codes = self._recall_code_set({"V0": v0_protocol})
            hits = self._recall(query, failure_codes=recall_codes, target_tool="T2")
            episode.memory = list(hits)
            patches = build_patches(
                {"V0": v0_protocol}, self.max_patches,
                policy=self.routing_policy)
            protocol_patches = patches
            fields_used.update(field for p in patches for field in (p.get("fields") or []))
            if hits:
                ctx.log("memory", "memory", "hit",
                        f"recalled {len(hits)} episode(s): " + ", ".join(h["id"] for h in hits))
                self._log_memory(ctx, "T2", hits)
            if patches:
                ctx.extra["last_t2"] = protocol
                ctx.extra["memory_hints"] = hits if self.inject_episodic_hints else []
                try:
                    repaired = self.tools["T2"].run({"task": episode.task, "repair": patches}, ctx)
                    episode.results["T2_repair"] = repaired.to_dict()
                    protocol = repaired.output
                    if not isinstance(protocol, dict):
                        protocol = {}
                    ctx.extra.update(protocol=protocol, last_t2=protocol)
                    ctx.log("repair", "T2", "ok", ", ".join(p["rule"] for p in patches))
                    target_tools_used.add("T2")
                    applied_patches.extend(patches)
                    if t2_error is not None:
                        t2_error_repaired = True
                    v0_protocol = run_v0({"protocol": protocol}, ctx.trace)
                except ToolError as exc:
                    ctx.log("repair", "T2", "fail", exc.code)
                    failure_codes.add(exc.code)
                    episode.report["t2_repair_error"] = exc.code
        episode.report["protocol_gate"] = v0_protocol.status
        if "T2_repair" in episode.results:
            episode.report["t2_repair"] = {
                "fields_before": len(episode.results["T2"]["output"])
                if isinstance(episode.results["T2"].get("output"), dict) else 0,
                "fields_after": len(protocol),
                "patches": [p["rule"] for p in protocol_patches],
            }
        self._emit("gate", episode, ctx, verdict=v0_protocol)
        ctx.extra.update(protocol=protocol, last_t2=protocol)

        # T3
        result = self.tools["T3"].run({"protocol": protocol}, ctx)
        criteria = result.output["criteria"]
        bundle = result.output["bundle"]
        episode.results["T3"] = result.to_dict()
        ctx.log("tool", "T3", "ok", f"{len(bundle.get('variables', []))} variables")
        decision = self._emit("t3", episode, ctx, result=result)
        if decision and ("override_output" in decision or decision.get("undo")):
            override = decision.get("override_output")
            if (isinstance(override, dict)
                    and ("bundle" in override or "criteria" in override)
                    and not decision.get("undo")):
                criteria = override.get("criteria", criteria)
                bundle = override.get("bundle", bundle)
            else:
                protocol = latest_result(episode.results, "T2").get("output") or protocol
                if not isinstance(protocol, dict):
                    protocol = {}
                ctx.extra.update(protocol=protocol, last_t2=protocol)
                t3_out = latest_result(episode.results, "T3").get("output") or {}
                criteria = t3_out.get("criteria", criteria)
                bundle = t3_out.get("bundle", bundle)
            ctx.bundle = bundle
            ctx.criteria = criteria

        prepared = build_dataset(bundle, self.data_dict)
        episode.report["dataset"] = self._dataset_summary(prepared)
        self._emit("data", episode, ctx, prepared=prepared)

        # T4 + bounded L1
        task = {"protocol": protocol, "t4_sql": None}
        try:
            result = self.tools["T4"].run({}, ctx)
            task["t4_sql"] = result.output["sql"]
            episode.results["T4"] = result.to_dict()
            ctx.log("tool", "T4", "ok", f"{len(result.output['sql'])} chars")
        except ToolError as exc:
            failure_codes.add(exc.code)
            task["t4_sql"] = ""
            result = _error_result("T4", {"sql": ""}, exc.code)
            episode.results["T4"] = result.to_dict()
            episode.report["t4_error"] = exc.code
            ctx.log("tool", "T4", "fail", exc.code)
        decision = self._emit("t4", episode, ctx, result=result)
        if decision and ("override_output" in decision or decision.get("undo")):
            override = decision.get("override_output")
            if (not decision.get("undo")
                    and (isinstance(override, str)
                         or (isinstance(override, dict) and "sql" in override))):
                task["t4_sql"] = (override if isinstance(override, str)
                                  else (override.get("sql") or ""))
            else:
                protocol = latest_result(episode.results, "T2").get("output") or protocol
                if not isinstance(protocol, dict):
                    protocol = {}
                t3_out = latest_result(episode.results, "T3").get("output") or {}
                bundle = t3_out.get("bundle") or ctx.bundle or bundle
                criteria = t3_out.get("criteria") or ctx.criteria or criteria
                ctx.bundle = bundle
                ctx.criteria = criteria
                ctx.extra["protocol"] = protocol
                prepared = build_dataset(bundle, self.data_dict)
                t4_out = latest_result(episode.results, "T4").get("output") or {}
                if t4_out.get("sql") is not None:
                    task["t4_sql"] = t4_out.get("sql") or ""
                task["protocol"] = protocol

        verdicts = self._verify(task, ctx, prepared, criteria)
        failure_codes.update(_failure_codes(verdicts))
        initial_fail_count = _counts(verdicts).get("fail", 0)
        decision = self._emit("verify", episode, ctx, verdicts=verdicts)
        skip_repair = bool(decision and decision.get("skip_repair"))

        t2_key = latest_result_key(episode.results, "T2") or "T2"
        t3_key = latest_result_key(episode.results, "T3") or "T3"
        t4_key = latest_result_key(episode.results, "T4") or "T4"
        best = {
            "round": 0,
            "score": _score_verdicts(verdicts),
            "protocol": protocol,
            "criteria": criteria,
            "bundle": ctx.bundle,
            "prepared": prepared,
            "sql": task["t4_sql"],
            "verdicts": verdicts,
            "t2_key": t2_key,
            "t3_key": t3_key,
            "t4_key": t4_key,
        }
        rounds = []
        signatures = set()
        tried_t4_codes = set()
        last_round = 0
        if skip_repair:
            rounds.append({"round": 1, "skipped": "operator skipped repair",
                           "tokens_in": 0, "tokens_out": 0})
        for round_no in range(1, self.max_rounds + 1):
            if skip_repair:
                break
            if all(v.status != "fail" for v in verdicts.values()):
                break
            last_round = round_no
            patches = build_patches(
                verdicts, self.max_patches, policy=self.routing_policy)
            if not patches:
                rounds.append({"round": round_no, "refused": "empty patch set",
                               "tokens_in": 0, "tokens_out": 0})
                break
            replan = replan_for(
                patches, protocol=protocol, tried_t4_codes=tried_t4_codes,
                policy=self.routing_policy)
            code_key = tuple(sorted({p["code"] for p in patches}))
            signature = (replan["target_tool"], code_key, _violation_fingerprint(verdicts))
            if signature in signatures:
                rounds.append({"round": round_no, "early_stop": list(code_key),
                               "tokens_in": 0, "tokens_out": 0})
                break
            signatures.add(signature)
            before = {key: value.status for key, value in verdicts.items()}
            target = replan["target_tool"]
            if target == "T2":
                patches = enrich_t2_patches(
                    [p for p in patches
                     if p["code"] in self.t2_codes
                     or p["code"] == "COHORT.NONEMPTY"],
                    self.data_dict, protocol)
                ctx.log("replan", "planner", "backtrack", f"T2: {replan['reason']}")
            if not patches:
                rounds.append({"round": round_no, "refused": "empty patch set",
                               "tokens_in": 0, "tokens_out": 0})
                break
            query = " ".join(p["code"] + " " + str(p.get("message") or "") for p in patches)
            recall_codes = {p["code"] for p in patches}
            hits = self._recall(query, failure_codes=recall_codes, target_tool=target)
            ctx.extra["memory_hints"] = hits if self.inject_episodic_hints else []
            if hits:
                self._append_memory(episode, hits)
                self._log_memory(ctx, target, hits)
            target_tools_used.add(target)
            applied_patches.extend(patches)
            fields_used.update(field for p in patches for field in (p.get("fields") or []))
            item = {"round": round_no, "before": before, "patches": patches,
                    **replan, "tokens_in": 0, "tokens_out": 0}
            try:
                if target == "T2":
                    ctx, prepared, pending, sql = self._rebuild(
                        episode, patches, f"_round{round_no}", ctx.trace,
                        memory_hints=ctx.extra.get("memory_hints") or [])
                    episode.results.update(pending)
                    episode.report["dataset"] = self._dataset_summary(prepared)
                    protocol = task["protocol"] = ctx.extra["protocol"]
                    criteria = ctx.criteria
                    bundle = ctx.bundle
                    tried_t4_codes.clear()
                    tin = sum(_entry_tokens(entry)[0] for entry in pending.values())
                    tout = sum(_entry_tokens(entry)[1] for entry in pending.values())
                    item["tokens_in"], item["tokens_out"] = tin, tout
                    t2_key = f"T2_round{round_no}"
                    t3_key = f"T3_round{round_no}"
                    t4_key = f"T4_round{round_no}"
                else:
                    tried_t4_codes.update(p["code"] for p in patches)
                    result = self.tools["T4"].run({"repair": patches}, ctx)
                    sql = result.output["sql"]
                    episode.results[f"T4_round{round_no}"] = result.to_dict()
                    ctx.log("repair", "T4", "ok", ", ".join(p["rule"] for p in patches))
                    meta = result.meta if isinstance(result.meta, dict) else {}
                    item["tokens_in"] = int(meta.get("tokens_in") or 0)
                    item["tokens_out"] = int(meta.get("tokens_out") or 0)
                    t4_key = f"T4_round{round_no}"
            except BackendError as exc:
                ctx.log("repair", target, "fail", exc.code)
                failure_codes.add(exc.code)
                item.update(refused=exc.code, after=before)
                rounds.append(item)
                self._emit("round", episode, ctx, round=item, verdicts=verdicts)
                break
            except ToolError as exc:
                ctx.log("repair", target, "fail", exc.code)
                failure_codes.add(exc.code)
                item.update(refused=exc.code, after=before)
                rounds.append(item)
                self._emit("round", episode, ctx, round=item, verdicts=verdicts)
                if round_no < self.max_rounds:
                    continue
                break
            task["t4_sql"] = sql
            verdicts = self._verify(task, ctx, prepared, criteria)
            failure_codes.update(_failure_codes(verdicts))
            item.update(after={key: value.status for key, value in verdicts.items()},
                        sql_preview=sql[:140])
            rounds.append(item)
            self._emit("round", episode, ctx, round=item, verdicts=verdicts)
            score = _score_verdicts(verdicts)
            if score > best["score"]:
                best = {
                    "round": round_no,
                    "score": score,
                    "protocol": protocol,
                    "criteria": criteria,
                    "bundle": ctx.bundle,
                    "prepared": prepared,
                    "sql": sql,
                    "verdicts": verdicts,
                    "t2_key": t2_key,
                    "t3_key": t3_key,
                    "t4_key": t4_key,
                }
        episode.l1_rounds = rounds

        # Restore the best-so-far snapshot before running T5 and final delivery.
        protocol = best["protocol"]
        criteria = best["criteria"]
        ctx.bundle = best["bundle"]
        ctx.criteria = criteria
        prepared = best["prepared"]
        task["protocol"] = protocol
        task["t4_sql"] = best["sql"]
        verdicts = best["verdicts"]
        episode.report["dataset"] = self._dataset_summary(prepared)
        ctx.extra.update(protocol=protocol, last_t2=protocol, last_t4=best["sql"])
        episode.report["best_round"] = best["round"]
        if best["round"] != last_round:
            for tool, key_name in (("T2", "t2_key"), ("T3", "t3_key"), ("T4", "t4_key")):
                key = best.get(key_name)
                if key and key in episode.results:
                    episode.results[f"{tool}_best"] = copy.deepcopy(episode.results[key])
            if "T4_best" not in episode.results:
                episode.results["T4_best"] = {
                    "tool": "T4", "output": {"sql": best["sql"]}, "meta": {}, "raw": "",
                }
            else:
                episode.results["T4_best"].setdefault("output", {})["sql"] = best["sql"]
        self._emit("checked", episode, ctx, verdicts=verdicts,
                   counts=_counts(verdicts), rounds=rounds)

        # T5
        t5_error = None
        t5_result = None
        try:
            result = self.tools["T5"].run({"protocol": protocol}, ctx)
            t5_result = result
            episode.results["T5"] = result.to_dict()
            task["covariates"] = result.output.get("covariates")
            ctx.log("tool", "T5", "ok", f"{len(task['covariates'] or [])} covariates")
        except ToolError as exc:
            t5_error = exc
            failure_codes.add(exc.code)
            task["covariates"] = None
            t5_result = _error_result("T5", {"covariates": []}, exc.code)
            episode.results["T5"] = t5_result.to_dict()
            episode.report["t5_error"] = exc.code
            ctx.log("tool", "T5", "fail", exc.code)

        need_t5_repair = t5_error is not None
        t5_patches = []
        if not need_t5_repair:
            v0_cov = run_v0({"covariates": task["covariates"]}, ctx.trace)
            cov_failures = [f for f in v0_cov.failures
                            if f.code == "SCHEMA.COVARIATES"
                            or f.assertion == "SCHEMA.COVARIATES"]
            if cov_failures:
                need_t5_repair = True
                t5_patches = [p for p in build_patches(
                                  {"V0": v0_cov}, self.max_patches,
                                  policy=self.routing_policy)
                              if p.get("code") == "SCHEMA.COVARIATES"][:1]
        if need_t5_repair:
            if not t5_patches:
                rule, instruction = rule_for(
                    "SCHEMA.COVARIATES", self.routing_policy)
                detail = ""
                if t5_error is not None:
                    detail = getattr(t5_error, "detail", "") or str(t5_error)
                t5_patches = [{
                    "rule": rule,
                    "target": "V0",
                    "target_tool": "T5",
                    "assertion": "SCHEMA.COVARIATES",
                    "code": "SCHEMA.COVARIATES",
                    "instruction": instruction,
                    "message": detail,
                    "fields": [],
                }]
            query = " ".join(
                str(p.get("code") or "") + " " + str(p.get("message") or "")
                for p in t5_patches)
            hits = self._recall(query, failure_codes=["SCHEMA.COVARIATES"], target_tool="T5")
            ctx.extra["memory_hints"] = hits if self.inject_episodic_hints else []
            if hits:
                self._append_memory(episode, hits)
                self._log_memory(ctx, "T5", hits)
            fields_used.update(field for p in t5_patches for field in (p.get("fields") or []))
            try:
                repaired = self.tools["T5"].run(
                    {"protocol": protocol, "repair": t5_patches}, ctx)
                episode.results["T5_repair"] = repaired.to_dict()
                t5_result = repaired
                task["covariates"] = repaired.output.get("covariates")
                ctx.log("repair", "T5", "ok", ", ".join(p.get("rule", "") for p in t5_patches))
                target_tools_used.add("T5")
                applied_patches.extend(t5_patches)
            except ToolError as exc:
                ctx.log("repair", "T5", "fail", exc.code)
                failure_codes.add(exc.code)
                episode.report["t5_repair_error"] = exc.code
        decision = self._emit("t5", episode, ctx, result=t5_result)
        if decision and ("override_output" in decision or decision.get("undo")):
            override = decision.get("override_output")
            if (not decision.get("undo")
                    and (isinstance(override, list)
                         or (isinstance(override, dict) and "covariates" in override))):
                task["covariates"] = (override if isinstance(override, list)
                                      else override.get("covariates"))
            else:
                protocol = latest_result(episode.results, "T2").get("output") or protocol
                if not isinstance(protocol, dict):
                    protocol = {}
                t3_out = latest_result(episode.results, "T3").get("output") or {}
                bundle = t3_out.get("bundle") or ctx.bundle or bundle
                criteria = t3_out.get("criteria") or ctx.criteria or criteria
                ctx.bundle = bundle
                ctx.criteria = criteria
                ctx.extra["protocol"] = protocol
                ctx.extra["last_t2"] = protocol
                prepared = build_dataset(bundle, self.data_dict)
                task["protocol"] = protocol
                t4_out = latest_result(episode.results, "T4").get("output") or {}
                if t4_out.get("sql") is not None:
                    task["t4_sql"] = t4_out.get("sql") or ""
                t5_out = latest_result(episode.results, "T5").get("output") or {}
                if t5_out.get("covariates") is not None:
                    task["covariates"] = t5_out.get("covariates")

        final = self._verify(task, ctx, prepared, criteria)
        episode.verdicts = {key: value.to_dict() for key, value in final.items()}
        counts = _counts(final)

        # Real episodic memory writeback goes to out_dir, never the tracked seed.
        if self.memory is not None and applied_patches:
            outcome = "fixed" if counts.get("fail", 0) == 0 else "partial"
            record = {
                "id": episode.id,
                "scenario": scenario,
                "source": "auto",
                "failure_codes": sorted(failure_codes),
                "fields": sorted(fields_used),
                "target_tools": sorted(target_tools_used),
                "patch": _patch_summary(applied_patches),
                "outcome": outcome,
                "note": (f"{scenario}: {outcome} after {len(rounds)} repair round(s); "
                         f"codes={','.join(sorted(failure_codes)) or 'none'}; "
                         f"tools={','.join(sorted(target_tools_used)) or 'none'}"),
            }
            self.memory.remember(record)
            episode.report["memory_written"] = True

        t2_repair_count = 1 if (t2_error_repaired and "T2_repair" in episode.results) else 0
        episode.report.update({
            "elapsed_s": round(time.time() - started, 2),
            "assertion_counts": counts,
            "tool_calls": len([e for e in ctx.trace if e["kind"] == "tool"]),
            "repairs": len([item for item in rounds if "patches" in item]) + t2_repair_count,
            "triggered": bool(initial_fail_count > 0),
            "token_usage": _token_usage(episode.results),
            "memory_layers": {
                "working": "episode context",
                "episodic": (self.memory.stats() if self.memory else {}),
                "semantic": f"{len(self.dictionary.variables)} variables, {self.dictionary.dict_version}",
                "procedural": "prompts/ + fixtures/",
            },
        })
        self._emit("final", episode, ctx, verdicts=final, counts=counts)
        episode.trace = ctx.trace
        episode.report["episode_path"] = episode.save(self.out_dir)
        self._emit("saved", episode, ctx, path=episode.report["episode_path"])
        return episode

    # -------------------------------------------------------------- revision
    def revise(self, episode, instruction: str, target_tool: str = None):
        """Apply one human revision incrementally and append it to memory."""
        instruction = str(instruction or "").strip()
        if target_tool not in ("T2", "T4"):
            lowered = instruction.lower()
            sql_cues = ("sql", "cte", "query", "column", "syntax",
                        "列名", "码值", "语法", "where")
            target_tool = "T4" if any(cue in lowered for cue in sql_cues) else "T2"
        patch = {
            "rule": "HUMAN",
            "target": "HUMAN",
            "target_tool": target_tool,
            "assertion": "HUMAN.REVISION",
            "code": "HUMAN.REVISION",
            "instruction": instruction,
            "message": "",
            "fields": [],
        }
        revision_no = len(episode.report.get("human_revisions", [])) + 1
        suffix = f"_human_{revision_no}"
        if target_tool == "T2":
            ctx, prepared, pending, sql = self._rebuild(episode, [patch], suffix)
            result = self.tools["T5"].run({"protocol": ctx.extra["protocol"]}, ctx)
            pending["T5" + suffix] = result.to_dict()
            covariates = result.output.get("covariates")
            ctx.log("tool", "T5", "ok", f"{len(covariates or [])} covariates")
        else:
            ctx = self._task_context(episode)
            prepared = build_dataset(ctx.bundle, self.data_dict)
            result = self.tools["T4"].run({"repair": [patch]}, ctx)
            sql = result.output["sql"]
            pending = {"T4" + suffix: result.to_dict()}
            covariates = ctx.extra["last_t5"].get("covariates")
            ctx.log("repair", "T4", "ok", f"HUMAN revision {revision_no}: {instruction[:80]}")

        task = {"protocol": ctx.extra["protocol"], "t4_sql": sql, "covariates": covariates}
        verdicts = self._verify(task, ctx, prepared, ctx.criteria)
        episode.results.update(pending)
        episode.report["dataset"] = self._dataset_summary(prepared)
        revisions = episode.report.setdefault("human_revisions", [])
        episode.verdicts = {key: value.to_dict() for key, value in verdicts.items()}
        counts = _counts(verdicts)
        episode.report["assertion_counts"] = counts
        episode.trace = ctx.trace
        outcome = "fixed" if counts.get("fail", 0) == 0 else "partial"
        record = {
            "id": episode.id,
            "scenario": episode.scenario,
            "source": "human",
            "target_tool": target_tool,
            "revision": revision_no,
            "instruction": instruction[:600],
            "failure_codes": ["HUMAN.REVISION"],
            "fields": [],
            "target_tools": [target_tool],
            "patch": f"HUMAN {target_tool}: {instruction[:180]}",
            "outcome": outcome,
            "note": f"human revision {revision_no} via {target_tool}",
        }
        revisions.append(record)
        if self.memory is not None:
            self.memory.remember(record)
            episode.report["memory_written"] = True
            layers = episode.report.get("memory_layers")
            if isinstance(layers, dict):
                layers["episodic"] = self.memory.stats()
        episode.report["token_usage"] = _token_usage(episode.results)
        episode.report["episode_path"] = episode.save(self.out_dir)
        return episode, record

    # ---------------------------------------------------------- step review
    def step_edit(self, stage: str, episode, ctx, instruction, intent: dict = None) -> dict:
        """Convenience wrapper for a human step edit specified by raw text."""
        if isinstance(instruction, dict) and intent is None:
            intent = instruction
        else:
            text = str(instruction or "").strip()
            if intent is None:
                intent = {
                    "target_step": str(stage or "").upper(),
                    "summary": text[:240],
                    "fields_affected": [],
                    "instruction": text,
                }
            if str(stage or "").upper() == "T3" and "directives" not in intent:
                add, remove = parse_step_directives(text)
                intent["directives"] = {"add": add, "remove": remove}
        return self.edit_step(stage, episode, ctx, intent)

    def edit_step(self, stage: str, episode, ctx, intent: dict) -> dict:
        """Re-run one pipeline stage in place from a human step-review edit."""
        stage = str(stage or "").upper()
        intent = intent if isinstance(intent, dict) else {}
        instruction = str(intent.get("instruction") or intent.get("summary") or "").strip()
        patch = {
            "rule": "HUMAN",
            "target": "HUMAN",
            "target_tool": stage,
            "assertion": "HUMAN.REVISION",
            "code": "HUMAN.REVISION",
            "instruction": instruction,
            "message": str(intent.get("summary") or ""),
            "fields": list(intent.get("fields_affected") or []),
        }
        revisions = episode.report.setdefault("human_revisions", [])
        revision_no = len(revisions) + 1
        suffix = f"_human_{revision_no}"

        if stage == "T2":
            previous = latest_result(episode.results, "T2").get("output")
            if isinstance(previous, dict):
                ctx.extra["last_t2"] = previous
            result = self.tools["T2"].run({"task": episode.task, "repair": [patch]}, ctx)
            protocol = result.output
            episode.results[f"T2{suffix}"] = result.to_dict()
            ctx.extra.update(protocol=protocol, last_t2=protocol)
            gate = run_v0({"protocol": protocol}, ctx.trace)
            ctx.log("repair", "T2", "ok", f"HUMAN step edit: {instruction[:80]}")
            outcome = "fixed" if not gate.failures else "partial"
            record = self._remember_human(
                episode, stage, revision_no, instruction, patch, outcome)
            return {"output": protocol, "result": result.to_dict(), "record": record}

        if stage == "T3":
            output = latest_result(episode.results, "T3").get("output") or {}
            bundle = copy.deepcopy(ctx.bundle or output.get("bundle") or {})
            criteria = copy.deepcopy(ctx.criteria or output.get("criteria") or [])
            directives = intent.get("directives") if isinstance(intent, dict) else None
            add = list((directives or {}).get("add") or [])
            remove = list((directives or {}).get("remove") or [])
            if not add and not remove:
                add, remove = parse_step_directives(instruction)
            variables = list(bundle.get("variables") or [])

            def _matches(variable, name):
                return (str(variable.get("sql_name", "")).lower() == str(name).lower()
                        or str(variable.get("name", "")).lower() == str(name).lower())

            new_variables = []
            for variable in variables:
                if any(_matches(variable, name) for name in remove):
                    continue
                new_variables.append(variable)
            for name in add:
                if any(_matches(variable, name) for variable in new_variables):
                    continue
                var = self.dictionary.find(name) if self.dictionary is not None else None
                if var is not None:
                    from ..dict.index import _render_variable, compress_codes
                    block = _render_variable(var)
                    new_variables.append({
                        "name": var.name,
                        "sql_name": var.sql_name,
                        "label": var.label,
                        "dtype": var.dtype,
                        "unit": var.unit,
                        "domain_type": var.domain_type,
                        "codes": compress_codes(var),
                        "description": (var.description or "")[:280],
                        "score": 0.0,
                        "matched_criteria": [],
                        "text": block,
                    })
                else:
                    block = f"[{name}] {name} (text)"
                    new_variables.append({
                        "name": name,
                        "sql_name": name,
                        "label": name,
                        "dtype": "text",
                        "unit": "",
                        "domain_type": "unknown",
                        "codes": "",
                        "description": "",
                        "score": 0.0,
                        "matched_criteria": [],
                        "text": block,
                    })
            new_bundle = dict(bundle)
            new_bundle["criteria"] = criteria
            new_bundle["variables"] = new_variables
            body = "\n\n".join(str(variable.get("text") or "") for variable in new_variables)
            new_bundle["text"] = body
            new_bundle["tokens_est"] = sum(
                max(1, len(str(variable.get("text") or "")) // 4)
                for variable in new_variables)
            new_output = {"criteria": criteria, "bundle": new_bundle, "text": body}
            entry = {
                "tool": "T3",
                "output": new_output,
                "meta": {
                    "model_version": "human-step-edit",
                    "prompt_hash": "",
                    "prompt_source": "human",
                    "tokens_in": 0,
                    "tokens_out": new_bundle["tokens_est"],
                    "latency_ms": 0,
                    "cache_hit": False,
                    "dict_version": str(getattr(self.dictionary, "dict_version", "") or ""),
                    "extra": {},
                },
                "raw": "",
            }
            episode.results[f"T3{suffix}"] = entry
            ctx.bundle = new_bundle
            ctx.criteria = criteria
            ctx.log("edit", "T3", "ok",
                    f"added={add} removed={remove} total={len(new_variables)}")
            record = self._remember_human(
                episode, stage, revision_no, instruction, patch, "fixed")
            return {"output": new_output, "result": entry, "record": record}

        if stage == "T4":
            protocol = latest_result(episode.results, "T2").get("output") or ctx.extra.get("protocol") or {}
            t3_out = latest_result(episode.results, "T3").get("output") or {}
            bundle = t3_out.get("bundle") or ctx.bundle or {}
            criteria = t3_out.get("criteria") or ctx.criteria or []
            ctx.bundle = bundle
            ctx.criteria = criteria
            ctx.extra["protocol"] = protocol
            prepared = build_dataset(bundle, self.data_dict)
            previous = latest_result(episode.results, "T4").get("output")
            if isinstance(previous, dict) and previous.get("sql"):
                ctx.extra["last_t4"] = previous
            result = self.tools["T4"].run({"repair": [patch]}, ctx)
            sql = result.output["sql"]
            episode.results[f"T4{suffix}"] = result.to_dict()
            ctx.extra["last_t4"] = result.output
            task = {"protocol": protocol, "t4_sql": sql}
            verdicts = self._verify(task, ctx, prepared, criteria)
            episode.verdicts = {key: value.to_dict() for key, value in verdicts.items()}
            counts = _counts(verdicts)
            outcome = "fixed" if counts.get("fail", 0) == 0 else "partial"
            ctx.log("repair", "T4", "ok", f"HUMAN step edit: {instruction[:80]}")
            record = self._remember_human(
                episode, stage, revision_no, instruction, patch, outcome)
            return {"output": result.output, "result": result.to_dict(),
                    "record": record, "verdicts": verdicts}

        if stage == "T5":
            protocol = latest_result(episode.results, "T2").get("output") or ctx.extra.get("protocol") or {}
            ctx.extra["protocol"] = protocol
            ctx.extra["t5_protocol"] = protocol
            result = self.tools["T5"].run(
                {"protocol": protocol, "repair": [patch]}, ctx)
            covariates = result.output.get("covariates")
            episode.results[f"T5{suffix}"] = result.to_dict()
            v0 = run_v0({"covariates": covariates}, ctx.trace)
            outcome = "fixed" if not v0.failures else "partial"
            ctx.log("repair", "T5", "ok", f"HUMAN step edit: {instruction[:80]}")
            record = self._remember_human(
                episode, stage, revision_no, instruction, patch, outcome)
            return {"output": result.output, "result": result.to_dict(), "record": record}

        raise ToolError("HUMAN.UNKNOWN_STAGE", f"cannot edit stage {stage}")

    def _remember_human(self, episode, stage, revision_no, instruction, patch,
                        outcome) -> dict:
        record = {
            "id": episode.id,
            "scenario": episode.scenario,
            "source": "human",
            "target_tool": stage,
            "revision": revision_no,
            "instruction": instruction[:600],
            "failure_codes": ["HUMAN.REVISION"],
            "fields": list(patch.get("fields") or []),
            "target_tools": [stage],
            "patch": f"HUMAN {stage}: {instruction[:180]}",
            "outcome": outcome,
            "note": f"human step edit {revision_no} via {stage}",
        }
        episode.report.setdefault("human_revisions", []).append(record)
        if self.memory is not None:
            self.memory.remember(record)
            episode.report["memory_written"] = True
            layers = episode.report.get("memory_layers")
            if isinstance(layers, dict):
                layers["episodic"] = self.memory.stats()
        return record

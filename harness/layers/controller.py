"""Layer 3: Controller — executes the plan, runs verifiers, drives L1 repairs."""
from __future__ import annotations

import time
from pathlib import Path

from ..backends.base import BackendError
from ..contracts import TaskContext, ToolError
from ..dataset import build as build_dataset
from ..episode import new_episode
from ..memory import Memory
from ..verifier.v0 import run_v0
from ..verifier.v1 import run_v1
from ..verifier.v2 import run_v2
from .planner import plan_for, replan_for
from .reflector import T2_CODES, build_patches, enrich_t2_patches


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
    return codes


def latest_result(results: dict, tool: str) -> dict:
    """Pick the latest result for a tool, honoring human > round > repair > base."""
    best_key = None
    best_rank = None
    for index, key in enumerate((results or {}).keys()):
        if key == tool:
            tier = 0
        elif key == f"{tool}_repair":
            tier = 1
        elif key.startswith(f"{tool}_round"):
            tier = 2
        elif key.startswith(f"{tool}_human"):
            tier = 3
        else:
            continue
        rank = (tier, index)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_key = key
    if best_key is None:
        return {}
    return (results or {}).get(best_key) or {}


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
                 backend_name: str = "scripted", on_step=None):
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

    def _emit(self, stage: str, episode, ctx, **payload):
        if not self.on_step:
            return None
        event = {"stage": stage, "episode": episode, "ctx": ctx}
        event.update(payload)
        return self.on_step(event)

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
        return ctx

    def _recall(self, query):
        if self.memory is None:
            return []
        if not isinstance(self.memory, Memory):
            return self.memory.recall(query)
        # Repeated demo runs must not crowd curated hints out of the top three.
        hits = self.memory.recall(query, k=len(self.memory.records))
        hits.sort(key=lambda h: (-h["score"], bool(h.get("source"))))
        distinct = {}
        for hit in hits:
            distinct.setdefault(hit.get("patch") or hit["id"], hit)
            if len(distinct) == 3:
                break
        return list(distinct.values())

    def _rebuild(self, episode, patches, suffix, trace=None):
        """Stage a replacement protocol and its dependents in an isolated context."""
        ctx = self._task_context(episode, trace)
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

    def run(self, task_spec, scenario: str = None, t1_result=None):
        started = time.time()
        scenario = scenario or task_spec.scenario
        episode = new_episode(scenario)
        episode.task = task_spec.to_dict()
        ctx = TaskContext(data_dict=self.data_dict, out_dir=self.out_dir)
        episode.report["plan"] = plan_for(task_spec)
        episode.report["backend"] = self.backend_name
        failure_codes = set()
        fields_used = set()
        target_tools_used = set()
        applied_patches = []

        # T1 — reuse the retrieval the workspace already showed the user
        if t1_result is None:
            result = self.tools["T1"].run(
                {"disease": task_spec.disease, "treatments": task_spec.treatments, "top_k": 3}, ctx)
        else:
            result = t1_result
        episode.results["T1"] = result.to_dict()
        ctx.log("tool", "T1", "ok", f"{len(result.output.get('trials', []))} trials",
                result.meta.get("latency_ms", 0))
        self._emit("t1", episode, ctx, result=result)

        # T2
        result = self.tools["T2"].run({"task": episode.task}, ctx)
        protocol = result.output
        episode.results["T2"] = result.to_dict()
        ctx.log("tool", "T2", "ok", "protocol generated", result.meta.get("latency_ms", 0))
        self._emit("t2", episode, ctx, result=result)

        # structural gate before T3: a broken protocol is repaired (and recalled) here
        v0_protocol = run_v0({"protocol": protocol}, ctx.trace)
        protocol_patches = []
        if v0_protocol.status == "fail":
            failure_codes.update(_failure_codes({"V0": v0_protocol}))
            query = " ".join(f.message for f in v0_protocol.failures) + " " + " ".join(v0_protocol.codes)
            hits = self._recall(query)
            episode.memory = hits
            patches = build_patches({"V0": v0_protocol}, self.max_patches)
            protocol_patches = patches
            fields_used.update(field for p in patches for field in (p.get("fields") or []))
            if hits:
                ctx.log("memory", "memory", "hit",
                        f"recalled {len(hits)} episode(s): " + ", ".join(h["id"] for h in hits))
            if patches:
                ctx.extra["last_t2"] = protocol
                repaired = self.tools["T2"].run({"task": episode.task, "repair": patches}, ctx)
                episode.results["T2_repair"] = repaired.to_dict()
                protocol = repaired.output
                ctx.log("repair", "T2", "ok", ", ".join(p["rule"] for p in patches))
                target_tools_used.add("T2")
                applied_patches.extend(patches)
                v0_protocol = run_v0({"protocol": protocol}, ctx.trace)
        episode.report["protocol_gate"] = v0_protocol.status
        if "T2_repair" in episode.results:
            episode.report["t2_repair"] = {
                "fields_before": len(episode.results["T2"]["output"]),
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
        self._emit("t3", episode, ctx, result=result)

        prepared = build_dataset(bundle, self.data_dict)
        episode.report["dataset"] = self._dataset_summary(prepared)
        self._emit("data", episode, ctx, prepared=prepared)

        # T4 + bounded L1
        task = {"protocol": protocol, "t4_sql": None}
        result = self.tools["T4"].run({}, ctx)
        task["t4_sql"] = result.output["sql"]
        episode.results["T4"] = result.to_dict()
        ctx.log("tool", "T4", "ok", f"{len(result.output['sql'])} chars")
        self._emit("t4", episode, ctx, result=result)

        verdicts = self._verify(task, ctx, prepared, criteria)
        failure_codes.update(_failure_codes(verdicts))
        decision = self._emit("verify", episode, ctx, verdicts=verdicts)
        skip_repair = bool(decision and decision.get("skip_repair"))
        rounds = []
        signatures = set()
        tried_t4_codes = set()
        if skip_repair:
            rounds.append({"round": 1, "skipped": "operator skipped repair"})
        for round_no in range(1, self.max_rounds + 1):
            if skip_repair:
                break
            if all(v.status != "fail" for v in verdicts.values()):
                break
            patches = build_patches(verdicts, self.max_patches)
            if not patches:
                rounds.append({"round": round_no, "refused": "empty patch set"})
                break
            replan = replan_for(patches, protocol=protocol, tried_t4_codes=tried_t4_codes)
            code_key = tuple(sorted({p["code"] for p in patches}))
            signature = (replan["target_tool"], code_key)
            if signature in signatures:
                rounds.append({"round": round_no, "early_stop": list(code_key)})
                break
            signatures.add(signature)
            before = {key: value.status for key, value in verdicts.items()}
            if replan["target_tool"] == "T2":
                patches = enrich_t2_patches(
                    [p for p in patches if p["code"] in T2_CODES or p["code"] == "COHORT.NONEMPTY"],
                    self.data_dict, protocol)
                ctx.log("replan", "planner", "backtrack", f"T2: {replan['reason']}")
                query = " ".join(p["code"] + " " + p["message"] for p in patches)
                for hit in self._recall(query):
                    episode.memory.append(hit)
                    hint = str(hit.get("patch") or hit.get("note") or "")[:180]
                    ctx.log("memory", "T2", "hint", f"{hit['id']}: {hint}")
            target = replan["target_tool"]
            target_tools_used.add(target)
            applied_patches.extend(patches)
            fields_used.update(field for p in patches for field in (p.get("fields") or []))
            item = {"round": round_no, "before": before, "patches": patches, **replan}
            try:
                if target == "T2":
                    ctx, prepared, pending, sql = self._rebuild(
                        episode, patches, f"_round{round_no}", ctx.trace)
                    episode.results.update(pending)
                    episode.report["dataset"] = self._dataset_summary(prepared)
                    protocol = task["protocol"] = ctx.extra["protocol"]
                    criteria = ctx.criteria
                    tried_t4_codes.clear()
                else:
                    tried_t4_codes.update(p["code"] for p in patches)
                    result = self.tools["T4"].run({"repair": patches}, ctx)
                    sql = result.output["sql"]
                    episode.results[f"T4_round{round_no}"] = result.to_dict()
                    ctx.log("repair", "T4", "ok", ", ".join(p["rule"] for p in patches))
            except (ToolError, BackendError) as exc:
                ctx.log("repair", target, "fail", exc.code)
                failure_codes.add(exc.code)
                item.update(refused=exc.code, after=before)
                rounds.append(item)
                self._emit("round", episode, ctx, round=item, verdicts=verdicts)
                break
            task["t4_sql"] = sql
            verdicts = self._verify(task, ctx, prepared, criteria)
            failure_codes.update(_failure_codes(verdicts))
            item.update(after={key: value.status for key, value in verdicts.items()},
                        sql_preview=sql[:140])
            rounds.append(item)
            self._emit("round", episode, ctx, round=item, verdicts=verdicts)
        episode.l1_rounds = rounds
        self._emit("checked", episode, ctx, verdicts=verdicts,
                   counts=_counts(verdicts), rounds=rounds)

        # T5
        result = self.tools["T5"].run({"protocol": protocol}, ctx)
        episode.results["T5"] = result.to_dict()
        task["covariates"] = result.output.get("covariates")
        ctx.log("tool", "T5", "ok", f"{len(task['covariates'] or [])} covariates")
        self._emit("t5", episode, ctx, result=result)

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

        episode.report.update({
            "elapsed_s": round(time.time() - started, 2),
            "assertion_counts": counts,
            "tool_calls": len([e for e in ctx.trace if e["kind"] == "tool"]),
            "repairs": len([item for item in rounds if "patches" in item]),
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
        episode.report["episode_path"] = episode.save(self.out_dir)
        return episode, record

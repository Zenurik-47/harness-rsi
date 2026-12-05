"""Layer 3: Controller — executes the plan, runs verifiers, drives L1 repairs."""
from __future__ import annotations

import time

from ..contracts import TaskContext
from ..dataset import build as build_dataset
from ..episode import new_episode
from ..verifier.v0 import run_v0
from ..verifier.v1 import run_v1
from ..verifier.v2 import run_v2
from .planner import plan_for
from .reflector import build_patches


def _counts(verdicts: dict) -> dict:
    counts = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}
    for verdict in verdicts.values():
        for finding in verdict.findings:
            counts[finding.status] = counts.get(finding.status, 0) + 1
    return counts


class Controller:
    def __init__(self, tools: dict, dictionary, data_dict: dict, memory=None,
                 out_dir: str = ".tmp/out", max_rounds: int = 3, max_patches: int = 3,
                 backend_name: str = "scripted", on_step=None):
        self.tools = tools
        self.dictionary = dictionary
        self.data_dict = data_dict or {}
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

    # ------------------------------------------------------------------- run
    def run(self, task_spec, scenario: str = None, t1_result=None):
        started = time.time()
        scenario = scenario or task_spec.scenario
        episode = new_episode(scenario)
        episode.task = task_spec.to_dict()
        ctx = TaskContext(data_dict=self.data_dict, out_dir=self.out_dir)
        episode.report["plan"] = plan_for(task_spec)
        episode.report["backend"] = self.backend_name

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
            query = " ".join(f.message for f in v0_protocol.failures) + " " + " ".join(v0_protocol.codes)
            hits = self.memory.recall(query) if self.memory else []
            episode.memory = hits
            patches = build_patches({"V0": v0_protocol}, self.max_patches)
            protocol_patches = patches
            if hits:
                ctx.log("memory", "memory", "hit",
                        f"recalled {len(hits)} episode(s): " + ", ".join(h["id"] for h in hits))
            if patches:
                repaired = self.tools["T2"].run({"task": episode.task, "repair": patches}, ctx)
                episode.results["T2_repair"] = repaired.to_dict()
                protocol = repaired.output
                ctx.log("repair", "T2", "ok", ", ".join(p["rule"] for p in patches))
                v0_protocol = run_v0({"protocol": protocol}, ctx.trace)
        episode.report["protocol_gate"] = v0_protocol.status
        if "T2_repair" in episode.results:
            episode.report["t2_repair"] = {
                "fields_before": len(episode.results["T2"]["output"]),
                "fields_after": len(protocol),
                "patches": [p["rule"] for p in protocol_patches],
            }
        self._emit("gate", episode, ctx, verdict=v0_protocol)
        ctx.extra["protocol"] = protocol

        # T3
        result = self.tools["T3"].run({"protocol": protocol}, ctx)
        criteria = result.output["criteria"]
        bundle = result.output["bundle"]
        episode.results["T3"] = result.to_dict()
        ctx.log("tool", "T3", "ok", f"{len(bundle.get('variables', []))} variables")
        self._emit("t3", episode, ctx, result=result)

        prepared = build_dataset(bundle, self.data_dict)
        episode.report["dataset"] = {"rows": prepared["rows"], "expected": prepared["expected"],
                                     "columns": len(prepared["columns"])}
        self._emit("data", episode, ctx, prepared=prepared)

        # T4 + bounded L1
        task = {"protocol": protocol, "t4_sql": None}
        result = self.tools["T4"].run({}, ctx)
        task["t4_sql"] = result.output["sql"]
        episode.results["T4"] = result.to_dict()
        ctx.log("tool", "T4", "ok", f"{len(result.output['sql'])} chars")
        self._emit("t4", episode, ctx, result=result)

        verdicts = self._verify(task, ctx, prepared, criteria)
        decision = self._emit("verify", episode, ctx, verdicts=verdicts)
        skip_repair = bool(decision and decision.get("skip_repair"))
        rounds = []
        signatures = set()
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
            signature = tuple(sorted({p["code"] for p in patches}))
            if signature in signatures:
                rounds.append({"round": round_no, "early_stop": list(signature)})
                break
            signatures.add(signature)
            before = {key: value.status for key, value in verdicts.items()}
            result = self.tools["T4"].run({"repair": patches}, ctx)
            task["t4_sql"] = result.output["sql"]
            episode.results[f"T4_round{round_no}"] = result.to_dict()
            ctx.log("repair", "T4", "ok", ", ".join(p["rule"] for p in patches))
            verdicts = self._verify(task, ctx, prepared, criteria)
            rounds.append({
                "round": round_no,
                "before": before,
                "patches": patches,
                "after": {key: value.status for key, value in verdicts.items()},
                "sql_preview": task["t4_sql"][:140],
            })
            self._emit("round", episode, ctx, round=rounds[-1], verdicts=verdicts)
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

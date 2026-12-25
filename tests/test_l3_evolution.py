from __future__ import annotations

import copy
import json
import re
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch as mock_patch

from harness.backends.http import HttpBackend
from harness.contracts import ToolError
from harness.l3.proposer import build_failure_digest, propose_candidates

from harness.backends.base import Backend
from harness.l3.freeze import (FROZEN_FILES, compute_freeze_manifest,
                               verify_freeze_manifest)
from harness.l3.patch import (apply_patch_to_state, default_state,
                              validate_patch)
from harness.l3.runner import decide_promotion, run_l3, score_episode
from harness.l3.split import build_split_manifest

from .helpers import ROOT, fixture, protocol
from .registry import test


def _work() -> Path:
    (ROOT / ".tmp").mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))


@test
def l3_freeze_manifest_detects_tampering():
    manifest = compute_freeze_manifest(ROOT)
    assert "files" in manifest and "manifest_sha256" in manifest
    assert set(FROZEN_FILES) <= set(manifest["files"])
    assert all(len(value) == 64 for value in manifest["files"].values())
    ok, mismatched = verify_freeze_manifest(ROOT, manifest)
    assert ok and mismatched == [], mismatched

    work = _work()
    try:
        for rel in FROZEN_FILES:
            source = ROOT / rel
            target = work / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        temp_manifest = compute_freeze_manifest(work)
        ok, mismatched = verify_freeze_manifest(work, temp_manifest)
        assert ok and mismatched == []
        added = work / "knowledge" / "nested" / "new.json"
        added.parent.mkdir()
        added.write_text("{}", encoding="utf-8")
        ok, mismatched = verify_freeze_manifest(work, temp_manifest)
        assert not ok and "knowledge/nested/new.json" in mismatched
        temp_manifest = compute_freeze_manifest(work)
        tampered = "harness/verifier/v0.py"
        with open(work / tampered, "a", encoding="utf-8") as handle:
            handle.write("\n# tampered\n")
        ok, mismatched = verify_freeze_manifest(work, temp_manifest)
        assert not ok and tampered in mismatched, mismatched
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def l3_split_prioritises_oncology_and_is_disjoint():
    work = _work()
    try:
        src = work / "standard.jsonl"
        lines = []
        for index in range(8):
            output = {
                "question": f"Question {index} for breast cancer patients?",
                "treatments": [
                    {"group": "Arm A", "treatment": f"drug A{index}"},
                    {"group": "Arm B", "treatment": f"drug B{index}"},
                ],
                "eligibility": "Inclusion Criteria:\n* Breast cancer\nExclusion Criteria:\n* None",
            }
            lines.append(json.dumps({
                "input": f"Does drug A{index} improve survival in patients with breast cancer compared with drug B{index}?",
                "output": json.dumps(output),
            }))
        for index in range(4):
            output = {
                "question": f"Question {index} for migraine patients?",
                "treatments": [
                    {"group": "Arm A", "treatment": f"drug C{index}"},
                    {"group": "Arm B", "treatment": f"drug D{index}"},
                ],
                "eligibility": "Inclusion Criteria:\n* Migraine\nExclusion Criteria:\n* None",
            }
            lines.append(json.dumps({
                "input": f"Does drug C{index} reduce migraine attacks compared with drug D{index}?",
                "output": json.dumps(output),
            }))
        # Single-arm item must be excluded.
        lines.append(json.dumps({
            "input": "Single arm study of breast cancer drug",
            "output": json.dumps({
                "question": "Single arm?",
                "treatments": [{"group": "Arm A", "treatment": "drug E"}],
                "eligibility": "Inclusion Criteria:\n* Breast cancer",
            }),
        }))
        src.write_text("\n".join(lines), encoding="utf-8")
        out = work / "split.json"
        manifest = build_split_manifest(str(src), str(out), per_split=2, seed=42)
        assert manifest["version"] == "1.0"
        assert manifest["seed"] == 42 and manifest["per_split"] == 2
        assert manifest["manifest_sha256"]
        splits = manifest["splits"]
        assert set(splits) == {"selftest", "dev", "holdout"}
        source_indices = []
        questions = []
        for name, prefix in (("selftest", "l3_st_"),
                             ("dev", "l3_dev_"),
                             ("holdout", "l3_ho_")):
            tasks = splits[name]
            assert len(tasks) == 2, (name, len(tasks))
            for number, task in enumerate(tasks, start=1):
                assert task["task_id"] == f"{prefix}{number:02d}", task
                assert task["is_oncology"] is True, task
                assert task["disease"] and len(task["treatments"]) >= 2
                assert task["criteria"] == [] and task["exclude_nct_ids"] == []
                source_indices.append(task["source_index"])
                questions.append(task["question"])
        assert len(set(source_indices)) == len(source_indices) == 6
        assert len(set(questions)) == len(questions) == 6
        assert json.loads(out.read_text(encoding="utf-8")) == manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def l3_patch_validation_and_isolated_state_application():
    holdout = [{
        "task_id": "l3_ho_01",
        "disease": "metastatic breast cancer",
        "question": ("I need help analyzing whether drug alpha reduces tumor growth "
                     "in patients with metastatic breast cancer compared with "
                     "standard therapy."),
        "treatments": ["drug alpha", "standard therapy"],
    }]
    base_op = {
        "target": "prompt_slot",
        "path": "t4_sql.txt",
        "op": "append",
        "value": "Always quote leading-zero code values.",
        "failure_code": "CODE.VERSION_GUARD",
        "evidence": ["ep_001"],
    }

    ok, code, _detail = validate_patch(
        {"candidate_id": "bad_frozen", "ops": [dict(
            base_op, target="prompt_slot", path="harness/verifier/v0.py")]},
        holdout, valid_evidence_ids={"ep_001"})
    assert not ok and code == "REJECT.FROZEN_TOUCH", code

    ok, code, _detail = validate_patch(
        {"candidate_id": "bad_evidence", "ops": [dict(
            base_op, failure_code="", evidence=[])]},
        holdout, valid_evidence_ids={"ep_001"})
    assert not ok and code == "REJECT.NO_EVIDENCE", code

    ok, code, _detail = validate_patch(
        {"candidate_id": "bad_unbound", "ops": [dict(
            base_op, evidence=["ep_missing"])]},
        holdout, valid_evidence_ids={"ep_001"})
    assert not ok and code == "REJECT.NO_EVIDENCE", code

    leak_patch = {
        "candidate_id": "bad_leak",
        "rationale": "Tighten SQL output.",
        "ops": [dict(
            base_op,
            value="in patients with metastatic breast cancer compared with")],
    }
    ok, code, _detail = validate_patch(
        leak_patch, holdout, valid_evidence_ids={"ep_001"})
    assert not ok and code == "REJECT.LEAKAGE", code

    before_policy = (ROOT / "harness" / "prompts" / "routing_policy.json").read_bytes()
    before_syn = (ROOT / "harness" / "prompts" / "t3_synonyms.json").read_bytes()
    state = default_state()
    original = copy.deepcopy(state)
    valid = {
        "candidate_id": "gen1_cand1",
        "rationale": "Use concise SQL output.",
        "ops": [
            dict(base_op, value="Always quote leading-zero code values."),
            {
                "target": "routing_policy",
                "path": "cohorts_backtrack_round1",
                "op": "set",
                "value": True,
                "failure_code": "COHORT.NONEMPTY",
                "evidence": ["ep_001"],
            },
            {
                "target": "t3_synonyms",
                "path": "synonyms",
                "op": "append",
                "value": {"pattern": r"\bnsclc\b",
                          "expansion": "lung bronchus primary site"},
                "failure_code": "CODE.DOMAIN",
                "evidence": ["ep_001"],
            },
        ],
    }
    ok, code, detail = validate_patch(
        valid, holdout, valid_evidence_ids={"ep_001"})
    assert ok, (code, detail)
    child = apply_patch_to_state(state, valid)
    assert state == original, "parent state must not be mutated"
    assert "Always quote leading-zero" in child["prompt_slots"]["t4_sql.txt"]
    assert child["routing_policy"]["cohorts_backtrack_round1"] is True
    assert any(item["pattern"] == r"\bnsclc\b"
               for item in child["t3_synonyms"]["synonyms"])
    param_patch = {
        "candidate_id": "gen1_cand2",
        "rationale": "Reduce SQL repair budget.",
        "ops": [{
            "target": "param",
            "path": "budget_tokens",
            "op": "set",
            "value": 1200,
            "failure_code": "PARSE.SYNTAX",
            "evidence": ["ep_001"],
        }],
    }
    ok, code, detail = validate_patch(
        param_patch, holdout, valid_evidence_ids={"ep_001"})
    assert ok, (code, detail)
    child2 = apply_patch_to_state(state, param_patch)
    assert child2["params"]["budget_tokens"] == 1200
    # Out-of-bounds param is rejected.
    bad_param = {
        "candidate_id": "gen1_cand3",
        "rationale": "Too big.",
        "ops": [dict(param_patch["ops"][0], value=9999)],
    }
    ok, code, _detail = validate_patch(
        bad_param, holdout, valid_evidence_ids={"ep_001"})
    assert not ok and code == "REJECT.PARAM_BOUNDS", code
    assert (ROOT / "harness" / "prompts" / "routing_policy.json").read_bytes() == before_policy
    assert (ROOT / "harness" / "prompts" / "t3_synonyms.json").read_bytes() == before_syn


def _task(task_id: str, hard: int, tier: int = None, passes: int = None,
          zero: int = 0, repairs: int = 0, tokens: int = 0) -> dict:
    return {
        "task_id": task_id,
        "hard_pass": hard,
        "tier_score": hard if tier is None else tier,
        "pass_count": hard * 16 if passes is None else passes,
        "zero_repair": zero,
        "repairs": repairs,
        "total_tokens": tokens,
        "v0_crashes": 0,
    }


@test
def l3_promotion_selftest_holdout_and_dev_gates():
    selftest_ok = [_task("s1", 1, 3, 16, 1)]
    holdout_same = [_task("h1", 1, 3, 16, 1), _task("h2", 0, 1, 10)]
    dev_same = [_task("d1", 0, 0, 4)]

    dropped_selftest = decide_promotion(
        selftest_ok, [_task("s1", 0, 0, 4)],
        dev_same, [_task("d1", 1, 3, 16)],
        holdout_same, [_task("h1", 1, 3, 16), _task("h2", 1, 3, 16)])
    assert not dropped_selftest["promoted"]
    assert dropped_selftest["reject_code"] == "REJECT.SELFTEST"

    # Small holdout (<=10 tasks): n10=1 must be rejected even if n01=2.
    parent_hold = [_task("h1", 1, 3, 16), _task("h2", 0, 0, 4),
                   _task("h3", 0, 0, 4)]
    child_hold = [_task("h1", 0, 0, 4), _task("h2", 1, 3, 16),
                  _task("h3", 1, 3, 16)]
    holdout_reject = decide_promotion(
        selftest_ok, selftest_ok,
        dev_same, [_task("d1", 1, 3, 16)],
        parent_hold, child_hold)
    assert not holdout_reject["promoted"]
    assert holdout_reject["reject_code"] == "REJECT.HOLDOUT_REGRESSION"
    assert holdout_reject["metrics"]["n10_hold"] == 1
    assert holdout_reject["metrics"]["n01_hold"] == 2

    # Dev net hard gain with zero holdout regression promotes.
    net_hard = decide_promotion(
        selftest_ok, selftest_ok,
        [_task("d1", 0, 0, 4), _task("d2", 0, 0, 4)],
        [_task("d1", 1, 3, 16), _task("d2", 0, 0, 4)],
        holdout_same, holdout_same)
    assert net_hard["promoted"] and net_hard["decision"] == "PROMOTE", net_hard
    assert net_hard["metrics"]["net_hard_dev"] == 1

    # Tier gain with zero net hard gain promotes.
    tier_gain = decide_promotion(
        selftest_ok, selftest_ok,
        [_task("d1", 0, 0, 4)],
        [_task("d1", 0, 1, 8)],
        holdout_same, holdout_same)
    assert tier_gain["promoted"], tier_gain

    # +2 fixed pass count with zero net hard gain promotes.
    pass_gain = decide_promotion(
        selftest_ok, selftest_ok,
        [_task("d1", 0, 0, 5)],
        [_task("d1", 0, 0, 8)],
        holdout_same, holdout_same)
    assert pass_gain["promoted"], pass_gain

    # No gain rejects.
    no_gain = decide_promotion(
        selftest_ok, selftest_ok,
        dev_same, copy.deepcopy(dev_same),
        holdout_same, copy.deepcopy(holdout_same))
    assert not no_gain["promoted"]
    assert no_gain["reject_code"] == "REJECT.NO_GAIN"


@test
def l3_score_episode_fixed_denominator_and_tier_score():
    verdicts = {
        "V0": {"findings": [
            {"assertion": "SCHEMA.PROTOCOL", "status": "pass"},
            {"assertion": "FIELD.NO_EMPTY", "status": "pass"},
            {"assertion": "SCHEMA.COVARIATES", "status": "pass"},
            {"assertion": "DIALECT.NO_PROSE", "status": "pass"},
            {"assertion": "PARSE.SQL", "status": "pass"},
            {"assertion": "ORDER.T3_BEFORE_T4", "status": "pass"},
        ]},
        "V1": {"findings": [
            {"assertion": "VAR.IN_T3", "status": "pass"},
            {"assertion": "CODE.DOMAIN", "status": "pass"},
            {"assertion": "CODE.VERSION_GUARD", "status": "pass"},
            {"assertion": "CODE.SYNTAX", "status": "pass"},
            {"assertion": "COVERAGE.CRITERIA", "status": "pass"},
        ]},
        "V2": {"findings": [
            {"assertion": "EXEC.SUCCESS", "status": "pass"},
            {"assertion": "COHORT.NONEMPTY", "status": "pass"},
            {"assertion": "TIME.WINDOW", "status": "skip"},
            {"assertion": "FOLLOWUP.COVERAGE", "status": "pass"},
            {"assertion": "CRITERIA.CONSISTENT", "status": "pass"},
        ]},
    }
    score = score_episode({"id": "ep1", "task": {"task_id": "t1"},
                           "verdicts": verdicts,
                           "report": {"repairs": 0, "token_usage": {"total": 10}}})
    assert score["v0_pass"] and score["v1_pass"] and score["v2_pass"]
    assert score["hard_pass"] == 1
    assert score["tier_score"] == 3
    assert score["pass_count"] == 15, score["pass_count"]
    assert score["total_assertions"] == 16
    assert score["zero_repair"] == 1

    failed = copy.deepcopy(verdicts)
    failed["V1"]["findings"][1]["status"] = "fail"
    score2 = score_episode({"verdicts": failed, "report": {"repairs": 1}})
    assert score2["v0_pass"] and not score2["v1_pass"]
    assert score2["hard_pass"] == 0 and score2["tier_score"] == 1
    assert score2["zero_repair"] == 0


class _MockBackend(Backend):
    name = "mock"

    def __init__(self):
        self.protocol = json.loads(fixture("t2_ok.json"))
        self.sql_ok = fixture("t4_ok.sql")
        self.covariates = ["age", "sex", "tumor_size", "surgery_type",
                           "behavior_code"]

    def generate(self, tool: str, prompt: str, ctx=None, repair=None) -> dict:
        if tool == "T2":
            output = copy.deepcopy(self.protocol)
        elif tool == "T4":
            if "OPTIMIZED_MARKER" in (prompt or ""):
                output = {"sql": self.sql_ok}
            else:
                output = {"sql": "SELECT * FROM seer_base WHERE;"}
        elif tool == "T5":
            output = list(self.covariates)
        elif tool in ("PROPOSER", "SYNTH"):
            match = re.search(r'"episode_id"\s*:\s*"([^"]+)"', prompt or "")
            evidence = match.group(1) if match else ""
            candidate = {
                "candidate_id": "gen1_cand1",
                "rationale": "Tighten the SQL output.",
                "ops": [{
                    "target": "prompt_slot",
                    "path": "t4_sql.txt",
                    "op": "append",
                    "value": "OPTIMIZED_MARKER",
                    "failure_code": "PARSE.SYNTAX",
                    "evidence": [evidence],
                }],
            }
            second = copy.deepcopy(candidate)
            second["candidate_id"] = "gen1_cand2"
            output = json.dumps([candidate, second])
        else:
            output = None
        meta = {"model_version": "mock", "prompt_hash": "",
                "prompt_source": "mock", "tokens_in": 1, "tokens_out": 1,
                "latency_ms": 0, "cache_hit": False, "dict_version": "",
                "extra": {}}
        raw = output if isinstance(output, str) else json.dumps(output)
        return {"output": output, "raw": raw, "meta": meta}


@test
def l3_run_end_to_end_mock_archives_and_reports():
    work = _work()
    try:
        manifest_path = work / "split_manifest.json"
        task_base = {
            "scenario": "L3",
            "disease": "breast cancer",
            "treatments": ["mastectomy", "lumpectomy"],
            "question": "Which treatment improves survival for breast cancer?",
            "criteria": [],
            "exclude_nct_ids": [],
            "source_index": 0,
            "is_oncology": True,
        }
        tasks = {}
        for split_name, prefix in (("selftest", "l3_st"),
                                   ("dev", "l3_dev"),
                                   ("holdout", "l3_ho")):
            task = dict(task_base)
            task["task_id"] = f"{prefix}_01"
            task["source_index"] = len(tasks)
            task["question"] += " " + split_name
            tasks[split_name] = [task]
        manifest = {
            "version": "1.0",
            "source": "synthetic",
            "seed": 42,
            "per_split": 1,
            "splits": tasks,
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        config = {
            "dict": {"path": "knowledge/seer_vars.json", "budget_tokens": 1500},
            "verifier": {"max_l1_rounds": 1, "max_patches": 1,
                         "inject_episodic_hints": True},
        }
        try:
            run_l3(str(manifest_path), config=config,
                   out_dir=str(work / "forbidden"),
                   backend_name="scripted", allow_mock=False)
        except ValueError as exc:
            assert "scripted" in str(exc).lower()
        else:
            raise AssertionError("scripted backend must be rejected")

        archive = run_l3(
            str(manifest_path), config=config,
            out_dir=str(work / "out"), generations=1, candidates=2,
            backend_name="scripted", backend=_MockBackend(), allow_mock=True)
        out_dir = work / "out"
        assert (out_dir / "archive.json").exists()
        assert (out_dir / "evolution_report.md").exists()
        assert archive["candidate_count"] == 2, archive["candidate_count"]
        assert len(archive["archive"]) == 2
        assert archive["lineage"], "the first candidate should promote"
        assert archive["final_state"]["prompt_slots"]["t4_sql.txt"].count(
            "OPTIMIZED_MARKER") == 1
        serialized = json.loads((out_dir / "archive.json").read_text(encoding="utf-8"))
        assert serialized["candidate_count"] == 2
        assert serialized["freeze_manifest"]["manifest_sha256"]
        report = (out_dir / "evolution_report.md").read_text(encoding="utf-8")
        assert "L3 Cross-Generation Evolution Report" in report
        assert "gen1_cand1" in report

        # Fail one candidate task and verify that its sibling still runs.
        from harness.layers.controller import Controller
        original = Controller.run
        failed = []
        def run_once(controller, spec, **kwargs):
            if (not failed and spec.task_id == "l3_dev_01"
                    and controller.l3_prompt_slots.get("t4_sql.txt")):
                failed.append(True)
                raise ToolError("T1.SEARCH_FAILED")
            return original(controller, spec, **kwargs)

        with mock_patch.object(Controller, "run", run_once):
            retry = run_l3(manifest, config=config, out_dir=str(out_dir),
                           backend_name="scripted", backend=_MockBackend(), allow_mock=True)
        assert retry["episodes_dir"] != archive["episodes_dir"]
        assert [item["decision"] for item in retry["archive"]] == [
            "REJECT.EVALUATION", "PROMOTE"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def l3_strict_evidence_and_pairing():
    op = dict(target="prompt_slot", path="t4_sql.txt", op="append", value="guard",
              failure_code="X", evidence=["a"])
    for invalid in (["a", "b"], ["a", None], ["c"]):
        result = validate_patch({"ops": [dict(op, evidence=invalid)]}, [],
                                {"a": {"X"}, "c": {"Y"}})
        assert result[1] == "REJECT.NO_EVIDENCE"
    assert validate_patch({"ops": [dict(op, op=[])]}, [])[1] == "REJECT.SCHEMA"
    assert validate_patch({"ops": [op], "extra": "one two three four five"},
                          [{"criteria": ["one two three four five"]}])[1] == "REJECT.LEAKAGE"
    s, d, gain = [_task("s", 1)], [_task("d", 0)], [_task("d", 1)]
    h = [_task("h", 0, 2)]
    for bad in ([], h + h, [_task("other", 0, 2)], [_task("h", 0, 1)]):
        assert not decide_promotion(s, s, d, gain, h, bad)["promoted"]


@test
def l3_holdout_filter_and_http_proposer_routes():
    digest = build_failure_digest([
        {"id": "secret", "report": {"split": "holdout", "failure_codes": ["secret"]}},
        {"id": "visible", "report": {"split": "dev", "failure_codes": ["X"]}}])
    assert "secret" not in json.dumps(digest)
    for role in ("T4", "SYNTH"):
        http = HttpBackend("http://localhost", "default",
                           models={role: "remote"}, base_urls={role: "https://example.org"},
                           api_key_envs={role: "REMOTE_KEY"})
        with mock_patch.object(http, "generate", return_value={
                "output": 'Proposals: ' + chr(96)*3 + 'json {"patches":[{"ops":[]}]}'
                          + chr(96)*3}) as call:
            assert len(propose_candidates({}, digest, http)) == 1
            tool, prompt, _ = call.call_args.args
            assert "secret" not in prompt and "visible" in prompt
            assert http._model(tool) == "remote"
            assert http._base(tool) == "https://example.org"
            assert http._key_env(tool) == "REMOTE_KEY"


@test
def l3_seer_stratified_disjoint_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "seer.json"
        manifest = build_split_manifest(None, path, mode="seer-oncology")
        assert manifest == build_split_manifest(None, path, mode="seer-oncology")
        assert manifest == json.loads(path.read_text(encoding="utf8"))
        assert set(manifest["splits"]) == {"selftest", "dev", "holdout"}
        tasks = []
        for group in manifest["splits"].values():
            assert len(group) == 6
            assert {task["site"] for task in group} == {
                "Breast", "Non-Small Cell Lung Cancer", "Prostate", "Colorectal",
                "Pancreatic/Gastric", "Renal/Melanoma"}
            for task in group:
                assert task["is_oncology"] and len(set(task["treatments"])) == 2
                assert "survival at 24 months" in task["question"]
            tasks.extend(group)
        for key in ("task_id", "question", "source_index", "disease"):
            assert len({task[key] for task in tasks}) == 18
        assert len({frozenset(task["treatments"]) for task in tasks}) == 18


@test
def l3_standard_nonclinical_priority_filter():
    from harness.l3.split import _is_oncology
    for term in ("behavioral", "mobile app", "VR", "education", "survey",
                 "wrist-cyst", "iPad", "questionnaire"):
        assert not _is_oncology("breast cancer", {}, [term, "control"])
    assert _is_oncology("breast cancer", {}, ["surgery", "radiation"])


@test
def l3_proposer_rejection_feedback_across_generations():
    class RecordingProposer(_MockBackend):
        def __init__(self):
            super().__init__()
            self.prompts = []

        def generate(self, tool, prompt, ctx=None, repair=None):
            self.prompts.append(prompt)
            result = super().generate(tool, prompt, ctx, repair)
            patches = json.loads(result["output"])
            patches[0]["ops"][0]["path"] = "invalid.txt"
            patches[1]["ops"][0]["value"] = "ineffective change"
            return {"output": patches}

    proposer = RecordingProposer()
    with tempfile.TemporaryDirectory() as tmp:
        groups = {name: [{"task_id": name, "question": "breast cancer " + name,
                          "disease": "breast cancer", "treatments": ["surgery", "radiation"],
                          "scenario": "L3", "criteria": []}]
                  for name in ("selftest", "dev", "holdout")}
        result = run_l3({"splits": groups}, out_dir=tmp, generations=2, candidates=2,
                        backend_name="scripted", allow_mock=True, backend=_MockBackend(),
                        proposer_backend=proposer)
    first, second = proposer.prompts
    header = "Prior rejected candidates (DO NOT repeat these mistakes):"
    assert header not in first and header in second
    assert "ONLY julianday() and date()" in first and "1–2 atomic ops" in first
    history, _ = json.JSONDecoder().raw_decode(second.split(header)[1].lstrip())
    assert len(history) == 2
    for entry, recorded in zip(history, result["archive"]):
        for key in ("generation", "candidate_id", "decision", "detail"):
            assert entry[key] == recorded[key]
        assert entry["ops_summary"] and entry["decision"].startswith("REJECT.")

import contextlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from harness.backends.http import HttpBackend
from harness.backends.replay import ReplayBackend
from harness.compare import render_modes, run_modes
from harness.contracts import TaskContext, Verdict
from harness.demo import build_controller, run_task
from harness.dict.index import DictIndex, _render_variable, build_bundle
from harness.dict.model import Variable, load_dictionary
from harness.dict.normalize import load_overrides
from harness.layers.controller import Controller, latest_result
from harness.layers.reflector import ORDER, RULES, build_patches
from harness.layers.task_spec import TaskSpec
from harness.memory import Memory
from harness.sqlparse import parse_sql
from harness.studio import Studio
from harness.tools import (CodeMapper, CovariateExtractor, ProtocolGenerator,
                           SqlGenerator, TrialSearch, parse_criteria)
from harness.verifier.v0 import run_v0
from harness.verifier.v1 import run_v1

from .helpers import ROOT, bundle, dictionary, fixture, protocol, task
from .registry import test


def _work() -> Path:
    return Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))


class _FakeResponse:
    def __init__(self, content="ok", model="fake-model"):
        self.body = {
            "model": model,
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


@test
def m2b_memory_hybrid_recall_filters_and_source_priority():
    work = _work()
    try:
        path = work / "memory.jsonl"
        memory = Memory(path=str(path), seed=str(path))
        for record in [
            {"id": "a_auto", "source": "auto", "failure_codes": ["CODE.DOMAIN"],
             "patch": "dictionary sex alpha", "outcome": "fixed", "note": "sex code"},
            {"id": "s_seed", "failure_codes": ["CODE.DOMAIN"],
             "patch": "dictionary sex beta", "outcome": "fixed", "note": "sex code"},
            {"id": "h_human", "source": "human", "failure_codes": ["CODE.DOMAIN"],
             "patch": "dictionary sex gamma", "outcome": "fixed", "note": "sex code"},
            {"id": "p_partial", "source": "human", "failure_codes": ["PARTIAL.ONLY"],
             "patch": "dictionary sex delta", "outcome": "partial", "note": "sex code"},
            {"id": "legacy_seed", "failure_codes": ["OTHER.CODE"],
             "patch": "legacy fix", "note": "legacy record"},
            {"id": "zh_ellipsis", "failure_codes": ["PARSE.ELLIPSIS"],
             "patch": "把省略号展开为完整码值列表", "outcome": "fixed",
             "note": "过程式伪代码里的省略号不能直接搬进 SQL"},
        ]:
            memory.remember(record)
        hits = memory.recall("dictionary sex", k=3, failure_codes=["CODE.DOMAIN"])
        assert [hit["id"] for hit in hits] == ["h_human", "s_seed", "a_auto"], hits
        assert hits[0]["score"] == 7, hits[0]
        assert memory.recall("delta", k=3, failure_codes=["PARTIAL.ONLY"]) == []
        relaxed = memory.recall("delta", k=3, failure_codes=["PARTIAL.ONLY"], only_fixed=False)
        assert [hit["id"] for hit in relaxed][:1] == ["p_partial"], relaxed
        legacy = memory.recall("legacy", k=3)
        assert legacy and legacy[0]["id"] == "legacy_seed", legacy
        zh_hits = memory.recall("省略号 展开 码值", k=3)
        assert zh_hits and zh_hits[0]["id"] == "zh_ellipsis", zh_hits
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_http_repair_feedback_injects_episodic_hints_only_when_enabled():
    configs = [
        (True, json.dumps(protocol())),
        (False, json.dumps(protocol())),
    ]
    sqls = [fixture("t4_bad0.sql"), fixture("t4_fixed1.sql"), fixture("t4_ok.sql")]
    covariates = ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]
    task_spec = TaskSpec.from_dict(task())
    for enabled, _ in configs:
        work = _work()
        try:
            controller = build_controller(
                task_spec, out_dir=str(work / "out"),
                config={"verifier": {"inject_episodic_hints": enabled}},
                backend_name="http",
            )
            contents = [json.dumps(protocol())] + sqls + [json.dumps(covariates)]
            prompts = []

            def fake_urlopen(request, timeout=None):
                payload = json.loads(request.data.decode("utf-8"))
                prompts.append(payload["messages"][1]["content"])
                content = contents[min(len(prompts) - 1, len(contents) - 1)]
                return _FakeResponse(content)

            with mock.patch("urllib.request.urlopen", fake_urlopen):
                episode = controller.run(task_spec)
            assert episode.report["assertion_counts"]["fail"] == 0
            repair_prompts = [text for text in prompts
                              if "=== REPAIR REQUIRED ===" in text]
            assert repair_prompts, prompts
            marker = "Historical verified fixes (reference only):"
            if enabled:
                assert any(marker in text for text in repair_prompts), repair_prompts
            else:
                assert all(marker not in text for text in repair_prompts), repair_prompts
        finally:
            shutil.rmtree(work, ignore_errors=True)


@test
def m2b_reflector_covers_new_codes_evidence_and_unknown_fallback():
    assert all(code in ORDER for code in RULES), set(RULES) - set(ORDER)
    base = fixture("t4_ok.sql")

    cast_verdict = run_v0({"t4_sql": base.replace(
        "Age_at_diagnosis >= 40",
        "CAST(Age_at_diagnosis AS INTEGER) >= 40", 1)})
    cast_patches = build_patches({"V0": cast_verdict})
    assert any(p["rule"] == "R13" and p["code"] == "PARSE.FUNC_NOT_ALLOWED"
               for p in cast_patches), cast_patches

    empty_verdict = run_v0({"t4_sql": ""})
    empty_patches = build_patches({"V0": empty_verdict})
    assert any(p["rule"] == "R14" and p["code"] == "PARSE.SYNTAX"
               for p in empty_patches), empty_patches

    chain_sql = base.replace("  SELECT * FROM inc_1\n",
                             "  SELECT * FROM seer_base\n", 1)
    chain_verdict = run_v0({"t4_sql": chain_sql})
    chain_patches = build_patches({"V0": chain_verdict})
    assert any(p["rule"] == "R15" and p["code"] == "PARSE.CTE_CHAIN"
               for p in chain_patches), chain_patches

    over = Verdict("V2")
    over.add("COHORT.NONEMPTY", "fail", "too many rows",
             code="COHORT.OVERINCLUSIVE", count=200, rows=200)
    over_patches = build_patches({"V2": over})
    assert over_patches and over_patches[0]["rule"] == "R9", over_patches
    assert over_patches[0]["code"] == "COHORT.OVERINCLUSIVE"

    cov_verdict = run_v0({"covariates": []})
    cov_patches = build_patches({"V0": cov_verdict})
    cov_patch = [p for p in cov_patches if p["code"] == "SCHEMA.COVARIATES"]
    assert cov_patch and cov_patch[0]["rule"] == "R17", cov_patches
    assert cov_patch[0]["target_tool"] == "T5", cov_patch[0]

    unknown = Verdict("V0")
    unknown.add("CUSTOM.ASSERTION", "fail", "boom", code="CUSTOM.UNKNOWN.CODE")
    unknown_patches = build_patches({"V0": unknown})
    assert len(unknown_patches) == 1 and unknown_patches[0]["rule"] == "R0", unknown_patches

    domain_sql = base.replace("WHERE Sex = '2'", "WHERE Sex = '3'", 1)
    v1 = run_v1({"t4_sql": domain_sql}, bundle(), task()["criteria"], dictionary())
    domain_patch = [p for p in build_patches({"V1": v1})
                    if p["code"] == "CODE.DOMAIN"][0]
    assert "Sex='3'@L4" in domain_patch["message"], domain_patch["message"]

    missing_sql = base.replace("  -- @criterion: EXC-2\n", "")
    v1_missing = run_v1({"t4_sql": missing_sql}, bundle(),
                        task()["criteria"], dictionary())
    coverage_patch = [p for p in build_patches({"V1": v1_missing})
                      if p["code"] == "COVERAGE.CRITERIA"][0]
    assert "missing:" in coverage_patch["message"], coverage_patch["message"]


@test
def m2b_best_so_far_retains_round_one_and_delivers_better_sql():
    work = _work()
    try:
        base = fixture("t4_ok.sql")
        initial_sql = base.replace(
            "WHERE Sex = '2'", "WHERE Sex = '2' OR Sex = '3'", 1
        ).replace(
            "WHERE Age_at_diagnosis >= 40",
            "WHERE Age_at_diagnosis >= 40 OR Sex = ' 2'", 1)
        round1_sql = base.replace(
            "WHERE Sex = '2'", "WHERE Sex = '2' OR Sex = '3'", 1)
        round2_sql = initial_sql.replace(
            "SELECT * FROM exc_2;", "SELECT * FROM exc_2 WHERE Sex = '2';")
        sequences = {
            "T2": [{"output": protocol()}],
            "T4": [
                {"output": {"sql": initial_sql}, "variant": "round-0"},
                {"output": {"sql": round1_sql}, "variant": "round-1-best"},
                {"output": {"sql": round2_sql}, "variant": "round-2-degraded"},
            ],
            "T5": [{"output": ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]}],
        }
        task_spec = TaskSpec.from_dict(task())
        episode = run_task(
            task_spec, sequences, {"verifier": {"max_l1_rounds": 2}},
            out_dir=str(work / "out"), scenario="BEST")
        assert len(episode.l1_rounds) == 2, episode.l1_rounds
        assert episode.report["best_round"] == 1, episode.report
        assert episode.results["T4_round2"]["output"]["sql"] == round2_sql.strip()
        assert episode.results["T4_best"]["output"]["sql"] == round1_sql.strip()
        assert latest_result(episode.results, "T4")["output"]["sql"] == round1_sql.strip()
        assert episode.verdicts["V0"]["status"] == "pass", episode.verdicts
        assert episode.verdicts["V1"]["status"] == "fail", episode.verdicts
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_progress_aware_early_stop_tracks_shrinking_violations():
    work = _work()
    try:
        base = fixture("t4_ok.sql")
        sql0 = base.replace(
            "WHERE Sex = '2'", "WHERE Sex = '2' OR Sex = '3'", 1
        ).replace(
            "WHERE Age_at_diagnosis >= 40",
            "WHERE Age_at_diagnosis >= 40 OR Behavior_code_ICD_O_3 = '9'", 1)
        sql1 = base.replace(
            "WHERE Sex = '2'", "WHERE Sex = '2' OR Sex = '3'", 1)
        sequences = {
            "T2": [{"output": protocol()}],
            "T4": [
                {"output": {"sql": sql0}, "variant": "two-violations"},
                {"output": {"sql": sql1}, "variant": "one-violation"},
                {"output": {"sql": base}, "variant": "fixed"},
            ],
            "T5": [{"output": ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]}],
        }
        task_spec = TaskSpec.from_dict(task())
        episode = run_task(task_spec, sequences, {}, out_dir=str(work / "out"),
                           scenario="PROGRESS")
        assert len(episode.l1_rounds) == 2, episode.l1_rounds
        assert all("early_stop" not in item for item in episode.l1_rounds), episode.l1_rounds
        assert all(v["status"] == "pass" for v in episode.verdicts.values()), episode.verdicts
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_tool_hygiene_parsing_budget_and_path_cache():
    eligibility = (
        "Inclusion Criteria:\n"
        "1. Female patients (Sex = 2).\n"
        "\u2022 Age 40 years or older.\n"
        "None specified\n"
        "Exclusion Criteria:\n"
        "- None specified.\n"
        "\u2022 N/A\n"
        "- Non-malignant behavior (Behavior code not 3).\n"
        "2) Unknown extent of disease (EOD extent 99).\n"
    )
    criteria = parse_criteria(eligibility)
    assert [item["id"] for item in criteria] == ["INC-1", "INC-2", "EXC-1", "EXC-2"], criteria
    assert criteria[0]["text"].startswith("Female"), criteria
    assert criteria[2]["text"].startswith("Non-malignant"), criteria

    work = _work()
    try:
        p1 = work / "overrides_one.json"
        p2 = work / "overrides_two.json"
        p1.write_text(json.dumps({"Age_at_diagnosis": {"label": "Age one"}}), encoding="utf-8")
        p2.write_text(json.dumps({"Age_at_diagnosis": {"label": "Age two"}}), encoding="utf-8")
        first = load_overrides(str(p1))
        second = load_overrides(str(p2))
        assert first["Age_at_diagnosis"]["label"] == "Age one"
        assert second["Age_at_diagnosis"]["label"] == "Age two"
        assert load_overrides(str(p1)) is first
    finally:
        shutil.rmtree(work, ignore_errors=True)

    def make_var(name, label, aliases, description):
        return Variable(name=name, sql_name=name, label=label, aliases=aliases,
                        dtype="text", description=description,
                        domain={"type": "unknown", "values": [], "ranges": []})

    variables = [
        make_var("Sex", "Sex variable", ["female"], "patient female sex field " * 8),
        make_var("Sex_Detail", "Sex detail", ["female"], "female sex detail " * 8),
        make_var("Tumor_Size", "Tumor size", ["size"], "tumor size measurement " * 8),
        make_var("Tumor_Detail", "Tumor detail", ["size"], "tumor size detail " * 8),
    ]
    criteria2 = [
        {"id": "INC-1", "type": "inclusion", "text": "female sex"},
        {"id": "INC-2", "type": "inclusion", "text": "tumor size"},
    ]
    index = DictIndex(variables)
    top_names = [index.search(item["text"], k=1)[0]["variable"].sql_name
                 for item in criteria2]
    blocks = {var.sql_name: _render_variable(var) for var in variables}
    budget = sum(max(1, len(blocks[name]) // 4) for name in top_names)
    selected = build_bundle(criteria2, variables, budget_tokens=budget, per_criterion=3)
    selected_names = {item["sql_name"] for item in selected["variables"]}
    assert set(top_names) <= selected_names, (top_names, selected_names)
    assert len(selected["variables"]) == 2, selected_names


@test
def m2b_http_temperature_zero_disk_cache_hits_without_second_call():
    work = _work()
    try:
        backend = HttpBackend("http://127.0.0.1:8000/v1", "cache-model",
                              cache_dir=str(work))
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(request)
            return _FakeResponse(content='{"ok": true}')

        with mock.patch("harness.backends.http.urllib.request.urlopen", fake_urlopen):
            first = backend.generate("T2", "same prompt")
            second = backend.generate("T2", "same prompt")
            third = backend.generate("T2", "different prompt")
        assert first["meta"]["cache_hit"] is False
        assert second["meta"]["cache_hit"] is True
        assert second["meta"]["latency_ms"] == 0
        assert first["output"] == second["output"] == '{"ok": true}'
        assert len(calls) == 2, len(calls)
        assert third["meta"]["cache_hit"] is False
        assert len(list(work.glob("*.json"))) == 2
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_replay_multiround_and_token_usage_ledger():
    replay = ReplayBackend({
        "T4": {"output": {"sql": "base"},
               "meta": {"tokens_in": 1, "tokens_out": 2}},
        "T4_round1": {"output": {"sql": "r1"},
                      "meta": {"tokens_in": 3, "tokens_out": 4}},
        "T4_round2": {"output": {"sql": "r2"},
                      "meta": {"tokens_in": 5, "tokens_out": 6}},
    })
    outputs = [replay.generate("T4", "prompt") for _ in range(4)]
    assert [item["output"]["sql"] for item in outputs] == ["base", "r1", "r2", "r2"]
    assert all(item["meta"]["prompt_source"] == "replay" for item in outputs)

    work = _work()
    try:
        dictionary_obj = load_dictionary(str(ROOT / "knowledge" / "seer_vars.json"))
        data_dict = json.loads((ROOT / "knowledge" / "data_dict.json").read_text(encoding="utf-8"))
        protocol_data = json.loads((ROOT / "fixtures" / "t2_ok.json").read_text(encoding="utf-8"))
        sql_ok = fixture("t4_ok.sql")
        task_spec = TaskSpec.from_dict(task())
        backend = ReplayBackend({
            "T2": {"output": protocol_data, "raw": "", "meta": {
                "model_version": "replay-t2", "prompt_hash": "", "prompt_source": "replay",
                "tokens_in": 10, "tokens_out": 5, "latency_ms": 1,
                "cache_hit": False, "dict_version": "", "extra": {}}},
            "T4": {"output": {"sql": sql_ok}, "raw": "", "meta": {
                "model_version": "replay-t4", "prompt_hash": "", "prompt_source": "replay",
                "tokens_in": 20, "tokens_out": 7, "latency_ms": 1,
                "cache_hit": True, "dict_version": "", "extra": {}}},
            "T5": {"output": ["age", "sex"], "raw": "", "meta": {
                "model_version": "replay-t5", "prompt_hash": "", "prompt_source": "replay",
                "tokens_in": 3, "tokens_out": 2, "latency_ms": 1,
                "cache_hit": False, "dict_version": "", "extra": {}}},
        })
        tools = {
            "T1": TrialSearch(str(ROOT / "knowledge" / "trials.json")),
            "T2": ProtocolGenerator(backend),
            "T3": CodeMapper(dictionary_obj),
            "T4": SqlGenerator(backend),
            "T5": CovariateExtractor(backend),
        }
        controller = Controller(tools, dictionary_obj, data_dict,
                                out_dir=str(work / "out"), max_rounds=0,
                                max_patches=3, backend_name="replay")
        episode = controller.run(task_spec, scenario="REPLAY")
        assert episode.report["assertion_counts"]["fail"] == 0
        usage = episode.report["token_usage"]
        entries = [value for value in episode.results.values() if isinstance(value, dict)]
        expected_in = sum(int((entry.get("meta") or {}).get("tokens_in") or 0)
                          for entry in entries)
        expected_out = sum(int((entry.get("meta") or {}).get("tokens_out") or 0)
                           for entry in entries)
        expected_bill = sum(
            int((entry.get("meta") or {}).get("tokens_in") or 0)
            + int((entry.get("meta") or {}).get("tokens_out") or 0)
            for entry in entries if not (entry.get("meta") or {}).get("cache_hit"))
        expected_hits = sum(1 for entry in entries
                            if (entry.get("meta") or {}).get("cache_hit"))
        assert usage == {
            "tokens_in": expected_in,
            "tokens_out": expected_out,
            "total": expected_in + expected_out,
            "billable_total": expected_bill,
            "cache_hits": expected_hits,
        }, usage
        assert usage["cache_hits"] >= 1, usage
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_studio_step_review_preview_confirm_and_undo_rollback():
    work = _work()
    config = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    answers = [
        "breast cancer", "1a,1b,4a", "",
        "", "", "fix sql", "", "undo", "",
    ]
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        if not answers:
            raise AssertionError("unexpected prompt: " + prompt)
        return answers.pop(0)

    try:
        studio = Studio(config, str(work / "out"), str(work / "deliveries"),
                        "scripted", False, ask=ask, step_review=True)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = studio.run()
        text = buffer.getvalue()
        assert code == 0, text
        assert any(p.startswith("Review T2?") for p in prompts), prompts
        assert any(p.startswith("Apply edit to T4?") for p in prompts), prompts
        assert "Intent for T4:" in text, text
        assert "Rolled back T4" in text, text
        episode = studio.episode
        assert episode is not None
        assert "T4_human_1" not in episode.results, episode.results.keys()
        assert any(item.get("source") == "human" and item.get("target_tool") == "T4"
                   for item in episode.report.get("human_revisions", [])), episode.report
        deliveries = [path for path in (work / "deliveries").iterdir() if path.is_dir()]
        assert len(deliveries) == 1
        sql = (deliveries[0] / "cohort.sql").read_text(encoding="utf-8")
        assert "-- @criterion: EXC-1" not in sql
        assert episode.report["assertion_counts"]["fail"] > 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def m2b_compare_modes_b0_b1_b2_b3_run_cleanly():
    work = _work()
    try:
        results = run_modes({}, str(work / "out"), backend_name="scripted",
                            modes=["B0", "B1", "B2", "B3"])
        assert set(results) == {"B0", "B1", "B2", "B3"}
        for mode in ("B0", "B1", "B2", "B3"):
            episode = results[mode]
            assert episode.id.startswith(f"ep_{mode}_"), episode.id
            assert Path(episode.report["episode_path"]).exists()
        assert results["B0"].report["assertion_counts"]["fail"] > 0
        assert results["B1"].report["assertion_counts"]["fail"] > 0
        assert results["B2"].report["assertion_counts"]["fail"] == 0, results["B2"].report
        assert results["B2"].report["repairs"] == 0
        assert (results["B2"].results["T4_best"]["output"]["sql"]
                == fixture("t4_ok.sql").strip())
        assert results["B3"].report["assertion_counts"]["fail"] == 0
        assert results["B3"].report["repairs"] > 0
        text = render_modes(results)
        for mode in ("B0", "B1", "B2", "B3"):
            assert mode in text, text
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            from harness.cli import main
            status = main(["compare", "--modes", "B0,B1,B2,B3",
                           "--out", str(work / "cli_out")])
        cli_text = buffer.getvalue()
        assert status == 0, (status, cli_text)
        for mode in ("B0", "B1", "B2", "B3"):
            assert mode in cli_text, cli_text
    finally:
        shutil.rmtree(work, ignore_errors=True)

import contextlib
import copy
import io
import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from harness.demo import build_controller, run_task
from harness.layers.planner import (_has_inverted_eligibility, plan_for,
                                    replan_for)
from harness.layers.task_spec import TaskSpec
from harness.studio import Studio

from .registry import test

ROOT = Path(__file__).resolve().parents[1]


class _Task:
    disease = "breast cancer"


def _inverted_protocol(ok: dict) -> dict:
    bad = json.loads(json.dumps(ok))
    bad["primary_outcomes"][0]["timeFrame"] = "5 years"
    bad["secondary_outcomes"][0]["timeFrame"] = "5 years"
    bad["eligibility"] = (
        "* Inclusion Criteria:\n"
        "* Female patients (Sex = 2).\n"
        "* Age 40 years or older at diagnosis.\n"
        "* Tumor size between 10 and 50 mm.\n"
        "* Breast-conserving surgery of the primary site.\n"
        "* Treatment started within 6 months of diagnosis.\n"
        "* Non-malignant behavior (Behavior code not 3).\n"
        "* Unknown extent of disease (EOD extent 99).\n"
        "* Exclusion Criteria:\n"
        "* None specified"
    )
    return bad


def _protocol() -> dict:
    return json.loads((ROOT / "fixtures" / "t2_ok.json").read_text(encoding="utf-8"))


def _studio_config() -> dict:
    return json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))


@test
def planner_replan_routes_followup_and_inverted_polarity_to_t2():
    followup = replan_for([{"code": "FOLLOWUP.COVERAGE"}], protocol=_protocol())
    assert followup["target_tool"] == "T2", followup
    assert followup["rerun_steps"] == ["T2", "T3", "data", "T4"], followup
    assert followup["reason"], followup

    inverted_protocol = _inverted_protocol(_protocol())
    assert _has_inverted_eligibility(inverted_protocol)
    inverted = replan_for([{"code": "COHORT.NONEMPTY"}], protocol=inverted_protocol)
    assert inverted["target_tool"] == "T2", inverted
    assert inverted["rerun_steps"] == ["T2", "T3", "data", "T4"], inverted

    normal = replan_for([{"code": "COHORT.NONEMPTY"}], protocol=_protocol())
    assert normal["target_tool"] == "T4", normal
    assert normal["rerun_steps"] == ["T4"], normal

    repeated = replan_for([{"code": "COHORT.NONEMPTY"}], protocol=_protocol(),
                          tried_t4_codes={"COHORT.NONEMPTY"})
    assert repeated["target_tool"] == "T2", repeated

    sql_only = replan_for([{"code": "PARSE.ELLIPSIS"}], protocol=_protocol())
    assert sql_only["target_tool"] == "T4", sql_only
    assert sql_only["rerun_steps"] == ["T4"], sql_only

    full_plan = plan_for(_Task())
    assert [item["tool"] for item in full_plan] == ["T1", "T2", "T3", "T4", "T5"]
    assert [item["step"] for item in full_plan] == [1, 2, 3, 4, 5]
    skip_plan = plan_for(_Task(), skip_t1=True)
    assert [item["tool"] for item in skip_plan] == ["T2", "T3", "T4", "T5"]
    assert [item["step"] for item in skip_plan] == [1, 2, 3, 4]


@test
def controller_backtracks_to_t2_and_persists_episodic_memory():
    seed_path = ROOT / "knowledge" / "memory" / "episodes.jsonl"
    seed_before = seed_path.read_bytes()
    work = Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))
    try:
        task = TaskSpec.from_dict(json.loads(
            (ROOT / "fixtures" / "task_s1.json").read_text(encoding="utf-8")))
        ok_protocol = _protocol()
        bad_protocol = _inverted_protocol(ok_protocol)
        sql_ok = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
        covariates = ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]
        sequences = {
            "T2": [
                {"output": bad_protocol, "variant": "five-year-inverted"},
                {"output": ok_protocol, "variant": "repaired"},
            ],
            "T4": [
                {"output": {"sql": sql_ok}, "variant": "initial"},
                {"output": {"sql": sql_ok}, "variant": "after-backtrack"},
            ],
            "T5": [{"output": covariates}],
        }
        out_dir = work / "out"
        episode = run_task(task, sequences, {}, out_dir=str(out_dir),
                           dictionary=None, data_dict=None, scenario="S3")
        assert all(v["status"] == "pass" for v in episode.verdicts.values()), episode.verdicts
        assert episode.report["assertion_counts"]["fail"] == 0, episode.report
        assert episode.report.get("memory_written") is True, episode.report
        first = episode.l1_rounds[0]
        assert first["target_tool"] == "T2", first
        assert first["rerun_steps"] == ["T2", "T3", "data", "T4"], first
        assert "T2_round1" in episode.results, episode.results.keys()
        assert "T3_round1" in episode.results, episode.results.keys()

        memory_path = out_dir / "episodes_memory.jsonl"
        assert memory_path.exists()
        records = [json.loads(line) for line in
                   memory_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == 1, records
        record = records[0]
        assert record["source"] == "auto", record
        assert record["outcome"] == "fixed", record
        assert "T2" in record["target_tools"], record
        assert "FOLLOWUP.COVERAGE" in record["failure_codes"], record
        assert record["id"] == episode.id, record
        assert seed_path.read_bytes() == seed_before
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def studio_human_revision_reruns_incrementally_and_remembers():
    work = Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))
    answers = [
        "breast cancer",
        "1a,1b,4a",
        "",
        "change primary outcome timeFrame to 24 months",
        "revise SQL",
        "",
    ]

    def ask(prompt):
        if not answers:
            raise AssertionError("unexpected prompt: " + prompt)
        return answers.pop(0)

    def fake_sequences(design, protocol):
        revised = copy.deepcopy(protocol)
        revised["question"] = protocol["question"] + " (human revised)"
        revised["primary_outcomes"][0]["timeFrame"] = "24 months"
        sql = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
        sql = sql.replace("Age_at_diagnosis >= 40",
                          f"Age_at_diagnosis >= {design['age_floor']}")
        covariates = ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]
        return {
            "T2": [
                {"output": _inverted_protocol(protocol)},
                {"output": protocol, "variant": "backtrack"},
                {"output": revised, "variant": "human-revised"},
            ],
            "T4": [{"output": {"sql": sql}} for _ in range(3)] + [
                {"output": {"sql": sql.replace(" >= 40", " >=  40")}}],
            "T5": [{"output": ["age"]}, {"output": covariates}],
        }

    try:
        studio = Studio(
            _studio_config(), str(work / "out"), str(work / "deliveries"),
            "scripted", False, ask=ask,
        )
        buffer = io.StringIO()
        with mock.patch("harness.studio.build_sequences", fake_sequences), \
                contextlib.redirect_stdout(buffer):
            code = studio.run()
        assert code == 0, buffer.getvalue()
        episode = studio.episode
        assert episode is not None
        assert "T2_human_1" in episode.results, episode.results.keys()
        assert "T3_human_1" in episode.results, episode.results.keys()
        assert "T4_human_1" in episode.results, episode.results.keys()
        assert "T5_human_1" in episode.results, episode.results.keys()
        assert episode.results["T2_human_1"]["output"]["question"].endswith("(human revised)")
        assert episode.report["assertion_counts"]["fail"] == 0, episode.report
        assert "T2_round1" in episode.results
        assert len(episode.report.get("human_revisions", [])) == 2
        revision = episode.report["human_revisions"][0]
        assert revision["source"] == "human", revision
        assert revision["target_tool"] == "T2", revision
        assert revision["instruction"] == "change primary outcome timeFrame to 24 months"

        memory_path = work / "out" / "episodes_memory.jsonl"
        assert memory_path.exists()
        records = [json.loads(line) for line in
                   memory_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        human = [item for item in records if item.get("source") == "human"]
        assert len(human) == 2, records
        assert human[0]["instruction"] == "change primary outcome timeFrame to 24 months"

        deliveries = [item for item in (work / "deliveries").iterdir() if item.is_dir()]
        assert len(deliveries) == 1, deliveries
        protocol = json.loads((deliveries[0] / "protocol.json").read_text(encoding="utf-8"))
        assert protocol["question"].endswith("(human revised)"), protocol
        plan = json.loads((deliveries[0] / "analysis_plan.json").read_text(encoding="utf-8"))
        assert plan["question"] == protocol["question"]
        assert plan["covariates"] == episode.results["T5_human_1"]["output"]["covariates"]
        delivered = (deliveries[0] / "cohort.sql").read_text(encoding="utf-8")
        assert delivered == episode.results["T4_human_2"]["output"]["sql"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _http_reply(content):
    if not isinstance(content, str):
        content = json.dumps(content)
    body = {"choices": [{"message": {"content": content}}]}
    return io.BytesIO(json.dumps(body).encode())


@test
def http_backtrack_rejects_bad_candidates_and_retains_previous_protocol():
    task = TaskSpec.from_dict(json.loads(
        (ROOT / "fixtures" / "task_s1.json").read_text(encoding="utf-8")))
    bad = _inverted_protocol(_protocol())
    sql = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as work:
        controller = build_controller(task, out_dir=work, backend_name="http")
        sql = sql.replace(">= 40", ">= 120")
        controller.memory.remember({"id": "prior", "failure_codes": ["FOLLOWUP.COVERAGE"],
                                    "patch": "check both windows"})
        for candidate, code in [("broken", "T2.NOT_JSON"), ({}, "T2.V0")]:
            replies = [_http_reply(c) for c in (bad, sql, candidate, ["age"])]
            with mock.patch("urllib.request.urlopen", side_effect=replies) as send:
                episode = controller.run(task)
            assert episode.l1_rounds[0]["refused"] == code
            assert "T2_round1" not in episode.results
            assert episode.verdicts["V2"]["status"] == "fail"
            assert any("check both windows" in e["detail"] for e in episode.trace)
            prompts = [json.loads(c.args[0].data)["messages"][1]["content"]
                       for c in send.call_args_list]
            assert json.dumps(bad, separators=(",", ":")) in prompts[2]
            assert "FOLLOWUP.COVERAGE" in prompts[2] and "24 months" in prompts[2]
            assert "COHORT.NONEMPTY" in prompts[2] and "移入" in prompts[2]
            assert bad["question"][:160] in prompts[3]
            assert controller.memory.records[-1]["outcome"] == "partial"


@test
def studio_retries_after_late_tool_and_backend_errors_without_partial_results():
    task = TaskSpec.from_dict(json.loads(
        (ROOT / "fixtures" / "task_s1.json").read_text(encoding="utf-8")))
    sql = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as work:
        controller = build_controller(task, out_dir=work, backend_name="http")
        revised = dict(_protocol(), question="discard this draft")
        replies = [_http_reply(c) for c in (_protocol(), sql, ["age"], revised, sql, "bad")]
        replies.extend([TimeoutError(), _http_reply(sql)])
        answers = iter(["change endpoint", "fix SQL", "retry SQL", ""])
        studio = Studio(_studio_config(), work, work, "http", False, ask=lambda _: next(answers))
        buffer = io.StringIO()
        with mock.patch("urllib.request.urlopen", side_effect=replies), contextlib.redirect_stdout(buffer):
            episode = controller.run(task)
            studio._revision_loop(controller, episode)
        assert "T5.NOT_LIST" in buffer.getvalue() and "BACKEND.UNREACHABLE" in buffer.getvalue()
        assert [k for k in episode.results if "_human_" in k] == ["T4_human_1"]
        assert [r["instruction"] for r in episode.report["human_revisions"]] == ["retry SQL"]

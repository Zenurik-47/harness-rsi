import json

from harness.backends.base import BackendError
from harness.backends.http import HttpBackend
from harness.backends.scripted import ScriptedBackend
from harness.contracts import TaskContext
from harness.tools import CodeMapper, TrialSearch, parse_criteria

from .helpers import dictionary, fixture, protocol
from .registry import test


@test
def t3_parses_criteria_ids_in_order():
    criteria = parse_criteria(protocol()["eligibility"])
    ids = [c["id"] for c in criteria]
    assert ids == ["INC-1", "INC-2", "INC-3", "INC-4", "INC-5", "EXC-1", "EXC-2"], ids


@test
def t3_bundle_contains_every_column_used_by_ok_sql():
    criteria = parse_criteria(protocol()["eligibility"])
    tool = CodeMapper(dictionary())
    ctx = TaskContext()
    result = tool.run({"protocol": protocol(), "criteria": criteria}, ctx)
    names = {v["sql_name"] for v in result.output["bundle"]["variables"]}
    needed = {"Sex", "Age_at_diagnosis", "Tumor_Size_Summary_2016",
              "RX_Summ_Surg_Prim_Site_1998", "Monthsfromdiagnosisto_treatment",
              "Behavior_code_ICD_O_3", "EOD_10_extent_1988_2003"}
    assert needed <= names, needed - names


@test
def t1_returns_breast_trial_first():
    tool = TrialSearch()
    result = tool.run({"disease": "breast cancer", "treatments": ["mastectomy"]}, TaskContext())
    assert result.output["trials"][0]["nct_id"] == "DEMO-NCT-001", result.output


@test
def scripted_backend_advances_queue_and_stops_at_last():
    backend = ScriptedBackend({"T2": [{"output": {"a": 1}}, {"output": {"a": 2}}]})
    first = backend.generate("T2", "prompt")
    second = backend.generate("T2", "prompt")
    third = backend.generate("T2", "prompt")
    assert first["output"] == {"a": 1}
    assert second["output"] == {"a": 2}
    assert third["output"] == {"a": 2}
    assert first["meta"]["prompt_hash"] and first["meta"]["prompt_hash"] == second["meta"]["prompt_hash"]


@test
def http_backend_without_key_raises():
    backend = HttpBackend("http://127.0.0.1:9/v1", "m", "HARNESS_TEST_KEY_ABSENT")
    try:
        backend.generate("T2", "prompt")
    except BackendError as exc:
        assert exc.code == "BACKEND.NO_KEY", exc.code
    else:
        raise AssertionError("expected BackendError")

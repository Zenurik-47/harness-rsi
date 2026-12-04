from harness.verifier.v2 import run_v2

from .helpers import fixture, prepared, protocol
from .registry import test


def _run(sql: str, proto: dict = None):
    task = {"protocol": proto or protocol(), "t4_sql": sql}
    return run_v2(task, prepared(), [], {"followup_months": 24})


def _codes(verdict) -> set:
    return {f.code for f in verdict.failures}


@test
def v2_ok_cohort_has_twelve_rows():
    verdict = _run(fixture("t4_ok.sql"))
    assert verdict.status == "pass", verdict.summary()


@test
def v2_missing_exclusion_doubles_cohort():
    sql = fixture("t4_ok.sql").replace(
        "WHERE Behavior_code_ICD_O_3 = '3'", "WHERE Behavior_code_ICD_O_3 IS NOT NULL")
    verdict = _run(sql)
    assert {"COHORT.NONEMPTY", "COHORT.OVERINCLUSIVE"} & _codes(verdict), verdict.summary()


@test
def v2_time_window_beyond_dictionary_limit_fails():
    sql = fixture("t4_ok.sql").replace(
        "WHERE Monthsfromdiagnosisto_treatment BETWEEN 0 AND 6",
        "WHERE Monthsfromdiagnosisto_treatment BETWEEN 0 AND 60")
    verdict = _run(sql)
    assert "TIME.WINDOW" in _codes(verdict), verdict.summary()


@test
def v2_followup_shorter_than_outcome_window_fails():
    proto = protocol()
    proto["primary_outcomes"][0]["timeFrame"] = "5 years"
    verdict = _run(fixture("t4_ok.sql"), proto)
    assert "FOLLOWUP.COVERAGE" in _codes(verdict)


@test
def v2_contradictory_predicates_fail():
    sql = fixture("t4_ok.sql").replace("WHERE Sex = '2'", "WHERE Sex = '2' AND Sex <> '2'")
    verdict = _run(sql)
    assert "CRITERIA.CONSISTENT" in _codes(verdict), verdict.summary()

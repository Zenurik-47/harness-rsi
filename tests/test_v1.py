from harness.verifier.v1 import run_v1

from .helpers import bundle, dictionary, fixture, task
from .registry import test


def _run(sql: str):
    return run_v1({"t4_sql": sql}, bundle(), task()["criteria"], dictionary())


def _codes(verdict) -> set:
    return {f.code for f in verdict.failures}


@test
def v1_ok_sql_passes():
    verdict = _run(fixture("t4_ok.sql"))
    assert verdict.status == "pass", verdict.summary()


@test
def v1_domain_violation_reports_code():
    sql = fixture("t4_ok.sql").replace("WHERE Sex = '2'", "WHERE Sex = '3'")
    verdict = _run(sql)
    assert "CODE.DOMAIN" in _codes(verdict), verdict.summary()
    assert any(f.where and f.where.get("violations") for f in verdict.failures)


@test
def v1_leading_zero_loss_is_guarded():
    sql = fixture("t4_ok.sql").replace("IN ('020','021','022')", "IN (20, 21)")
    verdict = _run(sql)
    assert "CODE.VERSION_GUARD" in _codes(verdict), verdict.summary()


@test
def v1_unknown_column_fails_bundle_membership():
    sql = fixture("t4_ok.sql").replace("WHERE Age_at_diagnosis >= 40",
                                       "WHERE Age_at_diagnosis >= 40 AND Not_a_column = '1'")
    verdict = _run(sql)
    assert "VAR.IN_T3" in _codes(verdict)


@test
def v1_missing_criterion_tag_fails_coverage():
    sql = fixture("t4_ok.sql").replace("  -- @criterion: EXC-2\n", "")
    verdict = _run(sql)
    assert "COVERAGE.CRITERIA" in _codes(verdict)

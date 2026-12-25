from pathlib import Path

from harness.verifier.v0 import run_v0

from .registry import test

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def load(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def codes(verdict) -> set:
    return {f.code for f in verdict.failures}


@test
def v0_ok_sql_passes():
    sql = load("t4_ok.sql")
    verdict = run_v0({"t4_sql": sql}, trace=[{"seq": 1, "kind": "tool", "tool": "T3"},
                                            {"seq": 2, "kind": "tool", "tool": "T4"}])
    assert verdict.status == "pass", verdict.summary()
    assert "PARSE.SQL" in {f.assertion for f in verdict.findings}
    assert "DIALECT.NO_PROSE" in {f.assertion for f in verdict.findings}


@test
def v0_bad_sql_reports_ellipsis_and_missing_tag():
    verdict = run_v0({"t4_sql": load("t4_bad0.sql")})
    assert verdict.status == "fail", verdict.summary()
    sql_findings = [f for f in verdict.findings if f.assertion == "PARSE.SQL"]
    assert len(sql_findings) == 1, verdict.summary()
    found = {
        item.get("code")
        for item in sql_findings[0].where.get("sub_errors", [])
    }
    assert "PARSE.ELLIPSIS" in found, found
    assert "PARSE.NO_CRITERION_TAG" in found, found


@test
def v0_prose_comment_fails():
    sql = "-- breast cancer only\n" + load("t4_ok.sql")
    verdict = run_v0({"t4_sql": sql})
    assert "PARSE.PROSE" in codes(verdict), verdict.summary()


@test
def v0_missing_protocol_field_fails():
    import json
    protocol = json.loads(load("t2_bad.json"))
    verdict = run_v0({"protocol": protocol})
    assert verdict.status == "fail"
    assert any(f.assertion == "SCHEMA.PROTOCOL" and f.status == "fail" for f in verdict.findings)
    assert "handling_interim_events" in " ".join(f.message for f in verdict.failures)


@test
def v0_order_violation_fails():
    sql = load("t4_ok.sql")
    verdict = run_v0({"t4_sql": sql}, trace=[{"seq": 1, "kind": "tool", "tool": "T4"},
                                            {"seq": 2, "kind": "tool", "tool": "T3"}])
    assert "ORDER.T3_BEFORE_T4" in codes(verdict)


@test
def v0_covariates_empty_fails():
    verdict = run_v0({"covariates": []})
    assert "SCHEMA.COVARIATES" in codes(verdict)

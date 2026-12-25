from harness.dataset import build as build_dataset
from harness.dict.model import Dictionary, Variable
from harness.sqlparse import Lexer, parse_sql
from harness.verifier.v0 import run_v0
from harness.verifier.v1 import run_v1
from harness.verifier.v2 import run_v2

from .helpers import bundle, dictionary, fixture, prepared, protocol, task
from .registry import test


def _find(verdict, assertion):
    for finding in verdict.findings:
        if finding.assertion == assertion:
            return finding
    raise AssertionError(f"missing assertion {assertion}: {verdict.summary()}")


def _v0_codes(verdict):
    found = set()
    for finding in verdict.failures:
        if finding.code:
            found.add(finding.code)
        for sub in finding.where.get("sub_errors") or []:
            if isinstance(sub, dict) and sub.get("code"):
                found.add(sub["code"])
    return found


@test
def hardening_v0_cte_chain_break_fails():
    sql = fixture("t4_ok.sql").replace(
        "  SELECT * FROM inc_1\n", "  SELECT * FROM seer_base\n", 1)
    verdict = run_v0({"t4_sql": sql})
    assert len(verdict.findings) == 6, verdict.summary()
    assert _find(verdict, "PARSE.SQL").status == "fail"
    assert "PARSE.CTE_CHAIN" in _v0_codes(verdict), _v0_codes(verdict)


@test
def hardening_v0_final_select_source_and_where():
    base = fixture("t4_ok.sql")
    source_sql = base.replace("SELECT * FROM exc_2;", "SELECT * FROM inc_1;")
    source_verdict = run_v0({"t4_sql": source_sql})
    assert "PARSE.FINAL_SOURCE" in _v0_codes(source_verdict), _v0_codes(source_verdict)
    where_sql = base.replace(
        "SELECT * FROM exc_2;", "SELECT * FROM exc_2 WHERE Sex = '2';")
    where_verdict = run_v0({"t4_sql": where_sql})
    assert "PARSE.FINAL_WHERE" in _v0_codes(where_verdict), _v0_codes(where_verdict)
    assert len(source_verdict.findings) == 6
    assert len(where_verdict.findings) == 6


@test
def hardening_v1_coverage_rejects_trivial_and_duplicate_tags():
    criteria = task()["criteria"]
    base = fixture("t4_ok.sql")

    def check(sql):
        verdict = run_v1({"t4_sql": sql}, bundle(), criteria, dictionary())
        assert len(verdict.findings) == 5, verdict.summary()
        finding = _find(verdict, "COVERAGE.CRITERIA")
        assert finding.status == "fail", verdict.summary()
        return finding

    check(base.replace("  WHERE Sex = '2'\n", "", 1))
    check(base.replace("WHERE Sex = '2'", "WHERE 1=1", 1))
    duplicate = check(base.replace("-- @criterion: INC-2", "-- @criterion: INC-1", 1))
    assert duplicate.where.get("duplicates") == ["INC-1"]


@test
def hardening_fixed_sixteen_assertions():
    criteria = task()["criteria"]
    proto = protocol()

    def check_all(sql_text, bundle_value=None, dict_value=None, crit=None):
        crit = crit or criteria
        v0 = run_v0(
            {"protocol": proto, "covariates": ["age", "sex"], "t4_sql": sql_text},
            trace=[{"seq": 1, "kind": "tool", "tool": "T3"},
                   {"seq": 2, "kind": "tool", "tool": "T4"}],
        )
        v1 = run_v1({"t4_sql": sql_text}, bundle_value or bundle(), crit,
                    dict_value or dictionary())
        v2 = run_v2({"protocol": proto, "t4_sql": sql_text}, prepared(), crit,
                    {"followup_months": 24})
        assert len(v0.findings) == 6, v0.summary()
        assert len(v1.findings) == 5, v1.summary()
        assert len(v2.findings) == 5, v2.summary()
        return v0, v1, v2

    ok_v0, ok_v1, ok_v2 = check_all(fixture("t4_ok.sql"))
    assert all(f.status == "pass" for f in ok_v0.findings), ok_v0.summary()
    assert all(f.status == "pass" for f in ok_v1.findings), ok_v1.summary()
    assert all(f.status == "pass" for f in ok_v2.findings), ok_v2.summary()

    bad_v0, bad_v1, bad_v2 = check_all(fixture("t4_bad0.sql"))
    subs = _find(bad_v0, "PARSE.SQL").where.get("sub_errors") or []
    assert len(subs) >= 2, subs
    assert all(f.status == "skip" for f in bad_v1.findings), bad_v1.summary()
    assert all(f.status == "skip" for f in bad_v2.findings), bad_v2.summary()

    empty_v0, empty_v1, empty_v2 = check_all("")
    assert _find(empty_v0, "DIALECT.NO_PROSE").status == "skip"
    empty_sql = _find(empty_v0, "PARSE.SQL")
    assert empty_sql.status == "fail" and empty_sql.code == "PARSE.SYNTAX"
    assert all(f.status == "skip" for f in empty_v1.findings), empty_v1.summary()
    assert all(f.status == "skip" for f in empty_v2.findings), empty_v2.summary()

    mystery = Variable(
        name="Mystery_col",
        sql_name="Mystery_col",
        dtype="numeric",
        domain={"type": "unknown", "values": [], "ranges": []},
    )
    mystery_dict = Dictionary(variables=[mystery])
    mystery_bundle = {"variables": [{"sql_name": "Mystery_col"}]}
    mystery_criteria = [{"id": "INC-1", "type": "inclusion", "text": "mystery"}]
    mystery_sql = (
        "-- @criterion: INC-1\n"
        "WITH inc_1 AS (\n"
        "  SELECT * FROM seer_base\n"
        "  WHERE Mystery_col >= 5\n"
        ")\n"
        "SELECT * FROM inc_1;\n"
    )
    _, mystery_v1, _ = check_all(
        mystery_sql, bundle_value=mystery_bundle,
        dict_value=mystery_dict, crit=mystery_criteria)
    domain_finding = _find(mystery_v1, "CODE.DOMAIN")
    assert domain_finding.status == "warn", mystery_v1.summary()
    assert domain_finding.code == "DICT.UNVERIFIED_DOMAIN"


@test
def hardening_v2_time_literal_and_string_outcome_do_not_crash():
    criteria = task()["criteria"]
    sql = fixture("t4_ok.sql").replace(
        "Monthsfromdiagnosisto_treatment BETWEEN 0 AND 6",
        "0 <= Monthsfromdiagnosisto_treatment", 1)
    verdict = run_v2(
        {"protocol": protocol(), "t4_sql": sql},
        prepared(), criteria, {"followup_months": 24})
    assert len(verdict.findings) == 5, verdict.summary()
    assert _find(verdict, "TIME.WINDOW").status == "pass"

    proto = protocol()
    proto["secondary_outcomes"] = list(proto.get("secondary_outcomes") or []) + [
        "not an object"
    ]
    verdict2 = run_v2(
        {"protocol": proto, "t4_sql": fixture("t4_ok.sql")},
        prepared(), criteria, {"followup_months": 24})
    assert len(verdict2.findings) == 5, verdict2.summary()
    followup = _find(verdict2, "FOLLOWUP.COVERAGE")
    assert followup.status == "warn" and followup.code == "FOLLOWUP.UNPARSED"


@test
def hardening_v2_criteria_conflicts_and_or_branches():
    criteria = task()["criteria"]
    base = fixture("t4_ok.sql")

    def run(sql):
        return run_v2(
            {"protocol": protocol(), "t4_sql": sql},
            prepared(), criteria, {"followup_months": 24})

    in_not_in = base.replace(
        "WHERE Sex = '2'",
        "WHERE Sex IN ('1','2') AND Sex NOT IN ('1','2','9')", 1)
    assert _find(run(in_not_in), "CRITERIA.CONSISTENT").status == "fail"

    distinct_eq = base.replace(
        "WHERE Sex = '2'", "WHERE Sex = '1' AND Sex = '2'", 1)
    assert _find(run(distinct_eq), "CRITERIA.CONSISTENT").status == "fail"

    range_flip = base.replace(
        "WHERE Age_at_diagnosis >= 40",
        "WHERE Age_at_diagnosis >= 65 AND Age_at_diagnosis < 50", 1)
    assert _find(run(range_flip), "CRITERIA.CONSISTENT").status == "fail"

    or_branches = base.replace(
        "WHERE Sex = '2'",
        "WHERE (Sex = '1' AND Age_at_diagnosis = 30) "
        "OR (Sex <> '1' AND Age_at_diagnosis = 40)", 1)
    assert _find(run(or_branches), "CRITERIA.CONSISTENT").status == "pass"


@test
def hardening_quoted_identifier_and_cast_parse():
    tokens = Lexer('SELECT "a""b"').run()
    assert any(tok.kind == "ident" and tok.value == 'a"b' for tok in tokens), tokens

    quoted = fixture("t4_ok.sql").replace(
        "Age_at_diagnosis >= 40", '"Age_at_diagnosis" >= 40', 1)
    _query, errors, _warnings = parse_sql(quoted)
    assert not errors, errors
    quoted_verdict = run_v0({"t4_sql": quoted})
    assert _find(quoted_verdict, "PARSE.SQL").status == "pass", quoted_verdict.summary()

    cast_sql = fixture("t4_ok.sql").replace(
        "Age_at_diagnosis >= 40",
        "CAST(Age_at_diagnosis AS INTEGER) >= 40", 1)
    _query2, cast_errors, _warnings2 = parse_sql(cast_sql)
    assert not cast_errors, cast_errors
    cast_verdict = run_v0({"t4_sql": cast_sql})
    cast_finding = _find(cast_verdict, "PARSE.SQL")
    assert cast_finding.status == "fail"
    assert "PARSE.FUNC_NOT_ALLOWED" in _v0_codes(cast_verdict), _v0_codes(cast_verdict)


@test
def hardening_dynamic_dataset_and_v2_cohort_bounds():
    golden = build_dataset(bundle(), {})
    assert golden["mode"] == "golden" and golden["expected"] == 12
    dynamic = build_dataset(bundle(), {"expected_eligible": None})
    assert dynamic["mode"] == "dynamic"
    assert dynamic["rows"] == 2000
    assert dynamic["expected"] is None
    criteria = task()["criteria"]

    ok_verdict = run_v2(
        {"protocol": protocol(), "t4_sql": fixture("t4_ok.sql")},
        dynamic, criteria, {"followup_months": 24})
    ok_finding = _find(ok_verdict, "COHORT.NONEMPTY")
    assert ok_finding.status == "pass", (ok_verdict.summary(), ok_finding.message)
    count = ok_finding.where.get("count", 0)
    assert 1 <= count < 2000, count

    zero_verdict = run_v2(
        {"protocol": protocol(),
         "t4_sql": "SELECT * FROM seer_base WHERE Age_at_diagnosis > 1000;"},
        dynamic, criteria, {"followup_months": 24})
    zero_finding = _find(zero_verdict, "COHORT.NONEMPTY")
    assert zero_finding.status == "fail"
    assert zero_finding.code == "COHORT.NONEMPTY"

    full_verdict = run_v2(
        {"protocol": protocol(), "t4_sql": "SELECT * FROM seer_base;"},
        dynamic, criteria, {"followup_months": 24})
    full_finding = _find(full_verdict, "COHORT.NONEMPTY")
    assert full_finding.status == "fail"
    assert full_finding.code == "COHORT.OVERINCLUSIVE"


@test
def hardening_invalid_inputs_preserve_assertion_counts():
    for sql in (None, 123, " ", "SELECT 1.2.3 FROM seer_base",
                'SELECT * FROM "seer_base', "SELECT 'unfinished FROM seer_base",
                "SELECT CAST(Sex AS ) FROM seer_base",
                "SELECT * FROM seer_base WHERE Sex IN ('1',)",
                "SELECT " + "1+" * 1500 + "1 FROM seer_base", fixture("t4_ok.sql")):
        item = {"t4_sql": sql}
        results = (run_v0(item, [None]), run_v1(item, None, None, None),
                   run_v2(item, None, None, {"followup_months": None}))
        for result, size in zip(results, (6, 5, 5)):
            assert len(result.findings) == len({f.assertion for f in result.findings}) == size
        if sql and sql != fixture("t4_ok.sql"):
            assert _find(results[0], "PARSE.SQL").status == "fail"


@test
def hardening_projection_functions_and_self_comparisons():
    base = fixture("t4_ok.sql")
    for source in ("seer_base", "exc_2"):
        sql = base.replace(f"SELECT * FROM {source}", f"SELECT date(lower(Sex)) FROM {source}")
        assert "PARSE.FUNC_NOT_ALLOWED" in _v0_codes(run_v0({"t4_sql": sql}))
        assert _find(run_v2({"t4_sql": sql}, prepared(), []), "EXEC.SUCCESS").status == "fail"
    for expr in ('Sex = "SEX"', "Sex IN (Sex)", "Sex = '1' OR 1=1", "date(Sex) = date(Sex)",
                 "Sex IS NULL OR Sex IS NOT NULL", "Sex = '1' OR Sex <> '1'"):
        sql = base.replace("Sex = '2'", expr)
        result = run_v1({"t4_sql": sql}, bundle(), task()["criteria"], dictionary())
        assert _find(result, "COVERAGE.CRITERIA").status == "fail", expr


@test
def hardening_signed_bounds_and_membership():
    for expr in ("Sex IN ('1','2') AND Sex NOT IN ('1') AND Sex <> '2'",
                 "Age_at_diagnosis IN (20, 30) AND Age_at_diagnosis > 40",
                 "-2 > Age_at_diagnosis AND Age_at_diagnosis >= -1"):
        sql = "SELECT * FROM seer_base WHERE " + expr
        result = run_v2({"t4_sql": sql}, prepared(), [])
        assert _find(result, "CRITERIA.CONSISTENT").status == "fail", expr
    sql = ("SELECT CAST(Sex AS DECIMAL(10,2)) FROM seer_base "
           "WHERE Sex NOT IN ('1') AND Age_at_diagnosis NOT BETWEEN 10 AND 20")
    query, errors, _ = parse_sql(sql)
    assert not errors and all(item.neg for item in query.final.where.items)
    for bound in ("-1", "'25'", "NULL"):
        sql = f"SELECT * FROM seer_base WHERE {bound} <= Monthsfromdiagnosisto_treatment"
        result = run_v2({"t4_sql": sql, "protocol": protocol()}, prepared(), [],
                        {"followup_months": None})
        assert _find(result, "TIME.WINDOW").status == "fail"
        assert _find(result, "FOLLOWUP.COVERAGE").status == "warn"


@test
def hardening_dynamic_restricted_domains():
    variables = [{"sql_name": "Sex", "codes": "1 | 2"},
                 {"sql_name": "Age_at_diagnosis", "dtype": "numeric", "codes": "5-7 | 12-14"},
                 {"sql_name": 'A"B', "domain_type": "numeric", "codes": "10-12"},
                 {"sql_name": "sex"}]

    def sample():
        db = build_dataset({"variables": variables}, {"dynamic_cohort": True})
        try:
            return db["conn"].execute('SELECT Sex, Age_at_diagnosis, "A""B" FROM seer_base').fetchall()
        finally:
            db["conn"].close()

    rows = sample()
    assert len(rows) == 2000 and rows == sample()
    for column, expected in zip(zip(*rows), ({"1", "2"}, {5, 6, 7, 12, 13, 14}, {10, 11, 12})):
        assert set(column) - {None} == expected


@test
def hardening_separate_temporal_domains():
    db = build_dataset(bundle(), {"expected_eligible": None})
    try:
        for predicate, expected in [
            ("Survival_months BETWEEN 7 AND 9998", "pass"),
            ("Survival_months <= 9999", "fail"),
            ("Monthsfromdiagnosisto_treatment <= 24", "pass"),
            ("Monthsfromdiagnosisto_treatment > 24", "fail"),
            ("24 < Monthsfromdiagnosisto_treatment", "fail"),
            ("Year_of_diagnosis BETWEEN 1975 AND 2030", "pass"),
            ("Year_of_diagnosis >= 2031", "fail"),
        ]:
            verdict = run_v2({"t4_sql": "SELECT * FROM seer_base WHERE " + predicate},
                             db, [], {"followup_months": 24})
            assert _find(verdict, "TIME.WINDOW").status == expected, predicate
    finally:
        db["conn"].close()


@test
def hardening_distinct_like_comparison_precedence():
    from harness.sqlparse import nodes as N
    query, errors, _ = parse_sql(
        "SELECT DISTINCT * FROM seer_base WHERE Primary_Site LIKE 'C5%' "
        "AND Primary_Site not like 'C50_'")
    assert not errors, errors
    assert query.final.cols == "*" and query.final.where.op == "AND"
    comparisons = query.final.where.items
    assert all(isinstance(p, N.Cmp) for p in comparisons)
    assert [p.op for p in comparisons] == ["LIKE", "NOT LIKE"]
    sql = fixture("t4_ok.sql").replace("Sex = '2'", "Sex LIKE '2%' OR Sex NOT LIKE '2%'")
    verdict = run_v1({"t4_sql": sql}, bundle(), task()["criteria"], dictionary())
    assert _find(verdict, "COVERAGE.CRITERIA").status == "fail"
    assert _find(verdict, "CODE.DOMAIN").status != "fail"


@test
def hardening_dynamic_ten_clinical_criteria():
    import json
    from .helpers import ROOT
    fields = {"Sex", "Age_at_diagnosis", "Year_of_diagnosis", "Survival_months",
              "Diagnostic_Confirmation", "Sequence_number", "Behavior_code_ICD_O_3",
              "Vitalstatusrecodestudycutoffus", "Monthsfromdiagnosisto_treatment",
              "Tumor_Size_Summary_2016"}
    data = json.loads((ROOT / "knowledge/seer_vars.json").read_text(encoding="utf8"))
    variables = [v for v in data["variables"] if v["sql_name"] in fields]
    sql = """SELECT count(*) FROM seer_base WHERE Sex = '2'
        AND Age_at_diagnosis BETWEEN 50 AND 75 AND Year_of_diagnosis >= 2010
        AND Survival_months BETWEEN 7 AND 9998 AND Diagnostic_Confirmation = '1'
        AND Sequence_number = '00' AND Behavior_code_ICD_O_3 = '3'
        AND Vitalstatusrecodestudycutoffus = '1'
        AND Monthsfromdiagnosisto_treatment BETWEEN 0 AND 6
        AND Tumor_Size_Summary_2016 BETWEEN 15 AND 50"""
    for seed in (7, 42, 123):
        db = build_dataset({"variables": variables}, {"expected_eligible": None}, seed)
        conn = db["conn"]
        try:
            assert conn.execute("SELECT count(*) FROM seer_base").fetchone() == (2000,)
            assert 1 <= conn.execute(sql).fetchone()[0] < 2000
            assert conn.execute(sql + " AND rowid <= 500").fetchone()[0] > 0
            assert conn.execute(sql + " AND Sex = '1'").fetchone() == (0,)
        finally:
            conn.close()

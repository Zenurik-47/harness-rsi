import json
import sqlite3
import tempfile
from pathlib import Path

from harness.contracts import TaskContext
from harness.studio import build_task
from harness.tools.t1_search import TrialSearch
from harness.trials_ingest import ingest_ctg_dir

from .registry import test


def _ctg_record(nct_id, title, summary="", conditions=None, keywords=None,
                interventions=None, arms=None, min_age="18 Years",
                enrollment=200, study_type="INTERVENTIONAL", phases=None,
                primary_outcome="Overall survival"):
    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": nct_id,
                "briefTitle": title,
                "officialTitle": title,
            },
            "descriptionModule": {"briefSummary": summary},
            "conditionsModule": {
                "conditions": list(conditions or []),
                "keywords": list(keywords or []),
            },
            "designModule": {
                "studyType": study_type,
                "phases": list(phases or []),
                "enrollmentInfo": {"count": enrollment},
            },
            "eligibilityModule": {"minimumAge": min_age},
            "outcomesModule": {"primaryOutcomes": [{"measure": primary_outcome}]},
            "armsInterventionsModule": {
                "interventions": list(interventions or []),
                "armGroups": list(arms or []),
            },
        }
    }


def _write_record(directory, nct_id, record):
    path = Path(directory) / f"{nct_id}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _search_corpus(directory):
    source = Path(directory) / "src"
    source.mkdir()
    _write_record(source, "NCT80000001", _ctg_record(
        "NCT80000001",
        "Non-small cell lung cancer drug and surgery trial",
        summary=("Randomized comparison of overall survival after targeted drug "
                 "and surgery in non-small cell lung cancer."),
        conditions=["Non-small Cell Lung Cancer"],
        keywords=["nsclc", "lung cancer"],
        interventions=[
            {"name": "Osimertinib", "type": "DRUG",
             "description": "Targeted kinase inhibitor", "armGroupLabels": ["Arm 1"]},
            {"name": "Lobectomy", "type": "PROCEDURE",
             "description": "Surgical resection", "armGroupLabels": ["Arm 2"]},
        ],
        arms=[
            {"label": "Arm 1", "type": "EXPERIMENTAL",
             "description": "Experimental drug arm",
             "interventionNames": ["DRUG: Osimertinib"]},
            {"label": "Arm 2", "type": "ACTIVE_COMPARATOR",
             "description": "Surgical arm",
             "interventionNames": ["PROCEDURE: Lobectomy"]},
        ],
        enrollment=350,
        primary_outcome="Overall survival",
        phases=["PHASE 3"],
    ))
    _write_record(source, "NCT80000002", _ctg_record(
        "NCT80000002",
        "Non-small cell lung cancer behavioral support trial",
        summary="Exercise and counseling for non-small cell lung cancer.",
        conditions=["Non-small Cell Lung Cancer"],
        keywords=["nsclc"],
        interventions=[
            {"name": "Counseling", "type": "BEHAVIORAL",
             "description": "Supportive counseling", "armGroupLabels": ["Arm 1"]},
        ],
        arms=[
            {"label": "Arm 1", "type": "EXPERIMENTAL",
             "description": "Behavioral arm",
             "interventionNames": ["BEHAVIORAL: Counseling"]},
        ],
        enrollment=40,
        primary_outcome="Quality of life",
    ))
    out = Path(directory) / "trials.sqlite"
    summary = ingest_ctg_dir(str(source), str(out))
    assert summary["indexed"] == 2, summary
    return out


@test
def ingest_ctg_dir_joins_arms_and_builds_fts5():
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "src"
        source.mkdir()
        _write_record(source, "NCT90000001", _ctg_record(
            "NCT90000001",
            "Pembrolizumab plus surgery for non-small cell lung cancer",
            summary=("A randomized study of overall survival in non-small cell "
                     "lung cancer."),
            conditions=["Non-small Cell Lung Cancer"],
            keywords=["nsclc", "immunotherapy"],
            interventions=[
                {"name": "Pembrolizumab", "type": "DRUG",
                 "description": "Checkpoint inhibitor", "armGroupLabels": ["Arm 1"]},
                {"name": "Surgery", "type": "PROCEDURE",
                 "description": "Surgical resection", "armGroupLabels": ["Arm 1"]},
                {"name": "Observation", "type": "OTHER",
                 "description": "Watchful waiting", "armGroupLabels": ["Arm 2"]},
            ],
            arms=[
                {"label": "Arm 1", "type": "EXPERIMENTAL", "description": "Generic arm",
                 "interventionNames": ["DRUG: Pembrolizumab", "PROCEDURE: Surgery"]},
                {"label": "Arm 2", "type": "ACTIVE_COMPARATOR",
                 "description": "Observation arm",
                 "interventionNames": ["OTHER: Observation"]},
            ],
            min_age="65 Years",
            enrollment=420,
            primary_outcome="Overall survival",
            phases=["PHASE 3"],
        ))
        _write_record(source, "NCT90000002", _ctg_record(
            "NCT90000002",
            "Behavioral support in lung cancer",
            summary="Supportive counseling for lung cancer.",
            conditions=["Lung Cancer"],
            interventions=[
                {"name": "Counseling", "type": "BEHAVIORAL",
                 "description": "Supportive counseling", "armGroupLabels": []},
            ],
            arms=[],
            min_age="6 Months",
            enrollment=40,
            primary_outcome="Quality of life",
        ))
        out = Path(tmp) / "trials.sqlite"
        summary = ingest_ctg_dir(str(source), str(out))
        assert summary["total_files"] == 2, summary
        assert summary["indexed"] == 2, summary
        assert summary["skipped"] == 0, summary
        assert Path(summary["out_db"]).exists()
        assert summary["elapsed_s"] >= 0

        conn = sqlite3.connect(str(out))
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT * FROM trials WHERE nct_id = ?", ("NCT90000001",)
            ).fetchone()
            assert row is not None
            arms = json.loads(row["arms_json"])
            assert row["arm_count"] == 2, row["arm_count"]
            assert arms[0]["name"] == "Arm 1: Pembrolizumab, Surgery", arms[0]
            assert "Generic arm" in arms[0]["description"], arms[0]
            assert "Checkpoint inhibitor" in arms[0]["description"], arms[0]
            assert arms[0]["modality"] == "drug", arms[0]
            assert arms[0]["age_floor"] == 65, arms[0]
            assert arms[1]["name"] == "Arm 2: Observation", arms[1]
            types = json.loads(row["intervention_types_json"])
            assert types == sorted(types), types
            assert {"DRUG", "PROCEDURE", "OTHER"} <= set(types), types
            assert row["min_age"] == 65, row["min_age"]
            assert row["primary_outcome"] == "Overall survival", row["primary_outcome"]
            assert row["enrollment"] == 420, row["enrollment"]
            assert row["study_type"] == "INTERVENTIONAL", row["study_type"]
            assert json.loads(row["phases_json"]) == ["PHASE 3"]

            second = conn.execute(
                "SELECT * FROM trials WHERE nct_id = ?", ("NCT90000002",)
            ).fetchone()
            assert second is not None
            assert second["min_age"] == 0, second["min_age"]
            assert second["arm_count"] == 1, second["arm_count"]
            second_arms = json.loads(second["arms_json"])
            assert second_arms[0]["name"] == "Counseling", second_arms[0]
            assert second_arms[0]["modality"] == "behavioral", second_arms[0]

            matched = conn.execute(
                "SELECT nct_id FROM trials_fts WHERE trials_fts MATCH ?",
                ('"non" OR "small" OR "cell" OR "lung" OR "cancer"',),
            ).fetchall()
            assert any(item["nct_id"] == "NCT90000001" for item in matched), matched
        finally:
            conn.close()


@test
def t1_sqlite_search_handles_special_chars_and_returns_joined_arms():
    with tempfile.TemporaryDirectory() as tmp:
        out = _search_corpus(tmp)
        tool = TrialSearch(str(out))
        result = tool.run(
            {"disease": "non-small cell lung cancer", "treatments": [], "top_k": 5},
            TaskContext(),
        )
        assert result.output["source"] == "local-ctg-sqlite", result.output
        trials = result.output["trials"]
        assert trials and trials[0]["nct_id"] == "NCT80000001", trials
        top = trials[0]
        assert top["arm_count"] == 2, top
        assert {"DRUG", "PROCEDURE"} <= set(top["intervention_types"]), top
        assert [arm["id"] for arm in top["arms"]] == ["1a", "1b"], top["arms"]
        assert top["arms"][0]["name"] == "Arm 1: Osimertinib", top["arms"][0]
        assert top["primary_outcome"] == "Overall survival", top

        special = tool.run(
            {"disease": "non-small cell lung cancer (NSCLC) - stage: III",
             "top_k": 3},
            TaskContext(),
        )
        assert special.output["trials"], special.output


@test
def t1_sqlite_reranks_two_arm_somatic_over_behavioral():
    with tempfile.TemporaryDirectory() as tmp:
        out = _search_corpus(tmp)
        tool = TrialSearch(str(out))
        result = tool.run(
            {"disease": "non-small cell lung cancer", "top_k": 5}, TaskContext())
        trials = result.output["trials"]
        ids = [item["nct_id"] for item in trials]
        assert ids[0] == "NCT80000001", ids
        assert ids[1] == "NCT80000002", ids
        assert trials[0]["score"] > trials[1]["score"], trials


@test
def t1_sqlite_applies_seer_dictionary_bonus_and_leave_one_out_exclusion():
    with tempfile.TemporaryDirectory() as tmp:
        out = _search_corpus(tmp)
        tool = TrialSearch(str(out))
        plain = tool.run(
            {"disease": "non-small cell lung cancer", "top_k": 5}, TaskContext())
        seer = tool.run(
            {"disease": "non-small cell lung cancer", "top_k": 5},
            TaskContext(data_dict={"dataset": "seer_medicare_breast_demo"}),
        )
        plain_scores = {item["nct_id"]: item["score"]
                        for item in plain.output["trials"]}
        seer_scores = {item["nct_id"]: item["score"]
                       for item in seer.output["trials"]}
        assert abs(seer_scores["NCT80000001"] - plain_scores["NCT80000001"] - 1.5) < 1e-3, (
            plain_scores, seer_scores)

        masked = tool.run({
            "disease": "non-small cell lung cancer",
            "top_k": 5,
            "exclude_nct_ids": ["nct80000001"],
        }, TaskContext())
        masked_ids = [item["nct_id"] for item in masked.output["trials"]]
        assert "NCT80000001" not in masked_ids, masked_ids
        assert masked_ids == ["NCT80000002"], masked_ids


@test
def studio_build_task_decouples_live_diseases_from_breast_criteria():
    design = {
        "age_floor": 40,
        "treatments": ["radical prostatectomy", "radiotherapy"],
        "question": ("Among patients aged 40 years or older with prostate cancer, "
                     "does radical prostatectomy compared with radiotherapy "
                     "improve overall survival?"),
        "references": [{
            "nct_id": "NCT00000001",
            "title": "Prostate cancer comparison",
            "question": "Prostate cancer question",
            "arm_ids": ["1a", "1b"],
        }],
        "expected": 12,
        "modalities": ["surgery", "radiation"],
    }
    live = build_task("prostate cancer", design, backend_name="http")
    assert live.disease == "prostate cancer"
    assert live.criteria == [], live.criteria
    assert live.treatments == ["radical prostatectomy", "radiotherapy"]

    scripted = build_task("breast cancer", design, backend_name="scripted")
    assert len(scripted.criteria) == 7, scripted.criteria
    texts = [item["text"] for item in scripted.criteria]
    assert any("Female patients" in text for text in texts), texts
    assert any("Tumor size between 10 and 50 mm" in text for text in texts), texts
    default = build_task("breast cancer", design)
    assert len(default.criteria) == 7, default.criteria

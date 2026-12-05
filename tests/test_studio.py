import contextlib
import io
import json
import re
import shutil
import tempfile
from pathlib import Path

from harness.studio import Studio

from .helpers import ROOT
from .registry import test


def _drive(answers: list) -> tuple:
    work = Path(tempfile.mkdtemp(prefix="studio_", dir=str(ROOT / ".tmp")))
    stream = iter(answers)
    studio = Studio(
        out_dir=str(work / "out"),
        delivery_root=str(work / "deliveries"),
        ask=lambda prompt: next(stream),
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = studio.run()
    return code, studio, buf.getvalue(), work


@test
def studio_recommended_option_delivers_five_files():
    code, studio, text, work = _drive(["breast cancer", "", "9", "1", ""])
    try:
        assert code == 0, text[-2000:]
        assert studio.option.key == "A", studio.option
        assert "Enter a number from 1 to 3" in text
        assert "I found three study options" in text
        assert "DELIVERED" in text
        assert not re.search(r"[\u4e00-\u9fff]", text), "UI must stay in English"

        episode = studio.episode
        counts = episode.report["assertion_counts"]
        assert counts["pass"] == 16, counts
        assert counts["fail"] == 0, counts
        assert episode.report["repairs"] == 2, episode.report
        assert len(episode.l1_rounds) == 2
        assert all(v["status"] == "pass" for v in episode.verdicts.values())

        run_dir = Path(work) / "deliveries" / episode.id
        names = {p.name for p in run_dir.iterdir()}
        assert names == {"study_brief.md", "protocol.json", "cohort.sql",
                         "analysis_plan.json", "verification.json"}, names

        brief = (run_dir / "study_brief.md").read_text(encoding="utf-8")
        assert "Harness study delivery" in brief
        assert "Assertions: 16 pass" in brief
        assert "The extract is synthetic" in brief
        assert "EPISODE.json" in brief

        sql = (run_dir / "cohort.sql").read_text(encoding="utf-8")
        assert "-- @criterion: INC-1" in sql
        assert "WITH INC_1 AS" in sql.upper()

        protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
        assert len(protocol) == 10, protocol.keys()

        plan = json.loads((run_dir / "analysis_plan.json").read_text(encoding="utf-8"))
        assert len(plan["covariates"]) == 5
        assert plan["question"] == studio.option.question

        verification = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
        assert verification["assertion_counts"]["pass"] == 16
        assert set(verification["status"].values()) == {"pass"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def studio_subgroup_option_repairs_protocol_and_uses_expected_count():
    code, studio, text, work = _drive(["breast cancer", "", "3", ""])
    try:
        assert code == 0, text[-2000:]
        assert studio.option.key == "C"
        assert "65 years or older" in text
        episode = studio.episode
        assert "T2_repair" in episode.results
        assert episode.report["protocol_gate"] == "pass"
        assert episode.report["assertion_counts"]["pass"] == 16
        assert episode.report["assertion_counts"]["fail"] == 0
        assert episode.report["repairs"] == 0
        assert len(episode.l1_rounds) == 0

        run_dir = Path(work) / "deliveries" / episode.id
        sql = (run_dir / "cohort.sql").read_text(encoding="utf-8")
        assert "Age_at_diagnosis >= 65" in sql
        verification = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
        assert verification["assertion_counts"]["pass"] == 16
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def studio_cancel_writes_no_delivery():
    code, studio, text, work = _drive(["breast cancer", "", "q"])
    try:
        assert code == 130, text[-2000:]
        assert studio.episode is None
        assert "Session closed" in text
        delivery = Path(work) / "deliveries"
        assert not delivery.exists() or not any(delivery.iterdir())
    finally:
        shutil.rmtree(work, ignore_errors=True)


@test
def studio_accepts_an_external_dictionary_path():
    path = str(ROOT / "knowledge" / "seer_vars.json")
    code, studio, text, work = _drive(["breast cancer", path, "2", ""])
    try:
        assert code == 0, text[-2000:]
        assert studio.option.key == "B"
        assert "Loaded seer_vars.json" in text
        assert studio.episode.report["assertion_counts"]["pass"] == 16
    finally:
        shutil.rmtree(work, ignore_errors=True)

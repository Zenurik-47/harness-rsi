import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from harness.studio import Studio
from .registry import test


ROOT = Path(__file__).resolve().parents[1]


def _config():
    path = ROOT / "configs" / "default.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _drive(answers):
    stream = list(answers)

    def ask(prompt):
        print(prompt, end="")
        if not stream:
            raise AssertionError("unexpected prompt: " + prompt)
        return stream.pop(0)

    work = Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))
    studio = Studio(
        _config(), str(work / "out"), str(work / "deliveries"),
        "scripted", False, ask=ask,
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = studio.run()
    return code, buffer.getvalue(), studio, work


def _delivery(work):
    dirs = [p for p in (work / "deliveries").iterdir() if p.is_dir()]
    assert len(dirs) == 1, dirs
    return dirs[0]


@test
def studio_multitrial_design_delivers_five_files():
    code, text, studio, work = _drive(["breast cancer", "1a", "1a,1b,4a", ""])
    assert code == 0
    assert "at least two arms" in text
    assert "NEW TARGET TRIAL" in text
    assert "3 arms from 2 trial(s)" in text
    assert "16/16 pass" in text
    assert "V0" not in text and "V1" not in text
    episode = studio.episode
    assert episode is not None
    assert episode.report["assertion_counts"]["pass"] == 16
    assert episode.report["assertion_counts"]["fail"] == 0
    assert len(episode.l1_rounds) == 1, episode.l1_rounds
    rules = [p["rule"] for p in episode.l1_rounds[0]["patches"]]
    assert "R6" in rules and "R12" in rules, rules
    assert episode.report["repairs"] == 1
    assert episode.results["T2"]["output"]["question"].lower().count("mastectomy") >= 1
    assert len(episode.task["references"]) == 2
    out = _delivery(work)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["analysis_plan.json", "cohort.sql", "protocol.json", "study_brief.md", "verification.json"]
    brief = (out / "study_brief.md").read_text(encoding="utf-8")
    assert "Assertions: 16 pass" in brief
    assert "The extract is synthetic" in brief
    assert "EPISODE.json" in brief
    assert "4a" in brief and "1b" in brief
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    assert len(protocol["treatments"]) == 3
    sql = (out / "cohort.sql").read_text(encoding="utf-8")
    assert "-- @criterion: EXC-1" in sql
    assert "-- @criterion: INC-4" in sql
    shutil.rmtree(work, ignore_errors=True)


@test
def studio_subgroup_design_uses_expected_count():
    code, text, studio, work = _drive(["breast cancer", "5a,5b", ""])
    assert code == 0
    assert "expected eligible = 2" in text
    episode = studio.episode
    assert episode.report["protocol_gate"] == "pass"
    assert "T2_repair" in episode.results
    assert episode.report["assertion_counts"]["pass"] == 16
    assert episode.report["repairs"] == 0
    assert episode.l1_rounds == []
    out = _delivery(work)
    sql = (out / "cohort.sql").read_text(encoding="utf-8")
    assert "Age_at_diagnosis >= 65" in sql
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    assert "handling_interim_events" in protocol
    assert episode.report["dataset"]["expected"] == 2
    shutil.rmtree(work, ignore_errors=True)


@test
def studio_cancel_writes_no_delivery():
    code, text, studio, work = _drive(["breast cancer", "q"])
    assert code == 130
    assert studio.episode is None
    assert not (work / "deliveries").exists() or not any((work / "deliveries").iterdir())
    shutil.rmtree(work, ignore_errors=True)


@test
def studio_accepts_an_external_dictionary_path():
    dictionary = str(ROOT / "knowledge" / "seer_vars.json")
    code, text, studio, work = _drive(["breast cancer", "1a,1b", dictionary, ""])
    assert code == 0
    assert "seer_vars.json" in text
    assert "Study locked" in text
    out = _delivery(work)
    assert (out / "cohort.sql").exists()
    assert studio.episode.report["assertion_counts"]["pass"] == 16


@test
def studio_accepts_any_arm_modality_at_selection():
    from harness.studio import _criteria, flatten_arms

    trials = json.loads((ROOT / "knowledge" / "trials.json").read_text(encoding="utf-8"))["trials"]
    studio = Studio(_config(), ".tmp/out", ".tmp/deliveries", "http", False,
                    ask=lambda prompt: "2a,2b")
    studio.arms = flatten_arms(trials)
    selected = studio._choose_arms()
    assert [arm["id"] for arm in selected] == ["2a", "2b"]
    criteria = _criteria(40, {"modalities": ["bcs", "endocrine"]})
    assert "Receipt of one of the treatment strategies" in criteria[3]["text"]

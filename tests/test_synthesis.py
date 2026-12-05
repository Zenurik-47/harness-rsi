import json

from harness.synthesis import (clean_arm_name, flatten_arms, synthesize,
                               synthesize_with_model)
from harness.tools.t1_search import _normalise_trial
from .registry import test


def _arms():
    return [
        {"id": "1a", "name": "Breast-conserving surgery", "modality": "bcs",
         "age_floor": 40, "nct_id": "NCT-1", "trial_title": "Surgery trial",
         "trial_question": "BCS versus mastectomy?"},
        {"id": "4a", "name": "Immediate reconstruction", "modality": "mastectomy",
         "age_floor": 40, "nct_id": "NCT-4", "trial_title": "Reconstruction trial",
         "trial_question": "Does reconstruction improve outcomes?"},
    ]


class FakeHTTP:
    name = "http"

    def __init__(self):
        self.calls = []

    def generate(self, tool, prompt, ctx=None, repair=None):
        self.calls.append((tool, prompt, ctx))
        return {
            "output": json.dumps({
                "question": "Among women with breast cancer, does BCS with radiation compared with immediate reconstruction improve overall survival?",
                "design": "Retrospective cohort built from two selected arms; 24-month follow-up.",
                "outcomes": ["Overall survival", "Treatment timing"],
                "rationale": "No single source trial compares these two arms.",
                "age_floor": 40,
            }),
            "raw": "",
            "meta": {"model_version": "fake-http", "prompt_hash": "abc123",
                     "latency_ms": 321},
        }


class FakeTTE:
    name = "tte"

    def __init__(self):
        self.calls = []

    def generate(self, tool, prompt, ctx=None, repair=None):
        self.calls.append((tool, prompt, ctx))
        return {
            "output": {
                "question": "Among women aged 40 or older with breast cancer, does BCS compared with reconstruction improve overall survival?",
                "allocation": "Randomized",
                "intervention_model": "Parallel Assignment",
                "primary_outcomes": [{"measure": "Overall survival", "timeFrame": "24 months"}],
                "secondary_outcomes": [{"measure": "Treatment timing"}],
            },
            "raw": "",
            "meta": {"model_version": "tte-t2", "prompt_hash": "ttehash",
                     "latency_ms": 412},
        }


@test
def synthesis_template_is_explicitly_local():
    design = synthesize("breast cancer", _arms())
    assert design["source"] == "local-template"
    assert design["latency_ms"] == 0
    assert "local template" in design["method"]
    assert design["treatments"] == ["Breast-conserving surgery", "Immediate reconstruction"]


@test
def synthesis_with_http_model_uses_prompt_and_keeps_selected_arms():
    backend = FakeHTTP()
    design = synthesize_with_model(backend, "breast cancer", _arms())
    assert backend.calls[0][0] == "SYNTH"
    assert "Breast-conserving surgery" in backend.calls[0][1]
    assert backend.calls[0][2].extra["synthesis_arms"][0]["id"] == "1a"
    assert design["source"] == "http"
    assert design["model"] == "fake-http"
    assert design["latency_ms"] == 321
    assert design["method"] == "http model call"
    assert "Retrospective cohort" in design["design"]
    assert design["treatments"] == ["Breast-conserving surgery", "Immediate reconstruction"]
    assert design["references"][0]["nct_id"] == "NCT-1"


@test
def synthesis_with_tte_reuses_generate_protocol():
    backend = FakeTTE()
    design = synthesize_with_model(backend, "breast cancer", _arms())
    assert backend.calls[0][0] == "T2"
    assert backend.calls[0][2].extra["t2_task"]["treatments"] == [
        "Breast-conserving surgery", "Immediate reconstruction"]
    assert design["source"] == "tte"
    assert design["model"] == "tte-t2"
    assert design["latency_ms"] == 412
    assert "Randomized" in design["design"]
    assert design["outcomes"] == ["Overall survival", "Treatment timing"]
    assert design["protocol"]["allocation"] == "Randomized"


@test
def synthesis_drops_placeholder_arms():
    assert clean_arm_name("N/A") == ""
    trials = [{
        "nct_id": "NCT-1", "title": "T", "question": "Q",
        "arms": [
            {"id": "1a", "name": "N/A"},
            {"id": "1b", "name": "Tamoxifen"},
        ],
    }]
    arms = flatten_arms(trials)
    assert [arm["id"] for arm in arms] == ["1b"]
    trial = _normalise_trial(
        {"nct_id": "NCT-2", "treatments": ["N/A", "Tamoxifen", "unknown"]}, 2)
    assert [arm["name"] for arm in trial["arms"]] == ["Tamoxifen"]
    grouped = _normalise_trial({"nct_id": "NCT-3", "treatments": [{
        "group": "AI screening",
        "treatment": "Participants aged 35-70 years will be screened.",
    }]}, 3)
    assert grouped["arms"][0]["name"] == "AI screening"
    assert "Participants" in grouped["arms"][0]["description"]

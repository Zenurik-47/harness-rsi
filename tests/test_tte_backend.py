import json

from harness.backends.base import BackendError
from harness.backends.tte import TTEBackend, _as_covariates, _as_protocol, _as_sql
from harness.contracts import TaskContext

from .registry import test


class FakeTTE(TTEBackend):
    def __init__(self, responses):
        super().__init__("https://tte.test")
        self.responses = responses
        self.calls = []

    def _post(self, path, payload):
        self.calls.append((path, payload))
        body = self.responses[path]
        return body, json.dumps(body, ensure_ascii=False), 7


@test
def tte_t2_posts_generate_with_disease_and_treatments():
    backend = FakeTTE({"/generate": {
        "protocol": {
            "question": "Does surgery improve survival?",
            "eligibility": "Inclusion Criteria:\n* Female",
            "treatments": [{"group": "Arm 1", "treatment": "BCS"}],
        }
    }})
    ctx = TaskContext(extra={"t2_task": {
        "disease": "breast cancer",
        "treatments": ["BCS", "Mastectomy"],
    }})
    result = backend.generate("T2", "rendered prompt", ctx)
    assert backend.calls == [("/generate", {
        "disease": "breast cancer",
        "treatments": ["BCS", "Mastectomy"],
        "stream": False,
    })], backend.calls
    assert result["output"]["question"].startswith("Does surgery")
    assert result["meta"]["prompt_source"] == "tte"
    assert result["meta"]["latency_ms"] == 7


@test
def tte_t4_posts_protocol_json_and_t3_bundle():
    protocol = {"question": "Does surgery improve survival?", "eligibility": "Inclusion Criteria:"}
    bundle = {"variables": [{"name": "age", "sql_name": "Age_at_diagnosis"}]}
    criteria = [{"id": "INC-1", "text": "Female patients"}]
    backend = FakeTTE({"/analyze/pseudocode": {"sql": "SELECT * FROM seer_base;"}})
    ctx = TaskContext(extra={
        "protocol": protocol,
        "t4_bundle": bundle,
        "t4_criteria": criteria,
    })
    result = backend.generate("T4", "rendered prompt", ctx)
    path, payload = backend.calls[0]
    assert path == "/analyze/pseudocode"
    assert isinstance(payload["protocol_json"], str)
    assert json.loads(payload["protocol_json"]) == protocol
    assert payload["data_type"] == "seer"
    assert isinstance(payload["custom_data_dict"], str)
    custom = json.loads(payload["custom_data_dict"])
    assert custom["variables"] == bundle["variables"]
    assert custom["criteria"] == criteria
    assert result["output"] == {"sql": "SELECT * FROM seer_base;"}


@test
def tte_t5_posts_protocol_json_and_returns_covariates():
    protocol = {"question": "Does surgery improve survival?", "eligibility": "Inclusion Criteria:"}
    backend = FakeTTE({"/analyze/covariates": {"covariates": ["age", "sex", "race"]}})
    ctx = TaskContext(extra={"t5_protocol": protocol})
    result = backend.generate("T5", "rendered prompt", ctx)
    path, payload = backend.calls[0]
    assert path == "/analyze/covariates"
    assert isinstance(payload["protocol_json"], str)
    assert json.loads(payload["protocol_json"]) == protocol
    assert result["output"] == {"covariates": ["age", "sex", "race"]}


@test
def tte_requires_structured_context():
    backend = FakeTTE({"/generate": {"protocol": {"question": "q"}}})
    try:
        backend.generate("T2", "rendered prompt", TaskContext())
    except BackendError as exc:
        assert exc.code == "TTE.CONTEXT", exc.code
    else:
        raise AssertionError("expected TTE.CONTEXT")


@test
def tte_response_parsers_accept_wrappers_and_fences():
    protocol = {"question": "q", "eligibility": "e"}
    assert _as_protocol({"protocol_json": json.dumps(protocol)}) == protocol
    assert _as_sql({"pseudocode": "~~~sql\nSELECT 1;\n~~~".replace("~", chr(96))}) == "SELECT 1;"
    assert _as_covariates({"covariates": [{"name": "age"}, {"covariate": "sex"}]}) == ["age", "sex"]
    assert TTEBackend("https://tte.test").search_endpoint == "https://tte.test/search"

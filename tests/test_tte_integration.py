import json
import shutil
import tempfile
from pathlib import Path

from harness.backends import tte as tte_module
from harness.contracts import TaskContext
from harness.demo import run_task
from harness.layers.task_spec import TaskSpec
from harness.studio import Studio
from harness.tools.t1_search import TrialSearch

from .registry import test


ROOT = Path(__file__).resolve().parents[1]


@test
def tte_studio_points_t1_at_native_search_endpoint():
    studio = Studio({"tte": {"base_url": "http://tte.test/", "timeout_s": 77}},
                    ".tmp/out", ".tmp/deliveries", backend_name="tte")
    assert studio.search.endpoint == "http://tte.test/search"
    assert studio.search.timeout_s == 77


@test
def tte_backend_runs_full_pipeline_with_structured_context():
    """Exercise T2/T4/T5 through the real tools and controller, not just adapters."""
    t2 = json.loads((ROOT / "fixtures" / "t2_ok.json").read_text(encoding="utf-8"))
    t4 = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
    covariates = ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]
    calls = []

    def fake_post(self, path, payload):
        calls.append((path, payload))
        if path == "/generate":
            body = {"protocol": t2}
        elif path == "/analyze/pseudocode":
            body = {"sql": t4}
        elif path == "/analyze/covariates":
            body = {"covariates": covariates}
        else:
            raise AssertionError("unexpected TTE path: " + path)
        return body, json.dumps(body, ensure_ascii=False), 11

    original = tte_module.TTEBackend._post
    tte_module.TTEBackend._post = fake_post
    work = Path(tempfile.mkdtemp(dir=str(ROOT / ".tmp")))
    try:
        config = {"tte": {"base_url": "http://tte.test", "timeout_s": 10}}
        task = TaskSpec.from_dict(json.loads((ROOT / "fixtures" / "task_s1.json").read_text(encoding="utf-8")))
        t1 = TrialSearch(str(ROOT / "knowledge" / "trials.json")).run(
            {"disease": task.disease, "top_k": 3}, TaskContext())
        episode = run_task(task, {}, config, str(work / "out"), backend_name="tte", t1_result=t1)
        assert episode.report["backend"] == "tte"
        assert episode.report["assertion_counts"]["pass"] == 16, episode.report["assertion_counts"]
        assert [path for path, _ in calls] == [
            "/generate", "/analyze/pseudocode", "/analyze/covariates"
        ], calls
        assert calls[0][1]["disease"] == task.disease
        assert calls[0][1]["treatments"] == list(task.treatments)
        assert json.loads(calls[1][1]["protocol_json"])["question"] == t2["question"]
        assert json.loads(calls[1][1]["custom_data_dict"])["criteria"]
        assert episode.results["T2"]["meta"]["prompt_source"] == "tte"
        assert episode.results["T4"]["meta"]["model_version"] == "tte-t4"
        assert episode.results["T5"]["output"]["covariates"] == covariates
    finally:
        tte_module.TTEBackend._post = original
        shutil.rmtree(work, ignore_errors=True)

import io
import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from harness.backends.base import BackendError
from harness.backends.http import HttpBackend
from harness.backends.scripted import ScriptedBackend
from harness.cli import main
from harness.demo import sequences_for
from harness.compare import render_comparison, run_compare
from harness.contracts import TaskContext
from harness.tools import CovariateExtractor, ProtocolGenerator, SqlGenerator

from .helpers import protocol, task
from .registry import test


class _FakeResponse:
    def __init__(self, content="ok", model="m"):
        self.body = {
            "model": model,
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


@test
def http_backend_injects_repair_instructions():
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["request"] = request
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse(content='{"ok": true}')

    backend = HttpBackend("https://models.test/v1", "m", "HARNESS_TEST_REPAIR_KEY", 5)
    ctx = TaskContext(extra={"last_t4": "BROKEN SQL DRAFT"})
    repair = [{
        "rule": "R1",
        "assertion": "PARSE.SQL",
        "code": "PARSE.ELLIPSIS",
        "instruction": "expand every ellipsis or use BETWEEN",
    }]
    with mock.patch("harness.backends.http.urllib.request.urlopen", fake_urlopen), \
            mock.patch.dict(os.environ, {"HARNESS_TEST_REPAIR_KEY": "secret-key"}, clear=False):
        result = backend.generate("T4", "base prompt", ctx, repair=repair)
    user_prompt = captured["payload"]["messages"][1]["content"]
    for token in ("base prompt", "R1", "PARSE.ELLIPSIS",
                  "expand every ellipsis or use BETWEEN", "BROKEN SQL DRAFT"):
        assert token in user_prompt, token
    assert result["meta"]["repair_count"] == 1
    assert result["output"] == '{"ok": true}'


@test
def http_backend_localhost_allows_empty_key_and_per_tool_key():
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        return _FakeResponse(model="m")

    backend = HttpBackend(
        "http://127.0.0.1:8000/v1", "t2-dpo",
        api_key_env="HARNESS_TEST_LOCAL_KEY", timeout_s=5,
        models={"T4": "deepseek-chat"},
        base_urls={"T4": "https://api.deepseek.com/v1"},
        api_key_envs={"T4": "HARNESS_TEST_T4_KEY"},
    )
    env = {"HARNESS_TEST_LOCAL_KEY": "", "HARNESS_TEST_T4_KEY": "sk-t4-secret"}
    with mock.patch("harness.backends.http.urllib.request.urlopen", fake_urlopen), \
            mock.patch.dict(os.environ, env, clear=False):
        backend.generate("T2", "local prompt")
        backend.generate("T4", "remote prompt")
    assert len(requests) == 2
    local_headers = {k.lower(): v for k, v in requests[0].headers.items()}
    assert requests[0].full_url == "http://127.0.0.1:8000/v1/chat/completions"
    assert "authorization" not in local_headers, local_headers
    remote_headers = {k.lower(): v for k, v in requests[1].headers.items()}
    assert requests[1].full_url == "https://api.deepseek.com/v1/chat/completions"
    assert remote_headers.get("authorization") == "Bearer sk-t4-secret", remote_headers
    remote_payload = json.loads(requests[1].data.decode("utf-8"))
    assert remote_payload["model"] == "deepseek-chat"
    with mock.patch("harness.backends.http.urllib.request.urlopen", fake_urlopen), \
            mock.patch.dict(os.environ, {"HARNESS_TEST_T4_KEY": ""}, clear=False):
        try:
            backend.generate("T4", "remote prompt")
        except BackendError as exc:
            assert exc.code == "BACKEND.NO_KEY", exc.code
        else:
            raise AssertionError("expected BACKEND.NO_KEY for remote endpoint")


@test
def tools_strip_markdown_code_fences():
    protocol_json = json.dumps(protocol(), ensure_ascii=False)
    t2_backend = ScriptedBackend({"T2": [{"output": "```json\n" + protocol_json + "\n```"}]})
    t2_ctx = TaskContext()
    t2_result = ProtocolGenerator(t2_backend).run({"task": task()}, t2_ctx)
    assert t2_result.output["question"] == protocol()["question"]
    assert "```" in str(t2_ctx.extra.get("last_t2", ""))

    prose_backend = ScriptedBackend({"T2": [{"output": "Here it is:\n" + protocol_json + "\nDone"}]})
    prose_result = ProtocolGenerator(prose_backend).run({"task": task()}, TaskContext())
    assert len(prose_result.output) == 10

    sql = "SELECT * FROM seer_base;"
    t4_backend = ScriptedBackend({"T4": [{"output": {"sql": "```sql\n" + sql + "\n```"}}]})
    t4_ctx = TaskContext(criteria=[], bundle={"text": "Table: seer_base"})
    t4_result = SqlGenerator(t4_backend).run({}, t4_ctx)
    assert t4_result.output["sql"] == sql
    assert t4_ctx.extra.get("last_t4") is not None

    t5_backend = ScriptedBackend({"T5": [{"output": "```json\n[\"age\", \"sex\"]\n```"}]})
    t5_ctx = TaskContext()
    t5_result = CovariateExtractor(t5_backend).run({"protocol": protocol()}, t5_ctx)
    assert t5_result.output["covariates"] == ["age", "sex"]
    assert t5_ctx.extra.get("last_t5") is not None


@test
def compare_scripted_shows_baseline_fail_and_harness_pass():
    with tempfile.TemporaryDirectory() as tmp:
        baseline, harness = run_compare({}, tmp, backend_name="scripted")
        assert baseline.id.startswith("ep_B0_"), baseline.id
        assert harness.id.startswith("ep_H1_"), harness.id
        assert Path(baseline.report["episode_path"]).exists()
        assert Path(harness.report["episode_path"]).exists()
        base_counts = baseline.report["assertion_counts"]
        harness_counts = harness.report["assertion_counts"]
        assert base_counts["fail"] > 0, base_counts
        assert harness_counts["pass"] == 16, harness_counts
        assert harness_counts["fail"] == 0, harness_counts
        assert harness.report["repairs"] > 0, harness.report
        text = render_comparison(baseline, harness)
        assert "Baseline" in text and "Harness" in text
        assert "16/16" in text
        assert "PARSE.ELLIPSIS" in text
        assert "ep_B0_" in text and "ep_H1_" in text
        assert "python -m harness trace --episode" in text


@test
def http_local_outage_and_invalid_completion_are_distinct():
    backend = HttpBackend("http://localhost:8000/v1", "local", api_key_env="")
    for response, code in [(ConnectionRefusedError(), "BACKEND.UNREACHABLE"),
                           (_FakeResponse(None), "BACKEND.BAD_RESPONSE")]:
        with mock.patch("urllib.request.urlopen", side_effect=[response]):
            try:
                backend.generate("T2", "prompt")
            except BackendError as exc:
                assert exc.code == code, exc
            else:
                raise AssertionError(code)


@test
def repair_preserves_compact_json_and_limits_long_drafts():
    backend = HttpBackend("http://localhost:8000/v1", "local")
    ctx = {"extra": {"last_t2": {"question": "中文"}, "last_t4": "x" * 10000}}
    patches = [{"code": "CHECK", "instruction": "fix it"}]
    assert '{"question":"中文"}' in backend._repair_feedback("T2", ctx, patches)
    feedback = backend._repair_feedback("T4", ctx, patches)
    assert "[truncated]" in feedback and "CHECK" in feedback and len(feedback) < 4500


@test
def compare_http_continues_after_baseline_tool_error():
    seq = sequences_for("S1")

    def fenced(lang, content):
        return "Answer:\n```" + lang + "\r\n" + content + "\r\n```\nExplanation."

    responses = [
        _FakeResponse("not JSON"),
        _FakeResponse(fenced("json", json.dumps(seq["T2"][0]["output"])), "org/local-v1"),
        _FakeResponse(fenced("sql", seq["T4"][0]["output"]["sql"]), "remote-code"),
        _FakeResponse(fenced("json", json.dumps(seq["T5"][0]["output"])), "org/local-v1"),
    ]
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch("urllib.request.urlopen", side_effect=responses) as send, \
            mock.patch.dict(os.environ, {"HARNESS_API_KEY": "", "TEST_T4": "test"}), \
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
        status = main(["compare", "--backend", "http", "--out", tmp,
                       "--base-url", "http://localhost:8000/v1", "--model", "local",
                       "--t4-base-url", "https://models.test/v1", "--t4-model", "code",
                       "--t4-api-key-env", "TEST_T4"])
        text = stdout.getvalue()
        assert status == 2 and "T2.NOT_JSON" in text and "16/16" in text, text
        assert "remote-code" in text and "org/local-v1" in text and "skip=0" in text
        assert len(list(Path(tmp).glob("ep_*.json"))) == 2
        requests = [call.args[0] for call in send.call_args_list]
        assert [r.get_header("Authorization") for r in requests] == [None, None, "Bearer test", None]
        assert [json.loads(r.data)["model"] for r in requests] == ["local", "local", "code", "local"]

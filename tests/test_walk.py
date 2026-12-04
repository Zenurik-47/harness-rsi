import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from harness.walk import Walkthrough

from .registry import test


def _run(scenario, answers):
    queue = list(answers)
    def ask(_prompt):
        return queue.pop(0) if queue else ""
    out = tempfile.mkdtemp(prefix="walk_")
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = Walkthrough(scenario, out_dir=out, ask=ask).run()
    files = sorted(Path(out).glob("ep_*.json"))
    assert code == 0, code
    assert len(files) == 1, files
    episode = json.loads(files[0].read_text(encoding="utf-8"))
    return buf.getvalue(), episode, str(files[0])


@test
def walk_stops_at_every_stage_and_saves_episode():
    text, episode, path = _run("S2", [""] * 20)
    for token in ("第 1 步 · 冻结研究委托", "T1 试验检索", "T2 协议生成",
                  "协议结构门 V0", "T3 编码 / 变量包", "合成队列（内存）",
                  "T4 队列 SQL", "三层验证 V0 / V1 / V2", "L1 有界修复 · 第 1 轮",
                  "L1 有界修复 · 第 2 轮", "T5 统计协变量", "终验与汇总",
                  "episode 落盘"):
        assert token in text, token
    assert "pass=16 fail=0" in text
    assert len(episode["l1_rounds"]) == 2
    assert episode["report"]["repairs"] == 2
    assert all(v["status"] == "pass" for v in episode["verdicts"].values())
    assert path in text


@test
def walk_prompt_key_shows_template():
    text, _episode, _path = _run("S2", [""] * 2 + ["p"] + [""] * 20)
    assert "提示词模板  harness/prompts/t2_protocol.txt" in text
    assert "You are a clinical trials expert" in text


@test
def walk_can_skip_repair_and_keeps_failure():
    text, episode, _path = _run("S2", [""] * 7 + ["s"])
    assert "跳过修复" in text
    assert len(episode["l1_rounds"]) == 1
    assert episode["l1_rounds"][0]["skipped"]
    assert episode["report"]["repairs"] == 0
    assert any(v["status"] == "fail" for v in episode["verdicts"].values())
    assert "fail=" in text

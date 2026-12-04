from harness.demo import run_scenario
from harness.trace import render_trace

from .registry import test


@test
def trace_names_every_artifact_and_step():
    episode = run_scenario("S2", out_dir=".tmp/out")
    text = render_trace(episode)
    for token in ("[0] 冻结输入", "[1] T1", "[4] T3", "[6] T4",
                  "[7] 三层验证", "[8] L1", "[9] T5", "[10] 终验",
                  "episode.results.T4.output.sql", "episode.results.T5.output",
                  "R1", "R4", "缺 EXC-1"):
        assert token in text, token
    assert "修复后: V0=pass / V1=pass / V2=pass" in text


@test
def trace_step_filter_shows_one_section():
    episode = run_scenario("S1", out_dir=".tmp/out")
    text = render_trace(episode, only="t4")
    assert "[6] T4" in text
    assert "[1] T1" not in text
    assert "episode.results.T4.output.sql" in text

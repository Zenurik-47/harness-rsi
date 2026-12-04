from harness.demo import run_scenario

from .registry import test


@test
def s1_passes_all_sixteen_assertions():
    episode = run_scenario("S1", out_dir=".tmp/out")
    assert all(v["status"] == "pass" for v in episode.verdicts.values()), episode.verdicts
    assert len(episode.l1_rounds) == 0


@test
def s2_needs_two_repair_rounds_and_ends_green():
    episode = run_scenario("S2", out_dir=".tmp/out")
    assert len(episode.l1_rounds) == 2, episode.l1_rounds
    assert all(v["status"] == "pass" for v in episode.verdicts.values())
    rules = [p["rule"] for item in episode.l1_rounds for p in item.get("patches", [])]
    assert "R1" in rules and "R4" in rules, rules


@test
def s3_recalls_memory_and_repairs_protocol():
    episode = run_scenario("S3", out_dir=".tmp/out")
    assert episode.memory and episode.memory[0]["id"] == "ep_seed_001", episode.memory
    assert episode.report["t2_repair"]["fields_after"] == 10
    assert all(v["status"] == "pass" for v in episode.verdicts.values())


@test
def episode_roundtrip_keeps_verdicts(tmp_path=None):
    from harness.episode import Episode
    episode = run_scenario("S1", out_dir=".tmp/out")
    path = episode.report["episode_path"]
    loaded = Episode.load(path)
    assert loaded.id == episode.id
    assert set(loaded.verdicts) == {"V0", "V1", "V2"}

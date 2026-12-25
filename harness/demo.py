"""Three demo scenarios; each one is a scripted backend queue."""
from __future__ import annotations

import json
from pathlib import Path

from .backends.scripted import ScriptedBackend
from .dict.model import load_dictionary
from .layers.controller import Controller
from .layers.task_spec import TaskSpec
from .memory import Memory
from .tools import CodeMapper, CovariateExtractor, ProtocolGenerator, SqlGenerator, TrialSearch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def resolve_trials_path(config: dict = None, backend_name: str = "scripted") -> str:
    """Pick the configured trial store, falling back to the bundled registry."""
    config = config or {}
    fallback = ROOT / "knowledge" / "trials.json"
    if backend_name == "scripted":
        return str(fallback)
    search_cfg = config.get("search", {}) or {}
    configured = search_cfg.get("trials_path")
    if configured:
        target = Path(configured)
        if not target.is_absolute():
            candidate = ROOT / target
            if candidate.exists():
                target = candidate
        if target.exists():
            return str(target)
    return str(fallback)


def sequences_for(scenario: str) -> dict:
    protocol_ok = json.loads(_fixture("t2_ok.json"))
    protocol_bad = json.loads(_fixture("t2_bad.json"))
    sql_ok = _fixture("t4_ok.sql")
    sql_bad = _fixture("t4_bad0.sql")
    sql_fixed = _fixture("t4_fixed1.sql")
    covariates = ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]
    if scenario == "S1":
        return {"T2": [{"output": protocol_ok}],
                "T4": [{"output": {"sql": sql_ok}}],
                "T5": [{"output": covariates}]}
    if scenario == "S2":
        return {"T2": [{"output": protocol_ok}],
                "T4": [{"output": {"sql": sql_bad}, "variant": "defect-3"},
                       {"output": {"sql": sql_fixed}, "variant": "fix-round-1"},
                       {"output": {"sql": sql_ok}, "variant": "fix-round-2"}],
                "T5": [{"output": covariates}]}
    if scenario == "S3":
        return {"T2": [{"output": protocol_bad, "variant": "missing-field"},
                       {"output": protocol_ok, "variant": "repaired"}],
                "T4": [{"output": {"sql": sql_ok}}],
                "T5": [{"output": covariates}]}
    raise ValueError(f"unknown scenario {scenario}")


def build_backend(config: dict = None, backend_name: str = "scripted",
                  sequences: dict = None):
    """Build the same backend for the studio and the controller."""
    config = config or {}
    if backend_name == "scripted":
        if sequences is None:
            raise ValueError("scripted backend needs a sequences queue")
        return ScriptedBackend(sequences)
    if backend_name == "http":
        from .backends.http import HttpBackend
        http_cfg = config.get("http", {})
        return HttpBackend(http_cfg.get("base_url", "http://127.0.0.1:8000/v1"),
                           http_cfg.get("model", "local-model"),
                           http_cfg.get("api_key_env", "HARNESS_API_KEY"),
                           int(http_cfg.get("timeout_s", 120)),
                           models=http_cfg.get("models") or {},
                           base_urls=http_cfg.get("base_urls") or {},
                           api_key_envs=http_cfg.get("api_key_envs") or {},
                           cache_dir=http_cfg.get("cache_dir", ""))
    if backend_name == "tte":
        from .backends.tte import TTEBackend
        tte_cfg = config.get("tte", {})
        return TTEBackend(tte_cfg.get("base_url", "https://tteagent.com"),
                          int(tte_cfg.get("timeout_s", 120)),
                          tte_cfg.get("api_key_env", "TTE_API_KEY"))
    raise ValueError(f"unknown backend {backend_name}")


def build_controller(task: TaskSpec = None, sequences: dict = None,
                     config: dict = None, out_dir: str = ".tmp/out",
                     backend_name: str = "scripted", on_step=None,
                     dictionary=None, data_dict: dict = None,
                     l3_overrides: dict = None, backend=None) -> Controller:
    """Build the full controller/tool set once and share it with Studio."""
    config = config or {}
    if dictionary is None:
        dictionary_path = config.get("dict", {}).get(
            "path", str(ROOT / "knowledge" / "seer_vars.json"))
        target = Path(dictionary_path)
        if not target.is_absolute() and not target.exists():
            candidate = ROOT / target
            if candidate.exists():
                dictionary_path = str(candidate)
        dictionary = load_dictionary(dictionary_path)
    if data_dict is None:
        data_dict = json.loads((ROOT / "knowledge" / "data_dict.json").read_text(encoding="utf-8"))
    memory = Memory(path=str(Path(out_dir) / "episodes_memory.jsonl"))

    if backend is None:
        backend = build_backend(config, backend_name, sequences)

    vers = config.get("verifier", {})
    search_cfg = config.get("search", {})
    search_endpoint = search_cfg.get("endpoint", "")
    if backend_name == "tte" and not search_endpoint:
        search_endpoint = backend.search_endpoint
    tools = {
        "T1": TrialSearch(resolve_trials_path(config, backend_name),
                          endpoint=search_endpoint,
                          timeout_s=int(search_cfg.get("timeout_s", 30)),
                          api_key_env=search_cfg.get("api_key_env", "TTE_API_KEY"),
                          dataset=search_cfg.get("dataset", "")),
        "T2": ProtocolGenerator(backend),
        "T3": CodeMapper(dictionary, budget_tokens=int(config.get("dict", {}).get("budget_tokens", 1500))),
        "T4": SqlGenerator(backend),
        "T5": CovariateExtractor(backend),
    }
    return Controller(
        tools, dictionary, data_dict, memory=memory, out_dir=out_dir,
        max_rounds=int(vers.get("max_l1_rounds", 3)),
        max_patches=int(vers.get("max_patches", 3)),
        backend_name=backend_name, on_step=on_step,
        inject_episodic_hints=bool(vers.get("inject_episodic_hints", True)),
        l3_overrides=l3_overrides,
    )


def run_task(task: TaskSpec, sequences: dict, config: dict = None,
             out_dir: str = ".tmp/out", backend_name: str = "scripted",
             on_step=None, dictionary=None, data_dict: dict = None,
             scenario: str = None, t1_result=None,
             l3_overrides: dict = None, backend=None) -> object:
    """Run one controller episode for an arbitrary task and backend queue."""
    controller = build_controller(
        task, sequences, config, out_dir, backend_name, on_step,
        dictionary=dictionary, data_dict=data_dict,
        l3_overrides=l3_overrides, backend=backend,
    )
    return controller.run(task, scenario or task.scenario, t1_result=t1_result)


def run_scenario(scenario: str, config: dict = None, out_dir: str = ".tmp/out",
                 backend_name: str = "scripted", on_step=None) -> object:
    task = TaskSpec.from_dict(json.loads(_fixture("task_s1.json")))
    return run_task(task, sequences_for(scenario), config, out_dir, backend_name,
                    on_step=on_step, scenario=scenario)

"""Command line entry: demo / verify / dict / probe / test."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_config(path: str) -> dict:
    target = Path(path) if path else ROOT / "configs" / "default.json"
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def _apply_http_args(args, config: dict) -> None:
    http_cfg = config.setdefault("http", {})
    if getattr(args, "base_url", None):
        http_cfg["base_url"] = args.base_url
    if getattr(args, "model", None):
        http_cfg["model"] = args.model
    base_urls = http_cfg.setdefault("base_urls", {})
    models = http_cfg.setdefault("models", {})
    if getattr(args, "t4_base_url", None):
        base_urls["T4"] = args.t4_base_url
    if getattr(args, "t4_model", None):
        models["T4"] = args.t4_model
    if getattr(args, "t5_base_url", None):
        base_urls["T5"] = args.t5_base_url
    if getattr(args, "t5_model", None):
        models["T5"] = args.t5_model
    if getattr(args, "api_key_env", None):
        http_cfg["api_key_env"] = args.api_key_env
    api_key_envs = http_cfg.setdefault("api_key_envs", {})
    if getattr(args, "t4_api_key_env", None):
        api_key_envs["T4"] = args.t4_api_key_env
    if getattr(args, "t5_api_key_env", None):
        api_key_envs["T5"] = args.t5_api_key_env
    if getattr(args, "timeout", None):
        http_cfg["timeout_s"] = args.timeout


def cmd_demo(args) -> int:
    from .demo import run_scenario
    from .report import render
    config = _load_config(args.config)
    out_dir = args.out or str(ROOT / ".tmp" / "out")
    scenarios = ["S1", "S2", "S3"] if args.scenario in (None, "all") else [args.scenario]
    failed = 0
    for scenario in scenarios:
        episode = run_scenario(scenario, config, out_dir, args.backend)
        print(render(episode))
        print()
        if any(v.get("status") == "fail" for v in episode.verdicts.values()):
            failed += 1
    return 1 if failed else 0


def cmd_verify(args) -> int:
    from .episode import Episode
    from .report import render
    episode = Episode.load(args.episode)
    print(render(episode))
    return 1 if any(v.get("status") == "fail" for v in episode.verdicts.values()) else 0


def cmd_trace(args) -> int:
    from .episode import Episode
    from .trace import render_trace
    episode = Episode.load(args.episode)
    print(render_trace(episode, full=args.full, only=args.step, episode_path=args.episode))
    return 0


def cmd_run(args) -> int:
    from .studio import run
    config = _load_config(args.config)
    _apply_http_args(args, config)
    if args.search_endpoint:
        config.setdefault("search", {})["endpoint"] = args.search_endpoint
    tte_cfg = config.setdefault("tte", {})
    if args.tte_base_url:
        tte_cfg["base_url"] = args.tte_base_url
    if args.tte_timeout:
        tte_cfg["timeout_s"] = args.tte_timeout
    out_dir = args.out or str(ROOT / ".tmp" / "out")
    delivery_root = args.deliveries or str(ROOT / ".tmp" / "deliveries")
    step_review = False if getattr(args, "no_step_review", False) else None
    return run(config, out_dir, delivery_root, args.backend, verbose=args.verbose,
               step_review=step_review)


def cmd_compare(args) -> int:
    from .compare import render_comparison, render_modes, run_compare, run_modes
    config = _load_config(args.config)
    _apply_http_args(args, config)
    if args.search_endpoint:
        config.setdefault("search", {})["endpoint"] = args.search_endpoint
    if getattr(args, "tte_base_url", None):
        config.setdefault("tte", {})["base_url"] = args.tte_base_url
    if getattr(args, "tte_timeout", None):
        config.setdefault("tte", {})["timeout_s"] = args.tte_timeout
    out_dir = args.out or str(ROOT / ".tmp" / "out")
    raw_modes = getattr(args, "modes", "B0,H1") or "B0,H1"
    modes = [item.strip().upper() for item in raw_modes.split(",") if item.strip()]
    if modes == ["B0", "H1"]:
        baseline, harness = run_compare(config, out_dir, args.backend, args.task)
        print(render_comparison(baseline, harness))
        if baseline.report.get("error") or harness.report.get("error"):
            return 2
        counts = harness.report.get("assertion_counts", {})
        return 0 if int(counts.get("fail", 0)) == 0 else 1
    results = run_modes(config, out_dir, args.backend, args.task, modes=modes)
    print(render_modes(results))
    episodes = list(results.values())
    if any(episode.report.get("error") for episode in episodes):
        return 2
    counts = (episodes[-1].report or {}).get("assertion_counts", {}) if episodes else {}
    return 0 if int(counts.get("fail", 0)) == 0 else 1


def cmd_dict(args) -> int:
    from .dict.ingest import ingest_file
    from .dict.model import load_dictionary, save_dictionary
    if args.action == "ingest":
        dictionary = ingest_file(args.file, dict_version=args.version or "")
        out = args.out or str(ROOT / "knowledge" / "seer_vars.json")
        save_dictionary(dictionary, out)
        coded = sum(1 for v in dictionary.variables if v.domain_type != "unknown")
        rows = sum(len(v.domain.get("codes", [])) for v in dictionary.variables)
        print(f"variables={len(dictionary.variables)} with_codes={coded} code_rows={rows}")
        print(f"saved={out}")
        for warning in dictionary.warnings:
            print("warning:", warning)
        return 0
    if args.action == "review":
        dictionary = load_dictionary(args.file or str(ROOT / "knowledge" / "seer_vars.json"))
        low = [v for v in dictionary.variables if v.confidence < 0.8]
        print(f"variables={len(dictionary.variables)} low_confidence={len(low)}")
        for var in low[:40]:
            print(f"  {var.confidence:.2f} {var.name}  p{var.provenance.get('page')}  {var.label[:50]}")
        return 0
    return 2


def cmd_trials(args) -> int:
    from .trials_ingest import ingest_ctg_dir
    if args.action == "ingest":
        summary = ingest_ctg_dir(args.src, args.out, int(args.limit or 0))
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    return 2


def cmd_probe(args) -> int:
    config = _load_config(args.config)
    backend = config.get("backend", "scripted")
    report = {"config": str(args.config or ROOT / "configs" / "default.json"),
              "backend": backend,
              "dict_path": config.get("dict", {}).get("path"),
              "dict_exists": Path(config.get("dict", {}).get("path", "")).exists() if config.get("dict", {}).get("path") else False}
    if backend == "http":
        import os
        http_cfg = config.get("http", {})
        key_env = http_cfg.get("api_key_env", "HARNESS_API_KEY")
        report["base_url"] = http_cfg.get("base_url")
        report["model"] = http_cfg.get("model")
        report["api_key_env"] = key_env
        report["api_key_present"] = bool(os.environ.get(key_env))
        report["note"] = "set the key and run a demo with --backend http to hit the endpoint"
    if backend == "tte":
        tte_cfg = config.get("tte", {})
        base = str(tte_cfg.get("base_url", "https://tteagent.com")).rstrip("/")
        report["tte_base_url"] = base
        report["search_endpoint"] = base + "/search"
        report["generate_endpoint"] = base + "/generate"
        report["timeout_s"] = tte_cfg.get("timeout_s", 120)
        report["note"] = "native TTE endpoints: /search, /generate, /analyze/pseudocode, /analyze/covariates"
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


def cmd_test(args) -> int:
    from tests.registry import main as run_tests
    return run_tests()


def cmd_l3_split(args) -> int:
    from .l3.split import build_split_manifest
    manifest = build_split_manifest(
        args.src, args.out,
        per_split=int(args.per_split), seed=int(args.seed), mode=args.mode)
    summary = {
        "out": str(args.out),
        "per_split": int(args.per_split),
        "seed": int(args.seed),
        "counts": {
            name: len(manifest.get("splits", {}).get(name, []))
            for name in ("selftest", "dev", "holdout")
        },
        "oncology": {
            name: sum(1 for task in manifest.get("splits", {}).get(name, [])
                      if task.get("is_oncology"))
            for name in ("selftest", "dev", "holdout")
        },
        "manifest_sha256": manifest.get("manifest_sha256", ""),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_l3_run(args) -> int:
    from .l3.runner import run_l3
    config = _load_config(args.config)
    _apply_http_args(args, config)
    if getattr(args, "search_endpoint", None):
        config.setdefault("search", {})["endpoint"] = args.search_endpoint
    if getattr(args, "tte_base_url", None):
        config.setdefault("tte", {})["base_url"] = args.tte_base_url
    if getattr(args, "tte_timeout", None):
        config.setdefault("tte", {})["timeout_s"] = args.tte_timeout
    out_dir = args.out or str(ROOT / ".tmp" / "l3_run")
    archive = run_l3(
        manifest_path=args.manifest,
        config=config,
        out_dir=out_dir,
        generations=int(args.generations),
        candidates=int(args.candidates),
        backend_name=args.backend,
        allow_mock=bool(getattr(args, "allow_mock", False)),
    )
    summary = {
        "out_dir": archive.get("out_dir"),
        "archive_path": archive.get("archive_path"),
        "report_path": archive.get("report_path"),
        "backend": archive.get("backend"),
        "candidate_count": archive.get("candidate_count", 0),
        "promoted": [
            item.get("candidate_id")
            for item in archive.get("lineage", []) or []
        ],
        "final_parent": archive.get("final_parent"),
        "proposal_errors": archive.get("proposal_errors", []),
        "stop_reason": archive.get("stop_reason"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["proposal_errors"] else 0


def main(argv=None) -> int:
    try:  # Windows default console encoding mangles Chinese report text
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(prog="python -m harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="run a demo scenario")
    p_demo.add_argument("--scenario", choices=["S1", "S2", "S3", "all"], default="all")
    p_demo.add_argument("--out", default=None)
    p_demo.add_argument("--config", default=None)
    p_demo.add_argument("--backend", choices=["scripted", "http", "tte"], default="scripted")
    p_demo.set_defaults(func=cmd_demo)

    p_verify = sub.add_parser("verify", help="re-render a recorded episode")
    p_verify.add_argument("--episode", required=True)
    p_verify.set_defaults(func=cmd_verify)

    p_trace = sub.add_parser("trace", help="explain a recorded episode step by step")
    p_trace.add_argument("--episode", required=True)
    p_trace.add_argument("--full", action="store_true", help="print full protocol/SQL")
    p_trace.add_argument("--step", default=None,
                         help="task|t1|t2|gate|t3|data|t4|verify|l1|t5|final|trace|map")
    p_trace.set_defaults(func=cmd_trace)

    p_run = sub.add_parser("run", help="interactive study workspace")
    p_run.add_argument("--out", default=None)
    p_run.add_argument("--deliveries", default=None)
    p_run.add_argument("--config", default=None)
    p_run.add_argument("--backend", choices=["scripted", "http", "tte"], default="scripted")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL for T2/T5")
    p_run.add_argument("--model", default=None, help="model id for T2/T5")
    p_run.add_argument("--t5-base-url", default=None, help="separate base URL for the covariates model")
    p_run.add_argument("--t5-model", default=None, help="separate model id for T5")
    p_run.add_argument("--t4-base-url", default=None, help="separate base URL for the code model")
    p_run.add_argument("--t4-model", default=None, help="separate model id for T4")
    p_run.add_argument("--api-key-env", default=None, help="environment variable holding the API key")
    p_run.add_argument("--t4-api-key-env", default=None, help="environment variable holding the T4 API key")
    p_run.add_argument("--t5-api-key-env", default=None, help="environment variable holding the T5 API key")
    p_run.add_argument("--timeout", type=int, default=None, help="per-call timeout in seconds")
    p_run.add_argument("--search-endpoint", default=None, help="POST endpoint for T1 retrieval")
    p_run.add_argument("--tte-base-url", default=None, help="native TTE service base URL (default https://tteagent.com)")
    p_run.add_argument("--tte-timeout", type=int, default=None, help="per-call timeout for native TTE endpoints")
    p_run.add_argument("--verbose", action="store_true", help="show verification findings and repair rules")
    p_run.add_argument("--no-step-review", action="store_true",
                       help="skip the per-step natural-language HITL checkpoints")
    p_run.set_defaults(func=cmd_run)

    p_compare = sub.add_parser("compare", help="same-case A/B comparison: baseline B0 vs harness H1")
    p_compare.add_argument("--out", default=None)
    p_compare.add_argument("--config", default=None)
    p_compare.add_argument("--task", default=None, help="task JSON path (default fixtures/task_s1.json)")
    p_compare.add_argument("--backend", choices=["scripted", "http", "tte"], default="scripted")
    p_compare.add_argument("--base-url", default=None, help="OpenAI-compatible base URL for T2/T5")
    p_compare.add_argument("--model", default=None, help="model id for T2/T5")
    p_compare.add_argument("--t4-base-url", default=None, help="separate base URL for the code model")
    p_compare.add_argument("--t4-model", default=None, help="separate model id for T4")
    p_compare.add_argument("--t5-base-url", default=None, help="separate base URL for the covariates model")
    p_compare.add_argument("--t5-model", default=None, help="separate model id for T5")
    p_compare.add_argument("--api-key-env", default=None, help="environment variable holding the API key")
    p_compare.add_argument("--t4-api-key-env", default=None, help="environment variable holding the T4 API key")
    p_compare.add_argument("--t5-api-key-env", default=None, help="environment variable holding the T5 API key")
    p_compare.add_argument("--timeout", type=int, default=None, help="per-call timeout in seconds")
    p_compare.add_argument("--search-endpoint", default=None, help="POST endpoint for T1 retrieval")
    p_compare.add_argument("--tte-base-url", default=None, help="native TTE service base URL")
    p_compare.add_argument("--tte-timeout", type=int, default=None, help="per-call timeout for TTE")
    p_compare.add_argument("--modes", default="B0,H1",
                           help="comma-separated ablation modes (default B0,H1; e.g. B0,B1,B2,B3)")
    p_compare.set_defaults(func=cmd_compare)

    p_dict = sub.add_parser("dict", help="dictionary ingestion")
    p_dict.add_argument("action", choices=["ingest", "review"])
    p_dict.add_argument("--file", default=None)
    p_dict.add_argument("--out", default=None)
    p_dict.add_argument("--version", default=None)
    p_dict.set_defaults(func=cmd_dict)

    p_trials = sub.add_parser("trials", help="ClinicalTrials.gov trial corpus tools")
    p_trials_sub = p_trials.add_subparsers(dest="action", required=True)
    p_trials_ingest = p_trials_sub.add_parser(
        "ingest", help="ingest CTG v2 NCT*.json files into SQLite FTS5")
    p_trials_ingest.add_argument("--src", required=True, help="directory with NCT*.json files")
    p_trials_ingest.add_argument("--out", required=True, help="output SQLite path")
    p_trials_ingest.add_argument("--limit", type=int, default=0,
                                 help="ingest only the first N sorted files (0 = all)")
    p_trials_ingest.set_defaults(func=cmd_trials)

    p_probe = sub.add_parser("probe", help="inspect backend configuration")
    p_probe.add_argument("--config", default=None)
    p_probe.set_defaults(func=cmd_probe)

    p_test = sub.add_parser("test", help="run the test suite")
    p_test.set_defaults(func=cmd_test)

    p_l3 = sub.add_parser("l3", help="L3 cross-generation harness evolution")
    p_l3_sub = p_l3.add_subparsers(dest="action", required=True)

    p_l3_split = p_l3_sub.add_parser(
        "split", help="build disjoint selftest/dev/holdout split manifest")
    p_l3_split.add_argument("--src", help="standard.jsonl path (required in standard mode)")
    p_l3_split.add_argument("--mode", choices=["standard", "seer-oncology"], default="standard")
    p_l3_split.add_argument("--out", required=True, help="output split manifest JSON")
    p_l3_split.add_argument("--per-split", type=int, default=6)
    p_l3_split.add_argument("--seed", type=int, default=42)
    p_l3_split.set_defaults(func=cmd_l3_split)

    p_l3_run = p_l3_sub.add_parser("run", help="run L3 evolution")
    p_l3_run.add_argument("--manifest", required=True, help="split manifest JSON")
    p_l3_run.add_argument("--config", default=None)
    p_l3_run.add_argument("--out", default=None)
    p_l3_run.add_argument("--generations", type=int, default=1)
    p_l3_run.add_argument("--candidates", type=int, default=2)
    p_l3_run.add_argument("--backend", choices=["http", "tte", "scripted"],
                          default="http")
    p_l3_run.add_argument("--allow-mock", action="store_true",
                          help="allow mock/scripted backends for unit testing")
    p_l3_run.add_argument("--base-url", default=None)
    p_l3_run.add_argument("--model", default=None)
    p_l3_run.add_argument("--t4-base-url", default=None)
    p_l3_run.add_argument("--t4-model", default=None)
    p_l3_run.add_argument("--t5-base-url", default=None)
    p_l3_run.add_argument("--t5-model", default=None)
    p_l3_run.add_argument("--api-key-env", default=None)
    p_l3_run.add_argument("--t4-api-key-env", default=None)
    p_l3_run.add_argument("--t5-api-key-env", default=None)
    p_l3_run.add_argument("--timeout", type=int, default=None)
    p_l3_run.add_argument("--search-endpoint", default=None)
    p_l3_run.add_argument("--tte-base-url", default=None)
    p_l3_run.add_argument("--tte-timeout", type=int, default=None)
    p_l3_run.set_defaults(func=cmd_l3_run)

    args = parser.parse_args(argv)
    if args.func == cmd_l3_split and args.mode == "standard" and not args.src:
        parser.error("--src is required in standard mode")
    return args.func(args)

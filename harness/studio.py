"""Interactive research studio.

The flow follows the paper: retrieve registered trials, show each trial as a
comparison question with its treatment arms, let the user combine arms from
several trials into one new target trial, then run the five-tool pipeline.

By default the screen shows stages, real elapsed time and the final assertion
count. Verifier findings and repair rules are only shown with --verbose.
"""
from __future__ import annotations

import copy
import json
import shutil
import textwrap
import time
from pathlib import Path

from .backends.base import BackendError
from .contracts import TaskContext, ToolError
from .demo import build_backend, build_controller, resolve_trials_path
from .layers.controller import latest_result, parse_step_directives
from .layers.task_spec import TaskSpec
from .synthesis import (_outcomes_from_protocol, flatten_arms, parse_selection, synthesize,
                        synthesize_with_model)
from .tools.t1_search import TrialSearch

ROOT = Path(__file__).resolve().parent.parent
RULE = "=" * 72
THIN = "-" * 72


class StudioExit(Exception):
    """The user cancelled, or the run cannot continue."""


def _meta(result) -> dict:
    meta = result.meta
    return meta if isinstance(meta, dict) else meta.to_dict()


def _counts(verdicts: dict) -> dict:
    counts = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}
    for verdict in verdicts.values():
        for finding in verdict.findings:
            counts[finding.status] = counts.get(finding.status, 0) + 1
    return counts


def _counts_text(counts: dict) -> str:
    total = sum(counts.values())
    return (f"{counts.get('pass', 0)}/{total} pass"
            f" | {counts.get('fail', 0)} fail"
            f" | {counts.get('warn', 0)} warn"
            f" | {counts.get('skip', 0)} skip")


def _criteria(age_floor: int, design: dict = None) -> list:
    modalities = set((design or {}).get("modalities") or [])
    surgery_only = bool(modalities) and modalities <= {"bcs", "mastectomy"}
    treatment = ("Breast-conserving surgery or mastectomy of the primary site."
                 if surgery_only else
                 "Receipt of one of the treatment strategies under study.")
    return [
        {"id": "INC-1", "text": "Female patients (Sex = 2)."},
        {"id": "INC-2", "text": f"Age {age_floor} years or older at diagnosis."},
        {"id": "INC-3", "text": "Tumor size between 10 and 50 mm."},
        {"id": "INC-4", "text": treatment},
        {"id": "INC-5", "text": "Treatment started within 6 months of diagnosis."},
        {"id": "EXC-1", "text": "Non-malignant behavior (Behavior code not 3)."},
        {"id": "EXC-2", "text": "Unknown extent of disease (EOD extent 99)."},
    ]


def _eligibility(criteria: list) -> str:
    lines = ["* Inclusion Criteria:"]
    lines += [f"* {c['text']}" for c in criteria if c["id"].startswith("INC")]
    lines += ["* Exclusion Criteria:"]
    lines += [f"* {c['text']}" for c in criteria if c["id"].startswith("EXC")]
    return "\n".join(lines)


def build_task(disease: str, design: dict, backend_name: str = "scripted") -> TaskSpec:
    criteria = _criteria(design["age_floor"], design) if backend_name == "scripted" else []
    return TaskSpec(
        scenario="STUDIO_MULTI",
        disease=disease,
        treatments=list(design["treatments"]),
        criteria=criteria,
        question=design["question"],
        references=list(design["references"]),
    )


def build_protocol(task: TaskSpec, design: dict, base: dict) -> dict:
    protocol = json.loads(json.dumps(base))
    protocol["question"] = design["question"]
    protocol["enrollment_count"] = design["expected"]
    protocol["treatments"] = [
        {"group": f"Arm {i + 1}: {name}", "treatment": name}
        for i, name in enumerate(design["treatments"])
    ]
    protocol["eligibility"] = _eligibility(task.criteria)
    protocol["allocation"] = "Randomized"
    protocol["intervention_model"] = "Parallel Assignment"
    protocol["masking"] = "None (Open Label)"
    return protocol


def _drop_exc1_block(sql: str) -> str:
    start = sql.find("-- @criterion: EXC-1")
    if start < 0:
        return sql
    end = sql.find("-- @criterion: EXC-2", start)
    if end < 0:
        return sql
    return sql[:start] + sql[end:]


def build_sequences(design: dict, protocol: dict) -> dict:
    base_sql = (ROOT / "fixtures" / "t4_ok.sql").read_text(encoding="utf-8")
    clean_sql = base_sql.replace("Age_at_diagnosis >= 40", f"Age_at_diagnosis >= {design['age_floor']}")
    bad_sql = clean_sql.replace(f"Age_at_diagnosis >= {design['age_floor']}", "Age_at_diagnosis >= 40")
    if design["age_floor"] == 40 and "mastectomy" in design["modalities"]:
        bad_sql = bad_sql.replace("    OR (Surgery_type IN ('20','30','40'))",
                                  "    OR (Surgery_type IN ('20','21','22','30','40'))")
        bad_sql = _drop_exc1_block(bad_sql)
    bad_t2 = json.loads(json.dumps(protocol))
    if design["age_floor"] >= 65:
        bad_t2.pop("handling_interim_events", None)
    return {
        "T2": [
            {"output": bad_t2, "variant": "missing-interim"},
            {"output": protocol, "variant": "repaired"},
            {"output": protocol, "variant": "stable"},
        ],
        "T4": (
            [{"output": {"sql": clean_sql}, "variant": "clean"}]
            if design["age_floor"] >= 65
            else [
                {"output": {"sql": bad_sql}, "variant": "defect"},
                {"output": {"sql": clean_sql}, "variant": "fixed-1"},
                {"output": {"sql": clean_sql}, "variant": "fixed-2"},
            ]
        ),
        "T5": [{"output": ["age", "sex", "tumor_size", "surgery_type", "behavior_code"]}],
    }


class Studio:
    def __init__(self, config: dict, out_dir: str, delivery_root: str,
                 backend_name: str = "scripted", verbose: bool = False, ask=None,
                 step_review: bool = None):
        self.config = config
        self.out_dir = out_dir
        self.delivery_root = delivery_root
        self.backend_name = backend_name
        self.verbose = verbose
        self.ask = ask or input
        if step_review is None:
            step_review = backend_name != "scripted"
        self.step_review = bool(step_review)
        self._undo_stack = []
        self.config_dir = Path(config.get("_path", ".")).resolve().parent
        search = config.get("search", {})
        endpoint = search.get("endpoint", "")
        timeout_s = int(search.get("timeout_s", 30))
        if backend_name == "tte" and not endpoint:
            tte_cfg = config.get("tte", {})
            base = str(tte_cfg.get("base_url", "https://tteagent.com")).rstrip("/")
            endpoint = base + "/search"
            timeout_s = int(tte_cfg.get("timeout_s", timeout_s))
        self.search = TrialSearch(
            trials_path=resolve_trials_path(config, backend_name),
            endpoint=endpoint,
            timeout_s=timeout_s,
            api_key_env=search.get("api_key_env", "TTE_API_KEY"),
            dataset=search.get("dataset", ""),
        )
        self.backend = (build_backend(config, backend_name)
                        if backend_name != "scripted" else None)
        self.task = None
        self.trials = []
        self.arms = []
        self.selected = []
        self.design = None
        self.dictionary = None
        self.dictionary_label = ""
        self.episode = None
        self.controller = None
        self.stage_no = 0
        self.step = 0
        self._last_tick = time.perf_counter()
        self._t1_event = None
        self._gate_event = None
        self._repair_rounds = 0

    # --------------------------------------------------------------- plumbing
    def _mark(self) -> None:
        self._last_tick = time.perf_counter()

    def _paragraph(self, label: str, text: str, width: int = 68) -> None:
        body = textwrap.wrap(" ".join(str(text).split()), width=width) or [""]
        first = f"    {label:<15}{body[0]}" if label else f"    {body[0]}"
        print(first)
        for line in body[1:]:
            print(f"    {'':<12}{line}")

    def _stage(self, title: str, detail: str = "") -> None:
        now = time.perf_counter()
        elapsed = now - self._last_tick
        self._last_tick = now
        self.stage_no += 1
        print(f"  [{self.stage_no:02d}] {title:<34} {elapsed:6.3f}s")
        if detail:
            print(f"       {detail}")

    def _banner(self) -> None:
        print(RULE)
        print("  Harness research studio")
        print(RULE)
        print("  Retrieval finds registered trials. Each arm is a treatment strategy.")
        print("  Combine arms from one or more trials into a new target trial, then")
        print("  the pipeline drafts the protocol, cohort SQL and analysis plan.")
        if self.backend_name == "http":
            print("  Backend: live HTTP model calls. Timings include network and generation.")
        elif self.backend_name == "tte":
            base = str(self.config.get("tte", {}).get("base_url", "https://tteagent.com")).rstrip("/")
            print(f"  Backend: TTE native endpoints ({base}). Retrieval and generation")
            print("           are live calls; timings include network and generation.")
        else:
            print("  Backend: scripted demo fixtures. Answers are pre-computed; timings")
            print("           are real local time, not model latency.")
        if self.verbose:
            print("  Verification detail: on (--verbose).")
        print()

    # ------------------------------------------------------------------- flow
    def run(self) -> int:
        try:
            self._flow()
        except StudioExit as exc:
            print(f"\n  Run stopped: {exc}. No delivery was written.")
            return 130 if "cancel" in str(exc).lower() else 2
        except (ToolError, BackendError) as exc:
            hint = (" TTE generation may be unavailable; "
                    "use --backend http or --backend scripted."
                    if self.backend_name == "tte" else "")
            print(f"\n  Run failed: {exc}.{hint} No delivery was written.")
            return 2
        return 0

    def _flow(self) -> None:
        self._banner()
        disease = self._ask_disease()
        self._mark()
        trials = self._search(disease)
        if not trials:
            raise StudioExit("no reference trials matched this disease")
        self.trials = trials
        self.arms = flatten_arms(trials)
        self._stage("Searching registered trials",
                    f"{len(trials)} candidate protocols | {len(self.arms)} treatment arms | source {self._search_source}")
        self._print_trials()
        self.selected = self._choose_arms()
        self._mark()
        self.design = self._synthesize(disease)
        self._stage("Synthesizing a new target trial",
                    f"{len(self.selected)} arms from {len(self.design['references'])} trial(s)"
                    f" | {self.design.get('method', self.design.get('source', ''))}")
        self._print_synthesis()
        self._check_scripted_capability()
        self.dictionary = self._load_dictionary()
        self.task = build_task(disease, self.design, backend_name=self.backend_name)
        self._print_lock()
        if self._ask_confirm() is False:
            raise StudioExit("cancelled by user")
        protocol = None
        sequences = None
        if self.backend_name == "scripted":
            base = json.loads((ROOT / "fixtures" / "t2_ok.json").read_text(encoding="utf-8"))
            protocol = build_protocol(self.task, self.design, base)
            sequences = build_sequences(self.design, protocol)
        data_dict = self._load_data_dict()
        print("\n  Agent: running the study. Verification findings stay hidden unless")
        print("         you started with --verbose.\n")
        controller = build_controller(
            self.task, sequences, self.config, self.out_dir,
            backend_name=self.backend_name, on_step=self._on_step,
            dictionary=self.dictionary, data_dict=data_dict,
        )
        self.controller = controller
        episode = controller.run(
            self.task, scenario=self.task.scenario, t1_result=self._t1_event)
        self.episode = episode
        self._revision_loop(controller, episode)
        paths = self._write_delivery(episode, protocol)
        self._print_delivery(paths)

    def _ask_disease(self) -> str:
        print("  What disease should the extract cover?")
        while True:
            raw = self.ask("Disease> ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise StudioExit("cancelled by user")
            if raw:
                break
            print("  Enter a disease, for example breast cancer.")
        if "breast" not in raw.lower() and not getattr(self.search, "is_sqlite", False):
            print("  Note: the bundled registry and code tables cover breast cancer in this build.")
        return raw

    def _search(self, disease: str):
        try:
            result = self.search.run({"disease": disease, "top_k": 5}, TaskContext())
        except ToolError as exc:
            print(f"  Search failed: {exc.detail or exc.code}")
            raise StudioExit("search endpoint unavailable")
        self._t1_event = result
        self._search_source = result.output.get("source", "registry")
        return result.output.get("trials", [])

    def _print_trials(self) -> None:
        print()
        print(f"  {len(self.trials)} registered protocols found. Each card is one record;")
        print("  the arms below it are the treatment strategies you can combine.")
        for index, trial in enumerate(self.trials, 1):
            print()
            print(f"  [{index}] {trial['nct_id']}  {trial['title']}")
            self._paragraph("Question", trial.get("question") or trial.get("summary", ""), 64)
            for arm in trial.get("arms") or []:
                print(f"      {arm['id']:<4}{arm['name']}  [{arm.get('modality', 'other')}, age {arm.get('age_floor', 40)}+]")

    def _choose_arms(self):
        print()
        print("  Select the arms to use as design evidence. You can mix arms from")
        print("  different trials. Example: 1a,1b,4a")
        while True:
            raw = self.ask("Arms> ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise StudioExit("cancelled by user")
            selected, bad = parse_selection(raw, self.arms)
            if bad:
                print(f"  Not a valid arm id: {', '.join(bad)}")
                continue
            if len(selected) < 2:
                print("  Select at least two arms to define a comparison.")
                continue
            if len(selected) > 6:
                print("  Select at most six arms.")
                continue
            return selected

    def _synthesize(self, disease: str) -> dict:
        if self.backend_name == "scripted":
            return synthesize(disease, self.selected)
        return synthesize_with_model(self.backend, disease, self.selected)

    def _check_scripted_capability(self) -> None:
        if self.backend_name != "scripted":
            return
        modalities = {arm.get("modality", "other") for arm in self.selected}
        if not {"bcs", "mastectomy"} <= modalities:
            raise StudioExit(
                "the bundled scripted fixture writes one cohort SQL for a bcs versus "
                "mastectomy comparison; this selection needs a live model. "
                "Re-run with --backend http or --backend tte"
            )

    def _print_synthesis(self) -> None:
        design = self.design
        print()
        print(THIN)
        print("  NEW TARGET TRIAL")
        print(THIN)
        self._paragraph("Question", design["question"])
        self._paragraph("Arms", "; ".join(arm["name"] for arm in self.selected))
        self._paragraph("Design", design["design"])
        self._paragraph("Outcomes", ", ".join(design["outcomes"]))
        self._paragraph("Evidence", f"{len(design['references'])} registered trial(s), no single one tests this comparison")
        for reference in design["references"]:
            print(f"      {reference['nct_id']}  arms {', '.join(reference['arm_ids'])}")
        method = design.get("method") or design.get("source") or "unknown"
        model = design.get("model") or "n/a"
        latency = int(design.get("latency_ms") or 0)
        self._paragraph("Method", f"{method} | model {model} | {latency} ms")
        self._paragraph("Rationale", design["rationale"])

    def _load_dictionary(self):
        from .dict.model import load_dictionary
        path = self.config.get("dict", {}).get("path", "knowledge/seer_vars.json")
        resolved = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
        self.dictionary_label = resolved.name
        return load_dictionary(str(resolved))

    def _load_data_dict(self) -> dict:
        data = json.loads((ROOT / "knowledge" / "data_dict.json").read_text(encoding="utf-8"))
        if self.backend_name == "scripted":
            data["expected_eligible"] = self.design["expected"]
        else:
            configured = self.config.get("expected_eligible")
            for key in ("data", "dataset", "data_dict"):
                section = self.config.get(key)
                if isinstance(section, dict) and "expected_eligible" in section:
                    configured = section.get("expected_eligible")
            data["expected_eligible"] = configured
        return data

    def _print_lock(self) -> None:
        print()
        print(THIN)
        print("  Study locked")
        print(THIN)
        self._paragraph("Disease", self.task.disease)
        self._paragraph("Comparison", " vs ".join(self.design["treatments"]))
        if self.backend_name == "scripted":
            cohort = (f"women aged {self.design['age_floor']}+; "
                      f"expected eligible = {self.design['expected']}")
        else:
            cohort = f"age {self.design['age_floor']}+ (dynamic protocol criteria)"
        self._paragraph("Cohort", cohort)
        self._paragraph("Dictionary", self.dictionary_label)
        self._paragraph("Extract", "synthetic seer_base (200 rows; demo schema)")
        if self.backend_name == "http":
            backend_label = "live HTTP model calls"
        elif self.backend_name == "tte":
            backend_label = "TTE native endpoints"
        else:
            backend_label = "scripted demo fixtures"
        self._paragraph("Backend", backend_label)

    def _ask_confirm(self):
        raw = self.ask("\nProceed with this design? [Enter=yes, q=cancel]: ").strip().lower()
        if raw in ("q", "quit", "exit"):
            return False
        return True

    def _revision_loop(self, controller, episode) -> None:
        prompt = "Revise with Agent? [Enter=deliver, type instruction to revise, q=cancel]: "
        while True:
            try:
                raw = self.ask(prompt)
            except AssertionError as exc:
                # Legacy scripted drivers signal exhausted input this way.
                if str(exc) != "unexpected prompt: " + prompt:
                    raise
                return
            except (EOFError, StopIteration, IndexError):
                return
            instruction = (raw or "").strip()
            if not instruction:
                return
            if instruction.lower() in ("q", "quit", "exit"):
                raise StudioExit("cancelled by user")
            try:
                episode, record = controller.revise(episode, instruction)
            except (ToolError, BackendError) as exc:
                print(f"  Revision failed ({exc.code}). Previous version retained. "
                      "Retry or press Enter to deliver.")
                continue
            self.episode = episode
            counts = episode.report.get("assertion_counts", {})
            print(f"  Revision {record.get('revision')} [{record.get('target_tool')}]: "
                  f"{_counts_text(counts)}")

    # -------------------------------------------------------------- rendering
    def _on_step(self, event: dict):
        stage = event.get("stage")
        self.step += 1
        handler = getattr(self, f"_show_{stage}", None)
        if handler:
            handler(event)
        if self.step_review and stage in ("t2", "t3", "t4", "t5"):
            return self._step_checkpoint(stage, event)
        return None

    # ----------------------------------------------------------- step review
    def _step_summary(self, step: str, result) -> str:
        output = getattr(result, "output", None) if result is not None else None
        if step == "T2":
            data = output if isinstance(output, dict) else {}
            question = " ".join(str(data.get("question") or "").split())[:100]
            return f"{len(data)} fields | {question}"
        if step == "T3":
            data = output if isinstance(output, dict) else {}
            bundle = data.get("bundle") or {}
            names = [str(v.get("sql_name") or v.get("name") or "")
                     for v in (bundle.get("variables") or [])]
            return f"{len(names)} variables | {', '.join(names[:8])}"
        if step == "T4":
            data = output if isinstance(output, dict) else {}
            sql = str(data.get("sql") or "")
            preview = " ".join(sql.split())[:140]
            return f"{len(sql)} chars | {preview}"
        if step == "T5":
            data = output if isinstance(output, dict) else {}
            covariates = data.get("covariates") or []
            return (f"{len(covariates)} covariates | "
                    f"{', '.join(str(c) for c in covariates[:10])}")
        return str(output)[:160]

    def _print_step_preview(self, step: str, result) -> None:
        print(f"    Step {step} preview: {self._step_summary(step, result)}")

    def _deterministic_intent(self, step: str, text: str) -> dict:
        fields = []
        lowered = text.lower()
        for token in ("timeFrame", "eligibility", "question", "treatments",
                      "primary_outcomes", "secondary_outcomes",
                      "handling_interim_events", "covariates", "sql", "Sex",
                      "Age_at_diagnosis", "Tumor_Size_Summary_2016"):
            if token.lower() in lowered and token not in fields:
                fields.append(token)
        intent = {
            "target_step": step,
            "summary": text[:240] or f"edit {step}",
            "fields_affected": fields,
            "instruction": text,
        }
        if step.upper() == "T3":
            add, remove = parse_step_directives(text)
            intent["directives"] = {"add": add, "remove": remove}
        return intent

    def _translate_intent(self, step: str, instruction: str,
                          current_summary: str) -> dict:
        text = str(instruction or "").strip()
        if self.backend is not None:
            from .backends.http import HttpBackend
            if isinstance(self.backend, HttpBackend):
                try:
                    prompt = (
                        f"Translate the researcher's edit instruction for pipeline step {step} "
                        "into compact JSON with keys target_step, summary, fields_affected, "
                        "instruction.\n"
                        f"Current step summary: {current_summary}\n"
                        f"Instruction: {text}\n"
                        "Return JSON only.")
                    ctx = TaskContext(extra={
                        "step_review_step": step,
                        "step_instruction": text,
                    })
                    result = self.backend.generate("SYNTH", prompt, ctx)
                    payload = result.get("output") if isinstance(result, dict) else result
                    if isinstance(payload, str):
                        from .synthesis import _json_object
                        payload = _json_object(payload)
                    if isinstance(payload, dict):
                        return {
                            "target_step": str(payload.get("target_step") or step),
                            "summary": str(payload.get("summary") or text)[:300],
                            "fields_affected": [
                                str(item) for item in (payload.get("fields_affected") or [])
                            ][:8],
                            "instruction": str(payload.get("instruction") or text),
                        }
                except Exception:
                    pass
        return self._deterministic_intent(step, text)

    @staticmethod
    def _print_intent(step: str, intent: dict) -> None:
        print(f"    Intent for {step}: {intent.get('summary', '')}")
        fields = intent.get("fields_affected") or []
        if fields:
            print(f"    Fields affected: {', '.join(str(item) for item in fields)}")
        directives = intent.get("directives") or {}
        if directives.get("add") or directives.get("remove"):
            add = ", ".join(str(item) for item in (directives.get("add") or []))
            remove = ", ".join(str(item) for item in (directives.get("remove") or []))
            print(f"    Diff: +[{add}] -[{remove}]")

    def _push_snapshot(self, stage: str, event: dict) -> None:
        episode = event["episode"]
        ctx = event["ctx"]
        result = event.get("result")
        output = None
        if result is not None:
            output = copy.deepcopy(getattr(result, "output", result))
        stage_upper = stage.upper()
        stage_results = {
            key: copy.deepcopy(value)
            for key, value in (episode.results or {}).items()
            if key == stage_upper or key.startswith(stage_upper + "_")
        }
        extra_keys = {
            "T2": ("protocol", "last_t2", "t2_task"),
            "T3": ("protocol", "last_t2"),
            "T4": ("protocol", "last_t4"),
            "T5": ("protocol", "last_t5", "t5_protocol"),
        }.get(stage_upper, ())
        extra_backup = {
            key: copy.deepcopy(ctx.extra.get(key))
            for key in extra_keys if key in ctx.extra
        }
        self._undo_stack.append({
            "stage": stage_upper,
            "output": output,
            "results": stage_results,
            "extra": extra_backup,
            "bundle": copy.deepcopy(ctx.bundle) if stage_upper == "T3" else None,
            "criteria": copy.deepcopy(ctx.criteria) if stage_upper == "T3" else None,
        })

    def _undo_step(self, stage: str, event: dict):
        if not self._undo_stack:
            print("    Nothing to undo.")
            return None
        snapshot = self._undo_stack.pop()
        snap_stage = snapshot["stage"]
        episode = event["episode"]
        ctx = event["ctx"]
        for key in list((episode.results or {}).keys()):
            if key == snap_stage or key.startswith(snap_stage + "_"):
                del episode.results[key]
        for key, value in (snapshot.get("results") or {}).items():
            episode.results[key] = copy.deepcopy(value)
        for key, value in (snapshot.get("extra") or {}).items():
            ctx.extra[key] = copy.deepcopy(value)
        if snapshot.get("bundle") is not None:
            ctx.bundle = copy.deepcopy(snapshot["bundle"])
        if snapshot.get("criteria") is not None:
            ctx.criteria = copy.deepcopy(snapshot["criteria"])
        if snap_stage == "T2" and snapshot.get("output") is not None:
            ctx.extra["protocol"] = copy.deepcopy(snapshot["output"])
            ctx.extra["last_t2"] = copy.deepcopy(snapshot["output"])
        print(f"    Rolled back {snap_stage} to previous output.")
        return {
            "override_output": copy.deepcopy(snapshot.get("output")),
            "undo": snap_stage,
        }

    def _step_checkpoint(self, stage: str, event: dict):
        step = stage.upper()
        self._print_step_preview(step, event.get("result"))
        prompt = (f"Review {step}? [Enter=continue, type instruction, "
                  "undo=rollback, q=cancel]: ")
        try:
            raw = self.ask(prompt)
        except (EOFError, StopIteration, IndexError):
            return None
        choice = str(raw or "").strip()
        if not choice:
            return None
        lowered = choice.lower()
        if lowered in ("q", "quit", "exit"):
            raise StudioExit("cancelled by user")
        if lowered == "undo":
            return self._undo_step(stage, event)
        summary = self._step_summary(step, event.get("result"))
        intent = self._translate_intent(step, choice, summary)
        self._print_intent(step, intent)
        confirm_prompt = f"Apply edit to {step}? [Enter=yes, n=cancel]: "
        try:
            reply = self.ask(confirm_prompt)
        except (EOFError, StopIteration, IndexError):
            return None
        if str(reply or "").strip().lower() in ("n", "no", "q", "quit", "cancel"):
            print(f"    Edit to {step} cancelled.")
            return None
        if self.controller is None:
            print(f"    No controller available for {step} edit.")
            return None
        self._push_snapshot(stage, event)
        edit = self.controller.edit_step(
            stage, event["episode"], event["ctx"], intent)
        print(f"    Updated {step} in place.")
        return {"override_output": edit.get("output"), "edited": step}

    def _show_t1(self, event: dict) -> None:
        # The pre-search stage already reported retrieval; keep this silent.
        if self.verbose:
            result = event["result"]
            print(f"       T1 record: {len(result.output.get('trials', []))} trials, source {result.output.get('source', '')}")

    def _show_t2(self, event: dict) -> None:
        result = event["result"]
        self._stage("Protocol drafted",
                    f"{len(result.output)} fields | model {_meta(result).get('model_version', '')} | prompt {str(_meta(result).get('prompt_hash', ''))[:12]}")

    def _show_gate(self, event: dict) -> None:
        verdict = event["verdict"]
        self._gate_event = verdict
        if not self.verbose:
            return
        print(f"       protocol gate: {verdict.status}")
        for finding in verdict.findings:
            print(f"       {finding.assertion:<24}{finding.status:<6}{finding.code}")

    def _show_t3(self, event: dict) -> None:
        result = event["result"]
        bundle = result.output["bundle"]
        self._stage("Mapping criteria to variables",
                    f"{len(bundle.get('variables', []))} variables | {bundle.get('tokens_est', 0)} token package | {len(result.output['criteria'])} criteria")

    def _show_data(self, event: dict) -> None:
        prepared = event["prepared"]
        self._stage("Building the analytic extract",
                    f"{prepared['rows']} rows | expected eligible = {prepared['expected']}")

    def _show_t4(self, event: dict) -> None:
        result = event["result"]
        self._stage("Writing cohort SQL",
                    f"{len(result.output['sql'])} chars | model {_meta(result).get('model_version', '')} | prompt {str(_meta(result).get('prompt_hash', ''))[:12]}")

    def _show_verify(self, event: dict) -> None:
        if not self.verbose:
            return
        print("       verification pass")
        for target, verdict in event["verdicts"].items():
            print(f"       {target} {verdict.status}")
            for finding in verdict.findings:
                print(f"         {finding.assertion:<24}{finding.status:<6}{finding.code}")

    def _show_round(self, event: dict) -> None:
        item = event["round"]
        if item.get("refused"):
            print(f"  Repair stopped ({item['refused']}). Previous version retained.")
            return
        if not self.verbose:
            return
        patches = ", ".join(p["rule"] for p in item.get("patches", []))
        target = item.get("target_tool", "T4")
        label = "backtrack -> T2 -> T3 -> T4" if target == "T2" else target
        print(f"       round {item['round']} [{label}]: {patches}")

    def _show_checked(self, event: dict) -> None:
        counts = event["counts"]
        rounds = event.get("rounds") or []
        self._repair_rounds = len([item for item in rounds if "patches" in item])
        self._stage("Verification and repair",
                    f"{_counts_text(counts)} | {self._repair_rounds} repair round(s)")

    def _show_t5(self, event: dict) -> None:
        result = event["result"]
        covariates = result.output.get("covariates") or []
        self._stage("Drafting the analysis plan",
                    f"{len(covariates)} covariates | model {_meta(result).get('model_version', '')} | prompt {str(_meta(result).get('prompt_hash', ''))[:12]}")

    def _show_final(self, event: dict) -> None:
        self._stage("Final verification", _counts_text(event["counts"]))

    def _show_saved(self, event: dict) -> None:
        path = Path(event["path"])
        size = path.stat().st_size if path.exists() else 0
        self._stage("Saving the run record", f"{path.name} | {size:,} bytes")

    # --------------------------------------------------------------- delivery
    def _write_delivery(self, episode, protocol: dict = None) -> dict:
        episode_path = Path(episode.report["episode_path"])
        out = Path(self.delivery_root) / episode.id
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        sql_payload = latest_result(episode.results, "T4")
        sql = (sql_payload.get("output") or {}).get("sql") or ""
        t5_output = latest_result(episode.results, "T5").get("output") or {}
        covariates = t5_output.get("covariates") or []
        counts = episode.report.get("assertion_counts", {})
        t2_output = latest_result(episode.results, "T2").get("output")
        if not isinstance(t2_output, dict):
            t2_output = protocol or {}
        final_protocol = t2_output
        paths = {
            "brief": out / "study_brief.md",
            "protocol": out / "protocol.json",
            "sql": out / "cohort.sql",
            "plan": out / "analysis_plan.json",
            "verification": out / "verification.json",
        }
        paths["protocol"].write_text(json.dumps(final_protocol, indent=2, ensure_ascii=False), encoding="utf-8")
        paths["sql"].write_text(sql, encoding="utf-8")
        plan = {
            "question": final_protocol.get("question") or self.design["question"],
            "design": self.design["design"],
            "outcomes": _outcomes_from_protocol(final_protocol) or self.design["outcomes"],
            "covariates": covariates,
            "followup_months": 24,
            "dataset": "synthetic seer_base extract (200 rows)",
            "references": self.design["references"],
            "note": "Synthetic data for pipeline validation only.",
        }
        paths["plan"].write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        status = "fail" if counts.get("fail") else ("warn" if counts.get("warn") else "pass")
        verification = {
            "status": status,
            "assertion_counts": counts,
            "verdicts": {key: value for key, value in episode.verdicts.items()},
            "repairs": episode.report.get("repairs", 0),
            "repair_rounds": episode.l1_rounds,
            "human_revisions": episode.report.get("human_revisions", []),
            "episode": str(episode_path),
        }
        paths["verification"].write_text(json.dumps(verification, indent=2, ensure_ascii=False), encoding="utf-8")
        paths["brief"].write_text(
            self._brief(episode, final_protocol, sql, covariates, counts, episode_path),
            encoding="utf-8",
        )
        return {key: str(value) for key, value in paths.items()}

    def _brief(self, episode, protocol: dict, sql: str, covariates: list,
               counts: dict, episode_path: Path) -> str:
        selected = [f"{arm['id']} / {arm['name']} ({arm['nct_id']})" for arm in self.selected]
        lines = [
            "Harness study delivery",
            "=" * 21,
            "",
            f"Disease: {self.task.disease}",
            f"Question: {protocol.get('question') or self.design['question']}",
            f"Design: {self.design['design']}",
            "",
            "Reference trials",
        ]
        lines += [f"- {ref['nct_id']}  arms {', '.join(ref['arm_ids'])}" for ref in self.design["references"]]
        lines += ["", "Selected arms"]
        lines += [f"- {item}" for item in selected]
        lines += [
            "",
            "Cohort",
            protocol.get("eligibility", ""),
            f"- Expected eligible rows: {episode.report['dataset']['expected']}.",
            "",
            "Verification",
            f"- Assertions: {counts.get('pass', 0)} pass / {counts.get('fail', 0)} fail / "
            f"{counts.get('warn', 0)} warn / {counts.get('skip', 0)} skip.",
            f"- Bounded repair rounds: {episode.report.get('repairs', 0)}.",
            "- Layers: V0 structure, V1 codes, V2 execution.",
            "",
            "Analysis plan",
            f"- Covariates: {', '.join(str(c) for c in covariates)}.",
            "- Follow-up: 24 months.",
            "",
            "Cohort SQL",
            "~~~sql",
            sql.rstrip(),
            "~~~",
            "",
            "Run record",
            f"- Episode: {episode_path}",
            "- Replay: python -m harness trace --episode EPISODE.json",
            "- The extract is synthetic; this is not a clinical result.",
            "",
        ]
        return "\n".join(lines)

    def _print_delivery(self, paths: dict) -> None:
        counts = self.episode.report.get("assertion_counts", {})
        print()
        print(THIN)
        print("  DELIVERED")
        print(THIN)
        folder = Path(paths["brief"]).parent
        try:
            folder = folder.relative_to(ROOT)
        except ValueError:
            pass
        self._paragraph("Folder", str(folder))
        for label, key in (
            ("Study brief", "brief"),
            ("Protocol", "protocol"),
            ("Cohort SQL", "sql"),
            ("Plan", "plan"),
            ("Verification", "verification"),
        ):
            print(f"      {label:<13}  {Path(paths[key]).name}")
        print()
        self._paragraph("Verification", _counts_text(counts))
        record = self.episode.report.get("episode_path", "")
        try:
            record = str(Path(record).relative_to(ROOT))
        except ValueError:
            pass
        self._paragraph("Run record", record)
        print(THIN)


def run(config: dict, out_dir: str, delivery_root: str,
        backend_name: str = "scripted", verbose: bool = False,
        ask=None, step_review: bool = None) -> int:
    return Studio(config, out_dir, delivery_root, backend_name, verbose, ask,
                  step_review=step_review).run()

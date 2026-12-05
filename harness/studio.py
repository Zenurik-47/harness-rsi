"""Interactive study workspace for the Harness.

This is the product-facing demo flow: the user enters a disease, optionally
points at a data dictionary, chooses one of several study options, and then
watches the agent call tools, pass verification, repair its own SQL, and write
a delivery bundle.

The clinical answers are pre-computed for the demo, but every verifier, SQL
parse, SQLite execution, and repair decision runs through the real controller.
"""
from __future__ import annotations

import copy
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

from .demo import run_task
from .dict.ingest import ingest_file
from .dict.model import load_dictionary
from .layers.task_spec import TaskSpec

ROOT = Path(__file__).resolve().parent.parent
RULE = "=" * 78
THIN = "-" * 78

PATCH_GUIDANCE = {
    "R1": "Expand the ellipsis; write every code value or use BETWEEN.",
    "R2": "Remove explanatory prose; comments may only carry criterion tags.",
    "R3": "Add one -- @criterion tag to every CTE, using the criterion IDs.",
    "R4": "Use a code value that exists in the data dictionary domain.",
    "R5": "Keep code values quoted and preserve leading zeros.",
    "R6": "Add the missing criterion CTE and remove any extra CTE.",
    "R7": "Use only columns that appear in the T3 variable package.",
    "R8": "Fill the missing protocol field before coding continues.",
    "R9": "Keep the cohort and time window consistent with the protocol.",
    "R10": "Extend follow-up to cover the protocol time window.",
    "R11": "Remove contradictory equality or inequality predicates.",
    "R12": "Rewrite the SQL so it executes on the analytic extract.",
}


class StudioExit(Exception):
    """Raised when the user closes the session."""


@dataclass
class StudyOption:
    key: str
    title: str
    subtitle: str
    question: str
    design: str
    outcomes: list
    rationale: str
    scenario: str
    protocol_variant: str
    sql_variant: str
    covariates: list
    age_floor: int = 40
    expected: int = 12
    recommended: bool = False


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _fixture(name: str) -> str:
    return _read(ROOT / "fixtures" / name)


def _criteria(age_floor: int) -> list:
    return [
        {"id": "INC-1", "type": "inclusion", "text": "Female patients (Sex = 2)."},
        {"id": "INC-2", "type": "inclusion",
         "text": f"Age {age_floor} years or older at diagnosis."},
        {"id": "INC-3", "type": "inclusion",
         "text": "Tumor size between 10 and 50 mm."},
        {"id": "INC-4", "type": "inclusion",
         "text": "Breast-conserving surgery or mastectomy of the primary site."},
        {"id": "INC-5", "type": "inclusion",
         "text": "Treatment started within 6 months of diagnosis."},
        {"id": "EXC-1", "type": "exclusion",
         "text": "Non-malignant behavior (Behavior code not 3)."},
        {"id": "EXC-2", "type": "exclusion",
         "text": "Unknown extent of disease (EOD extent 99)."},
    ]


def _eligibility(criteria: list) -> str:
    lines = ["* Inclusion Criteria:"]
    lines += ["* " + c["text"] for c in criteria if c["type"] == "inclusion"]
    lines += ["* Exclusion Criteria:"]
    lines += ["* " + c["text"] for c in criteria if c["type"] == "exclusion"]
    return "\n".join(lines)


def options_for(disease: str) -> list:
    """Return the curated study frames for the bundled breast-cancer extract."""
    return [
        StudyOption(
            key="A",
            title="Comparative effectiveness",
            subtitle="Breast-conserving surgery vs mastectomy",
            question=("Among women aged 40 years or older with early-stage breast cancer, "
                      "does breast-conserving surgery compared with mastectomy improve "
                      "overall survival?"),
            design="Retrospective cohort; nonrandomized; 24-month follow-up",
            outcomes=["Overall survival", "Treatment timing"],
            rationale=("Directly answers the request and exercises the full verification "
                       "and repair path."),
            scenario="STUDIO_A",
            protocol_variant="clean",
            sql_variant="repair-demo",
            covariates=["age", "sex", "tumor_size", "surgery_type", "behavior_code"],
            age_floor=40,
            expected=12,
            recommended=True,
        ),
        StudyOption(
            key="B",
            title="Treatment timing",
            subtitle="Time from diagnosis to definitive surgery",
            question=("Among women aged 40 years or older with early-stage breast cancer, "
                      "is a longer interval from diagnosis to definitive surgery associated "
                      "with worse overall survival?"),
            design="Retrospective cohort; exposure is months to treatment; 24-month follow-up",
            outcomes=["Overall survival", "Time from diagnosis to surgery"],
            rationale=("Uses the same eligible cohort but changes the estimand, so it works "
                       "as a pre-specified secondary analysis."),
            scenario="STUDIO_B",
            protocol_variant="clean",
            sql_variant="clean",
            covariates=["age", "sex", "tumor_size", "surgery_type", "time_to_surgery"],
            age_floor=40,
            expected=12,
        ),
        StudyOption(
            key="C",
            title="Older-adult subgroup",
            subtitle="Women aged 65 years or older",
            question=("Among women aged 65 years or older with early-stage breast cancer, "
                      "does breast-conserving surgery compared with mastectomy improve "
                      "overall survival?"),
            design="Pre-specified subgroup; same cohort restricted to age 65+; 24-month follow-up",
            outcomes=["Overall survival", "Treatment timing"],
            rationale=("Tests whether the main result holds in older patients, where "
                       "treatment selection differs."),
            scenario="STUDIO_C",
            protocol_variant="missing-field",
            sql_variant="age65",
            covariates=["age", "sex", "tumor_size", "surgery_type", "behavior_code"],
            age_floor=65,
            expected=2,
        ),
    ]


def build_task(option: StudyOption, disease: str) -> TaskSpec:
    criteria = _criteria(option.age_floor)
    return TaskSpec(
        scenario=option.scenario,
        disease=disease,
        treatments=["breast-conserving surgery", "mastectomy"],
        criteria=criteria,
        question=option.question,
    )


def build_protocol(option: StudyOption, task: TaskSpec, base: dict) -> dict:
    protocol = copy.deepcopy(base)
    protocol["question"] = option.question
    protocol["enrollment_count"] = option.expected
    protocol["treatments"] = [
        {"group": "Breast-conserving surgery", "treatment": "Lumpectomy followed by radiation"},
        {"group": "Mastectomy", "treatment": "Total mastectomy"},
    ]
    protocol["eligibility"] = _eligibility(task.criteria)
    if option.key == "B":
        protocol["primary_outcomes"] = [{
            "measure": "Overall survival",
            "description": "Time from diagnosis to death from any cause",
            "timeFrame": "24 months",
        }]
        protocol["secondary_outcomes"] = [{
            "measure": "Time from diagnosis to surgery",
            "description": "Months from diagnosis to first definitive surgery",
            "timeFrame": "6 months",
        }]
    else:
        protocol["primary_outcomes"] = [{
            "measure": "Overall survival",
            "description": "Time from diagnosis to death from any cause",
            "timeFrame": "24 months",
        }]
        protocol["secondary_outcomes"] = [{
            "measure": "Treatment timing",
            "description": "Months from diagnosis to first treatment",
            "timeFrame": "6 months",
        }]
    return protocol


def build_sequences(option: StudyOption, protocol: dict) -> dict:
    protocol_ok = protocol
    t2_queue = [{"output": protocol_ok, "variant": "studio-" + option.key}]
    if option.protocol_variant == "missing-field":
        bad = copy.deepcopy(protocol_ok)
        bad.pop("handling_interim_events", None)
        t2_queue = [
            {"output": bad, "variant": "missing-field"},
            {"output": protocol_ok, "variant": "repaired"},
        ]

    sql_ok = _fixture("t4_ok.sql")
    if option.age_floor != 40:
        sql_ok = sql_ok.replace("Age_at_diagnosis >= 40",
                                f"Age_at_diagnosis >= {option.age_floor}")
    if option.sql_variant == "repair-demo":
        sql_queue = [
            {"output": {"sql": _fixture("t4_bad0.sql")}, "variant": "defect-3"},
            {"output": {"sql": _fixture("t4_fixed1.sql")}, "variant": "fix-round-1"},
            {"output": {"sql": sql_ok}, "variant": "fix-round-2"},
        ]
    else:
        sql_queue = [{"output": {"sql": sql_ok}}]
    return {"T2": t2_queue, "T4": sql_queue, "T5": [{"output": option.covariates}]}


class Studio:
    def __init__(self, config: dict = None, out_dir: str = ".tmp/out",
                 delivery_root: str = ".tmp/deliveries",
                 backend_name: str = "scripted", ask=None):
        self.config = config or {}
        self.out_dir = out_dir
        self.delivery_root = delivery_root
        self.backend_name = backend_name
        self.ask_fn = ask
        self.step = 0
        self.episode = None
        self.option = None
        self.task = None
        self.dictionary = None

    # ------------------------------------------------------------- input
    def _ask(self, prompt: str) -> str:
        try:
            if self.ask_fn is not None:
                return self.ask_fn(prompt)
            return input(prompt)
        except EOFError as exc:
            raise StudioExit("stdin closed") from exc

    def _paragraph(self, label: str, text: str) -> None:
        body = textwrap.fill(str(text), width=72,
                             subsequent_indent=" " * (len(label) + 2))
        print(f"  {label}  {body}")

    def run(self) -> int:
        try:
            return self._flow()
        except StudioExit as exc:
            print(f"\nSession closed: {exc}. No delivery was written.")
            return 130
        except KeyboardInterrupt:
            print("\nInterrupted. No delivery was written.")
            return 130

    def _flow(self) -> int:
        self._banner()
        disease = self._ask_disease()
        self.dictionary = self._load_dictionary()
        options = options_for(disease)
        if "breast" not in disease.lower():
            print()
            print("  Note: this workspace ships a curated breast-cancer extract.")
            print("  I will use it to show the workflow; the request text is kept as entered.")
        self._print_options(options)
        option = self._choose(options)
        self.option = option
        task = build_task(option, disease)
        self.task = task
        self._print_lock(option, task)
        self._print_plan(option, task)
        answer = self._ask("\nPress Enter to run the plan, or q to cancel: ").strip().lower()
        if answer in ("q", "quit", "exit"):
            raise StudioExit("cancelled before execution")

        base_protocol = json.loads(_fixture("t2_ok.json"))
        protocol = build_protocol(option, task, base_protocol)
        sequences = build_sequences(option, protocol)
        data_dict = json.loads((ROOT / "knowledge" / "data_dict.json").read_text(encoding="utf-8"))
        data_dict["expected_eligible"] = option.expected

        print("\nAgent: starting the study. I will report each tool call as it completes.")
        episode = run_task(
            task, sequences, self.config, self.out_dir, self.backend_name,
            on_step=self._on_step, dictionary=self.dictionary, data_dict=data_dict,
            scenario=option.scenario,
        )
        self.episode = episode
        paths = self._write_delivery(episode, option, protocol)
        self._print_delivery(episode, paths)
        return 0

    def _banner(self) -> None:
        print(RULE)
        print("  HARNESS  /  Clinical study workspace")
        print("  From a clinical question to a verified cohort definition")
        print(RULE)
        print("  The agent grounds the request, drafts a protocol, maps variables,")
        print("  writes cohort SQL, verifies it, repairs it when needed, and delivers")
        print("  a study bundle. All clinical answers in this demo are pre-computed;")
        print("  the verifiers and the SQLite execution are real.")
        print()

    def _ask_disease(self) -> str:
        print("  Start a new study.")
        print()
        while True:
            raw = self._ask("What disease or condition do you want to study?\n> ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise StudioExit("cancelled at the request")
            if raw:
                return raw
            print("  Please enter a disease or condition, for example: breast cancer.")

    def _load_dictionary(self):
        print()
        print("  Data dictionary (optional)")
        print("  Press Enter to use the bundled SEER-Medicare dictionary, or enter a")
        print("  path to a JSON, CSV, or PDF dictionary.")
        default_path = self.config.get("dict", {}).get(
            "path", str(ROOT / "knowledge" / "seer_vars.json"))
        while True:
            raw = self._ask("> ").strip().strip('"')
            if raw.lower() in ("q", "quit", "exit"):
                raise StudioExit("cancelled at the dictionary")
            if not raw:
                path = Path(default_path)
                try:
                    dictionary = load_dictionary(str(path))
                except Exception as exc:  # pragma: no cover - environment error
                    print(f"  Could not load the bundled dictionary: {exc}")
                    raise StudioExit("bundled dictionary unavailable")
                source = "bundled"
                break
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                print(f"  File not found: {path}")
                print("  Try again, or press Enter for the bundled dictionary.")
                continue
            try:
                if path.suffix.lower() == ".json":
                    dictionary = load_dictionary(str(path))
                elif path.suffix.lower() in (".csv", ".tsv", ".pdf"):
                    dictionary = ingest_file(str(path))
                else:
                    print("  Supported formats: .json, .csv, .tsv, .pdf.")
                    continue
            except Exception as exc:
                print(f"  Could not read that dictionary: {exc}")
                print("  Try another file, or press Enter for the bundled dictionary.")
                continue
            source = path.name
            break
        coded = sum(1 for v in dictionary.variables if v.domain_type != "unknown")
        print(f"  Loaded {source}: {len(dictionary.variables)} variables, "
              f"{coded} with code lists, version {dictionary.dict_version or 'n/a'}.")
        return dictionary

    def _print_options(self, options: list) -> None:
        print()
        print("  I found three study options that fit this request and the extract.")
        for index, option in enumerate(options, 1):
            tag = "  (recommended)" if option.recommended else ""
            print()
            print(f"  [{index}] {option.title}{tag}")
            self._paragraph("Topic", option.subtitle)
            self._paragraph("Question", option.question)
            self._paragraph("Design", option.design)
            self._paragraph("Outcomes", "; ".join(option.outcomes))
            self._paragraph("Why", option.rationale)

    def _choose(self, options: list) -> StudyOption:
        print()
        while True:
            raw = self._ask("Select a study option [1-3], or q to cancel: ").strip().lower()
            if raw in ("q", "quit", "exit"):
                raise StudioExit("cancelled at option selection")
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                return options[int(raw) - 1]
            print(f"  Enter a number from 1 to {len(options)}, or q to cancel.")

    def _print_lock(self, option: StudyOption, task: TaskSpec) -> None:
        print()
        print(THIN)
        print(f"  Study locked: {option.title}")
        self._paragraph("Disease", task.disease)
        self._paragraph("Comparison", " vs ".join(task.treatments))
        self._paragraph("Cohort", f"{len(task.criteria)} criteria; age {option.age_floor}+; "
                                 f"expected eligible rows {option.expected}")
        self._paragraph("Dictionary", f"{len(self.dictionary.variables)} variables; "
                                     f"{self.dictionary.dict_version or 'n/a'}")
        print(THIN)

    def _print_plan(self, option: StudyOption, task: TaskSpec) -> None:
        print()
        print("  Agent plan")
        steps = [
            ("T1", "Search registered trials for reference protocols"),
            ("T2", "Draft the structured protocol from the request"),
            ("V0", "Gate the protocol schema before any coding starts"),
            ("T3", "Map each criterion to variables and code lists"),
            ("DATA", "Build the 200-row synthetic analytic extract"),
            ("T4", "Write one SQLite cohort query from the variable package"),
            ("V0/V1/V2", "Verify syntax, coding, coverage, and execution"),
            ("L1", "Repair any failed assertion, up to three rounds"),
            ("T5", "Extract the covariates for the analysis plan"),
            ("DELIVERY", "Write the protocol, cohort SQL, and study brief"),
        ]
        for index, (tool, text) in enumerate(steps, 1):
            print(f"    {index:2}. {tool:9} {text}")
        print()
        print("  The agent may repair its own SQL. Repairs are bounded and rule-driven;")
        print("  the model rewrites, the verifier decides whether the rewrite is acceptable.")

    # ---------------------------------------------------------- live events
    def _on_step(self, event: dict):
        self.step += 1
        stage = event["stage"]
        handler = getattr(self, f"_show_{stage}", None)
        if handler is not None:
            handler(event)
        return None

    def _head(self, number: int, title: str, subtitle: str = "") -> None:
        print()
        print(f"  [{number:02d}] {title}")
        if subtitle:
            print(f"       {subtitle}")

    def _show_t1(self, event) -> None:
        result = event["result"]
        trials = result.output.get("trials") or []
        self._head(self.step, "T1  Search registered trials", "local index; no model call")
        for trial in trials:
            print(f"       {trial.get('nct_id', ''):14} score={trial.get('score')}  "
                  f"{str(trial.get('title', ''))[:62]}")
        print(f"       {len(trials)} candidate protocols retained as background evidence.")

    def _show_t2(self, event) -> None:
        result = event["result"]
        protocol = result.output
        meta = getattr(result, "meta", {}) or {}
        eligibility = str(protocol.get("eligibility") or "")
        self._head(self.step, "T2  Draft structured protocol", "model call; scripted demo backend")
        print(f"       model={meta.get('model_version', 'scripted')}  "
              f"prompt={str(meta.get('prompt_hash', ''))[:12]}  "
              f"tokens_in={meta.get('tokens_in')}")
        print(f"       fields={len(protocol)}  eligibility_lines={len(eligibility.splitlines())}")
        print(f"       question: {str(protocol.get('question', ''))[:88]}")

    def _show_gate(self, event) -> None:
        verdict = event["verdict"]
        episode = event["episode"]
        self._head(self.step, "V0  Protocol gate", "schema and empty-field checks")
        print(f"       status={verdict.status.upper()}")
        fails = [f for f in verdict.findings if f.status == "fail"]
        for finding in fails:
            print(f"       {finding.code}: {finding.message}")
        if fails and episode.memory:
            print(f"       recalled {len(episode.memory)} prior episode(s): "
                  + ", ".join(item["id"] for item in episode.memory))
        if "T2_repair" in episode.results:
            before = len(episode.results["T2"]["output"])
            after = len(episode.results["T2_repair"]["output"])
            print(f"       repaired protocol: {before} -> {after} fields; "
                  f"gate={episode.report.get('protocol_gate')}")
        if not fails:
            print("       protocol is structurally valid; coding may start.")

    def _show_t3(self, event) -> None:
        result = event["result"]
        out = result.output
        bundle = out.get("bundle") or {}
        variables = bundle.get("variables") or []
        self._head(self.step, "T3  Map variables and codes", "local dictionary index; no model call")
        print(f"       criteria={len(out.get('criteria') or [])}  "
              f"variables={len(variables)}  tokens={bundle.get('tokens_est')}")
        print(f"       dictionary={getattr(result, 'meta', {}).get('dict_version', '')}")
        names = ", ".join(str(v.get("sql_name", "")) for v in variables[:6])
        print(f"       sample columns: {names}")

    def _show_data(self, event) -> None:
        prepared = event["prepared"]
        self._head(self.step, "DATA  Build the analytic extract", "SQLite in memory")
        print(f"       table=seer_base  rows={prepared.get('rows')}  "
              f"columns={len(prepared.get('columns') or [])}  "
              f"known_eligible={prepared.get('expected')}")
        print("       synthetic rows only; every verifier query runs on this extract.")

    def _show_t4(self, event) -> None:
        result = event["result"]
        sql = str(result.output.get("sql") or "")
        tags = re.findall(r"--\s*@criterion:\s*([A-Za-z0-9_-]+)", sql)
        criteria = [c.get("id") for c in event["ctx"].criteria]
        missing = [cid for cid in criteria if cid not in tags]
        self._head(self.step, "T4  Write cohort SQL", "model call; one SQLite SELECT")
        print(f"       length={len(sql)}  cte_tags={', '.join(tags) or 'none'}")
        if missing:
            print(f"       missing criterion tags: {', '.join(missing)}")
        print(f"       first line: {next((line for line in sql.splitlines() if line.strip()), '')[:88]}")

    def _show_verify(self, event) -> None:
        verdicts = event["verdicts"]
        self._head(self.step, "VERIFY  V0 / V1 / V2", "deterministic checks on the drafted SQL")
        for name, verdict in verdicts.items():
            fails = [f for f in verdict.findings if f.status == "fail"]
            warns = [f for f in verdict.findings if f.status == "warn"]
            print(f"       {name:2} {verdict.status.upper():4}  "
                  f"assertions={len(verdict.findings):2}  fail={len(fails)}  warn={len(warns)}")
            for finding in fails:
                print(f"            {finding.code}  {finding.assertion}")

    def _show_round(self, event) -> None:
        item = event["round"]
        patches = item.get("patches") or []
        self._head(self.step, f"L1  Repair round {item.get('round')}",
                   "rule table selects patches; the model rewrites the SQL")
        print("       before: " + ", ".join(f"{k}={v}" for k, v in (item.get("before") or {}).items()))
        for patch in patches:
            rule = str(patch.get("rule", ""))
            guidance = PATCH_GUIDANCE.get(rule, "Apply the verifier-guided repair.")
            print(f"       {rule:3} {patch.get('code'):24} {guidance}")
        print("       after:  " + ", ".join(f"{k}={v}" for k, v in (item.get("after") or {}).items()))

    def _show_t5(self, event) -> None:
        result = event["result"]
        covariates = result.output.get("covariates") or []
        self._head(self.step, "T5  Extract analysis covariates", "model call; shape-checked")
        print(f"       covariates: {', '.join(covariates)}")

    def _show_final(self, event) -> None:
        counts = event["counts"]
        self._head(self.step, "FINAL  Re-run all verifiers", "the last SQL against the same extract")
        print(f"       pass={counts.get('pass', 0)}  fail={counts.get('fail', 0)}  "
              f"warn={counts.get('warn', 0)}  skip={counts.get('skip', 0)}")
        if counts.get("fail"):
            print("       the run is saved with failures; it is not presented as validated.")
        else:
            print("       all assertions pass; the delivery bundle is ready.")

    def _show_saved(self, event) -> None:
        path = event["path"]
        size = Path(path).stat().st_size if Path(path).exists() else 0
        self._head(self.step, "EPISODE  Save the full run record", "one JSON file, every artifact")
        print(f"       path={path}  bytes={size}")

    # ------------------------------------------------------------ delivery
    def _write_delivery(self, episode, option: StudyOption, protocol: dict) -> dict:
        run_dir = Path(self.delivery_root) / episode.id
        run_dir.mkdir(parents=True, exist_ok=True)
        final_protocol = episode.results.get("T2_repair", episode.results["T2"])["output"]
        final_sql = ""
        for key in ("T4_round2", "T4_round1", "T4"):
            if key in episode.results:
                final_sql = episode.results[key]["output"].get("sql", "")
                break
        covariates = episode.results.get("T5", {}).get("output", {}).get("covariates", [])
        counts = episode.report.get("assertion_counts", {})
        verdicts = episode.verdicts or {}

        files = {
            "protocol.json": json.dumps(final_protocol, ensure_ascii=False, indent=2),
            "cohort.sql": final_sql.rstrip() + "\n",
            "analysis_plan.json": json.dumps({
                "question": option.question,
                "design": option.design,
                "outcomes": option.outcomes,
                "covariates": covariates,
                "followup_months": 24,
                "dataset": "seer_medicare_breast_demo",
                "note": "Synthetic extract; not patient data.",
            }, ensure_ascii=False, indent=2),
            "verification.json": json.dumps({
                "status": {name: verdict.get("status") for name, verdict in verdicts.items()},
                "assertion_counts": counts,
                "verdicts": verdicts,
                "repairs": episode.report.get("repairs", 0),
                "episode": episode.report.get("episode_path", ""),
            }, ensure_ascii=False, indent=2),
        }
        for name, text in files.items():
            (run_dir / name).write_text(text, encoding="utf-8")

        brief = self._brief(episode, option, final_protocol, final_sql, covariates, counts)
        (run_dir / "study_brief.md").write_text(brief, encoding="utf-8")
        return {"run_dir": str(run_dir), "files": sorted(files) + ["study_brief.md"]}

    def _brief(self, episode, option: StudyOption, protocol: dict, sql: str,
               covariates: list, counts: dict) -> str:
        lines = [
            "# Harness study delivery",
            "",
            "## Request",
            "",
            f"- Disease: {episode.task.get('disease', '')}",
            f"- Selected option: {option.title}: {option.subtitle}",
            f"- Question: {option.question}",
            f"- Design: {option.design}",
            "",
            "## Cohort definition",
            "",
        ]
        for criterion in episode.task.get("criteria", []):
            lines.append(f"- {criterion.get('id')}: {criterion.get('text')}")
        lines += [
            "",
            "## Verification",
            "",
            f"- Assertions: {counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail, "
            f"{counts.get('warn', 0)} warn, {counts.get('skip', 0)} skip",
            f"- Repair rounds: {episode.report.get('repairs', 0)}",
            f"- Backend: {episode.report.get('backend', '')}",
            "",
            "## Analysis plan",
            "",
            f"- Covariates: {', '.join(covariates)}",
            "- Follow-up: 24 months",
            "",
            "## Cohort SQL",
            "",
            "~~~sql",
            sql.rstrip(),
            "~~~",
            "",
            "## Run record",
            "",
            f"- Episode: {episode.report.get('episode_path', '')}",
            "- Replay: python -m harness trace --episode EPISODE.json",
            "",
            "This bundle is a demonstration artifact. The extract is synthetic; the",
            "verification checks establish internal consistency, not clinical validity.",
            "",
        ]
        return "\n".join(lines)

    def _print_delivery(self, episode, paths: dict) -> None:
        print()
        print(RULE)
        print("  DELIVERED")
        print(RULE)
        print(f"  Study brief     {Path(paths['run_dir']) / 'study_brief.md'}")
        for name in ("protocol.json", "cohort.sql", "analysis_plan.json", "verification.json"):
            print(f"  {name:15} {Path(paths['run_dir']) / name}")
        print(f"  Run record      {episode.report.get('episode_path', '')}")
        print()
        counts = episode.report.get("assertion_counts", {})
        print(f"  Verification    {counts.get('pass', 0)} pass / "
              f"{counts.get('fail', 0)} fail / {counts.get('warn', 0)} warn / "
              f"{counts.get('skip', 0)} skip")
        print(f"  Repair rounds   {episode.report.get('repairs', 0)}")
        print()
        print("  Inspect the run:")
        print(f"    python -m harness trace --episode {episode.report.get('episode_path', '')}")
        print(RULE)


def run(config: dict = None, out_dir: str = ".tmp/out",
        delivery_root: str = ".tmp/deliveries",
        backend_name: str = "scripted", ask=None) -> int:
    return Studio(config, out_dir, delivery_root, backend_name, ask).run()

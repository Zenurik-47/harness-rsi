"""Interactive, pause-at-every-step Harness walkthrough.

This is the demo front end for a live group meeting: it executes the same
Controller pipeline as harness demo, but stops after every stage so the
operator can explain the input, the artifact, and the next hop before moving on.

The clinical request and all model answers are simulated; the verifier and
database checks are the real code paths.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .demo import run_scenario

ROOT = Path(__file__).resolve().parent.parent
PROMPT_FILES = {
    "t2": "t2_protocol.txt",
    "t4": "t4_sql.txt",
    "t5": "t5_covariates.txt",
}
LINE = "=" * 78
THIN = "-" * 78


class WalkthroughExit(Exception):
    """Raised when the operator types q or closes stdin."""


def _cut(text, limit: int = 88) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _measures(value) -> str:
    if isinstance(value, list):
        bits = []
        for item in value:
            if isinstance(item, dict):
                bits.append(str(item.get("measure") or item.get("name") or ""))
            else:
                bits.append(str(item))
        return "; ".join(bit for bit in bits if bit)
    return str(value or "")


def _load_case() -> dict:
    path = ROOT / "fixtures" / "task_s1.json"
    return json.loads(path.read_text(encoding="utf-8"))


class Walkthrough:
    def __init__(self, scenario: str = "S2", out_dir: str = ".tmp/out",
                 backend_name: str = "scripted", config: dict = None, ask=None):
        self.scenario = scenario
        self.out_dir = out_dir
        self.backend_name = backend_name
        self.config = config or {}
        self.ask_fn = ask
        self.step = 0
        self.event = None
        self.episode = None

    # ------------------------------------------------------------- input
    def _ask(self, prompt: str) -> str:
        try:
            if self.ask_fn is not None:
                return self.ask_fn(prompt)
            return input(prompt)
        except EOFError as exc:
            raise WalkthroughExit("stdin closed") from exc

    def run(self) -> int:
        self._intro()
        try:
            episode = run_scenario(
                self.scenario, self.config, self.out_dir,
                self.backend_name, on_step=self._on_step,
            )
        except WalkthroughExit:
            print("\n[已退出] 本次没有写入 episode；重新运行即可从头开始。")
            return 130
        except KeyboardInterrupt:
            print("\n[已中断] 本次没有写入 episode。")
            return 130
        print("\n演示结束。episode 已写入：", episode.report.get("episode_path", ""))
        print("回放：python -m harness trace --episode", episode.report.get("episode_path", ""))
        return 0

    # ------------------------------------------------------------ screens
    def _screen(self, title: str, actor: str, code: str) -> None:
        print()
        print(LINE)
        print(f" 第 {self.step} 步 · {title}")
        print(THIN)
        print(f"  执行者  {actor}")
        print(f"  代码    {code}")
        print(THIN)

    def _pause(self, detail, allow_skip: bool = False, stage: str = "") -> dict:
        opts = "[Enter] 继续  [d] 详情"
        if stage in PROMPT_FILES:
            opts += "  [p] 提示词"
        if allow_skip:
            opts += "  [s] 跳过修复"
        opts += "  [q] 退出"
        while True:
            print()
            print("  " + opts)
            raw = self._ask("  > ")
            cmd = raw.strip().lower()
            if cmd in ("", "n", "next"):
                return {}
            if cmd in ("q", "quit", "exit"):
                raise WalkthroughExit("operator quit")
            if cmd in ("d", "detail"):
                detail()
                continue
            if cmd in ("p", "prompt") and stage in PROMPT_FILES:
                self._show_prompt(stage)
                continue
            if cmd in ("?", "h", "help"):
                print("  Enter 继续；d 展开当前环节的完整对象；p 看提示词模板；q 退出。")
                if allow_skip:
                    print("  s 跳过修复：保留当前失败版 SQL，直接进入 T5 和终验。")
                continue
            if allow_skip and cmd in ("s", "skip"):
                return {"skip_repair": True}
            print("  未识别。可用：Enter / d / p（本步有提示词时）/ q" +
                  (" / s" if allow_skip else ""))

    def _show_prompt(self, stage: str) -> None:
        name = PROMPT_FILES[stage]
        path = ROOT / "harness" / "prompts" / name
        text = path.read_text(encoding="utf-8")
        result = (self.event or {}).get("result")
        meta = getattr(result, "meta", {}) or {}
        print(THIN)
        print(f"  提示词模板  harness/prompts/{name}")
        if meta:
            print(f"  prompt_hash {meta.get('prompt_hash', '')}  tokens_in={meta.get('tokens_in', '')}")
        print(THIN)
        for line in text.rstrip().splitlines():
            print("  " + line)
        print(THIN)
        print("  这是模板；本次渲染值见上一屏的“输入”。真实模型与 scripted 后端共用这份模板。")

    # ------------------------------------------------------------- intro
    def _intro(self) -> None:
        case = _load_case()
        criteria = case.get("criteria") or []
        print(LINE)
        print(" Harness 临床研究协作台 · 交互式演示")
        print(" 案例：SEER-Medicare 乳腺癌 · 保乳 vs 全切（40 岁及以上）")
        print(LINE)
        print("【委托方】临床流行病学课题组")
        print("【请求】比较 40 岁及以上早期乳腺癌女性中，保乳手术与全切的总生存与复发差异；")
        print("        先给出可执行的队列定义和统计分析计划。")
        print("【数据】演示用 200 行合成 seer_base（12 行金标 + 188 行 decoy），不是患者数据。")
        print("【约束】7 条纳排条件；随访 24 个月；模型回答由 fixtures 预置，验证器真实执行。")
        print()
        print("说明：这次不是一条命令跑完。每一步都停下来，先看输入和产物，再决定是否继续。")
        self.step = 1
        self._screen("冻结研究委托", "临床研究者 → Harness", "fixtures/task_s1.json")
        print(f"  疾病      {case.get('disease')}")
        print(f"  干预      {' / '.join(case.get('treatments') or [])}")
        print(f"  纳排条件  {len(criteria)} 条")
        for item in criteria:
            print(f"    {item.get('id'):5} {_cut(item.get('text', ''), 72)}")
        print(THIN)
        print("  产物：episode.task；T1 只取 disease/treatments，T2 拿全部条件。")
        print("  下一步：T1 先在本地试验库里找可参照的已注册试验。")
        self._pause(lambda: print(json.dumps(case, ensure_ascii=False, indent=2)))

    # -------------------------------------------------------------- hooks
    def _on_step(self, event: dict):
        stage = event["stage"]
        self.step += 1
        self.event = event
        self.episode = event["episode"]
        handler = getattr(self, f"_show_{stage}", None)
        if handler is None:
            return None
        detail = handler(event)
        allow_skip = stage == "verify" and self._has_failure(event.get("verdicts") or {})
        return self._pause(detail, allow_skip=allow_skip, stage=stage)

    def _has_failure(self, verdicts: dict) -> bool:
        return any(getattr(v, "status", "") == "fail" for v in verdicts.values())

    def _show_t1(self, event):
        result = event["result"]
        out = result.output
        task = event["episode"].task
        self._screen("T1 试验检索", "本地词项检索（不调用模型）",
                     "harness/tools/t1_search.py:29")
        print("  查询      " + str(task.get("disease")) + " / " +
              " / ".join(task.get("treatments") or []))
        print("  top_k     3")
        print(THIN)
        for trial in out.get("trials") or []:
            print(f"  {trial.get('nct_id'):14} score={trial.get('score')}  {_cut(trial.get('title'), 60)}")
        print(THIN)
        print("  规则：3×标题交集 + 2×干预 + 摘要 + 2×条件；按分数降序、nct_id 升序。")
        print("  去向：只作背景候选，不进入 T2 提示词；当前实现不让模型“挑试验”。")
        print("  下一步：T2 把自然语言委托翻成十字段协议。")

        def detail():
            print(json.dumps(out, ensure_ascii=False, indent=2))
            print("meta:", json.dumps(getattr(result, "meta", {}), ensure_ascii=False, indent=2))
        return detail

    def _show_t2(self, event):
        result = event["result"]
        protocol = result.output
        meta = getattr(result, "meta", {})
        elig = str(protocol.get("eligibility") or "")
        self._screen("T2 协议生成", "模型调用（演示后端返回预置协议）",
                     "harness/tools/t2_protocol.py:13")
        print(f"  模型      {meta.get('model', 'scripted')}  prompt_hash={meta.get('prompt_hash', '')}")
        print(f"  tokens    in={meta.get('tokens_in')} out={meta.get('tokens_out')}")
        print(THIN)
        print(f"  question        {_cut(protocol.get('question'), 74)}")
        print(f"  enrollment      {protocol.get('enrollment_count')}")
        print(f"  treatments      {'; '.join(t.get('treatment', '') for t in protocol.get('treatments') or [])}")
        print(f"  allocation      {protocol.get('allocation')} / {protocol.get('intervention_model')} / {protocol.get('masking')}")
        print(f"  primary         {_cut(_measures(protocol.get('primary_outcomes')), 70)}")
        print(f"  secondary       {_cut(_measures(protocol.get('secondary_outcomes')), 70)}")
        print(f"  interim         {_cut(protocol.get('handling_interim_events'), 70)}")
        print(f"  eligibility     {len(elig.splitlines())} 行，含 Inclusion / Exclusion 两段")
        print(THIN)
        print("  去向：episode.results.T2；下一步先过 V0 结构门，不合格不进 T3。")

        def detail():
            print(json.dumps(protocol, ensure_ascii=False, indent=2))
        return detail

    def _show_gate(self, event):
        verdict = event["verdict"]
        episode = event["episode"]
        self._screen("协议结构门 V0", "确定性检查（schema + 空字段）",
                     "harness/verifier/v0.py:163")
        print(f"  结果      {verdict.status.upper()}")
        for finding in verdict.findings:
            print(f"    {finding.status.upper():4}  {finding.assertion:24} {finding.code}")
        if verdict.status == "fail":
            hits = episode.memory or []
            print(THIN)
            print(f"  情景记忆  召回 {len(hits)} 条：" +
                  (", ".join(h.get("id", "") for h in hits) if hits else "无"))
            if episode.results.get("T2_repair"):
                before = len(episode.results["T2"]["output"])
                after = len(episode.results["T2_repair"]["output"])
                print(f"  R8 补字段  T2 字段 {before} → {after}；重跑后 gate={episode.report.get('protocol_gate')}")
            print("  解释：结构门先挡；这里失败不会让 T3/T4 去猜坏协议。")
        else:
            print("  解释：十个字段齐全且非空，才允许进入编码。")
        print("  下一步：T3 把条件切成 INC/EXC 编号，检索字典变量包。")

        def detail():
            print(json.dumps(verdict.to_dict(), ensure_ascii=False, indent=2))
            if episode.memory:
                print("memory:", json.dumps(episode.memory, ensure_ascii=False, indent=2))
        return detail

    def _show_t3(self, event):
        result = event["result"]
        out = result.output
        bundle = out.get("bundle") or {}
        variables = bundle.get("variables") or []
        self._screen("T3 编码 / 变量包", "本地字典检索（BM25 + 预算裁剪）",
                     "harness/tools/t3_codes.py:48")
        print(f"  条件      {len(out.get('criteria') or [])} 条（{', '.join(c.get('id', '') for c in out.get('criteria') or [])}）")
        print(f"  变量包    {len(variables)} 个变量 / {bundle.get('tokens_est')} token")
        print(f"  字典      {result.meta.get('dict_version', '')}")
        print(THIN)
        for item in variables[:8]:
            print(f"    {item.get('sql_name', ''):38} {_cut(item.get('label', ''), 28)}")
        if len(variables) > 8:
            print(f"    ... 其余 {len(variables) - 8} 个按 d 展开")
        print(THIN)
        print("  为什么先做：T4 只能用变量包里的列，T3 必须先于 T4。")
        print("  下一步：用这套列建 200 行 SQLite 合成队列。")

        def detail():
            print("criteria:", json.dumps(out.get("criteria"), ensure_ascii=False, indent=2))
            print("variables:")
            for item in variables:
                print(f"  {item.get('sql_name', ''):38} {item.get('label', '')}  domain={item.get('domain', '')}")
            print("bundle.text 前 80 行:")
            for line in str(bundle.get("text", "")).splitlines()[:80]:
                print("  " + line)
        return detail

    def _show_data(self, event):
        prepared = event["prepared"]
        cols = prepared.get("columns") or []
        self._screen("合成队列（内存）", "SQLite :memory:（确定性数据）",
                     "harness/dataset.py:57")
        print(f"  表        seer_base  {prepared.get('rows')} 行 × {len(cols)} 列")
        print(f"  金标      {prepared.get('expected')} 行满足全部条件；其余每行恰好违反一条")
        wanted = [("Sex", "Sex"), ("Age_at_diagnosis", "Age"),
                  ("Tumor_Size_Summary_2016", "TumorSize"),
                  ("RX_Summ_Surg_Prim_Site_1998", "Surgery"),
                  ("EOD_10_extent_1988_2003", "EOD")]
        sample = [(c, alias) for c, alias in wanted if c in cols]
        rows = prepared["conn"].execute(
            "SELECT " + ", ".join('"' + c + '"' for c, _ in sample) + " FROM seer_base LIMIT 3"
        ).fetchall()
        print(f"  完整列    {len(cols)} 列；按 d 展开")
        print(THIN)
        print("  " + "  ".join(f"{alias:14}" for _, alias in sample))
        for row in rows:
            print("  " + "  ".join(f"{str(value):14}" for value in row))
        print(THIN)
        print("  这不是患者数据；V2 只在这里 dry-run，不碰真实数据库。")
        print("  下一步：T4 写一条 SQLite SELECT，把纳排条件落成 CTE。")

        def detail():
            print("columns:", json.dumps(cols, ensure_ascii=False))
            print("rows:", prepared.get("rows"), "expected:", prepared.get("expected"))
            for row in prepared["conn"].execute("SELECT * FROM seer_base LIMIT 8"):
                print(" ", row)
        return detail

    def _show_t4(self, event):
        result = event["result"]
        sql = str(result.output.get("sql") or "")
        tags = re.findall(r"--\s*@criterion:\s*([A-Za-z0-9_-]+)", sql)
        crit_ids = [c.get("id") for c in event["ctx"].criteria]
        missing = [cid for cid in crit_ids if cid not in tags]
        self._screen("T4 队列 SQL", "模型调用（演示后端返回候选 SQL）",
                     "harness/tools/t4_sql.py:11")
        print(f"  长度      {len(sql)} 字符")
        print(f"  CTE 标签  {', '.join(tags)}")
        if missing:
            print(f"  缺标签    {', '.join(missing)}  ← 先记住，验证器会抓")
        print(THIN)
        for line in [x for x in sql.splitlines() if x.strip()][:12]:
            print("  " + line)
        print("  ...（共 " + str(len([x for x in sql.splitlines() if x.strip()])) + " 行；d 看全文）")
        print(THIN)
        print("  约束：单条 SELECT；首 CTE 读 seer_base；每个 CTE 前有 -- @criterion；最多 12 个。")
        print("  下一步：V0 解析 / V1 编码 / V2 执行，三层各查各的。")

        def detail():
            print(sql)
            print("meta:", json.dumps(getattr(result, "meta", {}), ensure_ascii=False, indent=2))
        return detail

    def _show_verify(self, event):
        verdicts = event["verdicts"]
        self._screen("三层验证 V0 / V1 / V2", "确定性检查（16 条断言）",
                     "harness/verifier/v0.py · v1.py · v2.py")
        for name, verdict in verdicts.items():
            fails = [f for f in verdict.findings if f.status == "fail"]
            warns = [f for f in verdict.findings if f.status == "warn"]
            print(f"  {name}  {verdict.status.upper():4}  "
                  f"{len(verdict.findings):2} 条  fail={len(fails)} warn={len(warns)}")
            for finding in fails:
                print(f"      FAIL  {finding.assertion:24} {finding.code}")
        if self._has_failure(verdicts):
            print(THIN)
            print("  注意：V0 解析失败时 V1/V2 标 skip，但该层 verdict 仍是 fail，不是“没查就算过”。")
            print("  下一步：L1 按失败码生成补丁；也可以 s 跳过，看看失败版最后长什么样。")
        else:
            print(THIN)
            print("  16 条全过；下一步 T5 只做统计协变量的形态检查。")

        def detail():
            for name, verdict in verdicts.items():
                print(f"[{name}] {verdict.status}")
                for finding in verdict.findings:
                    print(f"  {finding.status:4} {finding.assertion:24} {finding.code:18} {finding.message}")
        return detail

    def _show_round(self, event):
        item = event["round"]
        patches = item.get("patches") or []
        self._screen(f"L1 有界修复 · 第 {item.get('round')} 轮", "规则表生成补丁；模型只负责重写",
                     "harness/layers/reflector.py:26")
        print(f"  修复前  {json.dumps(item.get('before'), ensure_ascii=False)}")
        print(f"  补丁    {len(patches)} 条（上限 3）")
        print(THIN)
        for patch in patches:
            print(f"    {patch.get('rule'):3} {patch.get('code'):22} target={patch.get('target')}")
            print(f"        指令：{_cut(patch.get('instruction'), 68)}")
        print(THIN)
        print(f"  修复后  {json.dumps(item.get('after'), ensure_ascii=False)}")
        if all(v == "pass" for v in (item.get("after") or {}).values()):
            print("  结果：三层全过，退出 L1，进入 T5。")
        else:
            print("  结果：还有失败层；按规则表再来一轮，最多 3 轮。")

        def detail():
            print(json.dumps(item, ensure_ascii=False, indent=2))
            print("当前 SQL:\n" + str(event["episode"].task.get("t4_sql") or ""))
        return detail

    def _show_t5(self, event):
        result = event["result"]
        covariates = result.output.get("covariates") or []
        self._screen("T5 统计协变量", "模型调用（演示后端返回预置列表）",
                     "harness/tools/t5_covariates.py:33")
        print(f"  协变量    {', '.join(covariates)}")
        print(f"  数量      {len(covariates)}")
        print(f"  模型      {result.meta.get('model', 'scripted')}  prompt_hash={result.meta.get('prompt_hash', '')}")
        print(THIN)
        print("  注意：T5 没有金标，只查“非空字符串列表、无重复”这类形态，不判统计方法对错。")
        print("  下一步：终验重跑 V0/V1/V2，汇总 16 条断言和 episode。")

        def detail():
            print(json.dumps(result.output, ensure_ascii=False, indent=2))
        return detail

    def _show_final(self, event):
        counts = event["counts"]
        report = event["episode"].report
        self._screen("终验与汇总", "三层验证再跑一遍 + 报告", "harness/layers/controller.py:140")
        print(f"  断言      pass={counts.get('pass', 0)} fail={counts.get('fail', 0)} "
              f"warn={counts.get('warn', 0)} skip={counts.get('skip', 0)}")
        print(f"  工具调用  {report.get('tool_calls')} 次")
        print(f"  修复轮数  {report.get('repairs')} 轮")
        print(f"  耗时      {report.get('elapsed_s')} s")
        if counts.get("fail"):
            print("  结论：仍有失败；episode 照样落盘，供复盘而不是假装通过。")
        else:
            print("  结论：16/16 pass；这套结果可以在固定数据切分与预算下复现。")
        print("  下一步：把 task/results/verdicts/trace 写成一个 episode JSON。")

        def detail():
            for name, verdict in (event.get("verdicts") or {}).items():
                print(f"[{name}] {verdict.status}")
                for finding in verdict.findings:
                    print(f"  {finding.status:4} {finding.assertion:24} {finding.code}")
        return detail

    def _show_saved(self, event):
        path = event["path"]
        size = os.path.getsize(path) if os.path.exists(path) else 0
        self._screen("episode 落盘", "文件系统", "harness/episode.py:37")
        print(f"  路径      {path}")
        print(f"  大小      {size} 字节")
        print("  内容      task / results / verdicts / l1_rounds / memory / report / trace")
        print(THIN)
        print("  现场可以继续追：")
        print(f"    python -m harness trace --episode {path}")
        print(f"    python -m harness trace --episode {path} --step l1")
        print(THIN)
        print("  一句话：episode 是完整证据；report 是它的摘要；trace 是按环节读它。")
        return lambda: print("episode 字段：\n" + json.dumps(event["episode"].to_dict(), ensure_ascii=False, indent=2)[:6000])


def run(scenario: str = "S2", out_dir: str = ".tmp/out",
        backend_name: str = "scripted", config: dict = None, ask=None) -> int:
    return Walkthrough(scenario, out_dir, backend_name, config, ask).run()

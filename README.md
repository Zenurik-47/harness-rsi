# Harness（演示版 v0.5）

TTE Agent 的薄层 Harness 演示实现：五个工具、V0–V2 共 16 条确定性断言、L1 修复闭环、四层记忆、三幕可复现 demo，以及一个交互式研究工作台。

- 仓库：https://github.com/Zenurik-47/harness-rsi
- 设计文档（仓库外）：`E:/Documents/RSI/方案文档/Harness落地实施方案_V0-V2.md`
- 组会演示指南：[docs/演示指南.md](docs/演示指南.md)（项目现状、三幕脚本、Q&A、排障）
- 全流程追踪：[docs/全流程追踪.md](docs/全流程追踪.md)（12 环节、提示词原文、产物落点、trace 命令）
- 上游论文与数据项目：`E:/Documents/Biostats_project`（不随本仓库分发）

范围声明：

- 本轮只做 V0–V2，不做 V3，不做 L2/L3 的候选演化（设计文档 §5 只是规则备忘）。
- 默认 `scripted` 后端用 fixture 序列模拟模型输出；HTTP 适配层已接好但未联调。演示结果不代表基座模型能力。
- 队列数据是 200 行合成数据，不是病人数据；trial 语料是 5 条 `DEMO-NCT-*` 合成记录。

## 快速开始

```bash
cd E:/Documents/RSI/codes/harness-rsi
python -m harness run                     # 交互式工作台：疾病 -> 字典 -> 3 个研究选项 -> 验证后的交付
python -m harness demo --scenario all     # 三幕依次跑；退出码 0 表示全部 16 条断言通过
python -m tests.run_tests                 # 35 项单元/集成测试
```

现场讲解用 `python -m harness run`：先输入疾病（如 breast cancer），字典直接回车用内置 SEER-Medicare，再从 3 个研究选项中选一个；工作台会打印每一步工具调用、验证结果和修复轮次，最后把交付写到 `.tmp/deliveries/EPISODE_ID/`。

单幕：`python -m harness demo --scenario S2`。每次运行把 episode 写到 `.tmp/out/ep_<场景>_<时间>.json`，可用
`python -m harness verify --episode .tmp/out/ep_S2_xxx.json` 重新渲染，或用
`python -m harness trace --episode .tmp/out/ep_S2_xxx.json --step t4` 按环节追踪。

## 交互式工作台

`python -m harness run` 是主入口，不是固定队列回放：

1. 输入疾病；字典可回车用内置 `knowledge/seer_vars.json`，也可给 JSON/CSV/TSV/PDF 路径。
2. 工作台打印 3 个研究选项（A 推荐、B 治疗时机、C 老年亚组），每个都有问题、设计、终点和推荐理由。
3. 选中后先显示锁定的任务与五步计划；回车执行，`q` 取消且不写交付。
4. 执行时逐条打印 T1–T5、V0/V1/V2、L1 每轮修复；A 注入 3 个 SQL 缺陷走 2 轮修复，C 缺协议字段走 T2 重跑，B 一次通过。
5. 交付目录含 `study_brief.md`、`protocol.json`、`cohort.sql`、`analysis_plan.json`、`verification.json`；完整运行记录仍是一个 episode JSON。

界面文案全英文；疾病名和字典路径是自由输入，演示语料固定为乳腺癌切分。

## 三幕演示看什么

| 场景 | 初始状态 | 过程 | 结果 |
|---|---|---|---|
| S1 | 金标协议 + 规整 SQL | 无失败 | 16/16 pass，0 轮修复 |
| S2 | SQL 注入 3 个缺陷（省略号、`Sex = '3'`、漏 EXC-1 标签） | 第 1 轮 V0 抓省略号与漏标签；第 2 轮 V1 抓码域与条件覆盖 | 2 轮后 16/16 pass |
| S3 | T2 缺 `handling_interim_events` | V0 结构门 fail → 情景记忆召回 `ep_seed_001` → 重生成 | 10 字段，随后全绿 |

报告逐行给出：工具调用、meta（模型/ prompt hash / dict_version）、每条断言状态、失败码、L1 每轮补丁、记忆召回、四层记忆规模。

## 目录

```text
harness/
  cli.py demo.py studio.py report.py episode.py contracts.py dataset.py memory.py
  layers/{task_spec,planner,controller,reflector}.py   七层中的 ①②③⑥
  tools/{base,t1_search,t2_protocol,t3_codes,t4_sql,t5_covariates}.py
  verifier/{v0,v1,v2}.py                              16 条断言
  sqlparse/{lexer,parser,nodes}.py                     T4 的 SQL 子集前端
  dict/{model,ingest,normalize,index}.py               字典摄取 + BM25
  backends/{base,scripted,http,replay}.py
  prompts/{t2_protocol,t4_sql,t5_covariates}.txt
knowledge/{seer_vars.json,seer_overrides.json,data_dict.json,trials.json,memory/episodes.jsonl}
fixtures/{task_s1.json,t2_ok.json,t2_bad.json,t4_ok.sql,t4_bad0.sql,t4_fixed1.sql}
configs/default.json
tests/
```

`knowledge/seer_vars.json` 由 `SEER.pdf` 离线解析得到，是 T3 检索与 V1 码域的共同来源；`seer_overrides.json` 是 7 个 demo 变量的人工校准（别名、dtype、sql_name）。

## 五个工具

- T1 试验检索：本地 BM25，返回 `{nct_id,title,score}`。线上应替换为 `/search`。
- T2 协议生成：十字段 JSON（question / enrollment_count / treatments / eligibility / allocation / intervention_model / masking / primary_outcomes / secondary_outcomes / handling_interim_events）。
- T3 条件与变量：把 `eligibility` 切成 `INC-n/EXC-n`，BM25 检索字典，按 1,500 token 预算生成变量包；**必须先于 T4**。
- T4 队列 SQL：只允许变量包里的列；单条 `SELECT`、CTE ≤ 12、每个 CTE 带 `-- @criterion`、禁省略号。
- T5 SAP 协变量：`{disease,treatments}` → `{covariates:[...]}`，只做形态校验。

## 16 条断言

V0（结构）6 条：`SCHEMA.PROTOCOL`、`SCHEMA.COVARIATES`、`PARSE.SQL`、`DIALECT.NO_PROSE`、`ORDER.T3_BEFORE_T4`、`FIELD.NO_EMPTY`。

V1（编码）5 条：`VAR.IN_T3`、`CODE.DOMAIN`、`CODE.VERSION_GUARD`、`CODE.SYNTAX`、`COVERAGE.CRITERIA`。

V2（落地）5 条：`EXEC.SUCCESS`、`COHORT.NONEMPTY`（200 行合成数据，12 例已知合格；多于此数判过松）、`TIME.WINDOW`、`FOLLOWUP.COVERAGE`、`CRITERIA.CONSISTENT`。

解析失败时 V1/V2 标 `skip`，verdict 仍 fail；报告分开计 pass/fail/warn/skip。

## L1 修复闭环

- 每轮最多 3 条补丁，按 V0 → V1 → V2、结构错误优先排序；空补丁拒绝执行。
- 同一组错误码重复出现 → 早停；最多 3 轮。
- 每条补丁记录 `{rule, assertion, code, instruction}` 与修前/修后状态，写入 episode 的 `l1_rounds`。

## 接真实模型

1. 起一个 OpenAI 兼容服务（`/chat/completions`），或把 `backends/http.py` 换成线协议适配。
2. 设置 `HARNESS_API_KEY`，改 `configs/default.json` 的 `http.base_url` 与 `http.model`。
3. `python -m harness probe` 看配置；`python -m harness demo --scenario S2 --backend http` 实跑。
4. 真实模型的输出质量必须重新评测；`scripted` 的通过率不能外推。

## 字典摄取

```bash
python -m harness dict ingest --file path/to/SEER.pdf --out knowledge/seer_vars.json
python -m harness dict ingest --file path/to/upload.csv --out knowledge/dicts/mine.json
python -m harness dict review
```

支持 PDF（SEER 版式）、CSV（name/label/type/codes 列，codes 用 `码=含义;...`）、JSON（`{variables:[...]}`）。XLSX/DOCX 未实现。解析产物记录 `provenance{file,page,line}` 与 `confidence`，`review` 列出 confidence < 0.8 的条目。

## 测试与验收

`python -m tests.run_tests` 覆盖：V0/V1/V2 正反例、T3 条件切分与 7 列全命中、T1 排序、scripted 序列、HTTP 无 key 报错、CSV 摄取、CLI probe/review、三幕 demo 端到端、工作台选 A/选 C/取消/外部字典、episode 落盘回读。

当前实测：35/35 通过；字典 168 变量 / 77 带码表 / 1,116 码行；demo 变量包 16 变量 ≈1,448 token。

## 已知限制

- V1 没有 ICD-9/ICD-10 正则校验（demo 无 ICD 码列）；接 GEM 词表后补。
- T5 无金标，不判对错。
- 中文报告在旧 Windows 终端可能花屏（CLI 已强制 UTF-8）。
- `replay` 后端可复放 episode，但没有独立 CLI 子命令。

## 迁移说明

2026-12-04 从 `E:/Documents/RSI` 根目录迁至 `codes/harness-rsi`。代码内的资源路径均相对仓库根目录（`parents[1]/knowledge` 等），不依赖旧位置；运行前先 `cd` 到仓库根目录。

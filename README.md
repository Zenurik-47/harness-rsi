# Harness（演示版 v0.5）

TTE Agent 的薄层 Harness 演示实现：五个工具、V0–V2 共 16 条确定性断言、L1 修复闭环、四层记忆、三幕可复现 demo，以及一个从试验检索到研究交付的交互式工作台。

- 仓库：https://github.com/Zenurik-47/harness-rsi
- 设计文档（仓库外）：`E:/Documents/RSI/方案文档/Harness落地实施方案_V0-V2.md`
- 组会演示指南：[docs/演示指南.md](docs/演示指南.md)（项目现状、三幕脚本、Q&A、排障）
- 全流程追踪：[docs/全流程追踪.md](docs/全流程追踪.md)（12 环节、提示词原文、产物落点、trace 命令）
- 上游论文与数据项目：`E:/Documents/Biostats_project`（不随本仓库分发）

范围声明：

- 本轮只做 V0–V2，不做 V3，不做 L2/L3 的候选演化（设计文档 §5 只是规则备忘）。
- 默认 `scripted` 后端用 fixture 序列模拟模型输出，合成试验阶段是本地模板并在界面标注 `local template (no model call)`；`http` 走 OpenAI 兼容服务，`tte` 走 TTE 的原生任务端点。
- 队列数据是 200 行合成数据，不是病人数据；trial 语料是 5 条 `DEMO-NCT-*` 合成记录。

## 快速开始

~~~bash
cd E:/Documents/RSI/codes/harness-rsi
python -m harness run                     # 交互式工作台：检索试验 -> 选臂 -> 合成新试验 -> 交付
python -m harness demo --scenario all     # 三幕依次跑；退出码 0 表示全部 16 条断言通过
python -m tests.run_tests                 # 47 项单元/集成测试
~~~

现场讲解用 `python -m harness run`。它不是“从三个预置方案里挑一个”，而是：

1. 输入疾病（如 breast cancer），从 5 条注册试验里检索出 10 个治疗臂；
2. 由研究者跨试验选 2–6 个臂（如 `1a,1b,4a`），系统把这些臂综合成一个**新的目标试验**，并打印问题、设计、终点、证据与理由；`scripted` 用本地模板，`http`/`tte` 调模型并在 Method 行显示 model 与真实延迟；
3. 确认后依次执行协议、条件、变量包、合成队列、队列 SQL、三层验证、L1 修复、分析计划与终验；
4. 最后把交付写到 `.tmp/deliveries/EPISODE_ID/`。

单幕：`python -m harness demo --scenario S2`。每次运行把 episode 写到 `.tmp/out/ep_S2_TIMESTAMP_SUFFIX.json`，可用
`python -m harness verify --episode .tmp/out/ep_S2_TIMESTAMP_SUFFIX.json` 重新渲染，或用
`python -m harness trace --episode .tmp/out/ep_S2_TIMESTAMP_SUFFIX.json --step t4` 按环节追踪。

## 交互式工作台

`python -m harness run` 是主入口，不是固定队列回放：

1. 输入疾病；字典可回车用内置 `knowledge/seer_vars.json`，也可给 JSON/CSV/TSV/PDF 路径。
2. 工作台先做 T1 检索，打印 5 条注册试验、10 个治疗臂；每个臂带 `1a` 这样的编号、治疗名、模态和年龄下限。
3. 选臂：至少 2 个、至多 6 个，可跨试验混选，不限制治疗类别。示例 `1a,1b,4a`。`--backend scripted` 的内置 SQL 只覆盖 bcs/mastectomy 对比；选其他类别时用 `--backend http`。
4. 系统综合出新目标试验：问题、设计、终点、证据试验与“为什么不是复制某一条记录”的理由。
5. 锁定任务后回车执行；`q` 取消且不写交付。
6. 执行阶段逐步打印真实耗时：检索、综合、协议、条件映射、建队列、写 SQL、验证修复、分析计划、终验、落盘；默认不打印 V0/V1/V2 明细，`--verbose` 才展开。
7. 交付目录含 `study_brief.md`、`protocol.json`、`cohort.sql`、`analysis_plan.json`、`verification.json`；完整运行记录仍是一个 episode JSON。

两条可直接复现的路径：

- `1a,1b,4a`：3 臂来自 2 条试验。首版 SQL 删掉 EXC-1 块并让 EXC-2 引用不存在的 CTE，V1 报 `COVERAGE.CRITERIA`、V2 报 `V2.SQL_ERROR`，L1 用 R6+R12 修 1 轮后 16/16。
- `5a,5b`：65+ 老年亚组，预期合格数 2。协议首版缺 `handling_interim_events`，V0 结构门 + 记忆 + R8 重跑 T2；SQL 一次通过，0 轮 L1。

界面文案全英文；疾病名和字典路径是自由输入，演示语料与合成队列固定为乳腺癌切分。

## 三幕演示看什么

| 场景 | 初始状态 | 过程 | 结果 |
|---|---|---|---|
| S1 | 金标协议 + 规整 SQL | 无失败 | 16/16 pass，0 轮修复 |
| S2 | SQL 注入 3 个缺陷（省略号、`Sex = '3'`、漏 EXC-1 标签） | 第 1 轮 V0 抓省略号与漏标签；第 2 轮 V1 抓码域与条件覆盖 | 2 轮后 16/16 pass |
| S3 | T2 缺 `handling_interim_events` | V0 结构门 fail → 情景记忆召回 `ep_seed_001` → 重生成 | 10 字段，随后全绿 |

报告逐行给出：工具调用、meta（模型/ prompt hash / dict_version）、每条断言状态、失败码、L1 每轮补丁、记忆召回、四层记忆规模。

## 目录

~~~text
harness/
  cli.py demo.py studio.py synthesis.py report.py episode.py contracts.py dataset.py memory.py
  layers/{task_spec,planner,controller,reflector}.py   七层中的 ①②③⑥
  tools/{base,t1_search,t2_protocol,t3_codes,t4_sql,t5_covariates}.py
  verifier/{v0,v1,v2}.py                              16 条断言
  sqlparse/{lexer,parser,nodes}.py                     T4 的 SQL 子集前端
  dict/{model,ingest,normalize,index}.py               字典摄取 + BM25
  backends/{base,scripted,http,tte,replay}.py
  prompts/{synthesis,t2_protocol,t4_sql,t5_covariates}.txt
knowledge/{seer_vars.json,seer_overrides.json,data_dict.json,trials.json,memory/episodes.jsonl}
fixtures/{task_s1.json,t2_ok.json,t2_bad.json,t4_ok.sql,t4_bad0.sql,t4_fixed1.sql}
configs/default.json
tests/
~~~

`knowledge/seer_vars.json` 由 `SEER.pdf` 离线解析得到，是 T3 检索与 V1 码域的共同来源；`seer_overrides.json` 是 7 个 demo 变量的人工校准（别名、dtype、sql_name）。`knowledge/trials.json` 现在每条记录带 `arms[]`，T1 返回完整臂，供工作台跨试验组合。

## 五个工具

- T1 试验检索：默认本地词项检索；每条记录返回 `{nct_id,title,question,arms[]}`，空名/`N/A` 等占位臂会被过滤。`--search-endpoint` 可改走远程 `POST /search`（需返回 `results` 或 `trials`，每条含 `question` 与 `treatments`）。
- T2 协议生成：十字段 JSON（question / enrollment_count / treatments / eligibility / allocation / intervention_model / masking / primary_outcomes / secondary_outcomes / handling_interim_events）。工作台会把选中的参考试验与臂写进提示词，要求生成**一个新比较**而不是复制单条记录。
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

通用 OpenAI 兼容服务（合成/T2/T4/T5）：

~~~bash
export HARNESS_API_KEY=...
python -m harness run --backend http \
  --base-url https://your-host/v1 --model your-model \
  --t4-base-url https://your-code-host/v1 --t4-model your-code-model
~~~

- 工作台的“合成新目标试验”也走同一后端（tool 名 `SYNTH`），`--model` 同时用于这一步；`--t4-base-url/--t4-model` 只把写 SQL 的 T4 路由到另一个模型。
- Method 行显示 `http model call | model <name> | <latency> ms`；延迟是本次网络与生成的真实耗时。
- `--timeout` 控制单次调用超时；`--api-key-env` 改读哪个环境变量（默认 `HARNESS_API_KEY`）。
- `--search-endpoint` 可把 T1 换成远程检索；接口需返回 `results` 或 `trials`，每条含 `question` 与 `treatments`。

TTE Agent 原生端点（`--backend tte`）：

~~~bash
export TTE_API_KEY=...   # 服务端不校验时可省略
python -m harness run --backend tte \
  --tte-base-url https://tteagent.com --tte-timeout 120
~~~

- T1 自动指向 `{base}/search`；合成试验先调 `/generate` 取 protocol，T2 再调 `/generate`；T4 走 `/analyze/pseudocode`；T5 走 `/analyze/covariates`。
- `/generate` 503 时会在合成阶段直接报 `TTE.HTTP` 并退出，**不会回退到本地模板**；此时改用 `--backend http` 或 `--backend scripted`。
- TTE 没有 `repair` 字段：L1 补丁不会发给服务端，只在 `episode.meta.extra.repair_ignored` 留痕。
- `/analyze/pseudocode` 返回的是论文方言的入排伪代码；适配器按 SQL 文本交给 V2，能否通过取决于返回内容。

TTE Agent 站点（2026-12-05 实测，`https://tteagent.com`）：

- `GET /health` 返回 200（0.056s），但 `protocol/coder/covariate` 三个 backend 的 `base_url` 都是 `null`。
- `POST /search` 返回 200（1.814s），确实是真实检索；但 top 5 是筛查、行为干预、药物试验，没有保乳/全切臂。
- `POST /generate` 返回 503 `protocol backend is unavailable`（0.259s）。
- `POST /analyze/covariates` 返回 503 `covariate backend is unavailable`（0.416s）。

因此 TTE 搜索可以接进 `--search-endpoint` 或 `--backend tte` 做真实检索演示，但当前返回的臂不适合本仓库的乳腺癌手术合成队列；论文生成与协变量端点不可用，原生适配器目前只验证了请求形状和响应解析，不能作为“论文模型已联调”的证据。

## 字典摄取

~~~bash
python -m harness dict ingest --file path/to/SEER.pdf --out knowledge/seer_vars.json
python -m harness dict ingest --file path/to/upload.csv --out knowledge/dicts/mine.json
python -m harness dict review
~~~

支持 PDF（SEER 版式）、CSV（name/label/type/codes 列，codes 用 `码=含义;...`）、JSON（`{variables:[...]}`）。XLSX/DOCX 未实现。解析产物记录 `provenance{file,page,line}` 与 `confidence`，`review` 列出 confidence < 0.8 的条目。

## 测试与验收

`python -m tests.run_tests` 覆盖：V0/V1/V2 正反例、T3 条件切分与 7 列全命中、T1 排序与占位臂清洗、scripted 序列、HTTP 无 key 报错、TTE 原生端点的请求/解析与全管线、合成试验的本地模板/HTTP 模型/TTE `/generate` 三条路径、CSV 摄取、CLI probe/review、三幕 demo 端到端、工作台多试验三臂设计/65+ 子组/取消/外部字典、episode 落盘回读。

当前实测：47/47 通过；字典 168 变量 / 77 带码表 / 1,116 码行；demo 变量包 16 变量 ≈1,448 token。

## 已知限制

- V1 没有 ICD-9/ICD-10 正则校验（demo 无 ICD 码列）；接 GEM 词表后补。
- T5 无金标，不判对错。
- 中文报告在旧 Windows 终端可能花屏（CLI 已强制 UTF-8）。
- `replay` 后端可复放 episode，但没有独立 CLI 子命令。
- TTE 的 `/generate` 与 `/analyze/covariates` 当前 503；原生适配器已写好并有单测，但端点恢复前不能算联调。TTE 也不接收 `repair`，L1 修复在 `--backend tte` 下不会改变服务端输出。
- 工作台的合成队列与条件仍是乳腺癌手术模板；换成其他疾病时只做流程演示，不能解释队列数。

## 迁移说明

2026-12-04 从 `E:/Documents/RSI` 根目录迁至 `codes/harness-rsi`。代码内的资源路径均相对仓库根目录（`parents[1]/knowledge` 等），不依赖旧位置；运行前先 `cd` 到仓库根目录。

# Harness-RSI

TTE Agent 的薄层验证器驱动有界 RSI（L1 任务内自省 + L3 跨代演化）实现：五个工具（T1–T5）、V0–V2 共 16 条确定性断言、L1 定向修复与跨阶段回溯、四层记忆、B0–B3 公平消融阶梯、L3 跨代程序记忆演化闭环，以及支持逐步自然语言介入（HITL）的多病种交互式研究工作台。

- 仓库：https://github.com/Zenurik-47/harness-rsi
- 方案文档（仓库外）：`E:/Documents/RSI/方案文档/Harness与RSI方案.md`、`E:/Documents/RSI/方案文档/Harness落地实施方案_V0-V2.md`
- 演化版本归档索引：[versions/INDEX.md](versions/INDEX.md)
- 组会演示指南：[docs/演示指南.md](docs/演示指南.md)
- 全流程追踪：[docs/全流程追踪.md](docs/全流程追踪.md)
- 上游论文与数据项目：`E:/Documents/Biostats_project`（不随本仓库分发）

### 范围声明

- 本仓库实现 **L1（任务内自省修复）+ L3（跨代演化外层程序记忆）**，不做 L2（权重微调迭代）；所有评测结论均限定在**固定数据切分、固定模型与预算下相对基线的对比**，不构成临床可用性声明。
- 当前验证器落地 **V0–V2 共 16 条确定性硬断言**（固定分母 16，`skip = 0`）；V3 方法学清单不计入硬门控与晋级判据。
- 默认 `scripted` 后端使用 fixture 序列做离线单测与演示；`http` 后端接入 OpenAI 兼容推理服务（支持按工具分别路由本地 vLLM/LoRA 与 DeepSeek API，并对 `temperature=0` 开启请求级磁盘缓存）；`tte` 后端接入 TTE Agent 原生端点。
- 队列执行基于 **2,000 行多病种动态合成数据**（按任务条件动态构造 `seer_base`），不含真实患者数据；T1 本地检索库支持 **6,065 条 ClinicalTrials.gov v2 试验**（SQLite FTS5）及演示语料回退。

---

## 快速开始

```bash
cd E:/Documents/RSI/codes/harness-rsi

# 1. 运行全套单元与集成测试（当前 100/100 通过）
python -m tests.run_tests

# 2. 启动多病种交互式研究工作台（检索 -> 选臂 -> 合成新试验 -> 逐步 HITL -> 交付）
python -m harness run

# 3. 离线三幕演示（S1/S2/S3）
python -m harness demo --scenario all

# 4. 同案公平消融对比（B0–B3 / H1）
python -m harness compare --modes B0,B1,B2,B3 --backend scripted

# 5. L3 跨代演化（先生成冻结划分清单，再运行多代演化）
python -m harness l3 split --mode seer-oncology --per-split 6 --out .tmp/split.json
python -m harness l3 run --manifest .tmp/split.json --config configs/route_a.json --generations 2 --candidates 2
```

其他常用诊断命令：

```bash
python -m harness probe --config configs/route_a.json        # 检查后端路由与环境变量配置
python -m harness verify --episode .tmp/out/<ep>.json        # 重新渲染单次 episode 验证报告
python -m harness trace --episode .tmp/out/<ep>.json --step t4  # 按环节追踪提示词、产物与耗时
```

---

## 目录结构

```text
harness/
  cli.py               统一 CLI 入口（run / demo / compare / verify / trace / dict / trials / probe / test / l3）
  studio.py            多病种交互式研究工作台（含逐步自然语言 HITL 检查点）
  compare.py           B0–B3 / H1 同案公平消融运行器与并排报告
  demo.py              三幕演示、控制器组装与后端构建
  synthesis.py         跨试验选臂后的目标试验综合器（SYNTH）
  dataset.py           多病种动态 2,000 行合成队列构造与 SQLite dry-run 执行器
  memory.py            四层记忆中的情景记忆实现（episodes.jsonl 召回与回写）
  contracts.py         ToolError / Meta / ToolResult / Finding / Verdict / TaskContext
  episode.py           Episode 持久化与读取
  report.py / trace.py 验证报告与全流程追踪渲染
  trials_ingest.py     ClinicalTrials.gov v2 JSON -> SQLite FTS5 索引构建
  layers/
    task_spec.py       ① 任务规范（TaskSpec，支持 exclude_nct_ids 留一屏蔽）
    planner.py         ② 规划器与执行序
    controller.py      ③ 控制器（协议门、L1 闭环、V2->T2 因果回溯、best-so-far）
    reflector.py       ⑥ 反射器（V0–V2 错误码到定向修复指令与路由策略）
  tools/
    base.py            工具基类
    t1_search.py       T1 试验检索（SQLite FTS5 + 可仿真度重排 + 留一屏蔽 / 远程 POST /search）
    t2_protocol.py     T2 协议生成（十字段 JSON + 尾括号容错恢复）
    t3_codes.py        T3 编码映射（条件切分 + 同义词扩展 + BM25 词表检索 + 逐条件保底装箱）
    t4_sql.py          T4 队列抽取 SQL 生成（受限子集方言）
    t5_covariates.py   T5 SAP 协变量提取
  verifier/
    v0.py              V0 结构层（6 条断言）
    v1.py              V1 编码层（5 条断言）
    v2.py              V2 落地执行层（5 条断言）
  sqlparse/
    lexer.py / parser.py / nodes.py   自研 SQL 子集词法/语法前端（支持 DISTINCT / LIKE / 带符号数）
  dict/
    model.py / ingest.py / normalize.py / index.py   数据字典摄取（PDF/CSV/JSON）与 BM25 索引
  backends/
    base.py / scripted.py / http.py / tte.py / replay.py
  l3/
    freeze.py          冻结区 SHA-256 校验（验证器/解析器/数据集/字典/划分清单）
    split.py           R1–R4 隔离划分生成器（standard / seer-oncology 模式）
    patch.py           4 类外置程序记忆白名单、因果证据绑定、5-gram Holdout 防泄露校验
    proposer.py        脱敏失败摘要（build_failure_digest）与候选补丁提议器
    runner.py          L3 演化主循环（层级分 S(x)、配对零退化 Holdout 门控、rejected_history 负反馈）
  prompts/
    synthesis.txt / t2_protocol.txt / t4_sql.txt / t5_covariates.txt
    routing_policy.json / t3_synonyms.json
knowledge/
  seer_vars.json       SEER 字典主库（168 变量 / 77 带码表 / 1,116 码行）
  seer_overrides.json  核心变量别名与类型校准
  data_dict.json       数据集级元信息（如随访上限）
  trials_ctg.sqlite    ClinicalTrials.gov v2 6,065 条试验 SQLite FTS5 库
  trials.json          离线演示试验语料
  memory/episodes.jsonl 情景记忆库
configs/
  default.json         默认配置
  route_a.json         Route A 混合路由配置（本地 LoRA T2/T5 + DeepSeek SYNTH/T4 + 磁盘缓存）
versions/              L3 真机演化各代候选的程序记忆独立归档（含 INDEX.md）
fixtures/              离线演示与单测 fixture
docs/                  架构决策、演示指南、全流程追踪文档
tests/                 20+ 测试模块，统一入口 python -m tests.run_tests
```

---

## 核心架构

### 1. 五个工具（严格顺序 T1 → T2 → T3 → T4 → T5）

| 工具 | 职责 | 关键约束 |
|---|---|---|
| **T1 试验检索** | 在 `trials_ctg.sqlite`（6,065 条 CTG 试验）或远程 `/search` 检索参考试验 | 支持 TTE 可仿真度先验重排与 `exclude_nct_ids` **留一屏蔽（Leave-One-Out）** |
| **T2 协议生成** | 输出 10 字段目标试验协议 JSON | 字段齐全、非空、含 `inclusion`/`exclusion` 段落与双臂定义 |
| **T3 编码映射** | 将纳排条件切分为 `INC-n`/`EXC-n`，经同义词扩展与 BM25 检索字典生成变量包 | **必须排在 T4 之前**；逐条件 Top-1 保底装箱，受 `budget_tokens` 控制 |
| **T4 队列抽取** | 仅依据 T3 变量包编写队列过滤 SQL | 单条 `SELECT`、CTE ≤ 12、首 CTE 读 `seer_base`、每 CTE 必带 `-- @criterion`、函数仅限 `julianday()`/`date()` |
| **T5 统计计划** | 结合疾病、干预与协议摘要输出 SAP 协变量清单 | 非空字符串列表，过 `SCHEMA.COVARIATES` 校验 |

### 2. V0–V2 确定性验证器（16 条断言，固定分母）

- **V0 结构层（6 条）**：`SCHEMA.PROTOCOL`、`SCHEMA.COVARIATES`、`PARSE.SQL`、`DIALECT.NO_PROSE`、`ORDER.T3_BEFORE_T4`、`FIELD.NO_EMPTY`。
- **V1 编码层（5 条）**：`VAR.IN_T3`、`CODE.DOMAIN`、`CODE.VERSION_GUARD`、`CODE.SYNTAX`、`COVERAGE.CRITERIA`（拒绝漏标、重复标、空/恒真 `WHERE`）。
- **V2 落地层（5 条）**：`EXEC.SUCCESS`、`COHORT.NONEMPTY`（2,000 行动态合成队列防全空与全未过滤）、`TIME.WINDOW`、`FOLLOWUP.COVERAGE`、`CRITERIA.CONSISTENT`（检测同列矛盾区间/等式）。

解析失败时 V1/V2 标 `skip`；L3 评分采用固定 16 分母（`skip = 0`）和层级分 $S(x) \in \{0,1,2,3\}$（依次通过 V0、V0+V1、V0+V1+V2）。

### 3. 四层记忆

- **工作记忆**：当前 episode 的 `TaskContext`、产物、报错与 trace（任务结束即归档）。
- **情景记忆**：`knowledge/memory/episodes.jsonl`，按错误码/工具/词元召回历史成功修复记录（人工来源优先），修复成功后自动回写。
- **语义记忆**：`knowledge/seer_vars.json` 等冻结领域知识，仅人工维护，L3 禁止修改。
- **程序记忆**：L3 允许演化的 4 类外置策略——`prompt_slots`（`t2_protocol.txt`、`t4_sql.txt`、`t5_covariates.txt` 中的 `{{L3_LEARNED_CONSTRAINTS}}` 槽位）、`routing_policy.json`、`t3_synonyms.json`、`params`（`budget_tokens`、`max_l1_rounds`、`max_patches`、`inject_episodic_hints`）。

### 4. L1 任务内自省修复

- 协议门（V0 `SCHEMA.PROTOCOL`/`FIELD.NO_EMPTY`）先守住 T2；后续每轮最多应用 `max_patches` 条补丁（默认 3），最多 `max_l1_rounds` 轮（默认 3）。
- 支持 **V2 → T2 因果回溯**（如 `FOLLOWUP.COVERAGE` 触发回退重修协议）与 **best-so-far** 保护（避免后续轮次改坏已通过断言）。
- 相同错误码集合重复出现时早停，防止死循环。

### 5. L3 跨代演化闭环

- **冻结区防篡改**：演化前后对验证器、SQL 解析器、数据集、字典和 `split_manifest.json` 执行 SHA-256 校验（`freeze.py`）。
- **脱敏失败摘要**：`proposer.py` 仅从 `selftest + dev` 失败断言中提取白名单诊断字段并截断，物理隔离 `holdout`，不喂入任务题面、协议全文或 SQL 原文。
- **跨代负反馈（`rejected_history`）**：将前代被拒候选的 `{generation, candidate_id, decision, detail, ops_summary}`（对 `REJECT.LEAKAGE` 脱敏清空 `ops_summary`）注入下一代提示词，避免重复无效试错。
- **前置校验门**：1–3 条原子 `ops`、白名单路径与参数边界、因果 `failure_code + evidence` 绑定、5-gram Holdout 防泄露校验（`REJECT.LEAKAGE`）。
- **晋级判据**：自测集准入（`hard_pass` 不降且无 V0 崩溃）→ 保留集逐题配对零退化红线（$n_{10}=0$ 且总层级分不降）→ 开发集配对净增益晋级（单线精英父代）。

---

## 交互式工作台与消融实验

### 交互式工作台（`python -m harness run`）

1. 自由输入疾病与可选外部字典（支持 PDF/CSV/JSON），T1 从本地 6,065 条 CTG SQLite 库或远程端点检索参考试验与治疗臂；
2. 跨试验选 2–6 个臂，`SYNTH` 综合出新的目标试验；
3. 支持在关键节点进行**逐步自然语言 HITL 审阅与修订**（传入 `--no-step-review` 可跳过）；
4. 完整交付写入 `.tmp/deliveries/<EPISODE_ID>/`（`study_brief.md`、`protocol.json`、`cohort.sql`、`analysis_plan.json`、`verification.json`）。

### B0–B3 公平消融（`python -m harness compare`）

| 模式 | 配置 | 检验目标 |
|---|---|---|
| `B0` | 原始单轮管线（给原始 `seer_base` 列名，无 T3 包、无 L1，含 T1 留一屏蔽） | 单轮生成基线 |
| `B1` | B0 + T3 变量包 + V0–V2 验证（不修复） | T3 编码前置与词表约束的贡献 |
| `B2` | 等 T4 预算独立采样 $k$ 个候选并按验证分选优（含 T1 留一屏蔽，无修复反馈） | 额外计算量能否解释 L1 收益 |
| `B3` / `H1` | 完整 Harness（T3 + 情景记忆 + V0–V2 + L1 定向修复与因果回溯） | 定向验证反馈闭环的净收益 |

---

## 接入真实模型与数据构建

### 1. OpenAI 兼容服务（支持分工具路由与磁盘缓存）

推荐使用配置文件（参考 [configs/route_a.json](configs/route_a.json)）或命令行覆盖：

```bash
export HARNESS_API_KEY=...       # DeepSeek / 主端点 key
export MATPOOL_VLLM_KEY=...      # 本地 vLLM / LoRA 端点 key（若需）

python -m harness run --backend http --config configs/route_a.json
```

`HttpBackend` 统一使用 `temperature = 0`（对 `deepseek-flash` 显式关闭 thinking），并在配置 `cache_dir`（如 `.tmp/llm_cache`）时启用请求级 SHA-256 磁盘缓存（命中标记 `cache_hit=True`），支持 L3 多代演化断点续跑与复现。

### 2. ClinicalTrials.gov 语料与字典构建

```bash
# 从 CTG v2 NCT*.json 目录构建本地 SQLite FTS5 索引
python -m harness trials ingest --src path/to/ctg_json_dir --out knowledge/trials_ctg.sqlite

# 字典摄取与低置信度条目复核
python -m harness dict ingest --file path/to/SEER.pdf --out knowledge/seer_vars.json
python -m harness dict ingest --file path/to/custom.csv --out knowledge/dicts/mine.json
python -m harness dict review
```

### 3. TTE Agent 原生端点（`--backend tte`）

```bash
python -m harness run --backend tte --tte-base-url https://tteagent.com --tte-timeout 120
```

注：2026-12-05 实测 `https://tteagent.com` 的 `/search` 可用，但 `/generate` 与 `/analyze/covariates` 返回 503；且 TTE 原生接口无 `repair` 字段，L1 补丁仅在 `meta.extra.repair_ignored` 留痕。

---

## 测试与真机实测概览

- **自动化测试**：`python -m tests.run_tests` 当前 **100/100 通过**，覆盖 V0–V2 正反例与加固、SQL 解析器、T1 FTS5 检索与留一屏蔽、T3/T4/T5、情景记忆召回与回写、V2→T2 回溯、HITL 工作台、B0–B3 消融、HTTP 缓存、TTE 适配器、L3 冻结校验/划分/防泄露/负反馈/晋级全链路。
- **L3 真机归档**：[versions/INDEX.md](versions/INDEX.md) 汇总了 6/6/6 切分下两轮真机演化各候选的程序记忆快照与配对指标（其中 Round 2 SEER oncology `gen2_cand1` 在避开第 1 代被拒路由后单点修改 `t4_sql.txt` 获 `PROMOTE`，自测 `hard_pass` 2/6 → 3/6，开发总层级分 +1，保留集 `hard_pass` 1/6 → 5/6 且 $n_{10}=0$）。

---

## 已知限制

- V1 尚未接入完整 ICD-9/ICD-10 GEM 词表校验；T5 仅做形态校验，无金标判对错。
- L3 当前落地为**单线唯一父代**（精英打擂台），多父代 `(dev_score, novelty)` 候选池尚未启用。
- `proposer.py` 的 `_desensitised_summary()` 目前依赖公开脱敏的验证器诊断文本，尚未对 `finding.message` 内置正则 PII/机构名掩码（接入真实受限日志前需补齐）。
- `replay` 后端支持代码级复放，暂未暴露独立 CLI 子命令。

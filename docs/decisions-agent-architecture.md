# 架构与研究路线决策记录（Agent Architecture & Bounded RSI）

> **日期**：2026-12-17  
> **状态**：已确认（Round 1 拷打收口）  
> **适用范围**：`codes/harness-rsi` 工程实现、2026-12-19 组会现场演示及后续本科毕业论文实验设计

---

## 已确认决策（Conclusions + Rationale）

### D1｜系统定位：强约束、条件回溯的领域 Agent（不走自由 ReAct）
- **结论**：保留 T1–T5 为核心工具骨干，但将 Planner / Controller 升级为**基于确定性验证器故障归因的动态跨阶段回溯状态机**（支持 V2 失败打回 T2 增量重算 `T2 → T3 → T4`、支持按需跳过 T1、支持交付前人机多轮局部修订）。
- **理由**：临床试验仿真（TTE）是强规范任务，过度自由的通用 ReAct 易被质疑为“套壳调 API”且可控性差；强约束 + 条件回溯既能盘活规划器/控制器/记忆层，又紧扣「验证器驱动的有界 RSI（L1 + L3）」主贡献。

### D2｜模型路线与控制变量边界（演示 vs 论文分层）
- **结论**：本周六（12/19）组会演示保留路线 A（矩池云 RTX 4090 跑原论文 `t2-dpo` / `t5-dpo` 双 LoRA + DeepSeek API 承载 `SYNTH` 与 `T4`），但必须跑通 **V2 失败归因回溯到原论文 `t2-dpo` 的真实自修复**；毕业论文正式实验将 T4 控制回原论文开源代码模型（`Qwen2.5-Coder-7B`），并补齐 B0 / B2（等预算独立采样 best-of-k） / B3（L1） / B4（L1+L3）对照。
- **理由**：在 48 小时内兼顾现场演示稳定性与学术诚实性，通过回溯修复 `t2-dpo` 直接回应“是否只吃通用大模型红利”的质疑。

### D3｜RSI 边界：坚持 L1 + L3（模型权重冻结，暂不做 L2）
- **结论**：沿用 2026-11-21 例会决议，保持 `t2-dpo` / `t5-dpo` 权重冻结；将 `t2-dpo` 暴露的固有缺陷（如纳排极性写反、随访窗超数据跨度）作为 L1 跨阶段回溯与后续 L3 提示词/编排演化的实验靶点。
- **理由**：外层 Harness 在冻结权重条件下拉高自训练模型通过率，能清晰隔离出 Harness 与有界 RSI 的净增益；同时保留后续向导师确认是否开启 L2 消融的扩展空间。

### D4｜今晚（12/17）工程升级范围（ROOM-002）
- **结论**：今晚高效率完成两项最能实质拉开与原论文差距的核心升级并完成 4090 真机实测：
  1. **跨阶段故障归因与回溯闭环**：Planner / Reflector 区分 `target_tool`（`T2` vs `T4`），当 V2 报 `FOLLOWUP.COVERAGE` 或协议级 `COHORT.NONEMPTY` 时，Controller 将结构化证据回溯给 `T2`（`t2-dpo`）修复协议并增量重跑 `T3 → 合成队列 → T4 → V0–V2`；
  2. **情景记忆真实自动写入 + 交付前人机多轮修订循环**：每次运行结束后自动调用 `memory.remember()` 将真实失败与修复记录入库；在 `studio.py` 交付前提供命令行多轮修订交互（用户可输入自然语言修订意见路由至 T2/T4 局部重跑复验，并将人工修订 diff 写入情景记忆，确认无误后再交付五文件）。
- **理由**：直接消除 Planner 静态化、L1 锁死 T4、Memory 未落盘、单向填空向导四项核心短板。

---

## 暂未确定 / 后续待推进项
1. **V3 方法学清单（6 条）与数据集知识表冻结签字**（周六组会后与导师确认）。
2. **100 条多病种/跨字典冻结任务集（`split_manifest.json`）与实验 0 基线失败分布**。
3. **正式实验将 T4 切换回 `Qwen2.5-Coder-7B` 并跑 B0–B4 全量对照**。

---

## 2026-12-21 新一轮架构升级决策（D5–D10，已定稿待落地）

### D5｜T1 接入真实 6,065 份 ClinicalTrials.gov 试验库（M1）
- **结论**：通过 `python -m harness trials ingest` 离线构建纯标准库 SQLite FTS5 + BM25 索引 `knowledge/trials_ctg.sqlite`（加入 `.gitignore`，不撑大仓库，保留 `trials.json` 供旧单测兼容）；建库期完成 `armGroups ↔ interventions` 关系缝合，检索期引入 TTE 可仿真度先验与数据字典联动重排，并支持评估期 `exclude_nct_ids` 留一屏蔽（Leave-One-Out）。
- **理由**：实测 600 份真实 `NCT*.json` 发现 100% 均为 `INTERVENTIONAL`、25.2% 为单臂/零臂、大量 `armGroups.label` 仅写 `"Arm 1"`/`"Experimental Group"`；必须缝合干预表并加权实体临床治疗试验，才能支持高质量跨试验选臂且防止基准泄露。

### D6｜逐阶段自然语言介入：采用轻量 LLM 意图翻译层 + Diff 预览 + `undo`（M2）
- **结论**：在 T2 / T3 / T4 / T5 每一步产出后提供交互式检查点（附 `--no-step-review` 供批量评估直通）；由可配置的通用模型充当人机意图翻译层，先输出结构化修改意图与 Diff 预览，经研究者回车确认后仅原地重跑当前步骤，支持 `undo` 一键回滚至上一步快照，并将介入记录写入情景记忆。
- **理由**：避免全流程跑完才返工，同时弥补 8B 专用 LoRA 对复杂中文口语指令遵循度不足的短板，且不牺牲控制面与验证器的确定性安全边界。

### D7｜动态合成队列、Best-so-far 快照与 T3/T4 实跑漏洞修复（M2）
- **结论**：`dataset.py` 支持对任意协议按 T3 变量包动态合成 200 行测试表（`V2.COHORT.NONEMPTY` 动态模式判据 `1 <= rows < 200`，保留乳腺癌 200 行模板兼容）；L1 循环增加 Best-so-far 快照保留（防止末轮退化覆盖历史最优解）；`t3_codes.py` 清洗 `None specified` 等空占位行并兼容多列表符号；`t4_sql.txt` 显式禁止 `CAST()` 并补充 `R13 (PARSE.FUNC_NOT_ALLOWED)`。
- **理由**：直接消除 2026-12-17 真机实跑暴露的 3 处退化与误报根因，并扫清多病种任务进入 L3 的阻塞。

### D8｜L3 搜索空间升级为“三层程序记忆联合演化”（M3）
- **结论**：L3 可修改空间不仅限于提示词文本，而是涵盖 ① 模块化提示词插槽 `{{L3_LEARNED_CONSTRAINTS}}`、② 外置归因与回溯路由表 `routing_policy.json`、③ 外置 T3 领域同义词表 `t3_synonyms.json` 及运行参数，强制每处修改绑定 `failure_digest` 失败码与证据 ID；验证器、解析器、字典、评估清单与模型权重全部 SHA-256 哈希冻结。
- **理由**：与普通自动提示优化（APO）拉开本质维度差距，同时确保演化过程完全可审计、可回滚。

### D9｜L3 评估防泄露、逐题配对零退化晋级与真实模型验收（M3）
- **结论**：① `split_manifest.json` 锚定 `standard.jsonl`（615 条留出测试划分）中的 SEER 实体瘤子集 + T1 留一屏蔽；② `selftest` 准入门槛设为 `>= parent.selftest_hard_pass` 且无 V0 崩溃；③ 晋级采用固定分母（`skip` 计 0）+ 层级推进分 `S(x) ∈ {0..3}` + 保留集逐题配对零退化（$n_{10}=0$）→ 开发集配对净胜；④ **L3 验收禁止用 `scripted`**，必须租卡用真实模型做小规模（如 `2×2×6/6/6`）实机验收。
- **理由**：彻底杜绝训练集与检索答案双重污染，避免集合均值掩盖单题退化，并保证小样本真实模型验收具备足够分辨率。

### D10｜真实模型 `temperature=0` 请求哈希磁盘缓存（M2/M3）
- **结论**：在 `HttpBackend` 增加透明磁盘缓存（键为 `sha256(url + model + messages + temp)`，仅 `temp=0` 启用，命中标记 `cache_hit=True`）。
- **理由**：100% 保留真实模型原始输出，同时避免 L3 多候选评估中重复计算未改动工具（如 `t2-dpo`），可节省 50%–70% 真机算力时间并支持断点续跑。

---

## 2026-12-25 L1 与验证器深度审查补丁决策（D11–D13，合并进 M1/M2）

### D11｜L3 冻结前验证器与解析器封板加固（M2-A）
- **结论**：① `V0 (PARSE.SQL)` 强制校验 CTE 线性过滤链拓扑（`ctes[i].source == ctes[i-1].name`、`final.source == ctes[-1].name` 且 `final.where is None`），`V0/V1` 全量覆盖 `select.cols` 与 `final.where`，`V1 (COVERAGE.CRITERIA)` 要求标签唯一且对应 CTE 含非空 `WHERE` 列谓词（堵死 Goodhart 钻空子漏洞）；② 确立严格固定 16 断言不变量（V0=6, V1=5, V2=5，1 断言 = 1 `Finding`，多处违规归并至 `sub_errors`）；③ 修复 `V2` 两处 `AttributeError` 崩溃、升级 `CRITERIA.CONSISTENT` 支持 `AND` 合取上的 `=/!=`、多等值互斥、`IN/NOT IN` 与数值区间冲突、补齐 `V0` 协议子对象校验及大小写无关纳排标题；④ `lexer/parser` 支持双引号列名并将 `CAST(expr AS type)` 直译为 `PARSE.FUNC_NOT_ALLOWED`。
- **理由**：`verifier/*` 与 `sqlparse/*` 一旦在 M3 纳入 SHA-256 冻结区就不可更改，必须在冻结前消除崩溃、分母漂移与奖励黑客隐患。

### D12｜L1 真闭环：情景记忆真注入、`Reflector` 全失败码覆盖与容错早停（M2-B）
- **结论**：① 打通情景记忆真实注入链路：对 `T2/T4/T5` 修复统一召回 `outcome=="fixed"` 历史经验（中英文混合分词，`human > seed > auto` 排序），经 `inject_episodic_hints` 开关真正拼入 `HttpBackend._repair_feedback()`；② `Reflector` 补齐 `PARSE.SYNTAX`、`PARSE.NO_SEER_BASE`、`PARSE.CTE_LIMIT`、`PARSE.STATEMENT_COUNT`、`PARSE.FUNC_NOT_ALLOWED`、`CODE.SYNTAX`、`COHORT.OVERINCLUSIVE`、`SCHEMA.COVARIATES` 全部映射并注入 `column/value/line` 定位证据；③ 将解析类 `ToolError` 转为 V0 失败纳入 L1 预算、为 T5 补 1 次有界格式修复、早停签名升级为 `(target_tool, code_key, violation_fingerprint)` 防误杀收敛过程。
- **理由**：消除早期实现的“只打印不注入”假记忆、首轮 `empty patch set` 拒修与格式异常直接崩溃。

### D13｜去乳腺癌硬编码、公平 `B0–B3` 基线与账本/回放完备性（M1/M2-B）
- **结论**：① `studio.py`/`synthesis.py` 剥离硬编码乳腺癌 7 条纳排与 `expected=12/2`（仅 `scripted` 演示保留），`t2_protocol.txt` 改用中性 `timeFrame` 占位（演示若需 5-year 回溯由任务需求自然引入）；② `T3` 升级为“逐条件 Top-1 保底 + 全局余量”两阶段装箱、取消 `_OVERRIDES` 进程级单例缓存、修复 `T5` 提示词接入协议摘要；③ `compare.py` 扩展公平 `B0`（全量表列名无 T3 压缩）/ `B1`（有 T3 无 L1）/ `B2`（等预算 Best-of-k）/ `B3`（完整 L1）消融阶梯；④ `Controller` 汇总整单与逐轮 Token/缓存账本，`ReplayBackend` 支持多轮修复序列回放。
- **理由**：确保多病种真实试验无缝贯通、毕业论文消融基线公平无懈可击，并为 M3 L3 晋级与离线审计提供完整账本。

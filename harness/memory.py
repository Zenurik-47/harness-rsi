"""Four-layer memory. This module owns the episodic layer.

semantic  = knowledge/seer_vars.json (dictionary)
procedural= prompts + fixtures (checked into the repo)
working   = TaskContext for the current episode
episodic  = knowledge/memory/episodes.jsonl, recalled by token overlap
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TOKEN = re.compile(r"[a-zA-Z0-9_.]+")
CJK = re.compile(r"[\u4e00-\u9fff]+")
STOP = {
    # English
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
    "does", "for", "from", "had", "has", "have", "if", "in", "into", "is", "it",
    "may", "might", "must", "no", "not", "of", "on", "only", "or", "over", "should",
    "so", "than", "that", "the", "then", "these", "this", "those", "to", "under",
    "was", "were", "will", "with", "would",
    # Chinese
    "的", "了", "在", "是", "和", "与", "及", "或", "为", "对", "把", "将", "中",
    "上", "下", "内", "时", "有", "无", "并", "而", "就", "都", "也", "很", "不",
    "要", "请", "用", "个", "这", "那", "等", "可", "以", "于", "之", "其", "他",
    "她", "它", "我", "你", "们", "从", "到", "被", "由", "让", "给", "吗", "呢",
    "啊", "缺失", "字段", "条件", "的问题", "问题", "不能", "不要", "直接", "同一",
    "协议", "过程式", "伪代码",
}


def _tokens(text: str) -> set:
    """Hybrid EN/ZH tokenizer: ASCII words plus CJK bigrams.

    Two-character CJK runs also emit their single characters so short phrases
    such as "码值" match records even when segmentation differs.
    """
    text = text or ""
    tokens = set()
    for raw in TOKEN.findall(text):
        low = raw.lower()
        if len(low) > 1 and low not in STOP:
            tokens.add(low)
    for run in CJK.findall(text):
        if len(run) == 1:
            if run not in STOP:
                tokens.add(run)
        elif len(run) == 2:
            if run not in STOP:
                tokens.add(run)
            for ch in run:
                if ch not in STOP:
                    tokens.add(ch)
        else:
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if bigram not in STOP:
                    tokens.add(bigram)
    return tokens


def _source_priority(record: dict) -> int:
    source = record.get("source")
    if source == "human":
        return 2
    if not source or source == "seed":
        return 1
    return 0


class Memory:
    def __init__(self, path: str = None, seed: str = None):
        root = Path(__file__).resolve().parents[1] / "knowledge" / "memory"
        self.path = Path(path) if path else root / "episodes.jsonl"
        self.records = []
        seen = set()
        for target in (Path(seed) if seed else root / "episodes.jsonl", self.path):
            key = str(target.resolve())
            if key in seen:
                continue
            seen.add(key)
            if target.exists():
                for line in target.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def recall(self, query: str, k: int = 3, failure_codes: list = None,
               target_tool: str = None, only_fixed: bool = True) -> list:
        wanted_codes = {str(code) for code in (failure_codes or []) if code}
        wanted_tokens = _tokens(query)
        if not wanted_codes and not wanted_tokens:
            return []
        scored = []
        for record in self.records:
            if only_fixed:
                outcome = record.get("outcome")
                if outcome not in (None, "", "fixed"):
                    continue
            rec_codes = {str(code) for code in (record.get("failure_codes") or []) if code}
            rec_tools = set(record.get("target_tools") or [])
            single_tool = record.get("target_tool")
            if single_tool:
                rec_tools.add(single_tool)
            haystack = " ".join([
                str(record.get("note") or ""),
                str(record.get("patch") or ""),
                str(record.get("instruction") or ""),
                " ".join(str(x) for x in (record.get("failure_codes") or [])),
                " ".join(str(x) for x in (record.get("fields") or [])),
            ])
            code_hits = len(wanted_codes & rec_codes)
            score = (
                5 * code_hits
                + (2 if target_tool and target_tool in rec_tools else 0)
                + len(wanted_tokens & _tokens(haystack))
            )
            if score <= 0:
                continue
            priority = _source_priority(record)
            scored.append((code_hits, priority if code_hits else 0, score, priority, str(record.get("id") or ""), record))
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3], item[4]))
        distinct = {}
        for _ch, _cp, score, _priority, _id, record in scored:
            key = record.get("patch") or record.get("id")
            if key in distinct:
                continue
            distinct[key] = {**record, "score": score}
            if len(distinct) >= k:
                break
        return list(distinct.values())

    def remember(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)

    def stats(self) -> dict:
        return {"episodic_records": len(self.records), "path": str(self.path)}

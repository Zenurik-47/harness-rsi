"""Layer 2: Planner — fixed five-step plan for the TTE pipeline."""
from __future__ import annotations


def plan_for(task) -> list:
    return [
        {"step": 1, "tool": "T1", "intent": f"检索与 {task.disease} 相关的已注册试验"},
        {"step": 2, "tool": "T2", "intent": "生成十字段协议 JSON"},
        {"step": 3, "tool": "T3", "intent": "解析纳排条件并检索变量包（必须先于 T4）"},
        {"step": 4, "tool": "T4", "intent": "在变量包约束下生成队列 SQL"},
        {"step": 5, "tool": "T5", "intent": "抽取 SAP 协变量清单"},
    ]

"""Helpers for coordinating note tool usage instructions."""

from __future__ import annotations

from models import TodoItem


def build_note_guidance(task: TodoItem) -> str:
    """Generate note tool usage guidance for a specific task."""

    if task.note_id:
        return (
            "笔记协作指引：\n"
            f"- 当前任务笔记 ID：{task.note_id}。\n"
            "- 在书写总结前建议先读取笔记内容以获取最新上下文。\n"
            "- 完成分析后请同步增量信息到该笔记中。\n"
            "- 建议保持原有段落结构，新增内容请在对应段落中补充。\n"
            "- 成功同步到笔记后，再输出面向用户的总结。\n"
        )

    return (
        "笔记协作指引：\n"
        "- 当前任务尚未建立笔记，请先创建一个任务笔记。\n"
        "- 创建成功后记录返回的 note_id，并在后续所有更新中复用。\n"
        "- 同步笔记后，再输出面向用户的总结。\n"
    )

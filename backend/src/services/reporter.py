"""Service that consolidates task results into the final report with tool support."""

from __future__ import annotations

import json
from typing import List, Optional, Callable, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool

from models import SummaryState
from config import Configuration
from utils import strip_thinking_tokens
from services.text_processing import strip_tool_calls
from mcp_server import manage_note

@tool
def note_tool(
    action: str,
    title: str = None,
    content: str = None,
    note_id: str = None,
    note_type: str = None,
    tags: List[str] = None
) -> str:
    """Manage research notes. Actions: create, update, read, list."""
    return manage_note(action, title, content, note_id, note_type, tags)

class ReportingService:
    """Generates the final structured report with tool support."""

    def __init__(self, llm: ChatOpenAI, config: Configuration) -> None:
        self._llm = llm.bind_tools([note_tool])
        self._config = config

    def generate_report(
        self, 
        state: SummaryState,
        on_tool_call: Optional[Callable[[dict[str, Any]], None]] = None
    ) -> str:
        """Generate a structured report based on completed tasks."""

        tasks_block = []
        for task in state.todo_items:
            summary_block = task.summary or "暂无可用信息"
            sources_block = task.sources_summary or "暂无来源"
            tasks_block.append(
                f"### 任务 {task.id}: {task.title}\n"
                f"- 任务目标：{task.intent}\n"
                f"- 检索查询：{task.query}\n"
                f"- 执行状态：{task.status}\n"
                f"- 任务总结：\n{summary_block}\n"
                f"- 来源概览：\n{sources_block}\n"
            )

        note_references = []
        for task in state.todo_items:
            if task.note_id:
                note_references.append(
                    f"- 任务 {task.id}《{task.title}》：note_id={task.note_id}"
                )

        notes_section = "\n".join(note_references) if note_references else "- 暂无可用任务笔记"

        prompt = (
            f"研究主题：{state.research_topic}\n"
            f"任务概览：\n{''.join(tasks_block)}\n"
            f"可用任务笔记：\n{notes_section}\n"
            "整合所有信息后撰写最终报告。"
        )

        messages = [SystemMessage(content=prompt)]
        response = self._llm.invoke(messages)

        # Handle tool calls if any
        while response.tool_calls:
            messages.append(response)
            for tool_call in response.tool_calls:
                if on_tool_call:
                    on_tool_call({
                        "type": "tool_call",
                        "tool": tool_call["name"],
                        "parameters": tool_call["args"]
                    })
                
                result = note_tool.invoke(tool_call["args"])
                
                if on_tool_call:
                    on_tool_call({
                        "type": "tool_result",
                        "tool": tool_call["name"],
                        "result": result
                    })
                
                messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
            response = self._llm.invoke(messages)

        report_text = response.content.strip()

        if self._config.strip_thinking_tokens:
            report_text = strip_thinking_tokens(report_text)

        report_text = strip_tool_calls(report_text).strip()

        return report_text or "报告生成失败，请检查输入。"

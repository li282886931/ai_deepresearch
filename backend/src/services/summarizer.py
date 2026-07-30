"""Task summarization utilities using native LangChain and MCP tools."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Tuple, List, Optional, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool

from models import SummaryState, TodoItem
from config import Configuration
from utils import strip_thinking_tokens
from services.notes import build_note_guidance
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

class SummarizationService:
    """Handles synchronous and streaming task summarization with tool support."""

    def __init__(
        self,
        llm: ChatOpenAI,
        config: Configuration,
    ) -> None:
        self._llm = llm.bind_tools([note_tool])
        self._config = config

    def summarize_task(
        self, 
        state: SummaryState, 
        task: TodoItem, 
        context: str,
        on_tool_call: Optional[Callable[[dict[str, Any]], None]] = None
    ) -> str:
        """Generate a task-specific summary using the summarizer agent."""

        prompt = self._build_prompt(state, task, context)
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
                        "parameters": tool_call["args"],
                        "task_id": task.id
                    })
                
                result = note_tool.invoke(tool_call["args"])
                
                if on_tool_call:
                    on_tool_call({
                        "type": "tool_result",
                        "tool": tool_call["name"],
                        "result": result,
                        "task_id": task.id
                    })
                
                messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
            response = self._llm.invoke(messages)

        summary_text = response.content.strip()
        if self._config.strip_thinking_tokens:
            summary_text = strip_thinking_tokens(summary_text)

        summary_text = strip_tool_calls(summary_text).strip()

        return summary_text or "暂无可用信息"

    def stream_task_summary(
        self, state: SummaryState, task: TodoItem, context: str
    ) -> Tuple[Iterator[str], Callable[[], str]]:
        """Stream the summary text for a task while collecting full output."""

        prompt = self._build_prompt(state, task, context)
        remove_thinking = self._config.strip_thinking_tokens
        
        raw_buffer = ""
        visible_output = ""
        emit_index = 0

        def flush_visible() -> Iterator[str]:
            nonlocal emit_index, raw_buffer
            while True:
                start = raw_buffer.find("<think>", emit_index)
                if start == -1:
                    if emit_index < len(raw_buffer):
                        segment = raw_buffer[emit_index:]
                        emit_index = len(raw_buffer)
                        if segment:
                            yield segment
                    break

                if start > emit_index:
                    segment = raw_buffer[emit_index:start]
                    emit_index = start
                    if segment:
                        yield segment

                end = raw_buffer.find("</think>", start)
                if end == -1:
                    break
                emit_index = end + len("</think>")

        def generator() -> Iterator[str]:
            nonlocal raw_buffer, visible_output
            messages = [SystemMessage(content=prompt)]
            
            # Simple streaming implementation
            for chunk in self._llm.stream(messages):
                content = chunk.content
                if not content: continue
                raw_buffer += content
                if remove_thinking:
                    for segment in flush_visible():
                        visible_output += segment
                        yield segment
                else:
                    visible_output += content
                    yield content

        def get_summary() -> str:
            cleaned = strip_thinking_tokens(visible_output) if remove_thinking else visible_output
            return strip_tool_calls(cleaned).strip()

        return generator(), get_summary

    def _build_prompt(self, state: SummaryState, task: TodoItem, context: str) -> str:
        """Construct the summarization prompt shared by both modes."""

        return (
            f"任务主题：{state.research_topic}\n"
            f"任务名称：{task.title}\n"
            f"任务目标：{task.intent}\n"
            f"检索查询：{task.query}\n"
            f"任务上下文：\n{context}\n"
            f"{build_note_guidance(task)}\n"
            "请返回一份面向用户的 Markdown 总结。"
        )

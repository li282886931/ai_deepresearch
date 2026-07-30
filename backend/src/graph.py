import json
import logging
import operator
from typing import Annotated, List, Optional, TypedDict, Union

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode

from config import Configuration
from models import TodoItem
from prompts import (
    report_writer_instructions,
    task_summarizer_instructions,
    todo_planner_instructions,
    get_current_date
)

logger = logging.getLogger(__name__)

class ResearchState(TypedDict):
    research_topic: str
    todo_items: Annotated[List[TodoItem], operator.add]
    web_research_results: Annotated[List[str], operator.add]
    sources_gathered: Annotated[List[str], operator.add]
    research_loop_count: int
    structured_report: Optional[str]
    report_note_id: Optional[str]
    report_note_path: Optional[str]
    # For LangGraph internal tracking if needed
    messages: Annotated[List[BaseMessage], operator.add]

def create_research_graph(config: Configuration, tools: List):
    """Create the LangGraph for deep research."""
    
    # Initialize LLM
    llm_kwargs = {
        "temperature": 0.0,
        "model": config.llm_model_id or config.local_llm,
    }
    
    if config.llm_provider == "ollama":
        llm_kwargs["base_url"] = config.sanitized_ollama_url()
        llm_kwargs["api_key"] = config.llm_api_key or "ollama"
    elif config.llm_provider == "lmstudio":
        llm_kwargs["base_url"] = config.lmstudio_base_url
        llm_kwargs["api_key"] = config.llm_api_key or "lmstudio"
    else:
        if config.llm_base_url:
            llm_kwargs["base_url"] = config.llm_base_url
        if config.llm_api_key:
            llm_kwargs["api_key"] = config.llm_api_key

    llm = ChatOpenAI(**llm_kwargs)
    
    # --- Nodes ---
    
    def planner_node(state: ResearchState):
        prompt = todo_planner_instructions.format(
            current_date=get_current_date(),
            research_topic=state["research_topic"],
        )
        # Using a fresh LLM call for planning
        response = llm.invoke([SystemMessage(content=prompt), HumanMessage(content="Please plan the research tasks.")])
        
        # Parse tasks from response (reusing logic or simple parsing)
        # For simplicity, we assume the planner returns a JSON with 'tasks'
        content = response.content
        try:
            # Try to find JSON in content
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                data = json.loads(content[start:end+1])
                tasks_data = data.get("tasks", [])
            else:
                tasks_data = []
        except:
            tasks_data = []
            
        todo_items = []
        for idx, item in enumerate(tasks_data, start=1):
            todo_items.append(TodoItem(
                id=idx,
                title=item.get("title", f"Task {idx}"),
                intent=item.get("intent", ""),
                query=item.get("query", state["research_topic"])
            ))
            
        if not todo_items:
            todo_items = [TodoItem(id=1, title="基础背景梳理", intent="收集核心背景", query=state["research_topic"])]
            
        return {"todo_items": todo_items}

    def researcher_node(state: ResearchState):
        # This node executes one task at a time or all tasks
        # In a real LangGraph, we might use a loop or map
        # For now, let's implement a simple loop inside the node or via edges
        
        # We'll handle tasks sequentially for now to match original logic
        new_results = []
        new_sources = []
        
        # We need tools here. Tools are passed to the graph.
        # However, researcher_node itself doesn't call tools directly if we use ToolNode.
        # But we want a more custom researcher that uses tools and then summarizes.
        
        # Let's use a ReAct style for each task? Or just a simple tool call.
        # Re-using the logic from summarizer and search service.
        
        return {} # Placeholder, logic will be handled in the main agent for now or expanded here

    def reporter_node(state: ResearchState):
        tasks_block = []
        for task in state["todo_items"]:
            tasks_block.append(
                f"### 任务 {task.id}: {task.title}\n"
                f"- 任务目标：{task.intent}\n"
                f"- 任务总结：\n{task.summary or '暂无'}\n"
            )
            
        prompt = report_writer_instructions.format(
            research_topic=state["research_topic"],
            tasks_block="".join(tasks_block)
        )
        
        response = llm.invoke([SystemMessage(content=prompt)])
        return {"structured_report": response.content}

    # --- Build Graph ---
    workflow = StateGraph(ResearchState)
    
    workflow.add_node("planner", planner_node)
    workflow.add_node("reporter", reporter_node)
    
    workflow.add_edge(START, "planner")
    # For now, we go straight to reporter as we'll handle researcher in agent.py 
    # to keep the streaming logic which is complex in LangGraph for this specific app
    workflow.add_edge("planner", "reporter")
    workflow.add_edge("reporter", END)
    
    return workflow.compile()

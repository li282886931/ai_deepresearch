"""Search dispatch helpers using native libraries."""

from __future__ import annotations

import logging
import json
import os
from typing import Any, Optional, Tuple

from duckduckgo_search import DDGS
from tavily import TavilyClient

from config import Configuration
from utils import (
    deduplicate_and_format_sources,
    format_sources,
    get_config_value,
)

logger = logging.getLogger(__name__)

MAX_TOKENS_PER_SOURCE = 2000

def dispatch_search(
    query: str,
    config: Configuration,
    loop_count: int,
) -> Tuple[dict[str, Any] | None, list[str], Optional[str], str]:
    """Execute configured search backend and normalise response payload."""

    search_api = get_config_value(config.search_api)
    results = []
    notices = []
    answer_text = None

    try:
        if search_api == "tavily":
            api_key = os.getenv("TAVILY_API_KEY")
            if api_key:
                client = TavilyClient(api_key=api_key)
                search_response = client.search(query, max_results=5)
                results = search_response.get("results", [])
                answer_text = search_response.get("answer")
            else:
                notices.append("Tavily API key not found, falling back to DuckDuckGo")
                search_api = "duckduckgo"

        if search_api == "duckduckgo":
            with DDGS() as ddgs:
                ddgs_results = list(ddgs.text(query, max_results=5))
                # Normalize DDGS results to match Tavily-like structure
                results = [
                    {
                        "title": r.get("title"),
                        "url": r.get("href"),
                        "content": r.get("body"),
                    }
                    for r in ddgs_results
                ]

    except Exception as exc:
        logger.exception("Search backend %s failed: %s", search_api, exc)
        notices.append(f"Search failed: {str(exc)}")

    payload = {
        "results": results,
        "backend": search_api,
        "answer": answer_text,
        "notices": notices,
    }

    return payload, notices, answer_text, search_api


def prepare_research_context(
    search_result: dict[str, Any] | None,
    answer_text: Optional[str],
    config: Configuration,
) -> tuple[str, str]:
    """Build structured context and source summary for downstream agents."""

    sources_summary = format_sources(search_result)
    context = deduplicate_and_format_sources(
        search_result or {"results": []},
        max_tokens_per_source=MAX_TOKENS_PER_SOURCE,
        fetch_full_page=config.fetch_full_page,
    )

    if answer_text:
        context = f"AI直接答案：\n{answer_text}\n\n{context}"

    return sources_summary, context

import os
import json
import logging
from pathlib import Path
from typing import Optional, List
from mcp.server.fastmcp import FastMCP
from duckduckgo_search import DDGS
from tavily import TavilyClient

logger = logging.getLogger(__name__)

mcp = FastMCP("ResearchTools")

# --- Note Tool ---

def get_notes_dir():
    notes_dir = os.getenv("NOTES_WORKSPACE", "notes")
    os.makedirs(notes_dir, exist_ok=True)
    return Path(notes_dir)

@mcp.tool()
def manage_note(
    action: str,
    title: Optional[str] = None,
    content: Optional[str] = None,
    note_id: Optional[str] = None,
    note_type: Optional[str] = None,
    tags: Optional[List[str]] = None
) -> str:
    """Manage research notes.
    Actions: create, update, read, list.
    """
    notes_dir = get_notes_dir()
    
    if action == "create":
        import uuid
        nid = str(uuid.uuid4())[:8]
        file_path = notes_dir / f"{nid}.md"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# {title or 'Untitled'}\n\n")
            if tags:
                f.write(f"Tags: {', '.join(tags)}\n\n")
            f.write(content or "")
        return f"Note created. ID: {nid}"
    
    elif action == "update":
        if not note_id:
            return "❌ Error: note_id is required for update"
        file_path = notes_dir / f"{note_id}.md"
        if not file_path.exists():
            return f"❌ Error: Note {note_id} not found"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"# {title or 'Untitled'}\n\n")
            if tags:
                f.write(f"Tags: {', '.join(tags)}\n\n")
            f.write(content or "")
        return f"Note {note_id} updated."
    
    elif action == "read":
        if not note_id:
            return "❌ Error: note_id is required for read"
        file_path = notes_dir / f"{note_id}.md"
        if not file_path.exists():
            return f"❌ Error: Note {note_id} not found"
        return file_path.read_text(encoding="utf-8")
    
    elif action == "list":
        notes = []
        for f in notes_dir.glob("*.md"):
            notes.append(f.stem)
        return "Notes: " + ", ".join(notes)
    
    return f"❌ Error: Unknown action {action}"

# --- Search Tool ---

@mcp.tool()
def search(query: str, backend: str = "ddgs", max_results: int = 5) -> str:
    """Search the web for information."""
    if backend == "tavily":
        api_key = os.getenv("TAVILY_API_KEY")
        if api_key:
            client = TavilyClient(api_key=api_key)
            results = client.search(query, max_results=max_results)
            return json.dumps(results)
    
    # Fallback to DDGS
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
        return json.dumps(results)

if __name__ == "__main__":
    mcp.run()

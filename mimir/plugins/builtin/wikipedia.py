"""
Mimir built-in English Wikipedia tool.

Provides real-time access to all 6.8+ million English Wikipedia articles
via the official Wikimedia REST & Action APIs with zero API keys required.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, List, Optional

from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class WikipediaPlugin(MimirPlugin):
    """Provides comprehensive English Wikipedia search and article retrieval."""

    def __init__(self, rag_engine: Optional[Any] = None) -> None:
        self.rag_engine = rag_engine

    @property
    def name(self) -> str:
        return "wikipedia"

    @property
    def description(self) -> str:
        return "Search and retrieve factual knowledge from all English Wikipedia articles."

    def get_tools(self) -> List[ToolDefinition]:
        def search_wikipedia(query: str, limit: int = 5) -> str:
            """Search English Wikipedia for matching article titles and descriptions.

            Args:
                query: Topic or entity to search for on Wikipedia.
                limit: Maximum number of search results to return (default 5).
            """
            try:
                encoded = urllib.parse.quote_plus(query)
                url = (
                    f"https://en.wikipedia.org/w/api.php?action=opensearch"
                    f"&search={encoded}&limit={limit}&namespace=0&format=json"
                )
                headers = {"User-Agent": "MimirAI/1.0 (https://github.com/mimir-ai; contact@mimir.ai)"}
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                # OpenSearch format: [query, [titles], [descriptions], [urls]]
                if len(data) >= 4 and data[1]:
                    titles, descs, urls = data[1], data[2], data[3]
                    entries = []
                    for t, d, u in zip(titles, descs, urls):
                        desc_str = f": {d}" if d else ""
                        entries.append(f"• **{t}**{desc_str}\n  Link: {u}")
                    return f"Wikipedia Search Results for '{query}':\n\n" + "\n\n".join(entries)
                return f"No Wikipedia articles found matching '{query}'."
            except Exception as e:
                return f"Wikipedia search error: {str(e)}"

        def get_wikipedia_summary(title: str) -> str:
            """Fetch the encyclopedic summary and key facts for an English Wikipedia article.

            Args:
                title: Exact or approximate article title (e.g. 'Quantum computing' or 'Albert Einstein').
            """
            try:
                # Format title for REST API (spaces to underscores)
                formatted_title = urllib.parse.quote(title.strip().replace(" ", "_"))
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{formatted_title}"
                headers = {"User-Agent": "MimirAI/1.0 (https://github.com/mimir-ai; contact@mimir.ai)"}
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                page_title = data.get("title", title)
                description = data.get("description", "")
                extract = data.get("extract", "")
                content_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")

                if not extract:
                    return f"No summary extract available for '{title}'."

                # Ingest into local RAG memory if available
                if self.rag_engine is not None:
                    try:
                        self.rag_engine.ingest_text(
                            text=f"{page_title}\n\n{extract}",
                            source_id=f"wikipedia:{page_title}",
                            metadata={"url": content_url, "title": page_title, "source": "wikipedia"},
                        )
                    except Exception:
                        pass

                header_line = f"### {page_title}"
                if description:
                    header_line += f" *({description})*"

                result = f"{header_line}\n\n{extract}"
                if content_url:
                    result += f"\n\nSource: {content_url}"
                return result
            except urllib.error.HTTPError as he:
                if he.code == 404:
                    # Try search fallback
                    return f"Article '{title}' not found directly. Try searching first with `search_wikipedia`."
                return f"Wikipedia API HTTP error {he.code}: {he.reason}"
            except Exception as e:
                return f"Could not retrieve Wikipedia article: {str(e)}"

        return [
            ToolDefinition(
                name="search_wikipedia",
                description="Search English Wikipedia for matching articles on any concept, person, or event.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search term or concept"},
                        "limit": {"type": "integer", "description": "Max number of results (default 5)"},
                    },
                    "required": ["query"],
                },
                fn=search_wikipedia,
            ),
            ToolDefinition(
                name="get_wikipedia_summary",
                description="Fetch the encyclopedic summary and facts for a specific Wikipedia article.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Title of the Wikipedia article"},
                    },
                    "required": ["title"],
                },
                fn=get_wikipedia_summary,
            ),
        ]

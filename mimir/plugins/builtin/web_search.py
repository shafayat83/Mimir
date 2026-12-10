"""
Mimir built-in web search tool.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import List

from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class WebSearchPlugin(MimirPlugin):
    """Provides web search query capabilities."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for real-time information and documentation."

    def get_tools(self) -> List[ToolDefinition]:
        def search_web(query: str, max_results: int = 5) -> str:
            """Search the web for a query and return relevant summaries.

            Args:
                query: Search query terms.
                max_results: Max results to fetch.
            """
            try:
                # Use DuckDuckGo Instant Answer API (zero API key required)
                encoded_query = urllib.parse.quote_plus(query)
                url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_html=1&skip_disambig=1"
                req = urllib.request.Request(url, headers={"User-Agent": "Mimir-AI/0.1.0"})
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                results = []
                abstract = data.get("AbstractText")
                if abstract:
                    results.append(f"Summary: {abstract}\nSource: {data.get('AbstractURL', '')}")

                related = data.get("RelatedTopics", [])
                for topic in related[:max_results]:
                    if "Text" in topic:
                        results.append(f"- {topic['Text']}\n  Link: {topic.get('FirstURL', '')}")

                if results:
                    return "\n\n".join(results)
                return f"No immediate instant results found for '{query}'. Try a more specific technical term."
            except Exception as e:
                return f"Web search could not be completed: {str(e)}"

        return [
            ToolDefinition(
                name="search_web",
                description="Search the web for real-time information.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query terms"},
                        "max_results": {"type": "integer", "description": "Max results"},
                    },
                    "required": ["query"],
                },
                fn=search_web,
            )
        ]


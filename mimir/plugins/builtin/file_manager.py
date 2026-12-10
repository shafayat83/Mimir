"""
Mimir built-in file manager plugin.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class FileManagerPlugin(MimirPlugin):
    """File reading, listing, and inspection tools."""

    @property
    def name(self) -> str:
        return "file_manager"

    @property
    def description(self) -> str:
        return "Inspect directories and read local file contents."

    def get_tools(self) -> List[ToolDefinition]:
        def read_file(path: str, max_lines: int = 200) -> str:
            """Read text from a local file up to max_lines.

            Args:
                path: Absolute or relative path to file.
                max_lines: Maximum lines to return.
            """
            p = Path(path)
            if not p.is_file():
                return f"Error: File not found at '{path}'"
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            preview = lines[:max_lines]
            result = "\n".join(preview)
            if len(lines) > max_lines:
                result += f"\n... [Truncated: {len(lines) - max_lines} more lines]"
            return result

        def list_directory(path: str = ".") -> str:
            """List files and subdirectories in a given path.

            Args:
                path: Directory path.
            """
            p = Path(path)
            if not p.is_dir():
                return f"Error: '{path}' is not a directory."
            entries = []
            for item in sorted(p.iterdir()):
                kind = "📁 [DIR] " if item.is_dir() else "📄 [FILE]"
                entries.append(f"{kind} {item.name}")
            return "\n".join(entries) if entries else "(Directory is empty)"

        return [
            ToolDefinition(
                name="read_file",
                description="Read text from a local file up to max_lines.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path to file"},
                        "max_lines": {"type": "integer", "description": "Max lines to read"},
                    },
                    "required": ["path"],
                },
                fn=read_file,
            ),
            ToolDefinition(
                name="list_directory",
                description="List files and subdirectories in a directory path.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Directory path"}
                    },
                    "required": [],
                },
                fn=list_directory,
            ),
        ]


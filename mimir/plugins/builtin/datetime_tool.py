"""
Mimir built-in date and time plugin.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class DateTimePlugin(MimirPlugin):
    """Provides current date and time information."""

    @property
    def name(self) -> str:
        return "datetime"

    @property
    def description(self) -> str:
        return "Retrieve the current system date, time, and UTC timestamp."

    def get_tools(self) -> List[ToolDefinition]:
        def get_current_time(timezone_name: str = "local") -> str:
            """Get current date and time formatted in ISO-8601.

            Args:
                timezone_name: 'local' or 'utc'
            """
            if timezone_name.lower() == "utc":
                now = datetime.now(timezone.utc)
                return now.strftime("%Y-%m-%d %H:%M:%S UTC")
            else:
                now = datetime.now()
                return now.strftime("%Y-%m-%d %H:%M:%S (Local time)")

        return [
            ToolDefinition(
                name="get_current_time",
                description="Get current date and time formatted in ISO-8601.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "timezone_name": {
                            "type": "string",
                            "description": "Either 'local' or 'utc'",
                        }
                    },
                    "required": [],
                },
                fn=get_current_time,
            )
        ]


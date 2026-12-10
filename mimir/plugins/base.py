"""
Mimir plugin base class and lifecycle interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from mimir.agent.tools import ToolDefinition


class MimirPlugin(ABC):
    """Abstract base class for all Mimir plugins."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Short summary of plugin capabilities."""
        pass

    @property
    def version(self) -> str:
        """Plugin version string."""
        return "1.0.0"

    @abstractmethod
    def get_tools(self) -> List[ToolDefinition]:
        """Return list of ToolDefinitions provided by this plugin."""
        pass

    def on_load(self) -> None:
        """Lifecycle hook invoked when plugin is loaded into agent."""
        pass

    def on_unload(self) -> None:
        """Lifecycle hook invoked when plugin is unloaded."""
        pass


"""
Mimir dynamic plugin discovery and loading engine.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
from pathlib import Path
from typing import Dict, List, Optional, Type

from mimir.agent.tools import ToolRegistry
from mimir.plugins.base import MimirPlugin

logger = logging.getLogger(__name__)


class PluginLoader:
    """Discovers, instantiates, and registers plugins into the Agent tool registry."""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self.tool_registry = tool_registry
        self.loaded_plugins: Dict[str, MimirPlugin] = {}

    def load_plugin(self, plugin: MimirPlugin) -> None:
        """Register a plugin instance and attach its tools to the tool registry."""
        name = plugin.name
        if name in self.loaded_plugins:
            logger.warning(f"Plugin '{name}' is already loaded. Reloading...")
            self.unload_plugin(name)

        plugin.on_load()
        tools = plugin.get_tools()
        for tool in tools:
            self.tool_registry._tools[tool.name] = tool

        self.loaded_plugins[name] = plugin
        logger.info(f"Loaded plugin '{name}' v{plugin.version} with {len(tools)} tools.")

    def unload_plugin(self, name: str) -> bool:
        """Unload a plugin and remove all its tools from registry."""
        plugin = self.loaded_plugins.get(name)
        if not plugin:
            return False

        plugin.on_unload()
        # Remove tools belonging to this plugin
        for tool in plugin.get_tools():
            self.tool_registry._tools.pop(tool.name, None)

        del self.loaded_plugins[name]
        logger.info(f"Unloaded plugin '{name}'.")
        return True

    def discover_and_load_from_directory(self, directory: Path | str) -> int:
        """Scan directory for Python files containing MimirPlugin subclasses and load them."""
        dir_path = Path(directory)
        if not dir_path.is_dir():
            return 0

        loaded_count = 0
        for py_file in dir_path.glob("*.py"):
            if py_file.name.startswith("__"):
                continue

            try:
                module_name = f"mimir_plugin_{py_file.stem}"
                spec = importlib.util.spec_from_file_location(module_name, py_file)
                if spec is None or spec.loader is None:
                    continue

                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                # Search for MimirPlugin subclasses
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (
                        inspect.isclass(attr)
                        and issubclass(attr, MimirPlugin)
                        and attr is not MimirPlugin
                    ):
                        plugin_instance = attr()
                        self.load_plugin(plugin_instance)
                        loaded_count += 1
            except Exception as e:
                logger.error(f"Failed to load plugin from {py_file}: {e}")

        return loaded_count


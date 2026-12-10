"""
Unit tests for Mimir plugin loader and built-in plugins.
"""

from mimir.agent.tools import ToolRegistry
from mimir.plugins.builtin.calculator import CalculatorPlugin
from mimir.plugins.builtin.datetime_tool import DateTimePlugin
from mimir.plugins.builtin.file_manager import FileManagerPlugin
from mimir.plugins.builtin.wikipedia import WikipediaPlugin
from mimir.plugins.loader import PluginLoader


class TestPluginSystem:
    """Test dynamic loading, execution, and unloading of plugins."""

    def test_load_and_unload_plugin(self):
        registry = ToolRegistry()
        loader = PluginLoader(registry)

        calc_plugin = CalculatorPlugin()
        loader.load_plugin(calc_plugin)

        assert "calculate" in registry._tools
        res = registry.execute_tool("calculate", {"expression": "2 ** 10"})
        assert res == "1024"

        # Unload
        loader.unload_plugin("calculator")
        assert "calculate" not in registry._tools

    def test_datetime_plugin(self):
        plugin = DateTimePlugin()
        tools = plugin.get_tools()
        assert len(tools) == 1
        assert tools[0].name == "get_current_time"
        time_str = tools[0].execute()
        assert len(time_str) > 0

    def test_file_manager_plugin(self, tmp_path):
        sample_file = tmp_path / "hello.txt"
        sample_file.write_text("Line 1\nLine 2", encoding="utf-8")

        plugin = FileManagerPlugin()
        tools = {t.name: t for t in plugin.get_tools()}

        read_res = tools["read_file"].execute(path=str(sample_file))
        assert "Line 1" in read_res

        list_res = tools["list_directory"].execute(path=str(tmp_path))
        assert "hello.txt" in list_res

    def test_wikipedia_plugin_structure(self):
        plugin = WikipediaPlugin()
        assert plugin.name == "wikipedia"
        tools = {t.name: t for t in plugin.get_tools()}
        assert "search_wikipedia" in tools
        assert "get_wikipedia_summary" in tools


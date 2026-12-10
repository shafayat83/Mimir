"""Mimir built-in plugins."""

from mimir.plugins.builtin.calculator import CalculatorPlugin
from mimir.plugins.builtin.datetime_tool import DateTimePlugin
from mimir.plugins.builtin.file_manager import FileManagerPlugin
from mimir.plugins.builtin.web_search import WebSearchPlugin
from mimir.plugins.builtin.wikipedia import WikipediaPlugin

__all__ = [
    "CalculatorPlugin",
    "DateTimePlugin",
    "FileManagerPlugin",
    "WebSearchPlugin",
    "WikipediaPlugin",
]


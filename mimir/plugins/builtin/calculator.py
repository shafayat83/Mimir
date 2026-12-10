"""
Mimir built-in calculator plugin for safe mathematical evaluation.
"""

from __future__ import annotations

import math
from typing import List

from mimir.agent.tools import ToolDefinition
from mimir.plugins.base import MimirPlugin


class CalculatorPlugin(MimirPlugin):
    """Provides safe mathematical calculation tools."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Evaluate mathematical expressions safely."

    def get_tools(self) -> List[ToolDefinition]:
        def calculate(expression: str) -> str:
            """Evaluate a mathematical expression string (e.g. '3 * (4 + 5)' or 'sqrt(144)').

            Args:
                expression: Mathematical expression.
            """
            allowed_names = {
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "log": math.log,
                "log10": math.log10,
                "exp": math.exp,
                "pi": math.pi,
                "e": math.e,
                "pow": pow,
                "abs": abs,
                "round": round,
            }
            # Only allow arithmetic characters and known functions
            code = compile(expression, "<string>", "eval")
            for name in code.co_names:
                if name not in allowed_names:
                    raise NameError(f"Use of '{name}' is not allowed in expressions.")
            result = eval(code, {"__builtins__": {}}, allowed_names)
            return str(result)

        return [
            ToolDefinition(
                name="calculate",
                description="Evaluate a mathematical expression string.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "The math expression to evaluate"}
                    },
                    "required": ["expression"],
                },
                fn=calculate,
            )
        ]


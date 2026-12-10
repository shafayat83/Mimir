"""
Mimir agent tool registry and function-calling schemas.
"""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, get_type_hints

logger = logging.getLogger(__name__)


@dataclass
class ToolDefinition:
    """Metadata and execution callable for a registered agent tool."""

    name: str
    description: str
    parameters_schema: Dict[str, Any]
    fn: Callable[..., Any]

    def execute(self, **kwargs) -> Any:
        """Execute the tool function with provided keyword arguments."""
        return self.fn(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to OpenAI / JSON Schema compatible tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """Central registry for managing tools accessible by the agent."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator to register a Python function as a tool."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            tool_desc = description or fn.__doc__ or f"Execute {tool_name}"
            # Clean up docstring
            tool_desc = inspect.cleandoc(tool_desc)

            schema = self._extract_schema(fn)
            self._tools[tool_name] = ToolDefinition(
                name=tool_name,
                description=tool_desc,
                parameters_schema=schema,
                fn=fn,
            )
            return fn

        return decorator

    def _extract_schema(self, fn: Callable[..., Any]) -> Dict[str, Any]:
        """Infer JSON schema parameters from function signature and type hints."""
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)

        properties: Dict[str, Any] = {}
        required: List[str] = []

        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
            list: "array",
            dict: "object",
        }

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            param_type = hints.get(param_name, str)
            json_type = type_map.get(param_type, "string")

            properties[param_name] = {
                "type": json_type,
                "description": f"Parameter {param_name}",
            }

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        """Get a registered tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[ToolDefinition]:
        """List all registered tools."""
        return list(self._tools.values())

    def get_tools_description_prompt(self) -> str:
        """Format all available tools as a readable string for system prompt injection."""
        if not self._tools:
            return "No tools currently registered."

        lines = []
        for name, tool in self._tools.items():
            lines.append(f"- **{name}**: {tool.description}")
            params = tool.parameters_schema.get("properties", {})
            req = tool.parameters_schema.get("required", [])
            param_strs = []
            for p_name, p_info in params.items():
                req_marker = " (required)" if p_name in req else ""
                param_strs.append(f"{p_name}: {p_info.get('type')}{req_marker}")
            if param_strs:
                lines.append(f"  Arguments: {', '.join(param_strs)}")
        return "\n".join(lines)

    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        """Execute a tool and return its result as a string."""
        tool = self.get_tool(name)
        if not tool:
            return f"Error: Tool '{name}' is not registered."

        try:
            result = tool.execute(**arguments)
            if isinstance(result, (dict, list)):
                return json.dumps(result, indent=2)
            return str(result)
        except Exception as e:
            logger.exception(f"Execution error in tool {name}")
            return f"Error executing tool '{name}': {str(e)}"


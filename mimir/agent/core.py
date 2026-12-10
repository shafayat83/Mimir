"""
Mimir core agent loop — ReAct (Reason + Act) autonomous task execution.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Dict, Generator, List, Optional, Union

from mimir.agent.executor import CodeExecutor
from mimir.agent.planner import MimirPlanner, Plan
from mimir.agent.prompts import MIMIR_SYSTEM_PROMPT
from mimir.agent.tools import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentMessage:
    """A message in the agent conversation trajectory."""

    role: str  # "system", "user", "assistant", "observation"
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStepResult:
    """Summary of a single step in the ReAct loop."""

    step_index: int
    thought: str
    tool_called: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    observation: Optional[str] = None
    is_final: bool = False
    final_answer: Optional[str] = None


class MimirAgent:
    """The central Mimir autonomous reasoning agent."""

    def __init__(
        self,
        model_generate_fn: Callable[[str], str],
        tools: Optional[ToolRegistry] = None,
        system_prompt: str = MIMIR_SYSTEM_PROMPT,
        max_steps: int = 10,
    ) -> None:
        self.generate_fn = model_generate_fn
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.planner = MimirPlanner()
        self.executor = CodeExecutor()

        # Register standard built-in python executor tool if not already present
        if not self.tools.get_tool("python_interpreter"):
            @self.tools.register(
                name="python_interpreter",
                description="Execute Python code safely in a sandbox and return stdout/stderr.",
            )
            def python_interpreter(code: str) -> str:
                res = self.executor.execute_python(code)
                output = res.stdout if res.stdout else res.stderr
                return output if output.strip() else "(Code executed successfully with no output)"

    def _build_full_prompt(self, trajectory: List[AgentMessage]) -> str:
        """Construct the prompt string injected into the model."""
        tools_desc = self.tools.get_tools_description_prompt()
        prompt_parts = [
            f"{self.system_prompt}\n\nAvailable Tools:\n{tools_desc}\n\n--- Conversation ---"
        ]

        for msg in trajectory:
            if msg.role == "user":
                prompt_parts.append(f"\nUser: {msg.content}")
            elif msg.role == "assistant":
                prompt_parts.append(f"\nAssistant: {msg.content}")
            elif msg.role == "observation":
                prompt_parts.append(f"\n<observation>\n{msg.content}\n</observation>")

        prompt_parts.append("\nAssistant:")
        return "\n".join(prompt_parts)

    def _parse_action(self, response_text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Extract `<action>...</action>` JSON blocks from the model's generated text."""
        pattern = r"<action>\s*(\{.*?\})\s*</action>"
        match = re.search(pattern, response_text, re.DOTALL)
        if not match:
            return None

        json_str = match.group(1).strip()
        try:
            data = json.loads(json_str)
            tool_name = data.get("tool")
            args = data.get("arguments", {})
            if tool_name:
                return tool_name, args
        except json.JSONDecodeError as err:
            logger.warning(f"Could not parse action JSON: {json_str} ({err})")
        return None

    def run(self, user_query: str) -> str:
        """Execute the autonomous agent loop to resolve user query."""
        trajectory: List[AgentMessage] = [AgentMessage(role="user", content=user_query)]
        step = 0

        while step < self.max_steps:
            step += 1
            prompt = self._build_full_prompt(trajectory)
            raw_response = self.generate_fn(prompt)

            # Check if an action was requested
            action = self._parse_action(raw_response)
            if action is not None:
                tool_name, tool_args = action
                trajectory.append(AgentMessage(role="assistant", content=raw_response))

                # Execute tool
                obs = self.tools.execute_tool(tool_name, tool_args)
                trajectory.append(AgentMessage(role="observation", content=obs))
                continue

            # No action found -> Model provided final response
            trajectory.append(AgentMessage(role="assistant", content=raw_response))
            # Clean any trailing action tags if partially generated
            clean_answer = re.sub(r"<action>.*?</action>", "", raw_response, flags=re.DOTALL).strip()
            return clean_answer

        return "I have reached the maximum reasoning step budget. Here is my best current progress:\n" + trajectory[-1].content


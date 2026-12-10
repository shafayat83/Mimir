"""
Unit tests for Mimir Agent framework — tool registry, execution sandbox, planning, and ReAct loop.
"""

import pytest

from mimir.agent.core import MimirAgent
from mimir.agent.executor import CodeExecutor
from mimir.agent.planner import MimirPlanner, StepStatus
from mimir.agent.tools import ToolRegistry


class TestToolRegistry:
    """Test tool registration, parameter extraction, and invocation."""

    def test_tool_registration(self):
        registry = ToolRegistry()

        @registry.register(name="add_numbers", description="Add two numbers together")
        def add(a: int, b: int) -> int:
            return a + b

        tool = registry.get_tool("add_numbers")
        assert tool is not None
        assert tool.name == "add_numbers"
        assert tool.description == "Add two numbers together"
        assert "a" in tool.parameters_schema["properties"]
        assert "b" in tool.parameters_schema["properties"]
        assert "a" in tool.parameters_schema["required"]
        assert "b" in tool.parameters_schema["required"]

        result = registry.execute_tool("add_numbers", {"a": 10, "b": 32})
        assert result == "42"

    def test_unregistered_tool_error(self):
        registry = ToolRegistry()
        res = registry.execute_tool("missing_tool", {})
        assert "is not registered" in res


class TestCodeExecutor:
    """Test sandboxed code execution."""

    def test_successful_python_execution(self):
        executor = CodeExecutor()
        code = "print(17 * 3)"
        res = executor.execute_python(code)

        assert res.success is True
        assert res.stdout.strip() == "51"
        assert res.return_code == 0

    def test_failing_python_execution(self):
        executor = CodeExecutor()
        code = "raise ValueError('Custom error!')"
        res = executor.execute_python(code)

        assert res.success is False
        assert "ValueError: Custom error!" in res.stderr
        assert res.return_code != 0

    def test_timeout_execution(self):
        executor = CodeExecutor(default_timeout_sec=0.5)
        code = "import time; time.sleep(5)"
        res = executor.execute_python(code)

        assert res.success is False
        assert "timed out" in res.stderr.lower()


class TestPlanner:
    """Test plan creation and JSON parsing."""

    def test_plan_lifecycle(self):
        planner = MimirPlanner()
        plan_json = """
        {
          "thought": "Decompose calculation",
          "steps": [
            {"id": 1, "description": "Fetch data", "expected_tool": "web_search"},
            {"id": 2, "description": "Compute mean", "expected_tool": "python_interpreter"}
          ]
        }
        """
        plan = planner.parse_plan_json(goal="Calculate market mean", json_str=plan_json)

        assert len(plan.steps) == 2
        assert not plan.is_complete

        # Complete step 1
        plan.mark_step_completed(1, "Got data")
        assert plan.steps[0].status == StepStatus.COMPLETED
        assert not plan.is_complete

        # Complete step 2
        plan.mark_step_completed(2, "Mean is 4.5")
        assert plan.is_complete


class TestMimirAgent:
    """Test the autonomous ReAct agent loop."""

    def test_direct_answer(self):
        """Model returns answer directly without calling tools."""
        def mock_generate(prompt: str) -> str:
            return "The capital of France is Paris."

        agent = MimirAgent(model_generate_fn=mock_generate)
        answer = agent.run("What is the capital of France?")
        assert "Paris" in answer

    def test_react_tool_calling_loop(self):
        """Model triggers a tool call, receives observation, then answers."""
        registry = ToolRegistry()

        @registry.register(name="get_weather", description="Get weather for a city")
        def get_weather(city: str) -> str:
            return f"The weather in {city} is sunny and 22°C."

        turn = 0

        def mock_generate_with_tool(prompt: str) -> str:
            nonlocal turn
            turn += 1
            if turn == 1:
                # First turn: call get_weather tool
                return (
                    "I will check the weather for Tokyo.\n"
                    '<action>\n'
                    '{\n'
                    '  "tool": "get_weather",\n'
                    '  "arguments": {"city": "Tokyo"}\n'
                    '}\n'
                    '</action>'
                )
            else:
                # Second turn: observe result and respond
                return "Based on the latest report, it is sunny and 22°C in Tokyo."

        agent = MimirAgent(model_generate_fn=mock_generate_with_tool, tools=registry)
        final_answer = agent.run("What is the weather in Tokyo?")

        assert "sunny and 22°C in Tokyo" in final_answer
        assert turn == 2


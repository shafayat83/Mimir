"""
Mimir goal planning and multi-step reasoning engine.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    """An individual step within a larger multi-step plan."""

    id: int
    description: str
    expected_tool: Optional[str] = None
    status: StepStatus = StepStatus.PENDING
    result: Optional[str] = None


@dataclass
class Plan:
    """A multi-step execution plan."""

    goal: str
    thought: str
    steps: List[PlanStep] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return all(s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED) for s in self.steps)

    @property
    def current_step(self) -> Optional[PlanStep]:
        for step in self.steps:
            if step.status == StepStatus.PENDING:
                return step
        return None

    def mark_step_completed(self, step_id: int, result: str) -> None:
        for s in self.steps:
            if s.id == step_id:
                s.status = StepStatus.COMPLETED
                s.result = result
                break

    def to_markdown(self) -> str:
        """Render plan status as formatted markdown checklist."""
        lines = [f"**Goal**: {self.goal}\n"]
        for s in self.steps:
            if s.status == StepStatus.COMPLETED:
                icon = "✅"
            elif s.status == StepStatus.IN_PROGRESS:
                icon = "⏳"
            elif s.status == StepStatus.FAILED:
                icon = "❌"
            else:
                icon = "⚪"
            tool_info = f" `[{s.expected_tool}]`" if s.expected_tool else ""
            lines.append(f"- {icon} **Step {s.id}**: {s.description}{tool_info}")
        return "\n".join(lines)


class MimirPlanner:
    """Orchestrates goal analysis and structured plan generation."""

    def __init__(self, agent_model: Any = None) -> None:
        self.agent_model = agent_model

    def create_simple_plan(self, goal: str, steps_desc: List[str]) -> Plan:
        """Create a plan directly from step descriptions."""
        steps = [
            PlanStep(id=i + 1, description=desc)
            for i, desc in enumerate(steps_desc)
        ]
        return Plan(goal=goal, thought="Created manual execution plan", steps=steps)

    def parse_plan_json(self, goal: str, json_str: str) -> Plan:
        """Parse structured plan JSON produced by the model."""
        try:
            # Strip markdown codeblocks if present
            clean_str = json_str.strip()
            if clean_str.startswith("```"):
                clean_str = clean_str.split("\n", 1)[1]
                if clean_str.endswith("```"):
                    clean_str = clean_str.rsplit("\n", 1)[0]
                clean_str = clean_str.strip()

            data = json.loads(clean_str)
            thought = data.get("thought", "")
            raw_steps = data.get("steps", [])

            steps = [
                PlanStep(
                    id=s.get("id", i + 1),
                    description=s.get("description", ""),
                    expected_tool=s.get("expected_tool"),
                )
                for i, s in enumerate(raw_steps)
            ]
            return Plan(goal=goal, thought=thought, steps=steps)
        except Exception as e:
            logger.warning(f"Failed to parse plan JSON: {e}; falling back to single step plan.")
            return Plan(
                goal=goal,
                thought="Direct execution fallback",
                steps=[PlanStep(id=1, description=goal)],
            )


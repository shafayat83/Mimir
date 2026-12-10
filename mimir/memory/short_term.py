"""
Mimir short-term conversational context memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ConversationTurn:
    """A single turn in the active conversation."""

    role: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class ShortTermMemory:
    """Manages active conversation history within context limits."""

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns
        self.turns: List[ConversationTurn] = []

    def add_turn(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add a turn to conversation memory."""
        self.turns.append(ConversationTurn(role=role, content=content, metadata=metadata or {}))
        if len(self.turns) > self.max_turns:
            # Drop oldest turn beyond limit
            self.turns.pop(0)

    def get_turns(self) -> List[ConversationTurn]:
        """Return all turns in order."""
        return list(self.turns)

    def clear(self) -> None:
        """Clear short-term memory."""
        self.turns.clear()

    def to_messages(self) -> List[Dict[str, str]]:
        """Return history as standard list of role/content dictionaries."""
        return [{"role": t.role, "content": t.content} for t in self.turns]


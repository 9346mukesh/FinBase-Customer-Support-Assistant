
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4


@dataclass(frozen=True)
class ConversationTurn:
    """Represents one customer question and its assistant response."""

    question: str
    answer: str
    created_at: datetime


class ConversationMemory:
    """
    Stores conversation history in application memory.

    This implementation is intended for development and single-process
    deployments. Conversation data is lost when the application restarts.
    """

    def __init__(self, max_turns: int = 10) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")

        self._conversations: dict[str, list[ConversationTurn]] = {}
        self._max_turns = max_turns
        self._lock = Lock()

    def create_conversation(self) -> str:
        """Create an empty conversation and return its unique ID."""

        conversation_id = str(uuid4())

        with self._lock:
            self._conversations[conversation_id] = []

        return conversation_id

    def get_history(
        self,
        conversation_id: str,
    ) -> list[ConversationTurn]:
        """Return a copy of the conversation's recent history."""

        with self._lock:
            history = self._conversations.get(conversation_id, [])

            return list(history)

    def add_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
    ) -> None:
        """Store a completed question-and-answer pair."""

        if not conversation_id.strip():
            raise ValueError("conversation_id cannot be empty.")

        if not question.strip():
            raise ValueError("question cannot be empty.")

        if not answer.strip():
            raise ValueError("answer cannot be empty.")

        turn = ConversationTurn(
            question=question,
            answer=answer,
            created_at=datetime.now(timezone.utc),
        )

        with self._lock:
            history = self._conversations.setdefault(conversation_id, [])
            history.append(turn)

            if len(history) > self._max_turns:
                del history[:-self._max_turns]

    def clear_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and its stored history."""

        with self._lock:
            self._conversations.pop(conversation_id, None)


conversation_memory = ConversationMemory()

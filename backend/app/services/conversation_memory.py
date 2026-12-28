
from collections import OrderedDict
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
    standalone_question: str | None = None


class ConversationMemory:
    """
    Stores conversation history in application memory.

    This implementation is intended for development and single-process
    deployments. Conversation data is lost when the application restarts.
    Both the number of turns per conversation and the number of
    conversations are bounded. Idle conversations expire. Caller-supplied
    conversation IDs are accepted and are subject to the same limits.
    """

    def __init__(
        self,
        max_turns: int = 10,
        max_conversations: int = 1000,
        max_age_seconds: int = 24 * 60 * 60,
        clock=None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1.")

        if max_conversations < 1:
            raise ValueError("max_conversations must be at least 1.")

        if max_age_seconds < 1:
            raise ValueError("max_age_seconds must be at least 1.")

        self._conversations: OrderedDict[str, list[ConversationTurn]] = (
            OrderedDict()
        )
        self._touched: dict[str, datetime] = {}
        self._max_turns = max_turns
        self._max_conversations = max_conversations
        self._max_age_seconds = max_age_seconds
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = Lock()

    def _evict_oldest_if_needed(self) -> None:
        while len(self._conversations) > self._max_conversations:
            conversation_id, _ = self._conversations.popitem(last=False)
            self._touched.pop(conversation_id, None)

    def _purge_expired_unlocked(self, now: datetime) -> None:
        expired = [
            conversation_id
            for conversation_id, touched in self._touched.items()
            if (now - touched).total_seconds() > self._max_age_seconds
        ]

        for conversation_id in expired:
            self._conversations.pop(conversation_id, None)
            self._touched.pop(conversation_id, None)

    def _touch_unlocked(self, conversation_id: str, now: datetime) -> None:
        self._touched[conversation_id] = now

        if conversation_id in self._conversations:
            self._conversations.move_to_end(conversation_id)

    def create_conversation(self) -> str:
        """Create an empty conversation and return its unique ID."""

        conversation_id = str(uuid4())

        with self._lock:
            now = self._clock()
            self._purge_expired_unlocked(now)
            self._conversations[conversation_id] = []
            self._touch_unlocked(conversation_id, now)
            self._evict_oldest_if_needed()

        return conversation_id

    def get_history(
        self,
        conversation_id: str,
    ) -> list[ConversationTurn]:
        """Return a copy of the conversation's recent history."""

        with self._lock:
            now = self._clock()
            self._purge_expired_unlocked(now)
            history = self._conversations.get(conversation_id, [])

            if conversation_id in self._conversations:
                self._touch_unlocked(conversation_id, now)

            return list(history)

    def add_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        standalone_question: str | None = None,
    ) -> None:
        """Store a completed question-and-answer pair."""

        if not conversation_id.strip():
            raise ValueError("conversation_id cannot be empty.")

        if not question.strip():
            raise ValueError("question cannot be empty.")

        if not answer.strip():
            raise ValueError("answer cannot be empty.")

        if standalone_question is not None and not standalone_question.strip():
            raise ValueError("standalone_question cannot be empty.")

        turn = ConversationTurn(
            question=question,
            answer=answer,
            created_at=self._clock(),
            standalone_question=standalone_question,
        )

        with self._lock:
            now = self._clock()
            self._purge_expired_unlocked(now)
            history = self._conversations.get(conversation_id)

            if history is None:
                history = []
                self._conversations[conversation_id] = history

            self._touch_unlocked(conversation_id, now)

            history.append(turn)

            if len(history) > self._max_turns:
                del history[:-self._max_turns]

            self._evict_oldest_if_needed()

    def clear_conversation(self, conversation_id: str) -> None:
        """Delete a conversation and its stored history."""

        with self._lock:
            self._conversations.pop(conversation_id, None)
            self._touched.pop(conversation_id, None)


conversation_memory = ConversationMemory()

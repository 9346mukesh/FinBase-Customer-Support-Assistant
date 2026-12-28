from datetime import datetime, timezone

import pytest

from app.services.conversation_memory import ConversationMemory, ConversationTurn


def test_create_conversation_returns_unique_ids_and_empty_history():
    memory = ConversationMemory()

    first_id = memory.create_conversation()
    second_id = memory.create_conversation()

    assert first_id != second_id
    assert memory.get_history(first_id) == []
    assert memory.get_history(second_id) == []
    assert memory.get_history("unknown-conversation") == []


def test_add_turn_stores_history_and_returns_copy():
    memory = ConversationMemory()
    conversation_id = memory.create_conversation()

    memory.add_turn(conversation_id, "What is the FD minimum?", "₹1,000.")

    history = memory.get_history(conversation_id)
    assert len(history) == 1
    assert history[0].question == "What is the FD minimum?"
    assert history[0].answer == "₹1,000."
    assert isinstance(history[0].created_at, datetime)
    assert history[0].created_at.tzinfo == timezone.utc

    history.clear()
    assert len(memory.get_history(conversation_id)) == 1


def test_add_turn_keeps_only_most_recent_turns():
    memory = ConversationMemory(max_turns=2)
    conversation_id = memory.create_conversation()

    memory.add_turn(conversation_id, "Question 1", "Answer 1")
    memory.add_turn(conversation_id, "Question 2", "Answer 2")
    memory.add_turn(conversation_id, "Question 3", "Answer 3")

    history = memory.get_history(conversation_id)
    assert [turn.question for turn in history] == ["Question 2", "Question 3"]


def test_add_turn_creates_history_for_unknown_conversation():
    memory = ConversationMemory()

    memory.add_turn("new-conversation", "Question", "Answer")

    assert len(memory.get_history("new-conversation")) == 1


def test_clear_conversation_removes_history():
    memory = ConversationMemory()
    conversation_id = memory.create_conversation()
    memory.add_turn(conversation_id, "Question", "Answer")

    memory.clear_conversation(conversation_id)
    memory.clear_conversation("missing-conversation")

    assert memory.get_history(conversation_id) == []


@pytest.mark.parametrize("max_turns", [0, -1])
def test_rejects_invalid_max_turns(max_turns):
    with pytest.raises(ValueError, match="at least 1"):
        ConversationMemory(max_turns=max_turns)


@pytest.mark.parametrize(
    "conversation_id,question,answer",
    [
        ("   ", "Question", "Answer"),
        ("conversation", "   ", "Answer"),
        ("conversation", "Question", "   "),
    ],
)
def test_add_turn_rejects_empty_values(conversation_id, question, answer):
    memory = ConversationMemory()

    with pytest.raises(ValueError):
        memory.add_turn(conversation_id, question, answer)


def test_returns_stored_conversation_turn_instance():
    turn = ConversationTurn(
        question="Question",
        answer="Answer",
        created_at=datetime.now(timezone.utc),
    )
    memory = ConversationMemory()
    conversation_id = memory.create_conversation()
    memory.add_turn(conversation_id, turn.question, turn.answer)

    stored = memory.get_history(conversation_id)[0]
    assert isinstance(stored, ConversationTurn)
    assert stored.question == turn.question
    assert stored.answer == turn.answer


def test_evicts_oldest_conversation_when_limit_is_reached():
    memory = ConversationMemory(max_conversations=2)
    memory.add_turn("first", "Question 1", "Answer 1")
    memory.add_turn("second", "Question 2", "Answer 2")
    memory.add_turn("third", "Question 3", "Answer 3")

    assert memory.get_history("first") == []
    assert len(memory.get_history("second")) == 1
    assert len(memory.get_history("third")) == 1


def test_expires_idle_conversations():
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    memory = ConversationMemory(
        max_age_seconds=60,
        clock=lambda: now[0],
    )
    memory.add_turn("conversation", "Question", "Answer")

    now[0] = datetime(2026, 1, 1, 0, 1, 1, tzinfo=timezone.utc)

    assert memory.get_history("conversation") == []
    assert memory._touched == {}


def test_clear_conversation_removes_expiration_tracking():
    memory = ConversationMemory()
    memory.add_turn("conversation", "Question", "Answer")

    memory.clear_conversation("conversation")

    assert memory.get_history("conversation") == []
    assert memory._touched == {}


def test_stores_and_rejects_blank_standalone_question():
    memory = ConversationMemory()
    memory.add_turn(
        "conversation",
        "What about senior citizens?",
        "Answer",
        standalone_question="What is the FD rate for senior citizens?",
    )

    turn = memory.get_history("conversation")[0]
    assert turn.standalone_question == (
        "What is the FD rate for senior citizens?"
    )

    with pytest.raises(ValueError):
        memory.add_turn(
            "conversation",
            "Question",
            "Answer",
            standalone_question="   ",
        )

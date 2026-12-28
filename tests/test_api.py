import os

os.environ.setdefault("EMBEDDING_MODEL_NAME", "test-model")
os.environ.setdefault("EMBEDDING_MODEL_REVISION", "test-revision")
os.environ.setdefault("EMBEDDING_BATCH_SIZE", "16")

from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from app import main as main_module
from app.main import app
from app.routes import chat as chat_route
from app.services.conversation_memory import ConversationMemory
from app.services.llm_service import (
    ABSTENTION_RESPONSE,
    GroundedAnswer,
    SourceReference,
)
from app.services.retriever import RetrievedChunk


SAFE_502 = {
    "detail": (
        "Unable to generate an answer at this time. Please try again."
    )
}


def make_chunk(
    content="Fixed Deposit minimum deposit is ₹1,000.",
    source="sample_1.pdf",
    page=2,
    category="fixed_deposits_wealth",
):
    return RetrievedChunk(
        content=content,
        source=source,
        page=page,
        category=category,
        chunk_index=0,
        distance=0.1,
        metadata={
            "source": source,
            "page": page,
            "category": category,
        },
    )


class FakeLLMService:
    def __init__(
        self,
        answer="The minimum Fixed Deposit amount is ₹1,000.",
        sources=(SourceReference(
            source="sample_1.pdf",
            page=2,
            category="fixed_deposits_wealth",
            section_heading="Fixed Deposit Basics",
            policy_reference="Section 2.1",
            clause_reference="FD-REG-001",
        ),),
        abstained=False,
        standalone_question=None,
        resolve_error=None,
        generate_error=None,
    ):
        self.answer = answer
        self.sources = tuple(sources)
        self.abstained = abstained
        self.standalone_question = standalone_question
        self.resolve_error = resolve_error
        self.generate_error = generate_error
        self.resolve_calls = []
        self.generate_calls = []

    def resolve_follow_up_question(self, question, conversation_history):
        self.resolve_calls.append((question, list(conversation_history)))

        if self.resolve_error is not None:
            raise self.resolve_error

        if self.standalone_question is not None:
            return self.standalone_question

        return " ".join(question.split())

    def generate_answer(self, question, retrieved_chunks):
        self.generate_calls.append((question, list(retrieved_chunks)))

        if self.generate_error is not None:
            raise self.generate_error

        return GroundedAnswer(
            answer=self.answer,
            sources=self.sources,
            abstained=self.abstained,
            evidence=tuple(retrieved_chunks),
        )


class FakeRetriever:
    def __init__(self, chunks=None, error=None):
        self.chunks = [make_chunk()] if chunks is None else list(chunks)
        self.error = error
        self.calls = []

    def retrieve(self, query, top_k=5, category=None, max_distance=None):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "category": category,
                "max_distance": max_distance,
            }
        )

        if self.error is not None:
            raise self.error

        return list(self.chunks)


@pytest.fixture
def client():
    return TestClient(app)


def install_services(
    monkeypatch,
    llm=None,
    retriever=None,
    memory=None,
):
    memory = memory if memory is not None else ConversationMemory()
    llm = llm if llm is not None else FakeLLMService()
    retriever = retriever if retriever is not None else FakeRetriever()

    monkeypatch.setattr(chat_route, "conversation_memory", memory)
    monkeypatch.setattr(chat_route, "get_llm_service", lambda: llm)
    monkeypatch.setattr(chat_route, "get_retriever", lambda: retriever)

    return memory, llm, retriever


def test_health_endpoint_returns_healthy(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_ready_endpoint_reports_ready(monkeypatch, client):
    secret = Mock()
    secret.get_secret_value.return_value = "test-groq-key"
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(groq_api_key=secret),
    )
    monkeypatch.setattr(main_module, "get_vector_count", lambda: 950)

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {
            "groq_configured": True,
            "pinecone_ready": True,
            "vector_count": 950,
        },
    }


def test_ready_endpoint_reports_not_ready_without_groq(
    monkeypatch,
    client,
):
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(groq_api_key=None),
    )
    monkeypatch.setattr(main_module, "get_vector_count", lambda: 950)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["groq_configured"] is False


def test_ready_endpoint_reports_not_ready_when_vector_check_fails(
    monkeypatch,
    client,
):
    secret = Mock()
    secret.get_secret_value.return_value = "test-groq-key"
    monkeypatch.setattr(
        main_module,
        "get_settings",
        lambda: SimpleNamespace(groq_api_key=secret),
    )

    def fail_count():
        raise RuntimeError("Pinecone unavailable")

    monkeypatch.setattr(main_module, "get_vector_count", fail_count)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {
            "groq_configured": True,
            "pinecone_ready": False,
            "vector_count": 0,
        },
    }


@pytest.mark.parametrize("path", ["/chat", "/api/chat"])
def test_chat_endpoint_returns_answer_and_sources(
    path,
    monkeypatch,
    client,
):
    chunk = make_chunk()
    llm = FakeLLMService()
    retriever = FakeRetriever(chunks=[chunk])
    memory, llm, retriever = install_services(
        monkeypatch,
        llm=llm,
        retriever=retriever,
    )

    response = client.post(
        path,
        json={
            "question": "  What is the minimum Fixed Deposit amount?  ",
            "top_k": 3,
            "category": "  fixed_deposits_wealth  ",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "answer",
        "sources",
        "abstained",
        "conversation_id",
    }
    assert body["answer"] == (
        "The minimum Fixed Deposit amount is ₹1,000."
    )
    assert body["abstained"] is False
    assert body["sources"] == [
        {
            "source": "sample_1.pdf",
            "page": 2,
            "category": "fixed_deposits_wealth",
            "section_heading": "Fixed Deposit Basics",
            "policy_reference": "Section 2.1",
            "clause_reference": "FD-REG-001",
        }
    ]

    conversation_id = body["conversation_id"]
    assert isinstance(conversation_id, str)
    assert conversation_id

    assert llm.resolve_calls == [
        ("What is the minimum Fixed Deposit amount?", [])
    ]
    assert retriever.calls == [
        {
            "query": "What is the minimum Fixed Deposit amount?",
            "top_k": 3,
            "category": "fixed_deposits_wealth",
            "max_distance": None,
        }
    ]
    assert llm.generate_calls == [
        ("What is the minimum Fixed Deposit amount?", [chunk])
    ]

    history = memory.get_history(conversation_id)
    assert len(history) == 1
    assert history[0].question == (
        "What is the minimum Fixed Deposit amount?"
    )
    assert history[0].answer == body["answer"]


def test_chat_follow_up_uses_history_and_reuses_conversation_id(
    monkeypatch,
    client,
):
    memory = ConversationMemory()
    conversation_id = memory.create_conversation()
    memory.add_turn(
        conversation_id,
        "What is the minimum Fixed Deposit amount?",
        "The minimum Fixed Deposit amount is ₹1,000.",
    )
    llm = FakeLLMService(
        standalone_question=(
            "What is the minimum Fixed Deposit amount for senior citizens?"
        )
    )
    memory, llm, retriever = install_services(
        monkeypatch,
        llm=llm,
        memory=memory,
    )

    response = client.post(
        "/api/chat",
        json={
            "question": "What about senior citizens?",
            "conversation_id": conversation_id,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["conversation_id"] == conversation_id
    assert body["answer"] == (
        "The minimum Fixed Deposit amount is ₹1,000."
    )

    resolve_question, resolved_history = llm.resolve_calls[0]
    assert resolve_question == "What about senior citizens?"
    assert len(resolved_history) == 1
    assert resolved_history[0].question == (
        "What is the minimum Fixed Deposit amount?"
    )
    assert retriever.calls[0]["query"] == (
        "What is the minimum Fixed Deposit amount for senior citizens?"
    )
    assert llm.generate_calls[0][0] == (
        "What is the minimum Fixed Deposit amount for senior citizens?"
    )

    history = memory.get_history(conversation_id)
    assert len(history) == 2
    assert history[-1].question == "What about senior citizens?"


def test_chat_abstains_when_retrieval_returns_no_chunks(
    monkeypatch,
    client,
):
    llm = FakeLLMService()
    retriever = FakeRetriever(chunks=[])
    memory, llm, retriever = install_services(
        monkeypatch,
        llm=llm,
        retriever=retriever,
    )

    response = client.post(
        "/api/chat",
        json={"question": "How do I buy cryptocurrency?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ABSTENTION_RESPONSE
    assert body["sources"] == []
    assert body["abstained"] is True
    assert body["conversation_id"]
    assert llm.generate_calls == []

    history = memory.get_history(body["conversation_id"])
    assert len(history) == 1
    assert history[0].answer == ABSTENTION_RESPONSE


def test_chat_returns_llm_abstention_with_empty_sources(
    monkeypatch,
    client,
):
    llm = FakeLLMService(
        answer=ABSTENTION_RESPONSE,
        sources=(),
        abstained=True,
    )
    memory, llm, retriever = install_services(monkeypatch, llm=llm)

    response = client.post(
        "/api/chat",
        json={"question": "Is this covered by FinBase?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ABSTENTION_RESPONSE
    assert body["sources"] == []
    assert body["abstained"] is True
    assert len(llm.generate_calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "Valid?", "top_k": 0},
        {"question": "Valid?", "top_k": 11},
        {"question": "Valid?", "top_k": True},
        {"question": "Valid?", "top_k": "5"},
        {"question": "Valid?", "category": ""},
        {"question": "Valid?", "category": "   "},
        {"question": "Valid?", "conversation_id": ""},
        {"question": "Valid?", "unexpected": "field"},
        {"question": "x" * 2001},
    ],
)
def test_chat_rejects_invalid_payloads(
    payload,
    monkeypatch,
    client,
):
    memory, llm, retriever = install_services(monkeypatch)

    response = client.post("/api/chat", json=payload)

    assert response.status_code == 422
    assert llm.resolve_calls == []
    assert llm.generate_calls == []
    assert retriever.calls == []


def test_chat_rejects_malformed_json(monkeypatch, client):
    memory, llm, retriever = install_services(monkeypatch)

    response = client.post(
        "/api/chat",
        content='{"question": ',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert llm.resolve_calls == []
    assert retriever.calls == []


def test_chat_rejects_unsupported_method(monkeypatch, client):
    install_services(monkeypatch)

    response = client.get("/api/chat")

    assert response.status_code == 405


@pytest.mark.parametrize(
    "failure_stage",
    ["resolve", "retrieve", "generate"],
)
def test_chat_returns_safe_502_for_service_failures(
    failure_stage,
    monkeypatch,
    client,
):
    if failure_stage == "resolve":
        llm = FakeLLMService(
            resolve_error=RuntimeError("internal provider detail")
        )
        retriever = FakeRetriever()
    elif failure_stage == "retrieve":
        llm = FakeLLMService()
        retriever = FakeRetriever(
            error=RuntimeError("internal vector store detail")
        )
    else:
        llm = FakeLLMService(
            generate_error=RuntimeError("internal generation detail")
        )
        retriever = FakeRetriever()

    memory, llm, retriever = install_services(
        monkeypatch,
        llm=llm,
        retriever=retriever,
    )

    response = client.post(
        "/api/chat",
        json={
            "question": "What is the minimum Fixed Deposit amount?",
            "conversation_id": "existing-conversation",
        },
    )

    assert response.status_code == 502
    assert response.json() == SAFE_502
    assert "internal" not in response.text
    assert memory.get_history("existing-conversation") == []

    if failure_stage == "resolve":
        assert llm.generate_calls == []
        assert retriever.calls == []
    elif failure_stage == "retrieve":
        assert llm.generate_calls == []
    else:
        assert len(llm.generate_calls) == 1


def test_chained_follow_ups_use_previous_standalone_question(
    monkeypatch,
    client,
):
    llm = FakeLLMService(standalone_question=None)
    memory, llm, retriever = install_services(monkeypatch, llm=llm)

    llm.standalone_question = (
        "What is the minimum Fixed Deposit amount for senior citizens?"
    )
    first_response = client.post(
        "/api/chat",
        json={"question": "What about senior citizens?"},
    )

    assert first_response.status_code == 200
    conversation_id = first_response.json()["conversation_id"]

    llm.standalone_question = (
        "What is the minimum Fixed Deposit amount for NRI customers?"
    )
    second_response = client.post(
        "/api/chat",
        json={
            "question": "What about NRIs?",
            "conversation_id": conversation_id,
        },
    )

    assert second_response.status_code == 200
    second_history = llm.resolve_calls[1][1]
    assert len(second_history) == 1
    assert second_history[0].question == "What about senior citizens?"
    assert second_history[0].standalone_question == (
        "What is the minimum Fixed Deposit amount for senior citizens?"
    )
    assert retriever.calls[1]["query"] == (
        "What is the minimum Fixed Deposit amount for NRI customers?"
    )


@pytest.mark.parametrize(
    "failure_stage",
    ["resolve", "retrieve", "generate"],
)
def test_chat_failure_does_not_create_empty_conversation(
    failure_stage,
    monkeypatch,
    client,
):
    if failure_stage == "resolve":
        llm = FakeLLMService(
            resolve_error=RuntimeError("internal provider detail")
        )
        retriever = FakeRetriever()
    elif failure_stage == "retrieve":
        llm = FakeLLMService()
        retriever = FakeRetriever(
            error=RuntimeError("internal vector store detail")
        )
    else:
        llm = FakeLLMService(
            generate_error=RuntimeError("internal generation detail")
        )
        retriever = FakeRetriever()

    memory, llm, retriever = install_services(
        monkeypatch,
        llm=llm,
        retriever=retriever,
    )
    create_spy = Mock(wraps=memory.create_conversation)
    monkeypatch.setattr(memory, "create_conversation", create_spy)

    response = client.post(
        "/api/chat",
        json={"question": "What is the minimum Fixed Deposit amount?"},
    )

    assert response.status_code == 502
    assert response.json() == SAFE_502
    create_spy.assert_not_called()
    assert memory._conversations == {}

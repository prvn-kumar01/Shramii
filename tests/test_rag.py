"""RAG unit tests proving both grounded FAQ hits and strict Case 7 refusal."""

from __future__ import annotations

from app.rag import MultilingualFaqRag


def test_rag_positive_visiting_charge_en() -> None:
    rag = MultilingualFaqRag(use_dense_embeddings=False)
    ans, chunks, llm_calls = rag.answer("What is the visiting charge?", language="en", use_llm=False)
    assert ans.supported is True
    assert "299" in ans.answer
    assert len(chunks) > 0
    assert llm_calls == 0


def test_rag_positive_visiting_charge_hinglish() -> None:
    rag = MultilingualFaqRag(use_dense_embeddings=False)
    ans, _, _ = rag.answer("visiting charge kitna hai?", language="hinglish", use_llm=False)
    assert ans.supported is True
    assert "299" in ans.answer


def test_rag_case7_unknown_repair_cost_refuses_and_escalates() -> None:
    rag = MultilingualFaqRag(use_dense_embeddings=False)
    ans, _, llm_calls = rag.answer(
        "How much will the drum PCB repair cost?", language="en", use_llm=False
    )
    assert ans.supported is False
    assert ans.escalate_reason is not None
    assert "diagnosis" in ans.answer.lower()
    assert llm_calls == 0


def test_rag_unlisted_policy_refuses() -> None:
    rag = MultilingualFaqRag(use_dense_embeddings=False)
    ans, _, _ = rag.answer("Do you ship replacement motors to Dubai?", language="en", use_llm=False)
    assert ans.supported is False
    assert ans.escalate_reason is not None

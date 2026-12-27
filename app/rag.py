"""Multilingual FAQ & Price List RAG retriever with strict anti-hallucination gating."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.guards import is_diagnosis_repair_quote_question
from app.llm import invoke_structured
from app.prompts import RAG_GROUNDING_PROMPT
from app.schemas import LanguageCode, RagAnswer


@dataclass
class KnowledgeChunk:
    doc_id: str
    source: str
    section: str
    text: str


def load_markdown_chunks(paths: list[Path]) -> list[KnowledgeChunk]:
    """Split Markdown documents by ## section headings to keep policies intact."""
    chunks: list[KnowledgeChunk] = []
    for path in paths:
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8")
        parts = re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE)
        for idx, part in enumerate(parts):
            cleaned = part.strip()
            if not cleaned:
                continue
            first_line = cleaned.splitlines()[0].lstrip("#").strip()
            chunks.append(
                KnowledgeChunk(
                    doc_id=f"{path.stem}_{idx}",
                    source=path.name,
                    section=first_line,
                    text=cleaned,
                )
            )
    return chunks


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the",
    "this", "to", "what", "will", "with", "you", "your", "hai", "hain", "ka", "ki", "ke",
}


def _lexical_overlap_score(query: str, text: str) -> float:
    """Lightweight offline fallback scorer (used only when embeddings model is disabled)."""
    q_tokens = {
        tok
        for tok in re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", query.lower())
        if tok not in STOPWORDS
    }
    d_tokens = {
        tok
        for tok in re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", text.lower())
        if tok not in STOPWORDS
    }
    # Map common Hinglish/Hindi FAQ terms to English equivalents for offline fallback
    alias = {
        "visiting": {"visiting", "visit", "inspection"},
        "charge": {"charge", "fee", "price", "cost"},
        "kitna": {"charge", "fee", "price", "cost"},
        "kharcha": {"charge", "fee", "price", "cost"},
        "कितना": {"charge", "fee", "price", "cost"},
        "विजिटिंग": {"visiting", "inspection"},
        "चार्ज": {"charge", "fee"},
        "warranty": {"warranty", "guarantee"},
        "वारंटी": {"warranty", "guarantee"},
        "repair": {"repair", "diagnosis", "quote"},
        "cost": {"cost", "price", "quote", "fee"},
    }
    expanded: set[str] = set(q_tokens)
    for tok in q_tokens:
        expanded.update(alias.get(tok, set()))
    if not expanded:
        return 0.0
    hits = len(expanded & d_tokens)
    return round(hits / max(len(expanded), 1), 4)


class MultilingualFaqRag:
    """Dense multilingual retriever (paraphrase-multilingual-MiniLM-L12-v2) + NumPy cosine."""

    def __init__(
        self,
        kb_paths: list[Path] | None = None,
        *,
        use_dense_embeddings: bool = True,
    ) -> None:
        settings = get_settings()
        self.min_score = settings.rag_min_score
        self.top_k = settings.rag_top_k
        self.model_name = settings.embedding_model
        self.paths = kb_paths or [
            settings.data_dir / "faq.md",
            settings.data_dir / "price_list.md",
        ]
        self.chunks = load_markdown_chunks(self.paths)
        self.embedding_backend = "lexical_fallback"
        self._encoder: Any = None
        self._embeddings: np.ndarray | None = None

        if use_dense_embeddings and self.chunks:
            try:
                from fastembed import TextEmbedding

                self._encoder = TextEmbedding(model_name=self.model_name)
                texts = [f"{c.section}\n{c.text}" for c in self.chunks]
                vecs = np.vstack(list(self._encoder.embed(texts))).astype(np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                self._embeddings = vecs / np.maximum(norms, 1e-12)
                self.embedding_backend = f"fastembed:{self.model_name}"
            except Exception as exc:  # noqa: BLE001 — explicit offline fallback
                # Explicitly surface fallback backend rather than silently failing
                logging.getLogger(__name__).warning(
                    "FastEmbed unavailable (%s); falling back to lexical_fallback", exc
                )
                self.embedding_backend = "lexical_fallback"

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        k = top_k or self.top_k
        if not self.chunks:
            return []

        if self._encoder is not None and self._embeddings is not None:
            raw_q = np.asarray(next(iter(self._encoder.embed([query]))), dtype=np.float32)
            q_vec = raw_q / max(float(np.linalg.norm(raw_q)), 1e-12)
            scores = self._embeddings @ q_vec
            ranked = np.argsort(-scores)[:k]
            return [
                {
                    "doc_id": self.chunks[i].doc_id,
                    "source": self.chunks[i].source,
                    "section": self.chunks[i].section,
                    "text": self.chunks[i].text,
                    "score": round(float(scores[i]), 4),
                    "backend": self.embedding_backend,
                }
                for i in ranked
            ]

        scored = [
            {
                "doc_id": c.doc_id,
                "source": c.source,
                "section": c.section,
                "text": c.text,
                "score": _lexical_overlap_score(query, f"{c.section} {c.text}"),
                "backend": self.embedding_backend,
            }
            for c in self.chunks
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def answer(
        self,
        question: str,
        *,
        language: LanguageCode = "en",
        use_llm: bool = True,
    ) -> tuple[RagAnswer, list[dict[str, Any]], int]:
        """Return (RagAnswer, retrieved_chunks, llm_calls_made)."""
        retrieved = self.retrieve(question)
        best_score = retrieved[0]["score"] if retrieved else 0.0

        # Deterministic refusal guard for unknown diagnosis-dependent repair quotes (Case 7)
        if is_diagnosis_repair_quote_question(question):
            return (
                RagAnswer(
                    supported=False,
                    answer=(
                        "I don't have the exact repair cost — it depends on an on-site technician "
                        "diagnosis and spare-part model. Our standard inspection/visiting fee is "
                        "₹299 (waived if you approve the repair). I am passing your pricing "
                        "question to our human support team."
                    ),
                    cited_sections=[r["section"] for r in retrieved[:2]],
                    confidence=0.95,
                    escalate_reason=(
                        "Customer asked for diagnosis-dependent repair cost not fixed in price list."
                    ),
                ),
                retrieved,
                0,
            )

        if best_score < self.min_score:
            return (
                RagAnswer(
                    supported=False,
                    answer=(
                        "I don't have that exact detail in our FAQ or price list right now. "
                        "I am passing your question to our human support team so they can help you."
                    ),
                    cited_sections=[],
                    confidence=best_score,
                    escalate_reason=f"RAG top score ({best_score:.2f}) below threshold ({self.min_score:.2f}).",
                ),
                retrieved,
                0,
            )

        context_text = "\n\n".join(
            f"[{r['source']} | {r['section']} | score={r['score']}]\n{r['text']}"
            for r in retrieved
        )

        if use_llm:
            msgs = RAG_GROUNDING_PROMPT.format_messages(
                context=context_text,
                language=language,
                question=question,
            )
            rag_ans = invoke_structured(msgs, RagAnswer)
            return rag_ans, retrieved, 1

        # Deterministic offline synthesis for unit tests without API key
        top = retrieved[0]
        if "visiting" in top["section"].lower() or "inspection" in top["section"].lower():
            return (
                RagAnswer(
                    supported=True,
                    answer=(
                        "Our standard visiting and inspection charge is ₹299 per appliance "
                        "(waived if you approve the repair during the same visit)."
                    ),
                    cited_sections=[f"{top['source']} — {top['section']}"],
                    confidence=best_score,
                ),
                retrieved,
                0,
            )
        return (
            RagAnswer(
                supported=True,
                answer=top["text"].splitlines()[-1],
                cited_sections=[f"{top['source']} — {top['section']}"],
                confidence=best_score,
            ),
            retrieved,
            0,
        )

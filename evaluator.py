"""RAG evaluation suite: retrieval quality, answer relevance, and groundedness/faithfulness."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag_engine import RAGKnowledgeBase, RetrievedChunk, _extract_response_text, invoke_llm_with_fallback

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "it", "its", "this", "that", "these",
    "those", "and", "or", "but", "if", "so", "not", "no", "can", "could", "would", "should",
    "will", "may", "might", "do", "does", "did", "has", "have", "had", "what", "which", "who",
    "whom", "whose", "where", "when", "why", "how", "about", "into", "over", "after", "based",
    "provided", "context", "according", "sources", "source", "answer", "using", "used",
}


@dataclass
class SentenceAudit:
    sentence: str
    status: str  # "Supported" | "Partial" | "Unsupported"
    lexical_overlap: float
    semantic_similarity: Optional[float]
    best_source_rank: Optional[int]


@dataclass
class EvaluationResult:
    question: str
    answer: str
    retrieval_score: float       # 0..1
    answer_relevance: float      # 0..1
    groundedness_score: float    # 0..1
    overall_score: float         # 0..1
    top1_similarity: float       # 0..1
    mean_similarity: float       # 0..1
    keyword_coverage: float      # 0..1
    unique_sources: int
    citation_count: int
    latency_ms: float = 0.0
    source_hit_at_k: Optional[float] = None
    expected_answer_match: Optional[float] = None
    expected_source: Optional[str] = None
    expected_answer: Optional[str] = None
    llm_retrieval_score: Optional[float] = None
    llm_relevance_score: Optional[float] = None
    llm_groundedness_score: Optional[float] = None
    llm_rationale: Optional[str] = None
    unsupported_claims: list[str] = field(default_factory=list)
    supported_claims: list[str] = field(default_factory=list)
    sentence_audits: list[SentenceAudit] = field(default_factory=list)
    mode: str = "Fast (Embedding + Lexical)"

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "overall_pct": round(self.overall_score * 100, 1),
            "retrieval_pct": round(self.retrieval_score * 100, 1),
            "relevance_pct": round(self.answer_relevance * 100, 1),
            "groundedness_pct": round(self.groundedness_score * 100, 1),
            "top1_sim_pct": round(self.top1_similarity * 100, 1),
            "mean_sim_pct": round(self.mean_similarity * 100, 1),
            "keyword_cov_pct": round(self.keyword_coverage * 100, 1),
            "source_hit_at_k": round(self.source_hit_at_k * 100, 1) if self.source_hit_at_k is not None else None,
            "ref_match_pct": round(self.expected_answer_match * 100, 1) if self.expected_answer_match is not None else None,
            "unique_sources": self.unique_sources,
            "citations": self.citation_count,
            "latency_ms": round(self.latency_ms, 0),
            "mode": self.mode,
            "llm_rationale": self.llm_rationale or "",
            "unsupported_count": len(self.unsupported_claims),
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def _tokenize_content(text: str) -> set[str]:
    cleaned = re.sub(r"\[\d+\]", " ", text.lower())
    tokens = re.findall(r"[a-z0-9_]+", cleaned)
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    # Strip markdown list markers / headings
    lines = [re.sub(r"^\s*([-*•+]|\d+\.|#+)\s*", "", line).strip() for line in text.splitlines()]
    combined = " ".join(l for l in lines if l)
    parts = re.split(r"(?<=[.!?])\s+", combined)
    sentences: list[str] = []
    for part in parts:
        s = part.strip()
        if len(s.split()) < 4:
            continue
        low = s.lower()
        if any(phrase in low for phrase in ("i could not find", "i don't know", "do not contain enough information", "not mentioned in the provided")):
            continue
        sentences.append(s)
    return sentences


def _cosine_pair(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = np.linalg.norm(vec_a)
    nb = np.linalg.norm(vec_b)
    if na == 0 or nb == 0:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(vec_a, vec_b) / (na * nb)))))


def _tfidf_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(stop_words="english").fit_transform([text_a, text_b])
        score = float(cosine_similarity(vec[0:1], vec[1:2])[0][0])
        return max(0.0, min(1.0, score))
    except Exception:
        return 0.0


def _token_f1(pred: str, ref: str) -> float:
    pred_toks = _tokenize_content(pred)
    ref_toks = _tokenize_content(ref)
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = len(pred_toks & ref_toks)
    if overlap == 0:
        return 0.0
    p = overlap / len(pred_toks)
    r = overlap / len(ref_toks)
    return 2 * p * r / (p + r)


def _safe_embed_texts(embeddings_model, texts: list[str]) -> Optional[np.ndarray]:
    if embeddings_model is None or not texts:
        return None
    try:
        vecs = embeddings_model.embed_documents(texts)
        return np.asarray(vecs, dtype=np.float32)
    except Exception:
        return None


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
    raw = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence_match:
        raw = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if brace_match:
            raw = brace_match.group(0)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _extract_json_list(text: str) -> Optional[list[dict[str, Any]]]:
    raw = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, flags=re.DOTALL)
    if fence_match:
        raw = fence_match.group(1)
    else:
        bracket_match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if bracket_match:
            raw = bracket_match.group(0)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else None
    except Exception:
        return None


def _clamp01(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if f > 1.0 and f <= 5.0:
            f = f / 5.0
        elif f > 5.0:
            f = f / 100.0
        return max(0.0, min(1.0, f))
    except Exception:
        return default


def _run_llm_judge(
    llm,
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> Optional[dict[str, Any]]:
    context_text = "\n\n".join(
        f"[{c.rank}] ({c.title}): {c.text}" for c in chunks[:8]
    )
    system_msg = (
        "You are an impartial, strict RAG evaluation judge. "
        "Evaluate the RAG output ONLY from the provided question, context, and answer. "
        "Return ONLY valid JSON with no extra prose."
    )
    user_msg = f"""Evaluate this RAG response on three metrics (0.0 to 1.0):
1. retrieval_quality: Are the retrieved passages relevant and sufficient to answer the question?
2. answer_relevance: Does the answer directly and completely address the user's question?
3. groundedness: Are ALL factual claims in the answer strictly supported by the retrieved context?

Return JSON with this exact schema:
{{
  "retrieval_quality": 0.0,
  "answer_relevance": 0.0,
  "groundedness": 0.0,
  "supported_claims": ["short claim supported by context"],
  "unsupported_claims": ["short claim NOT supported by context"],
  "rationale": "2-3 concise sentences explaining the scores."
}}

Question: {question}

Retrieved Context:
{context_text}

Generated Answer:
{answer}
"""
    try:
        raw, _ = invoke_llm_with_fallback(llm, [SystemMessage(content=system_msg), HumanMessage(content=user_msg)])
        parsed = _extract_json_block(_extract_response_text(raw))
        return parsed
    except Exception:
        return None


def evaluate_rag_response(
    question: str,
    answer: str,
    sources: list[RetrievedChunk],
    embeddings_model=None,
    llm=None,
    use_llm_judge: bool = False,
    latency_ms: float = 0.0,
    expected_answer: Optional[str] = None,
    expected_source: Optional[str] = None,
) -> EvaluationResult:
    """Evaluate a single RAG interaction across retrieval, relevance, and groundedness."""
    if not sources:
        return EvaluationResult(
            question=question,
            answer=answer,
            retrieval_score=0.0,
            answer_relevance=0.0,
            groundedness_score=0.0,
            overall_score=0.0,
            top1_similarity=0.0,
            mean_similarity=0.0,
            keyword_coverage=0.0,
            unique_sources=0,
            citation_count=0,
            latency_ms=latency_ms,
            source_hit_at_k=0.0 if expected_source else None,
            expected_answer=expected_answer,
            expected_source=expected_source,
            llm_rationale="No context passages were retrieved for this question.",
            mode="Fast (No Context)",
        )

    # 1. Retrieval Quality metrics
    sim_scores = [c.score for c in sources]
    top1_sim = max(sim_scores)
    mean_sim = float(np.mean(sim_scores))
    all_context_text = "\n".join(c.text for c in sources)
    q_tokens = _tokenize_content(question)
    ctx_tokens = _tokenize_content(all_context_text)
    keyword_cov = (len(q_tokens & ctx_tokens) / len(q_tokens)) if q_tokens else 1.0
    unique_sources = len({c.source for c in sources})
    retrieval_score_fast = float(max(0.0, min(1.0, 0.45 * top1_sim + 0.30 * mean_sim + 0.25 * keyword_cov)))

    # Optional Hit@K against expected source substring
    source_hit_at_k: Optional[float] = None
    if expected_source and expected_source.strip():
        needle = expected_source.strip().lower()
        source_hit_at_k = 1.0 if any(
            needle in c.source.lower() or needle in c.title.lower()
            for c in sources
        ) else 0.0

    # 2. Answer Relevance (embedding cosine similarity + TF-IDF blend)
    sentences = _split_sentences(answer)
    texts_to_embed = [question, answer] + [c.text for c in sources] + sentences
    if expected_answer and expected_answer.strip():
        texts_to_embed.append(expected_answer.strip())
    embedded = _safe_embed_texts(embeddings_model, texts_to_embed)

    if embedded is not None:
        q_vec = embedded[0]
        a_vec = embedded[1]
        chunk_vecs = embedded[2 : 2 + len(sources)]
        sent_vecs = embedded[2 + len(sources) : 2 + len(sources) + len(sentences)]
        ref_vec = embedded[-1] if (expected_answer and expected_answer.strip()) else None
        qa_sem = _cosine_pair(q_vec, a_vec)
    else:
        chunk_vecs = None
        sent_vecs = None
        ref_vec = None
        qa_sem = _tfidf_similarity(question, answer)

    a_tokens = _tokenize_content(answer)
    qa_kw = (len(q_tokens & a_tokens) / len(q_tokens)) if q_tokens else 0.8
    relevance_fast = float(max(0.0, min(1.0, 0.72 * qa_sem + 0.28 * qa_kw)))

    # 3. Groundedness / Faithfulness (sentence-by-sentence audit)
    sentence_audits: list[SentenceAudit] = []
    supported_claims: list[str] = []
    unsupported_claims: list[str] = []
    if sentences:
        for i, sent in enumerate(sentences):
            s_toks = _tokenize_content(sent)
            best_lex = 0.0
            best_rank: Optional[int] = None
            for c in sources:
                c_toks = _tokenize_content(c.text)
                if s_toks:
                    ov = len(s_toks & c_toks) / len(s_toks)
                    if ov > best_lex:
                        best_lex = ov
                        best_rank = c.rank
            combined_ctx_ov = (len(s_toks & ctx_tokens) / len(s_toks)) if s_toks else 1.0
            lex_score = max(best_lex, combined_ctx_ov)

            sem_score: Optional[float] = None
            if sent_vecs is not None and chunk_vecs is not None and len(chunk_vecs) > 0:
                sims = [_cosine_pair(sent_vecs[i], cv) for cv in chunk_vecs]
                sem_score = max(sims)
                best_rank = sources[int(np.argmax(sims))].rank
                support_score = 0.50 * lex_score + 0.50 * sem_score
            else:
                tfidf_sim = _tfidf_similarity(sent, all_context_text)
                sem_score = tfidf_sim
                support_score = 0.65 * lex_score + 0.35 * tfidf_sim

            if support_score >= 0.58 or lex_score >= 0.70:
                status = "Supported"
                supported_claims.append(sent)
            elif support_score >= 0.38 or lex_score >= 0.45:
                status = "Partial"
                supported_claims.append(sent)
            else:
                status = "Unsupported"
                unsupported_claims.append(sent)

            sentence_audits.append(
                SentenceAudit(
                    sentence=sent,
                    status=status,
                    lexical_overlap=float(max(0.0, min(1.0, lex_score))),
                    semantic_similarity=float(max(0.0, min(1.0, sem_score))) if sem_score is not None else None,
                    best_source_rank=best_rank,
                )
            )
        weights = {"Supported": 1.0, "Partial": 0.6, "Unsupported": 0.0}
        grounded_fast = float(np.mean([weights[a.status] for a in sentence_audits]))
    else:
        # Answer explicitly abstained or was very short
        grounded_fast = 1.0

    # Reference answer match (optional)
    expected_match: Optional[float] = None
    if expected_answer and expected_answer.strip():
        f1 = _token_f1(answer, expected_answer)
        sem_ref = _cosine_pair(embedded[1], ref_vec) if (embedded is not None and ref_vec is not None) else _tfidf_similarity(answer, expected_answer)
        expected_match = float(max(0.0, min(1.0, 0.55 * sem_ref + 0.45 * f1)))

    citations = {int(m) for m in re.findall(r"\[(\d+)\]", answer) if 1 <= int(m) <= len(sources)}

    # 4. Optional LLM-as-a-Judge refinement
    llm_ret = llm_rel = llm_gnd = None
    llm_rationale = None
    final_ret = retrieval_score_fast
    final_rel = relevance_fast
    final_gnd = grounded_fast
    mode = "Fast (Embedding + Lexical)"

    if use_llm_judge and llm is not None:
        judged = _run_llm_judge(llm, question, answer, sources)
        if judged:
            llm_ret = _clamp01(judged.get("retrieval_quality"), retrieval_score_fast)
            llm_rel = _clamp01(judged.get("answer_relevance"), relevance_fast)
            llm_gnd = _clamp01(judged.get("groundedness"), grounded_fast)
            llm_rationale = str(judged.get("rationale", "")).strip() or None
            if isinstance(judged.get("supported_claims"), list) and judged["supported_claims"]:
                supported_claims = [str(c) for c in judged["supported_claims"]]
            if isinstance(judged.get("unsupported_claims"), list):
                unsupported_claims = [str(c) for c in judged["unsupported_claims"]]
            # Blend LLM judge strongly with objective retrieval signals
            final_ret = float(0.6 * llm_ret + 0.4 * retrieval_score_fast)
            final_rel = llm_rel
            final_gnd = llm_gnd
            mode = "Hybrid (LLM-as-a-Judge + Signals)"

    overall = float(0.30 * final_ret + 0.35 * final_rel + 0.35 * final_gnd)

    return EvaluationResult(
        question=question,
        answer=answer,
        retrieval_score=final_ret,
        answer_relevance=final_rel,
        groundedness_score=final_gnd,
        overall_score=overall,
        top1_similarity=top1_sim,
        mean_similarity=mean_sim,
        keyword_coverage=keyword_cov,
        unique_sources=unique_sources,
        citation_count=len(citations),
        latency_ms=latency_ms,
        source_hit_at_k=source_hit_at_k,
        expected_answer_match=expected_match,
        expected_source=expected_source,
        expected_answer=expected_answer,
        llm_retrieval_score=llm_ret,
        llm_relevance_score=llm_rel,
        llm_groundedness_score=llm_gnd,
        llm_rationale=llm_rationale,
        unsupported_claims=unsupported_claims,
        supported_claims=supported_claims,
        sentence_audits=sentence_audits,
        mode=mode,
    )


def generate_eval_questions(
    kb: RAGKnowledgeBase,
    llm,
    num_questions: int = 5,
) -> list[dict[str, str]]:
    """Auto-generate a realistic benchmark Q&A set from currently indexed chunks."""
    if not kb.is_ready:
        return []

    # Sample evenly across chunks for source diversity
    step = max(1, len(kb.chunks) // max(1, min(num_questions * 2, len(kb.chunks))))
    sampled = kb.chunks[::step][: max(num_questions * 2, 6)]
    snippets = "\n\n---\n\n".join(
        f"Source: {c.metadata.get('source', '')} | Title: {c.metadata.get('title', '')}\n{c.page_content[:700]}"
        for c in sampled
    )

    system_msg = (
        "You generate RAG evaluation benchmarks. "
        "Return ONLY a valid JSON array of objects, with no extra text."
    )
    user_msg = f"""Create {num_questions} diverse, specific evaluation questions that can be answered directly from the excerpts below.
Include one short expected_answer and the exact expected_source string for each question.

Format:
[
  {{
    "question": "...",
    "expected_answer": "...",
    "expected_source": "..."
  }}
]

Excerpts:
{snippets}
"""
    raw, _ = invoke_llm_with_fallback(llm, [SystemMessage(content=system_msg), HumanMessage(content=user_msg)])
    parsed = _extract_json_list(_extract_response_text(raw))
    if not parsed:
        return []

    items: list[dict[str, str]] = []
    for row in parsed[:num_questions]:
        if isinstance(row, dict) and row.get("question"):
            items.append(
                {
                    "question": str(row.get("question", "")).strip(),
                    "expected_answer": str(row.get("expected_answer", "")).strip(),
                    "expected_source": str(row.get("expected_source", "")).strip(),
                }
            )
    return items

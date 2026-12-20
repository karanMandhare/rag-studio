"""Portfolio-ready multi-source RAG assistant with source citations and RAG evaluation."""

from __future__ import annotations

import html
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from evaluator import (
    STOPWORDS,
    EvaluationResult,
    evaluate_rag_response,
    generate_eval_questions,
)
from rag_engine import (
    DEFAULT_DEMO_URL,
    INDEX_DIR,
    RAGKnowledgeBase,
    RAGResponse,
    RetrievedChunk,
    fetch_webpage,
    get_embeddings,
    get_llm,
    is_valid_url,
    list_ollama_models,
    parse_pdf,
)

# Safe env loading from .env (with fallback to .env.example); never crashes on missing keys
_PROJECT_DIR = Path(__file__).parent
load_dotenv(_PROJECT_DIR / ".env", override=False)
if not os.getenv("GOOGLE_API_KEY") and (_PROJECT_DIR / ".env.example").exists():
    load_dotenv(_PROJECT_DIR / ".env.example", override=False)

# Enable LangSmith automatically only if configured via env file
if os.getenv("LANGCHAIN_API_KEY") and os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

st.set_page_config(
    page_title="RAG Studio — Multi-Source AI Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean theme-adaptive CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1320px; }
    .hero-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin-bottom: 0.35rem; }
    .hero-sub { font-size: 0.96rem; opacity: 0.85; margin-bottom: 0.85rem; }
    .pill {
        display: inline-block;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-right: 0.35rem;
        border: 1px solid transparent;
    }
    .pill-web { background: rgba(59, 130, 246, 0.14); color: #3b82f6; border-color: rgba(59, 130, 246, 0.35); }
    .pill-pdf { background: rgba(239, 68, 68, 0.14); color: #ef4444; border-color: rgba(239, 68, 68, 0.35); }
    .pill-high { background: rgba(16, 185, 129, 0.15); color: #10b981; border-color: rgba(16, 185, 129, 0.35); }
    .pill-med { background: rgba(245, 158, 11, 0.15); color: #d97706; border-color: rgba(245, 158, 11, 0.35); }
    .pill-low { background: rgba(239, 68, 68, 0.15); color: #dc2626; border-color: rgba(239, 68, 68, 0.35); }
    .source-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-left: 4px solid #3b82f6;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.7rem;
        background: rgba(128, 128, 128, 0.04);
    }
    .source-card-cited { border-left-color: #10b981; }
    .source-snippet {
        font-size: 0.88rem;
        line-height: 1.5;
        margin-top: 0.45rem;
        padding: 0.55rem 0.7rem;
        border-radius: 8px;
        background: rgba(128, 128, 128, 0.06);
        white-space: pre-wrap;
        word-wrap: break-word;
        max-height: 280px;
        overflow-y: auto;
    }
    .meta-strip {
        font-size: 0.78rem;
        opacity: 0.75;
        margin-top: 0.25rem;
        margin-bottom: 0.4rem;
    }
    mark.kw {
        background: rgba(250, 204, 21, 0.35);
        color: inherit;
        padding: 0 2px;
        border-radius: 3px;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        background: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    if "kb" not in st.session_state:
        st.session_state.kb = RAGKnowledgeBase(chunk_size=1000, chunk_overlap=200)
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[dict]
    if "eval_history" not in st.session_state:
        st.session_state.eval_history = []  # list[EvaluationResult]
    if "last_audit" not in st.session_state:
        st.session_state.last_audit = {}  # msg_idx -> EvaluationResult
    if "benchmark_rows" not in st.session_state:
        st.session_state.benchmark_rows = pd.DataFrame(
            [
                {
                    "question": "What is IBM watsonx Orchestrate?",
                    "expected_answer": "An AI platform used to build and run agents that call tools such as local ML models.",
                    "expected_source": "agentic-ml-tasks",
                },
                {
                    "question": "Why should enterprises use local pre-trained ML models with AI agents?",
                    "expected_answer": "To keep sensitive or proprietary training data private instead of exposing raw data to public LLMs.",
                    "expected_source": "agentic-ml-tasks",
                },
            ]
        )
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "url_input_text" not in st.session_state:
        st.session_state.url_input_text = DEFAULT_DEMO_URL
    if "ollama_cache" not in st.session_state:
        st.session_state.ollama_cache = list_ollama_models()
    if "query_log" not in st.session_state:
        st.session_state.query_log = []  # list[dict] structured per-query tracker
    if "activity_log" not in st.session_state:
        st.session_state.activity_log = []  # list[dict] chronological audit events


def log_activity(action: str, detail: str, status: str = "Success") -> None:
    st.session_state.activity_log.append(
        {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Action": action,
            "Status": status,
            "Details": detail,
        }
    )


def _format_cited_names(sources: list[RetrievedChunk], used_citations: list[int]) -> str:
    if not sources:
        return "—"
    cited_set = set(used_citations)
    chosen = [c for c in sources if c.rank in cited_set] if cited_set else sources[:1]
    parts = []
    for c in chosen:
        pg = f" p.{c.page}" if c.page is not None else ""
        label = c.source if c.source_type == "pdf" else c.title[:32]
        parts.append(f"[{c.rank}] {label}{pg}")
    return ", ".join(parts)


def _score_pill(score: float) -> str:
    pct = score * 100
    if score >= 0.65:
        return f'<span class="pill pill-high">Match {pct:.0f}%</span>'
    if score >= 0.40:
        return f'<span class="pill pill-med">Match {pct:.0f}%</span>'
    return f'<span class="pill pill-low">Match {pct:.0f}%</span>'


def _highlight_keywords(text: str, query: str) -> str:
    escaped = html.escape(text)
    tokens = [
        t for t in re.findall(r"[A-Za-z0-9_]{3,}", query)
        if t.lower() not in STOPWORDS
    ]
    if not tokens:
        return escaped
    unique_tokens = sorted(set(tokens), key=len, reverse=True)[:12]
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in unique_tokens) + r")\b", re.IGNORECASE)
    return pattern.sub(r'<mark class="kw">\1</mark>', escaped)


def render_sources(sources: list[RetrievedChunk], query: str, used_citations: list[int]) -> None:
    if not sources:
        st.caption("No source chunks retrieved.")
        return

    cited_set = set(used_citations)
    cited_chunks = [c for c in sources if c.rank in cited_set]
    other_chunks = [c for c in sources if c.rank not in cited_set]

    def _render_card(chunk: RetrievedChunk, is_cited: bool) -> None:
        card_cls = "source-card source-card-cited" if is_cited else "source-card"
        type_pill = (
            '<span class="pill pill-web">🌐 Website</span>'
            if chunk.source_type == "web"
            else '<span class="pill pill-pdf">📄 PDF</span>'
        )
        cited_badge = '<span class="pill pill-high">✓ Cited</span>' if is_cited else ""
        page_label = f" • Page {chunk.page}" if chunk.page is not None else ""

        if chunk.source_type == "web":
            loc_html = f'<a href="{html.escape(chunk.source)}" target="_blank">{html.escape(chunk.source)}</a>'
        else:
            loc_html = f"<code>{html.escape(chunk.source)}</code>{html.escape(page_label)}"

        snippet = chunk.text if len(chunk.text) <= 4500 else chunk.text[:4500] + "…"
        highlighted = _highlight_keywords(snippet, query)

        st.markdown(
            f"""
            <div class="{card_cls}">
              <div>
                <strong>[{chunk.rank}] {html.escape(chunk.title)}</strong><br/>
                {type_pill}{_score_pill(chunk.score)}{cited_badge}
                <span style="font-size:0.8rem; opacity:0.8;">{loc_html}</span>
              </div>
              <div class="source-snippet">{highlighted}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if cited_chunks:
        st.caption(f"**Used in answer ({len(cited_chunks)})**")
        for chunk in cited_chunks:
            _render_card(chunk, is_cited=True)
    if other_chunks:
        st.caption(f"Other retrieved context ({len(other_chunks)})")
        for chunk in other_chunks:
            _render_card(chunk, is_cited=False)


def make_pillar_chart(ev: EvaluationResult) -> go.Figure:
    labels = [
        "Retrieval Quality",
        "Answer Relevance",
        "Groundedness",
        "Top-1 Similarity",
        "Keyword Coverage",
    ]
    values = [
        round(ev.retrieval_score * 100, 1),
        round(ev.answer_relevance * 100, 1),
        round(ev.groundedness_score * 100, 1),
        round(ev.top1_similarity * 100, 1),
        round(ev.keyword_coverage * 100, 1),
    ]
    colors = ["#3b82f6", "#8b5cf6", "#10b981", "#06b6d4", "#f59e0b"]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                text=[f"{v:.0f}%" for v in values],
                textposition="outside",
                marker_color=colors,
                cliponaxis=False,
            )
        ]
    )
    fig.update_layout(
        title="RAG Quality Breakdown (%)",
        yaxis=dict(range=[0, 112], title="Score (%)"),
        xaxis=dict(title=""),
        height=310,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_batch_chart(df: pd.DataFrame) -> go.Figure:
    short_q = [f"Q{i+1}" for i in range(len(df))]
    fig = go.Figure()
    series = [
        ("retrieval_pct", "Retrieval Quality", "#3b82f6"),
        ("relevance_pct", "Answer Relevance", "#8b5cf6"),
        ("groundedness_pct", "Groundedness", "#10b981"),
    ]
    for col, name, color in series:
        fig.add_trace(
            go.Bar(
                name=name,
                x=short_q,
                y=df[col],
                marker_color=color,
                hovertext=df["question"],
                hovertemplate="%{hovertext}<br>%{fullData.name}: %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Benchmark Evaluation Across Questions (%)",
        yaxis=dict(range=[0, 108], title="Score (%)"),
        xaxis=dict(title="Question ID"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def index_urls(
    urls: list[str],
    kb: RAGKnowledgeBase,
    embeddings_model,
    emb_sig: str,
) -> tuple[int, list[str], list[str]]:
    added_chunks = 0
    successes: list[str] = []
    errors: list[str] = []
    bar = st.progress(0, text="Starting website ingestion...")
    for idx, url in enumerate(urls):
        clean_url = url.strip()
        if not clean_url:
            continue
        if not is_valid_url(clean_url):
            errors.append(f"Invalid URL skipped: `{clean_url}`")
            continue
        try:
            bar.progress((idx) / max(1, len(urls)), text=f"Scraping {clean_url}...")
            docs, record = fetch_webpage(clean_url)
            n = kb.add_source_documents(
                docs=docs,
                record=record,
                embeddings_model=embeddings_model,
                embedding_signature=emb_sig,
                progress_cb=lambda msg: bar.progress((idx + 0.5) / max(1, len(urls)), text=msg),
            )
            added_chunks += n
            successes.append(f"Indexed **{record.title}** ({n} chunks, {record.chars:,} chars)")
            log_activity("Index Website", f"{record.title} ({clean_url}) — {n} chunks, {record.chars:,} chars")
        except Exception as exc:
            errors.append(f"Failed `{clean_url}`: {exc}")
            log_activity("Index Website", f"{clean_url} — {exc}", status="Error")
    bar.progress(1.0, text="Done!")
    bar.empty()
    return added_chunks, successes, errors


def index_pdfs(
    uploaded_files,
    kb: RAGKnowledgeBase,
    embeddings_model,
    emb_sig: str,
) -> tuple[int, list[str], list[str]]:
    added_chunks = 0
    successes: list[str] = []
    errors: list[str] = []
    bar = st.progress(0, text="Processing PDF uploads...")
    for idx, up in enumerate(uploaded_files):
        try:
            bar.progress(idx / max(1, len(uploaded_files)), text=f"Parsing {up.name}...")
            docs, record = parse_pdf(up.getvalue(), up.name)
            n = kb.add_source_documents(
                docs=docs,
                record=record,
                embeddings_model=embeddings_model,
                embedding_signature=emb_sig,
                progress_cb=lambda msg: bar.progress((idx + 0.5) / max(1, len(uploaded_files)), text=msg),
            )
            added_chunks += n
            successes.append(
                f"Indexed **{record.source}** ({record.pages} pages, {n} chunks)"
            )
            log_activity("Index PDF", f"{record.source} — {record.pages} page(s), {n} chunk(s), {record.chars:,} chars")
        except Exception as exc:
            errors.append(f"Failed `{up.name}`: {exc}")
            log_activity("Index PDF", f"{up.name} — {exc}", status="Error")
    bar.progress(1.0, text="Done!")
    bar.empty()
    return added_chunks, successes, errors


def render_inline_audit(ev: EvaluationResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall", f"{ev.overall_score * 100:.0f}%")
    c2.metric("Retrieval", f"{ev.retrieval_score * 100:.0f}%")
    c3.metric("Relevance", f"{ev.answer_relevance * 100:.0f}%")
    c4.metric("Groundedness", f"{ev.groundedness_score * 100:.0f}%")
    if ev.unsupported_claims:
        st.warning(f"{len(ev.unsupported_claims)} potentially unsupported claim(s) flagged — inspect in the **RAG Evaluation** tab.")
    else:
        st.success("All evaluated answer claims appear grounded in the retrieved sources.")


def main() -> None:
    init_session_state()
    kb: RAGKnowledgeBase = st.session_state.kb
    ollama_info = st.session_state.ollama_cache

    # ── Sidebar Configuration ─────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🔎 RAG Studio")
        st.caption("Multi-Source Cited RAG & Evaluation")
        st.divider()

        st.markdown("### 1. Models")
        # Reload env files dynamically if user updates .env / .env.example without restarting
        load_dotenv(_PROJECT_DIR / ".env", override=True)
        if not os.getenv("GOOGLE_API_KEY") and (_PROJECT_DIR / ".env.example").exists():
            load_dotenv(_PROJECT_DIR / ".env.example", override=False)

        if os.getenv("LANGCHAIN_API_KEY") and os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true":
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "false"

        env_google = os.getenv("GOOGLE_API_KEY") or ""
        env_langsmith_on = os.getenv("LANGCHAIN_TRACING_V2") == "true"
        has_ollama_chat = bool(ollama_info["chat"])
        has_ollama_emb = bool(ollama_info["embedding"])

        llm_providers = ["Google Gemini", "Ollama (Local)"]
        default_llm_idx = 0 if env_google else (1 if has_ollama_chat else 0)
        llm_provider = st.selectbox("LLM Provider", llm_providers, index=default_llm_idx)

        ollama_llm_num_gpu: Optional[int] = None
        ollama_emb_num_gpu: Optional[int] = 0
        ollama_num_ctx = 2048

        if llm_provider == "Google Gemini":
            llm_model = st.selectbox(
                "Gemini Model",
                ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
            )
            if env_google:
                st.caption("✓ Gemini API key loaded from environment file.")
            else:
                st.warning("`GOOGLE_API_KEY` not found in `.env` or `.env.example`. Add it there to use Gemini.")
            if env_langsmith_on:
                st.caption(f"✓ LangSmith tracing enabled (`{os.getenv('LANGCHAIN_PROJECT', 'rag-assistant-studio')}`).")
        else:
            ollama_chat_opts = ollama_info["chat"] or ["gemma:7b", "llama3.2:3b"]
            llm_model = st.selectbox("Ollama Chat Model", ollama_chat_opts)
            ollama_device = st.selectbox(
                "Ollama Compute Mode",
                ["Auto (GPU + CPU Fallback)", "CPU Only (Stable)", "GPU (Default)"],
                index=0,
                help="On 6 GB GPUs (e.g. RTX 4050), running embeddings on CPU and falling back to CPU prevents CUDA 0xc0000409 crashes.",
            )
            if ollama_device == "CPU Only (Stable)":
                ollama_llm_num_gpu = 0
            else:
                ollama_llm_num_gpu = None
            ollama_num_ctx = st.select_slider(
                "Ollama Context Window",
                options=[1024, 2048, 3072, 4096],
                value=2048,
                help="Lower values use less VRAM and avoid llama-server OOM/CUDA errors.",
            )
            if not has_ollama_chat:
                st.warning("Ollama server not detected locally. Start Ollama or select Google Gemini.")

        temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

        emb_providers = ["Ollama (Local)", "Google Gemini", "HuggingFace (Local)"]
        default_emb_idx = 0 if has_ollama_emb else (1 if env_google else 2)
        emb_provider = st.selectbox("Embedding Provider", emb_providers, index=default_emb_idx)

        if emb_provider == "Ollama (Local)":
            emb_opts = list(ollama_info["embedding"])
            # Prefer qwen3-embedding:8b (matches simpleapp.ipynb), keep nomic-embed-text selectable
            emb_opts.sort(key=lambda m: (0 if "qwen3-embedding" in m.lower() else 1, m))
            if not emb_opts:
                emb_opts = ["qwen3-embedding:8b", "nomic-embed-text:latest"]
            emb_model = st.selectbox(
                "Ollama Embedding Model",
                emb_opts,
                help="qwen3-embedding:8b (4096-dim) matches simpleapp.ipynb; nomic-embed-text (768-dim) is lighter.",
            )
        elif emb_provider == "Google Gemini":
            emb_model = st.selectbox("Gemini Embedding Model", ["models/text-embedding-004"])
            if not env_google:
                st.warning("`GOOGLE_API_KEY` not found in `.env` or `.env.example`.")
        else:
            emb_model = st.text_input("HF Model", value="sentence-transformers/all-MiniLM-L6-v2")

        emb_sig = f"{emb_provider}::{emb_model}"
        if kb.embedding_signature and kb.embedding_signature != emb_sig:
            st.warning(
                f"Active index uses `{kb.embedding_signature}`. "
                f"Vectors from different embedding models can't be mixed."
            )
            if st.button(f"🔄 Re-Index Sources with {emb_model}", use_container_width=True, type="primary"):
                with st.spinner(f"Re-embedding {len(kb.chunks)} chunk(s) with {emb_model}..."):
                    try:
                        new_emb = get_embeddings(
                            emb_provider,
                            emb_model,
                            api_key=env_google or None,
                            ollama_num_gpu=ollama_emb_num_gpu,
                        )
                        re_n = kb.reindex_all(new_emb, emb_sig)
                        log_activity(
                            "Re-Index Embeddings",
                            f"Re-embedded {re_n} chunk(s) using {kb.embedding_signature} (dim={kb.dimension})",
                        )
                        st.success(f"Re-indexed {re_n} chunk(s) with `{emb_model}`!")
                        st.rerun()
                    except Exception as exc:
                        log_activity("Re-Index Embeddings", str(exc), status="Error")
                        st.error(str(exc))

        if st.button("↻ Refresh Ollama Models", use_container_width=True):
            st.session_state.ollama_cache = list_ollama_models()
            st.rerun()

        st.divider()
        st.markdown("### 2. Retrieval & Chunking")
        top_k = st.slider("Top-K Passages", 1, 10, 4)
        min_score = st.slider("Min Cosine Similarity", 0.0, 0.85, 0.0, 0.05)
        chunk_size = st.slider("Chunk Size (chars)", 300, 2000, kb.chunk_size, 100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 500, kb.chunk_overlap, 50)
        kb.chunk_size = chunk_size
        kb.chunk_overlap = min(chunk_overlap, max(0, chunk_size - 100))

        source_filter_ids: Optional[list[str]] = None
        if len(kb.sources) > 1:
            options = {sid: f"{'🌐' if r.source_type=='web' else '📄'} {r.title[:38]}" for sid, r in kb.sources.items()}
            selected = st.multiselect(
                "Filter Sources (optional)",
                options=list(options.keys()),
                format_func=lambda s: options[s],
                help="Leave empty to search across all indexed sources.",
            )
            source_filter_ids = selected or None

        st.divider()
        st.markdown("### 3. Vector Index Storage")
        sc1, sc2 = st.columns(2)
        if sc1.button("💾 Save", disabled=not kb.is_ready, use_container_width=True):
            try:
                saved_path = kb.save(INDEX_DIR)
                log_activity("Save Index", f"Saved {len(kb.sources)} source(s) / {len(kb.chunks)} chunk(s) to {saved_path.name}/")
                st.success(f"Saved to `{saved_path.name}/`")
            except Exception as exc:
                log_activity("Save Index", str(exc), status="Error")
                st.error(str(exc))

        if sc2.button("📂 Load", disabled=not kb.has_saved_index(INDEX_DIR), use_container_width=True):
            try:
                st.session_state.kb = RAGKnowledgeBase.load(INDEX_DIR)
                loaded = st.session_state.kb
                log_activity("Load Index", f"Loaded {len(loaded.sources)} source(s) / {len(loaded.chunks)} chunk(s)")
                st.success("Index loaded!")
                st.rerun()
            except Exception as exc:
                log_activity("Load Index", str(exc), status="Error")
                st.error(str(exc))

        if st.button("🗑️ Clear Index & Chat", use_container_width=True):
            prev_s, prev_c = len(kb.sources), len(kb.chunks)
            kb.clear()
            st.session_state.messages = []
            st.session_state.last_audit = {}
            log_activity("Clear Index & Chat", f"Cleared {prev_s} source(s), {prev_c} chunk(s), and active chat")
            st.rerun()

    # Lazy factory helpers (API keys come strictly from .env / environment)
    def build_embeddings():
        return get_embeddings(
            emb_provider,
            emb_model,
            api_key=env_google or None,
            ollama_num_gpu=ollama_emb_num_gpu,
        )

    def build_llm():
        return get_llm(
            llm_provider,
            llm_model,
            temperature=temperature,
            api_key=env_google or None,
            ollama_num_gpu=ollama_llm_num_gpu,
            ollama_num_ctx=ollama_num_ctx,
        )

    # ── Top KPI Strip ─────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sources Indexed", len(kb.sources))
    k2.metric("Vector Chunks", len(kb.chunks))
    k3.metric("Queries Tracked", len(st.session_state.query_log))
    k4.metric("Active LLM", llm_model[:22])

    tab_chat, tab_kb, tab_eval, tab_track = st.tabs(
        ["💬 Ask & Sources", "📚 Knowledge Base", "🧪 RAG Evaluation", "📋 Activity & Tracking"]
    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1: ASK & SOURCES
    # ══════════════════════════════════════════════════════════════════════════
    with tab_chat:
        active_filter_ids: Optional[list[str]] = source_filter_ids
        active_scope_label = "All Sources"

        if kb.is_ready:
            tb_scope, tb_clear = st.columns([4, 1])
            scope_options: dict[str, str] = {"__all__": "All Indexed Sources"}
            if any(r.source_type == "pdf" for r in kb.sources.values()):
                scope_options["__pdf__"] = "📄 PDFs Only"
            if any(r.source_type == "web" for r in kb.sources.values()):
                scope_options["__web__"] = "🌐 Websites Only"
            for sid, r in kb.sources.items():
                icon = "📄" if r.source_type == "pdf" else "🌐"
                scope_options[sid] = f"{icon} {r.title} ({r.source if r.source_type=='pdf' else 'Web'})"

            chosen_scope = tb_scope.selectbox(
                "Query Scope (target a specific document or search all)",
                options=list(scope_options.keys()),
                format_func=lambda k: scope_options[k],
                label_visibility="collapsed",
                key="chat_query_scope",
            )
            active_scope_label = scope_options[chosen_scope]
            if chosen_scope == "__pdf__":
                active_filter_ids = [sid for sid, r in kb.sources.items() if r.source_type == "pdf"]
            elif chosen_scope == "__web__":
                active_filter_ids = [sid for sid, r in kb.sources.items() if r.source_type == "web"]
            elif chosen_scope != "__all__":
                active_filter_ids = [chosen_scope]

            if tb_clear.button(
                "🧹 Clear Chat",
                use_container_width=True,
                disabled=not st.session_state.messages,
                help="Clears the conversation only. Indexed sources and tracking history stay intact.",
            ):
                cleared_n = len([m for m in st.session_state.messages if m["role"] == "user"])
                st.session_state.messages = []
                st.session_state.last_audit = {}
                st.session_state.pending_question = None
                log_activity("Clear Chat", f"Cleared {cleared_n} chat turn(s); kept {len(kb.sources)} indexed source(s)")
                st.rerun()

        if not kb.is_ready:
            st.markdown(
                """
                <div class="hero-card">
                  <div class="hero-title">Welcome to RAG Studio</div>
                  <div class="hero-sub">
                    Upgrade your notebook prototype into a production-style, multi-source Retrieval-Augmented Generation workbench:
                    index <strong>websites & PDFs</strong>, inspect exact <strong>source citations & cosine scores</strong>,
                    and quantitatively <strong>evaluate retrieval quality, relevance, and groundedness</strong>.
                  </div>
                  <span class="pill pill-web">🌐 Multi-URL Web Scraper</span>
                  <span class="pill pill-pdf">📄 Multi-PDF Loader</span>
                  <span class="pill pill-high">✓ Inline Source Citations</span>
                  <span class="pill pill-med">🧪 Groundedness & LLM Judge</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_demo1, col_demo2 = st.columns([2, 3])
            with col_demo1:
                if st.button("🚀 One-Click Demo: Index IBM Article", type="primary", use_container_width=True):
                    try:
                        emb = build_embeddings()
                        n, ok, errs = index_urls([DEFAULT_DEMO_URL], kb, emb, emb_sig)
                        for m in ok:
                            st.success(m)
                        for e in errs:
                            st.error(e)
                        if n > 0:
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Could not index demo URL: {exc}")
            with col_demo2:
                st.info("Or open the **Knowledge Base** tab to enter multiple website URLs and upload PDF files.")
        else:
            # Starter prompts when chat is fresh
            if not st.session_state.messages:
                st.markdown("#### Suggested starter questions")
                s1, s2, s3 = st.columns(3)
                starters = [
                    "Summarize the key concepts from the indexed sources.",
                    "What is IBM watsonx Orchestrate?",
                    "How does the system protect sensitive or proprietary data?",
                ]
                for col, text in zip((s1, s2, s3), starters):
                    if col.button(text, use_container_width=True):
                        st.session_state.pending_question = text
                        st.rerun()

        # Render clean chat transcript (source references & metrics are tracked in Activity & Tracking)
        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "rag_meta" in msg:
                    meta = msg["rag_meta"]
                    audit_key = idx
                    if audit_key in st.session_state.last_audit:
                        render_inline_audit(st.session_state.last_audit[audit_key])
                    elif idx == len(st.session_state.messages) - 1:
                        if st.button("🧪 Quick-Audit This Answer", key=f"quick_audit_{idx}"):
                            with st.spinner("Evaluating retrieval, relevance, and groundedness..."):
                                try:
                                    emb = build_embeddings()
                                except Exception:
                                    emb = None
                                ev = evaluate_rag_response(
                                    question=meta["question"],
                                    answer=msg["content"],
                                    sources=meta["sources"],
                                    embeddings_model=emb,
                                    use_llm_judge=False,
                                    latency_ms=meta["latency_ms"],
                                )
                                st.session_state.last_audit[audit_key] = ev
                                st.session_state.eval_history.append(ev)
                                st.rerun()

        # Handle chat input or clicked starter prompt
        typed_q = st.chat_input(
            "Ask a question across your indexed websites and PDFs...",
            disabled=not kb.is_ready,
        )
        question = st.session_state.pending_question or typed_q
        st.session_state.pending_question = None

        if question and kb.is_ready:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner(f"Retrieving evidence & asking {llm_model}..."):
                    try:
                        emb = build_embeddings()
                        llm = build_llm()
                        history_for_llm = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[:-1]
                        ]
                        resp: RAGResponse = kb.answer_question(
                            question=question,
                            embeddings_model=emb,
                            llm=llm,
                            model_label=f"{llm_provider}: {llm_model}",
                            top_k=top_k,
                            source_filter=active_filter_ids,
                            min_score=min_score,
                            chat_history=history_for_llm,
                        )
                        st.markdown(resp.answer)
                        top_match_pct = round(max((c.score for c in resp.sources), default=0.0) * 100, 1)
                        cited_label = _format_cited_names(resp.sources, resp.used_citations)
                        st.session_state.query_log.append(
                            {
                                "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "#": len(st.session_state.query_log) + 1,
                                "Scope": active_scope_label,
                                "Question": resp.question,
                                "Answer Preview": resp.answer[:220].replace("\n", " "),
                                "Cited Sources": cited_label,
                                "Chunks": len(resp.sources),
                                "Citations": len(resp.used_citations),
                                "Top Match %": top_match_pct,
                                "Retrieval ms": round(resp.retrieval_ms, 0),
                                "Gen ms": round(resp.generation_ms, 0),
                                "Total ms": round(resp.latency_ms, 0),
                                "Model": resp.model_label,
                            }
                        )
                        log_activity(
                            "Chat Query",
                            f"Q: {resp.question[:80]} | Scope: {active_scope_label} | Cited: {cited_label} | {resp.latency_ms:.0f} ms",
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": resp.answer,
                                "rag_meta": {
                                    "question": resp.question,
                                    "sources": resp.sources,
                                    "latency_ms": resp.latency_ms,
                                    "retrieval_ms": resp.retrieval_ms,
                                    "generation_ms": resp.generation_ms,
                                    "model_label": resp.model_label,
                                    "used_citations": resp.used_citations,
                                    "scope": active_scope_label,
                                },
                            }
                        )
                        st.rerun()
                    except Exception as exc:
                        err_msg = f"⚠️ Generation failed: {exc}"
                        st.error(err_msg)
                        log_activity("Chat Query", f"Q: {question[:60]} — {exc}", status="Error")
                        st.session_state.messages.append({"role": "assistant", "content": err_msg})

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2: KNOWLEDGE BASE (MULTIPLE DATA SOURCES)
    # ══════════════════════════════════════════════════════════════════════════
    with tab_kb:
        st.markdown("### Add Multiple Data Sources")
        st.caption(
            "Combine multiple website articles and PDF documents into a single normalized cosine-similarity FAISS index. "
            "HTML navigation/boilerplate is automatically stripped for cleaner retrieval."
        )

        col_web, col_pdf = st.columns(2)

        with col_web:
            st.markdown("#### 🌐 Index Website URLs")
            urls_text = st.text_area(
                "Enter one URL per line",
                value=st.session_state.url_input_text,
                height=145,
                placeholder="https://example.com/article-1\nhttps://example.com/article-2",
            )
            st.session_state.url_input_text = urls_text
            wc1, wc2 = st.columns([2, 1])
            if wc1.button("➕ Index Websites", type="primary", use_container_width=True):
                urls = [line.strip() for line in urls_text.splitlines() if line.strip()]
                if not urls:
                    st.warning("Please enter at least one URL.")
                else:
                    try:
                        emb = build_embeddings()
                        _, ok, errs = index_urls(urls, kb, emb, emb_sig)
                        for m in ok:
                            st.success(m)
                        for e in errs:
                            st.error(e)
                        if ok:
                            st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
            if wc2.button("Use Demo URL", use_container_width=True):
                st.session_state.url_input_text = DEFAULT_DEMO_URL
                st.rerun()

        with col_pdf:
            st.markdown("#### 📄 Upload PDF Documents")
            uploaded_pdfs = st.file_uploader(
                "Drag & drop one or more PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                help="Text is extracted page-by-page with PyMuPDF so citations include exact page numbers.",
            )
            if st.button(
                "➕ Index Uploaded PDFs",
                type="primary",
                disabled=not uploaded_pdfs,
                use_container_width=True,
            ):
                try:
                    emb = build_embeddings()
                    _, ok, errs = index_pdfs(uploaded_pdfs, kb, emb, emb_sig)
                    for m in ok:
                        st.success(m)
                    for e in errs:
                        st.error(e)
                    if ok:
                        st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("### Indexed Sources")
        if not kb.sources:
            st.info("No sources indexed yet. Add website URLs or upload PDFs above.")
        else:
            src_rows = [
                {
                    "ID": rec.source_id,
                    "Type": "🌐 Web" if rec.source_type == "web" else "📄 PDF",
                    "Title": rec.title,
                    "Source": rec.source,
                    "Pages": rec.pages if rec.pages is not None else "—",
                    "Chunks": rec.chunks,
                    "Characters": f"{rec.chars:,}",
                    "Indexed At": rec.added_at,
                }
                for rec in kb.sources.values()
            ]
            st.dataframe(pd.DataFrame(src_rows), use_container_width=True, hide_index=True)

            rem_col1, rem_col2 = st.columns([3, 1])
            remove_choice = rem_col1.selectbox(
                "Select a source to remove or inspect",
                options=list(kb.sources.keys()),
                format_func=lambda sid: f"{'🌐' if kb.sources[sid].source_type=='web' else '📄'} {kb.sources[sid].title} ({kb.sources[sid].chunks} chunks)",
            )
            if rem_col2.button("Remove Source", use_container_width=True):
                try:
                    emb = build_embeddings() if len(kb.sources) > 1 else None
                    kb.remove_source(remove_choice, embeddings_model=emb)
                    st.success("Source removed.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

            with st.expander("🔍 Inspect Indexed Chunks"):
                search_chunk = st.text_input("Filter chunks by keyword (optional)")
                matching = [
                    d for d in kb.chunks
                    if d.metadata.get("source_id") == remove_choice
                    and (not search_chunk or search_chunk.lower() in d.page_content.lower())
                ]
                st.caption(f"Showing {min(len(matching), 15)} of {len(matching)} chunks")
                for d in matching[:15]:
                    pg = f" | Page {d.metadata['page']}" if d.metadata.get("page") else ""
                    st.markdown(f"**Chunk #{d.metadata.get('chunk_index', 0)}{pg}**")
                    st.code(d.page_content[:900], language=None)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3: RAG EVALUATION
    # ══════════════════════════════════════════════════════════════════════════
    with tab_eval:
        st.markdown("### RAG Quality Evaluation Suite")
        st.caption(
            "Measure **Retrieval Quality** (cosine similarity, keyword coverage, Hit@K), "
            "**Answer Relevance** (semantic alignment with question), and "
            "**Groundedness / Faithfulness** (sentence-level support & optional LLM-as-a-Judge)."
        )

        use_judge = st.toggle(
            "Enable LLM-as-a-Judge (slower, deeper claim verification using active LLM)",
            value=False,
        )

        eval_sub1, eval_sub2 = st.tabs(["🔬 Single-Query Audit", "📊 Batch Benchmark"])

        # ── Sub-tab A: Single-Query Audit ─────────────────────────────────────
        with eval_sub1:
            assistant_turns = [
                (i, m) for i, m in enumerate(st.session_state.messages)
                if m["role"] == "assistant" and "rag_meta" in m
            ]
            if not kb.is_ready:
                st.info("Index at least one website or PDF first to run evaluations.")
            else:
                mode_choice = st.radio(
                    "Choose what to audit",
                    ["Latest / previous chat answer", "Ask & evaluate a custom question"],
                    horizontal=True,
                )
                target_ev: Optional[EvaluationResult] = None

                if mode_choice == "Latest / previous chat answer":
                    if not assistant_turns:
                        st.info("Ask a question in the **Ask & Sources** tab first, or switch to **custom question**.")
                    else:
                        turn_options = [i for i, _ in assistant_turns]
                        selected_idx = st.selectbox(
                            "Select chat turn",
                            options=turn_options[::-1],
                            format_func=lambda idx: st.session_state.messages[idx]["rag_meta"]["question"][:90],
                        )
                        if st.button("▶ Evaluate Selected Answer", type="primary"):
                            msg = st.session_state.messages[selected_idx]
                            meta = msg["rag_meta"]
                            with st.spinner("Running RAG evaluation..."):
                                try:
                                    emb = build_embeddings()
                                except Exception:
                                    emb = None
                                llm = build_llm() if use_judge else None
                                target_ev = evaluate_rag_response(
                                    question=meta["question"],
                                    answer=msg["content"],
                                    sources=meta["sources"],
                                    embeddings_model=emb,
                                    llm=llm,
                                    use_llm_judge=use_judge,
                                    latency_ms=meta["latency_ms"],
                                )
                                st.session_state.last_audit[selected_idx] = target_ev
                                st.session_state.eval_history.append(target_ev)
                        elif selected_idx in st.session_state.last_audit:
                            target_ev = st.session_state.last_audit[selected_idx]
                else:
                    custom_q = st.text_input(
                        "Question",
                        placeholder="e.g., How does the trained ML model stay private from the LLM?",
                    )
                    custom_exp_src = st.text_input(
                        "Expected source substring (optional, for Hit@K)",
                        placeholder="e.g., agentic-ml-tasks or report.pdf",
                    )
                    custom_exp_ans = st.text_area(
                        "Expected reference answer (optional)",
                        height=70,
                    )
                    if st.button("▶ Generate & Evaluate", type="primary", disabled=not custom_q.strip()):
                        with st.spinner("Running RAG pipeline + evaluation..."):
                            try:
                                emb = build_embeddings()
                                llm = build_llm()
                                resp = kb.answer_question(
                                    question=custom_q.strip(),
                                    embeddings_model=emb,
                                    llm=llm,
                                    model_label=f"{llm_provider}: {llm_model}",
                                    top_k=top_k,
                                    source_filter=source_filter_ids,
                                    min_score=min_score,
                                )
                                target_ev = evaluate_rag_response(
                                    question=resp.question,
                                    answer=resp.answer,
                                    sources=resp.sources,
                                    embeddings_model=emb,
                                    llm=llm if use_judge else None,
                                    use_llm_judge=use_judge,
                                    latency_ms=resp.latency_ms,
                                    expected_answer=custom_exp_ans.strip() or None,
                                    expected_source=custom_exp_src.strip() or None,
                                )
                                st.session_state["last_custom_ev"] = (target_ev, resp.sources, resp.used_citations)
                                st.session_state.eval_history.append(target_ev)
                            except Exception as exc:
                                st.error(str(exc))
                    if target_ev is None and "last_custom_ev" in st.session_state:
                        target_ev = st.session_state["last_custom_ev"][0]

                if target_ev is not None:
                    st.divider()
                    st.markdown(f"**Evaluation Mode:** `{target_ev.mode}` • **Latency:** `{target_ev.latency_ms:.0f} ms`")
                    ec1, ec2, ec3, ec4 = st.columns(4)
                    ec1.metric("Overall Score", f"{target_ev.overall_score * 100:.1f}%")
                    ec2.metric("Retrieval Quality", f"{target_ev.retrieval_score * 100:.1f}%")
                    ec3.metric("Answer Relevance", f"{target_ev.answer_relevance * 100:.1f}%")
                    ec4.metric("Groundedness", f"{target_ev.groundedness_score * 100:.1f}%")

                    extra_cols = st.columns(4)
                    extra_cols[0].metric("Top-1 Cosine Sim", f"{target_ev.top1_similarity * 100:.1f}%")
                    extra_cols[1].metric("Keyword Coverage", f"{target_ev.keyword_coverage * 100:.1f}%")
                    extra_cols[2].metric(
                        "Source Hit@K",
                        f"{target_ev.source_hit_at_k * 100:.0f}%" if target_ev.source_hit_at_k is not None else "N/A",
                    )
                    extra_cols[3].metric(
                        "Reference Match",
                        f"{target_ev.expected_answer_match * 100:.1f}%" if target_ev.expected_answer_match is not None else "N/A",
                    )

                    st.plotly_chart(make_pillar_chart(target_ev), use_container_width=True)

                    if target_ev.llm_rationale:
                        st.info(f"**LLM Judge Rationale:** {target_ev.llm_rationale}")

                    with st.expander("Generated Answer", expanded=True):
                        st.markdown(target_ev.answer)

                    if target_ev.sentence_audits:
                        st.markdown("#### Sentence-Level Grounding Audit")
                        badge_map = {
                            "Supported": "✅ Supported",
                            "Partial": "🟡 Partial",
                            "Unsupported": "🔴 Unsupported",
                        }
                        audit_df = pd.DataFrame(
                            [
                                {
                                    "Status": badge_map.get(a.status, a.status),
                                    "Claim / Sentence": a.sentence,
                                    "Lexical Overlap": f"{a.lexical_overlap * 100:.0f}%",
                                    "Semantic Sim": f"{a.semantic_similarity * 100:.0f}%" if a.semantic_similarity is not None else "—",
                                    "Best Source": f"[{a.best_source_rank}]" if a.best_source_rank else "—",
                                }
                                for a in target_ev.sentence_audits
                            ]
                        )
                        st.dataframe(audit_df, use_container_width=True, hide_index=True)

        # ── Sub-tab B: Batch Benchmark ────────────────────────────────────────
        with eval_sub2:
            if not kb.is_ready:
                st.info("Index at least one website or PDF first to run a benchmark suite.")
            else:
                bc1, bc2, bc3 = st.columns([1.4, 1.4, 2])
                num_gen = bc1.number_input("Questions to auto-generate", min_value=2, max_value=10, value=4)
                if bc2.button("✨ Auto-Generate Q&A Set", use_container_width=True):
                    with st.spinner("Generating evaluation questions from your indexed sources..."):
                        try:
                            llm = build_llm()
                            generated = generate_eval_questions(kb, llm, num_questions=int(num_gen))
                            if generated:
                                st.session_state.benchmark_rows = pd.DataFrame(generated)
                                st.success(f"Generated {len(generated)} benchmark questions!")
                                st.rerun()
                            else:
                                st.warning("LLM did not return valid JSON questions. Try again or switch model.")
                        except Exception as exc:
                            st.error(str(exc))

                uploaded_bench = bc3.file_uploader(
                    "Or upload benchmark CSV/JSON",
                    type=["csv", "json"],
                    label_visibility="collapsed",
                )
                if uploaded_bench is not None:
                    try:
                        if uploaded_bench.name.endswith(".csv"):
                            st.session_state.benchmark_rows = pd.read_csv(uploaded_bench)
                        else:
                            st.session_state.benchmark_rows = pd.DataFrame(json.loads(uploaded_bench.getvalue().decode("utf-8")))
                        st.success("Loaded uploaded benchmark file!")
                    except Exception as exc:
                        st.error(f"Could not parse benchmark file: {exc}")

                st.markdown("#### Editable Test Cases")
                edited_df = st.data_editor(
                    st.session_state.benchmark_rows,
                    num_rows="dynamic",
                    use_container_width=True,
                    hide_index=True,
                )
                st.session_state.benchmark_rows = edited_df

                if st.button("▶ Run Full RAG Benchmark", type="primary", use_container_width=True):
                    rows = [
                        r for r in edited_df.to_dict(orient="records")
                        if str(r.get("question", "")).strip()
                    ]
                    if not rows:
                        st.warning("Add at least one benchmark question.")
                    else:
                        results: list[EvaluationResult] = []
                        prog = st.progress(0, text="Starting evaluation benchmark...")
                        try:
                            emb = build_embeddings()
                            llm = build_llm()
                            for i, row in enumerate(rows):
                                q = str(row.get("question", "")).strip()
                                exp_a = str(row.get("expected_answer", "")).strip() or None
                                exp_s = str(row.get("expected_source", "")).strip() or None
                                if exp_a == "nan":
                                    exp_a = None
                                if exp_s == "nan":
                                    exp_s = None
                                prog.progress(i / len(rows), text=f"Evaluating Q{i+1}/{len(rows)}: {q[:55]}...")
                                resp = kb.answer_question(
                                    question=q,
                                    embeddings_model=emb,
                                    llm=llm,
                                    model_label=f"{llm_provider}: {llm_model}",
                                    top_k=top_k,
                                    source_filter=source_filter_ids,
                                    min_score=min_score,
                                )
                                ev = evaluate_rag_response(
                                    question=resp.question,
                                    answer=resp.answer,
                                    sources=resp.sources,
                                    embeddings_model=emb,
                                    llm=llm if use_judge else None,
                                    use_llm_judge=use_judge,
                                    latency_ms=resp.latency_ms,
                                    expected_answer=exp_a,
                                    expected_source=exp_s,
                                )
                                results.append(ev)
                                st.session_state.eval_history.append(ev)
                            prog.progress(1.0, text="Benchmark complete!")
                            prog.empty()
                            st.session_state["batch_results"] = results
                        except Exception as exc:
                            prog.empty()
                            st.error(str(exc))

                batch_results: Optional[list[EvaluationResult]] = st.session_state.get("batch_results")
                if batch_results:
                    df_res = pd.DataFrame([r.to_flat_dict() for r in batch_results])
                    st.divider()
                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("Avg Overall", f"{df_res['overall_pct'].mean():.1f}%")
                    m2.metric("Avg Retrieval", f"{df_res['retrieval_pct'].mean():.1f}%")
                    m3.metric("Avg Relevance", f"{df_res['relevance_pct'].mean():.1f}%")
                    m4.metric("Avg Groundedness", f"{df_res['groundedness_pct'].mean():.1f}%")
                    hits = df_res["source_hit_at_k"].dropna()
                    m5.metric("Source Hit@K", f"{hits.mean():.0f}%" if len(hits) else "N/A")
                    m6.metric("Avg Latency", f"{df_res['latency_ms'].mean():.0f} ms")

                    st.plotly_chart(make_batch_chart(df_res), use_container_width=True)
                    st.dataframe(
                        df_res[
                            [
                                "question",
                                "overall_pct",
                                "retrieval_pct",
                                "relevance_pct",
                                "groundedness_pct",
                                "source_hit_at_k",
                                "ref_match_pct",
                                "citations",
                                "unsupported_count",
                                "latency_ms",
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                    dl1, dl2 = st.columns(2)
                    dl1.download_button(
                        "⬇️ Download CSV Report",
                        data=df_res.to_csv(index=False).encode("utf-8"),
                        file_name="rag_evaluation_report.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                    dl2.download_button(
                        "⬇️ Download JSON Report",
                        data=json.dumps([r.to_dict() for r in batch_results], indent=2).encode("utf-8"),
                        file_name="rag_evaluation_report.json",
                        mime="application/json",
                        use_container_width=True,
                    )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4: ACTIVITY & TRACKING
    # ══════════════════════════════════════════════════════════════════════════
    with tab_track:
        st.markdown("### Structured Activity & RAG Tracking")
        st.caption(
            "Complete session audit trail: every indexed source, every question & citation, "
            "evaluation scores, latency metrics, and chronological system events."
        )

        q_log = st.session_state.query_log
        ev_hist = st.session_state.eval_history
        act_log = st.session_state.activity_log

        tk1, tk2, tk3, tk4, tk5 = st.columns(5)
        tk1.metric("Sources Tracked", len(kb.sources))
        tk2.metric("Queries Asked", len(q_log))
        tk3.metric("Evaluations Run", len(ev_hist))
        avg_lat = (sum(r["Total ms"] for r in q_log) / len(q_log)) if q_log else 0.0
        tk4.metric("Avg Latency", f"{avg_lat:.0f} ms" if q_log else "—")
        avg_ov = (sum(e.overall_score for e in ev_hist) / len(ev_hist) * 100) if ev_hist else 0.0
        tk5.metric("Avg Eval Score", f"{avg_ov:.1f}%" if ev_hist else "—")

        st.divider()
        st.markdown("#### 1. Indexed Sources Registry")
        if kb.sources:
            src_track_df = pd.DataFrame(
                [
                    {
                        "Type": "🌐 Web" if r.source_type == "web" else "📄 PDF",
                        "Title": r.title,
                        "Source": r.source,
                        "Pages": r.pages if r.pages is not None else "—",
                        "Chunks": r.chunks,
                        "Chars": f"{r.chars:,}",
                        "Indexed At": r.added_at,
                    }
                    for r in kb.sources.values()
                ]
            )
            st.dataframe(src_track_df, use_container_width=True, hide_index=True)
        else:
            st.info("No sources currently indexed.")

        st.markdown("#### 2. Query & Citation History")
        if q_log:
            q_df = pd.DataFrame(q_log)
            st.dataframe(q_df, use_container_width=True, hide_index=True)
            qd1, qd2 = st.columns(2)
            qd1.download_button(
                "⬇️ Export Query Log (CSV)",
                data=q_df.to_csv(index=False).encode("utf-8"),
                file_name="rag_query_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
            qd2.download_button(
                "⬇️ Export Query Log (JSON)",
                data=json.dumps(q_log, indent=2).encode("utf-8"),
                file_name="rag_query_log.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.info("No queries asked yet in this session.")

        st.markdown("#### 3. Evaluation History")
        if ev_hist:
            ev_df = pd.DataFrame([e.to_flat_dict() for e in ev_hist])
            st.dataframe(
                ev_df[
                    [
                        "question",
                        "mode",
                        "overall_pct",
                        "retrieval_pct",
                        "relevance_pct",
                        "groundedness_pct",
                        "source_hit_at_k",
                        "citations",
                        "unsupported_count",
                        "latency_ms",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "⬇️ Export Evaluation History (CSV)",
                data=ev_df.to_csv(index=False).encode("utf-8"),
                file_name="rag_evaluation_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("No evaluations run yet. Use Quick-Audit or the **RAG Evaluation** tab.")

        st.markdown("#### 4. Chronological Activity Log")
        if act_log:
            act_df = pd.DataFrame(act_log[::-1])  # newest first
            st.dataframe(act_df, use_container_width=True, hide_index=True)
            if st.button("🧹 Clear Tracking Logs"):
                st.session_state.query_log = []
                st.session_state.eval_history = []
                st.session_state.activity_log = []
                st.rerun()
        else:
            st.info("No events recorded yet.")


if __name__ == "__main__":
    main()

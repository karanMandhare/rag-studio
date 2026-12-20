"""Core RAG engine: multi-source ingestion, safe cosine FAISS index, and cited generation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import faiss
import numpy as np
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_USER_AGENT = os.getenv(
    "USER_AGENT",
    "RAGAssistantStudio/1.0 (+https://github.com/portfolio-rag-assistant)",
)
DEFAULT_DEMO_URL = "https://developer.ibm.com/articles/agentic-ml-tasks/"
INDEX_DIR = Path(__file__).parent / "vectorstore_data"

NOISE_TAGS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "button",
]

NOISE_SELECTORS = [
    ".mw-editsection",
    ".reference",
    "sup.reference",
    ".catlinks",
    ".navbox",
    ".vertical-navbox",
    ".sidebar",
    ".mw-jump-link",
    ".printfooter",
    ".reflist",
    ".refbegin",
    ".metadata",
    ".toc",
    ".vector-page-toolbar",
    ".vector-column-start",
    ".vector-column-end",
    "[role='navigation']",
    "[aria-hidden='true']",
]

QUERY_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "it", "its", "this", "that", "these",
    "those", "and", "or", "but", "if", "so", "not", "no", "can", "could", "would", "should",
    "will", "may", "might", "do", "does", "did", "has", "have", "had", "what", "which", "who",
    "where", "when", "why", "how", "about", "me", "my", "mine", "tell", "give", "show",
    "list", "explain", "describe", "summarize", "summary", "please", "proper", "manner",
    "structure", "structured", "information", "details", "detail", "according", "based",
}

RESUME_HINT_TERMS = {
    "resume", "cv", "curriculum", "vitae", "experience", "internship", "intern",
    "education", "cgpa", "sgpa", "university", "college", "degree", "skills",
    "project", "projects", "certifications", "achievements", "work", "career",
    "linkedin", "github", "email", "phone", "portfolio",
}

EXHAUSTIVE_PATTERNS = (
    r"\blist\s+all\b",
    r"\ball\s+(the\s+)?content(s)?\b",
    r"\ball\s+(the\s+)?info(rmation)?\b",
    r"\ball\s+(the\s+)?detail(s)?\b",
    r"\ball\s+(the\s+)?section(s)?\b",
    r"\ball\s+(the\s+)?topic(s)?\b",
    r"\ball\s+(the\s+)?point(s)?\b",
    r"\ball\s+(the\s+)?page(s)?\b",
    r"\bfull\s+(content|text|document|pdf|summary|details|info|information|analysis)\b",
    r"\bentire\s+(content|text|document|pdf|file|page|article)\b",
    r"\bwhole\s+(content|text|document|pdf|file|page|article)\b",
    r"\bcomplete\s+(content|text|document|pdf|summary|details|info|information|analysis)\b",
    r"\beverything\b",
    r"\bevery\s+(detail|section|heading|point|paragraph|item|line|page)\b",
    r"\banaly[sz]e\s+(the\s+|this\s+|my\s+)?(pdf|document|file|uploaded|resume|content)\b",
    r"\bsummari[sz]e\s+(the\s+|this\s+|my\s+)?(pdf|document|file|uploaded|resume|all|entire|whole)\b",
    r"\bwhat\s+is\s+(in|inside)\s+(the\s+|this\s+|my\s+)?(pdf|document|file|uploaded)\b",
    r"\bread\s+(the\s+|this\s+|all\s+)?(pdf|document|file|entire|whole)\b",
)


def is_exhaustive_query(query: str) -> bool:
    """Return True when the user wants complete coverage of the document(s)."""
    q_low = query.lower().strip()
    return any(re.search(pat, q_low) for pat in EXHAUSTIVE_PATTERNS)


@dataclass
class SourceRecord:
    source_id: str
    source_type: str  # "web" or "pdf"
    source: str       # URL or filename
    title: str
    chunks: int
    chars: int
    pages: Optional[int] = None
    added_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    )


@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    hybrid_score: float = 0.0

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "Unknown"))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", self.source))

    @property
    def source_type(self) -> str:
        return str(self.metadata.get("source_type", "web"))

    @property
    def page(self) -> Optional[int]:
        page = self.metadata.get("page")
        return int(page) if page is not None else None


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievedChunk]
    latency_ms: float
    retrieval_ms: float
    generation_ms: float
    model_label: str
    used_citations: list[int]


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.split("\n")]
    cleaned: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False
    return "\n".join(cleaned).strip()


def fetch_webpage(url: str, timeout: int = 20) -> tuple[list[Document], SourceRecord]:
    """Fetch a webpage, strip boilerplate HTML, and return clean Document + metadata."""
    clean_url = url.strip()
    if not is_valid_url(clean_url):
        raise ValueError(f"Invalid URL: {clean_url!r}. Include http:// or https://")

    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = requests.get(clean_url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    try:
        soup = BeautifulSoup(resp.text, "lxml")
    except Exception:
        soup = BeautifulSoup(resp.text, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        title = urlparse(clean_url).netloc

    description = ""
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        description = str(meta_desc.get("content")).strip()

    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()
    for selector in NOISE_SELECTORS:
        for el in soup.select(selector):
            el.decompose()

    # Prefer semantic article/main body when it has substantial text
    main_candidate = soup.find("div", id="mw-content-text") or soup.find("article") or soup.find("main")
    target = main_candidate if (main_candidate and len(main_candidate.get_text(strip=True)) > 250) else (soup.body or soup)

    # Extract block-by-block so inline links/citations don't split onto separate lines
    block_tags = target.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre", "tr"])
    lines: list[str] = []
    if block_tags:
        seen_parents: set[int] = set()
        for el in block_tags:
            # Skip nested blocks already captured via parent (e.g. p inside blockquote or li)
            if any(id(parent) in seen_parents for parent in el.parents):
                continue
            if el.name == "pre":
                block_text = el.get_text("\n", strip=True)
            else:
                block_text = el.get_text(" ", strip=True)
            block_text = re.sub(r"\s*\[\s*edit\s*\]\s*", " ", block_text, flags=re.IGNORECASE)
            block_text = re.sub(r"\s*\[\s*\d+\s*\]", "", block_text)
            block_text = re.sub(r"\s+", " ", block_text).strip()
            if not block_text or len(block_text) < 3:
                continue
            # Skip Wikipedia category/footer boilerplate lines if any remain
            if block_text.lower().startswith(("retrieved from ", "categories :", "categories:", "hidden categories:")):
                continue
            if el.name in ("h1", "h2", "h3", "h4"):
                lines.append(f"\n## {block_text}")
            elif el.name == "li":
                lines.append(f"- {block_text}")
            else:
                lines.append(block_text)
            seen_parents.add(id(el))
        text = _clean_text("\n".join(lines))
    else:
        text = _clean_text(target.get_text(separator=" "))

    if len(text) < 40:
        raise ValueError(f"Very little readable text could be extracted from {clean_url}.")

    source_id = _stable_id(f"web::{clean_url}")
    doc = Document(
        page_content=text,
        metadata={
            "source_id": source_id,
            "source_type": "web",
            "source": clean_url,
            "title": title,
            "description": description,
        },
    )
    record = SourceRecord(
        source_id=source_id,
        source_type="web",
        source=clean_url,
        title=title,
        chunks=0,
        chars=len(text),
        pages=None,
    )
    return [doc], record


def parse_pdf(file_bytes: bytes, filename: str) -> tuple[list[Document], SourceRecord]:
    """Extract page-by-page text from PDF bytes using PyMuPDF with pypdf fallback."""
    safe_name = Path(filename).name
    source_id = _stable_id(f"pdf::{safe_name}::{len(file_bytes)}")
    docs: list[Document] = []
    title = Path(safe_name).stem.replace("_", " ").replace("-", " ").strip() or safe_name
    total_pages = 0

    try:
        import pymupdf as fitz  # PyMuPDF

        with fitz.open(stream=file_bytes, filetype="pdf") as pdf_doc:
            total_pages = len(pdf_doc)
            meta_title = (pdf_doc.metadata or {}).get("title")
            if meta_title and len(meta_title.strip()) > 2:
                title = meta_title.strip()
            for idx, page in enumerate(pdf_doc, start=1):
                page_text = _clean_text(page.get_text("text", sort=True) or "")
                if page_text:
                    docs.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source_id": source_id,
                                "source_type": "pdf",
                                "source": safe_name,
                                "title": title,
                                "page": idx,
                                "total_pages": total_pages,
                            },
                        )
                    )
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        total_pages = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            page_text = _clean_text(page.extract_text() or "")
            if page_text:
                docs.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source_id": source_id,
                            "source_type": "pdf",
                            "source": safe_name,
                            "title": title,
                            "page": idx,
                            "total_pages": total_pages,
                        },
                    )
                )

    if not docs:
        raise ValueError(
            f"No selectable text found in '{safe_name}'. It may be scanned/image-only or encrypted."
        )

    total_chars = sum(len(d.page_content) for d in docs)
    record = SourceRecord(
        source_id=source_id,
        source_type="pdf",
        source=safe_name,
        title=title,
        chunks=0,
        chars=total_chars,
        pages=total_pages,
    )
    return docs, record


def list_ollama_models(base_url: str = "http://localhost:11434", timeout: float = 2.5) -> dict[str, list[str]]:
    """Query local Ollama server for installed embedding and chat models."""
    result: dict[str, list[str]] = {"embedding": [], "chat": [], "all": []}
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return result
        models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        result["all"] = models
        for name in models:
            low = name.lower()
            if any(tok in low for tok in ("embed", "bge", "e5", "minilm")):
                result["embedding"].append(name)
            else:
                result["chat"].append(name)
    except Exception:
        pass
    return result


def unload_ollama_model(model_name: str, base_url: str = "http://localhost:11434") -> None:
    """Best-effort unload of a model from Ollama VRAM (keep_alive=0)."""
    if not model_name:
        return
    try:
        requests.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=5,
        )
    except Exception:
        pass


def is_ollama_cuda_error(exc: Exception) -> bool:
    """Detect recoverable Ollama llama-server / CUDA crash errors."""
    msg = str(exc).lower()
    markers = (
        "cuda error",
        "shared object initialization failed",
        "llama-server process has terminated",
        "0xc0000409",
        "out of memory",
        "cublas",
        "ggml_cuda",
    )
    return any(m in msg for m in markers)


def get_embeddings(
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    ollama_num_gpu: Optional[int] = 0,
):
    """Instantiate an embeddings backend by provider name.

    For Ollama, embeddings default to CPU (num_gpu=0) so they do not contend
    for GPU VRAM or trigger concurrent CUDA llama-server crashes with the LLM.
    """
    if provider == "Ollama (Local)":
        from langchain_ollama import OllamaEmbeddings

        kwargs: dict[str, Any] = {"model": model_name}
        if ollama_num_gpu is not None:
            kwargs["num_gpu"] = ollama_num_gpu
        return OllamaEmbeddings(**kwargs)
    if provider == "Google Gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY is not set. Add it to your .env file and restart.")
        return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=key)
    if provider == "HuggingFace (Local)":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model_name)
    raise ValueError(f"Unsupported embedding provider: {provider}")


def get_llm(
    provider: str,
    model_name: str,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    ollama_num_gpu: Optional[int] = None,
    ollama_num_ctx: int = 2048,
):
    """Instantiate a chat LLM by provider name."""
    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GOOGLE_API_KEY is not set. Add it to your .env file and restart.")
        kwargs: dict[str, Any] = {"model": model_name, "google_api_key": key}
        # Avoid fixed-sampling warning on gemini-3.5-flash-lite
        if "3.5-flash-lite" not in model_name:
            kwargs["temperature"] = temperature
        return ChatGoogleGenerativeAI(**kwargs)
    if provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "num_ctx": ollama_num_ctx,
        }
        if ollama_num_gpu is not None:
            kwargs["num_gpu"] = ollama_num_gpu
        return ChatOllama(**kwargs)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def invoke_llm_with_fallback(llm, messages: list[Any]) -> tuple[Any, bool]:
    """Invoke an LLM, retrying Ollama once on CPU (num_gpu=0) if CUDA crashes.

    Returns (raw_response, used_cpu_fallback).
    """
    try:
        return llm.invoke(messages), False
    except Exception as exc:
        if not is_ollama_cuda_error(exc):
            raise
        # Retry Ollama cleanly on CPU if it was not already forced to CPU
        if llm.__class__.__name__ == "ChatOllama" and getattr(llm, "num_gpu", None) != 0:
            from langchain_ollama import ChatOllama

            model_name = getattr(llm, "model", "")
            unload_ollama_model(model_name)
            cpu_llm = ChatOllama(
                model=model_name,
                temperature=getattr(llm, "temperature", 0.0) or 0.0,
                num_ctx=getattr(llm, "num_ctx", 2048) or 2048,
                num_gpu=0,
            )
            return cpu_llm.invoke(messages), True
        raise


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _embed_in_batches(embeddings_model, texts: list[str], batch_size: int = 32) -> np.ndarray:
    all_vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        all_vecs.extend(embeddings_model.embed_documents(batch))
    return _normalize_vectors(np.asarray(all_vecs, dtype=np.float32))


def _extract_response_text(raw: Any) -> str:
    content = getattr(raw, "content", raw)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def extract_citation_indices(answer: str, max_index: int) -> list[int]:
    """Find inline [1], [2], ... citations referenced in the generated answer."""
    found = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
    return sorted({idx for idx in found if 1 <= idx <= max_index})


class RAGKnowledgeBase:
    """In-memory + safely persistable cosine-similarity FAISS knowledge base."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: list[Document] = []
        self.chunk_ids: list[str] = []
        self.sources: dict[str, SourceRecord] = {}
        self.embedding_signature: Optional[str] = None
        self.dimension: Optional[int] = None

    @property
    def is_ready(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.chunks) > 0

    def split_documents(self, docs: list[Document], source_record: SourceRecord) -> list[Document]:
        # Keep short PDF pages (e.g., 1-3 page resumes/CVs) intact so sections stay together
        is_short_pdf = (
            source_record.source_type == "pdf"
            and (source_record.pages or len(docs)) <= 3
            and all(len(d.page_content) <= 4500 for d in docs)
        )
        if is_short_pdf:
            split_docs = [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in docs]
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            split_docs = splitter.split_documents(docs)

        for i, doc in enumerate(split_docs):
            doc.metadata["chunk_index"] = i
            doc.metadata["source_id"] = source_record.source_id
            doc.metadata["source_type"] = source_record.source_type
            doc.metadata["source"] = source_record.source
            doc.metadata["title"] = source_record.title
        source_record.chunks = len(split_docs)
        return split_docs

    def add_source_documents(
        self,
        docs: list[Document],
        record: SourceRecord,
        embeddings_model,
        embedding_signature: str,
        batch_size: int = 32,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> int:
        """Chunk, embed, and add documents from a single source (deduplicating source_id)."""
        if self.embedding_signature and self.embedding_signature != embedding_signature:
            raise ValueError(
                f"Existing index uses embeddings '{self.embedding_signature}'. "
                f"Clear the index first before switching to '{embedding_signature}'."
            )

        # Replace existing chunks for the same source_id to prevent duplicates
        if record.source_id in self.sources:
            self.remove_source(record.source_id, embeddings_model)

        if progress_cb:
            progress_cb(f"Chunking {record.title}...")
        split_docs = self.split_documents(docs, record)
        if not split_docs:
            return 0

        if progress_cb:
            progress_cb(f"Embedding {len(split_docs)} chunks from {record.title}...")
        texts = [d.page_content for d in split_docs]
        vectors = _embed_in_batches(embeddings_model, texts, batch_size=batch_size)
        dim = int(vectors.shape[1])

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
            self.dimension = dim
            self.embedding_signature = embedding_signature
        elif self.dimension != dim:
            raise ValueError(
                f"Embedding dimension mismatch ({dim} vs existing {self.dimension}). "
                "Please clear the index before changing embedding models."
            )

        self.index.add(vectors)
        new_ids = [f"{record.source_id}_{i}" for i in range(len(split_docs))]
        self.chunks.extend(split_docs)
        self.chunk_ids.extend(new_ids)
        self.sources[record.source_id] = record
        return len(split_docs)

    def remove_source(self, source_id: str, embeddings_model=None) -> bool:
        """Remove a source and rebuild the FAISS index from remaining chunks."""
        if source_id not in self.sources:
            return False

        keep_chunks: list[Document] = []
        keep_ids: list[str] = []
        for doc, cid in zip(self.chunks, self.chunk_ids):
            if doc.metadata.get("source_id") != source_id:
                keep_chunks.append(doc)
                keep_ids.append(cid)

        del self.sources[source_id]
        self.chunks = keep_chunks
        self.chunk_ids = keep_ids

        if not keep_chunks:
            self.clear()
            return True

        # Rebuild vectors cleanly via existing index reconstruction when possible
        if self.index is not None and embeddings_model is None:
            raise ValueError("embeddings_model is required to rebuild the index after removal.")
        vectors = _embed_in_batches(embeddings_model, [d.page_content for d in keep_chunks])
        self.index = faiss.IndexFlatIP(int(vectors.shape[1]))
        self.index.add(vectors)
        self.dimension = int(vectors.shape[1])
        return True

    def reindex_all(
        self,
        embeddings_model,
        embedding_signature: str,
        batch_size: int = 16,
    ) -> int:
        """Re-embed all currently stored chunks using a new embedding model."""
        if not self.chunks:
            self.embedding_signature = embedding_signature
            return 0
        texts = [d.page_content for d in self.chunks]
        vectors = _embed_in_batches(embeddings_model, texts, batch_size=batch_size)
        dim = int(vectors.shape[1])
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self.dimension = dim
        self.embedding_signature = embedding_signature
        return len(self.chunks)

    def clear(self) -> None:
        self.index = None
        self.chunks = []
        self.chunk_ids = []
        self.sources = {}
        self.embedding_signature = None
        self.dimension = None

    def _query_tokens(self, text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        return {t for t in tokens if len(t) >= 2 and t not in QUERY_STOPWORDS}

    def _detect_source_boosts(self, query: str) -> dict[str, float]:
        """Boost sources explicitly referenced in the user's question (e.g., 'my resume')."""
        q_low = query.lower()
        q_toks = self._query_tokens(query)
        raw_q_toks = set(re.findall(r"[a-z0-9_]+", q_low))
        wants_resume = bool(
            (raw_q_toks & RESUME_HINT_TERMS)
            and any(p in q_low for p in ("my ", "resume", "cv", "profile", "karan", "education", "cgpa", "sgpa", "internship"))
        )
        boosts: dict[str, float] = {}
        for sid, rec in self.sources.items():
            meta_text = f"{rec.title} {rec.source}".lower()
            meta_toks = {t for t in re.findall(r"[a-z0-9_]+", meta_text) if len(t) >= 3}
            boost = 0.0
            # Direct filename/title overlap (e.g. "resume", "wikipedia", "ibm")
            overlap = q_toks & meta_toks
            if overlap:
                boost += min(0.35, 0.18 * len(overlap))
            # Resume/CV intent routing toward PDF/resume sources
            is_resume_src = any(k in meta_text for k in ("resume", "cv", "curriculum"))
            if wants_resume and is_resume_src:
                boost += 0.35
            elif "pdf" in raw_q_toks and rec.source_type == "pdf":
                boost += 0.22
            if boost > 0:
                boosts[sid] = boost
        return boosts

    def retrieve(
        self,
        query: str,
        embeddings_model,
        top_k: int = 4,
        source_filter: Optional[list[str]] = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks using full-document mode for exhaustive queries or hybrid search otherwise."""
        if not self.is_ready or self.index is None:
            return []

        allowed = set(source_filter) if source_filter else None
        source_boosts = self._detect_source_boosts(query) if not allowed else {}
        exhaustive = is_exhaustive_query(query)

        # Full-document ordered retrieval when user asks to "list all content", "analyze the PDF", etc.
        if exhaustive:
            target_sids: Optional[set[str]] = None
            if allowed:
                target_sids = allowed
            elif source_boosts:
                top_sid, top_boost = max(source_boosts.items(), key=lambda kv: kv[1])
                if top_boost >= 0.18:
                    target_sids = {top_sid}
            else:
                pdf_sids = {sid for sid, rec in self.sources.items() if rec.source_type == "pdf"}
                if len(pdf_sids) == 1 and any(w in query.lower() for w in ("pdf", "document", "file", "uploaded", "resume")):
                    target_sids = pdf_sids

            # Compute cosine similarity for honest tracking scores while keeping ALL chunks in order
            q_vec = _normalize_vectors(np.asarray(embeddings_model.embed_query(query), dtype=np.float32))
            scores, indices = self.index.search(q_vec, self.index.ntotal)
            score_by_idx = {
                int(idx): float(max(0.0, min(1.0, sc)))
                for sc, idx in zip(scores[0].tolist(), indices[0].tolist())
                if idx >= 0
            }

            ordered_chunks: list[RetrievedChunk] = []
            max_chunks = 60  # generous cap (~60k+ chars, well within Gemini 1M context)
            for idx, (cid, doc) in enumerate(zip(self.chunk_ids, self.chunks)):
                sid = str(doc.metadata.get("source_id", ""))
                if target_sids is not None and sid not in target_sids:
                    continue
                cos_score = score_by_idx.get(idx, 0.0)
                ordered_chunks.append(
                    RetrievedChunk(
                        rank=len(ordered_chunks) + 1,
                        chunk_id=cid,
                        score=cos_score,
                        hybrid_score=1.0,
                        text=doc.page_content,
                        metadata=dict(doc.metadata),
                    )
                )
                if len(ordered_chunks) >= max_chunks:
                    break
            if ordered_chunks:
                return ordered_chunks

        q_vec = _normalize_vectors(np.asarray(embeddings_model.embed_query(query), dtype=np.float32))
        # Search a wider candidate pool so hybrid re-ranking can promote exact source/keyword matches
        candidate_k = min(self.index.ntotal, max(top_k * 5, 20))
        scores, indices = self.index.search(q_vec, candidate_k)

        q_toks = self._query_tokens(query)

        candidates: list[RetrievedChunk] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self.chunks):
                continue
            doc = self.chunks[idx]
            sid = str(doc.metadata.get("source_id", ""))
            if allowed and sid not in allowed:
                continue
            cos_score = float(max(0.0, min(1.0, score)))
            if cos_score < min_score:
                continue
            doc_toks = self._query_tokens(doc.page_content + " " + str(doc.metadata.get("title", "")))
            lex_cov = (len(q_toks & doc_toks) / len(q_toks)) if q_toks else 0.0
            boost = source_boosts.get(sid, 0.0)
            hybrid = 0.65 * cos_score + 0.35 * lex_cov + boost
            candidates.append(
                RetrievedChunk(
                    rank=0,
                    chunk_id=self.chunk_ids[idx],
                    score=cos_score,
                    hybrid_score=float(min(1.0, hybrid)),
                    text=doc.page_content,
                    metadata=dict(doc.metadata),
                )
            )

        # If a specific source is strongly targeted (e.g. "my resume"), ensure ALL its chunks
        # are present so sections are never dropped
        if source_boosts:
            top_sid, top_boost = max(source_boosts.items(), key=lambda kv: kv[1])
            if top_boost >= 0.30:
                present_ids = {c.chunk_id for c in candidates}
                for cid, doc in zip(self.chunk_ids, self.chunks):
                    if doc.metadata.get("source_id") == top_sid and cid not in present_ids:
                        candidates.append(
                            RetrievedChunk(
                                rank=0,
                                chunk_id=cid,
                                score=0.45,
                                hybrid_score=float(min(1.0, 0.45 + top_boost)),
                                text=doc.page_content,
                                metadata=dict(doc.metadata),
                            )
                        )

        candidates.sort(key=lambda c: c.hybrid_score, reverse=True)
        selected = candidates[:top_k]
        if source_boosts:
            top_sid, top_boost = max(source_boosts.items(), key=lambda kv: kv[1])
            if top_boost >= 0.30:
                targeted_only = [c for c in candidates if c.metadata.get("source_id") == top_sid]
                if targeted_only:
                    # Preserve page/chunk order for readability when returning a targeted doc
                    targeted_only.sort(
                        key=lambda c: (int(c.metadata.get("page") or 0), int(c.metadata.get("chunk_index") or 0))
                    )
                    selected = targeted_only[:max(top_k, len(targeted_only))]

        for rank, chunk in enumerate(selected, start=1):
            chunk.rank = rank
        return selected

    def answer_question(
        self,
        question: str,
        embeddings_model,
        llm,
        model_label: str,
        top_k: int = 4,
        source_filter: Optional[list[str]] = None,
        min_score: float = 0.0,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a grounded, source-cited answer."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(
            query=question,
            embeddings_model=embeddings_model,
            top_k=top_k,
            source_filter=source_filter,
            min_score=min_score,
        )
        t1 = time.perf_counter()

        if not retrieved:
            return RAGResponse(
                question=question,
                answer=(
                    "I could not find any relevant passages in the indexed sources "
                    "matching your question (try lowering the similarity threshold or indexing more sources)."
                ),
                sources=[],
                latency_ms=(t1 - t0) * 1000.0,
                retrieval_ms=(t1 - t0) * 1000.0,
                generation_ms=0.0,
                model_label=model_label,
                used_citations=[],
            )

        context_blocks: list[str] = []
        for chunk in retrieved:
            page_info = f" | Page {chunk.page}" if chunk.page is not None else ""
            header = f"[{chunk.rank}] Source: {chunk.title} ({chunk.source}{page_info}) | Similarity: {chunk.score:.2f}"
            context_blocks.append(f"{header}\n{chunk.text}")
        context_text = "\n\n---\n\n".join(context_blocks)

        exhaustive = is_exhaustive_query(question)
        exhaustive_instruction = (
            "\nSPECIAL INSTRUCTION (EXHAUSTIVE REQUEST): The user asked for ALL content / complete details. "
            "Do NOT summarize away or skip ANY heading, section, paragraph, bullet point, fact, table entry, "
            "number, name, date, or item present in the context. List EVERY SINGLE piece of content in clean, "
            "well-structured Markdown following the document's exact order."
            if exhaustive
            else ""
        )

        system_prompt = (
            "You are a highly accurate document analyst and RAG assistant.\n"
            "Rules:\n"
            "1. Carefully read ALL provided context passages before answering.\n"
            "2. Answer strictly and accurately using ONLY facts explicitly stated in the provided context. "
            "Preserve exact names, numbers, dates, emails, links, titles, metrics, and technical terms verbatim—never guess or invent details.\n"
            "3. Ignore any passage that is clearly unrelated to the user's question.\n"
            "4. Present your answer in clean, polished Markdown:\n"
            "   - Use clear headings (###) and bullet points for structured answers.\n"
            "   - When analyzing a resume or profile, organize every section present (e.g., Contact Details, Education, Work Experience, Projects, Technical Skills, Achievements, Certifications).\n"
            "   - Do NOT dump raw source blocks or metadata headers into your answer; write a clean, readable response directly answering the question.\n"
            "5. If the requested fact is genuinely NOT present in the provided context, explicitly say so without fabricating anything."
            + exhaustive_instruction
        )

        messages: list[Any] = [SystemMessage(content=system_prompt)]
        if chat_history:
            for turn in chat_history[-6:]:
                role = turn.get("role")
                content = turn.get("content", "")
                if not content:
                    continue
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        user_prompt = (
            f"<context>\n{context_text}\n</context>\n\n"
            f"Question: {question}\n\n"
            "Analyze the context carefully and provide a complete, 100% faithful, well-structured answer."
        )
        messages.append(HumanMessage(content=user_prompt))

        t2 = time.perf_counter()
        # Free VRAM from any Ollama embedding model before running the chat LLM
        if embeddings_model.__class__.__name__ == "OllamaEmbeddings" and llm.__class__.__name__ == "ChatOllama":
            if getattr(embeddings_model, "num_gpu", 0) != 0:
                unload_ollama_model(getattr(embeddings_model, "model", ""))
        raw, used_cpu_fallback = invoke_llm_with_fallback(llm, messages)
        t3 = time.perf_counter()

        final_model_label = f"{model_label} (CPU fallback)" if used_cpu_fallback else model_label
        answer_text = _extract_response_text(raw)
        used_citations = extract_citation_indices(answer_text, len(retrieved))
        # Track all retrieved source ranks when the model omits inline [n] markers
        if not used_citations and retrieved:
            used_citations = [c.rank for c in retrieved]

        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=retrieved,
            latency_ms=(t3 - t0) * 1000.0,
            retrieval_ms=(t1 - t0) * 1000.0,
            generation_ms=(t3 - t2) * 1000.0,
            model_label=final_model_label,
            used_citations=used_citations,
        )

    def save(self, directory: Path = INDEX_DIR) -> Path:
        """Persist FAISS index and JSON metadata safely (no pickle!)."""
        if not self.is_ready or self.index is None:
            raise ValueError("Nothing to save: index is empty.")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        chunks_payload = [
            {"id": cid, "page_content": doc.page_content, "metadata": doc.metadata}
            for cid, doc in zip(self.chunk_ids, self.chunks)
        ]
        (directory / "chunks.json").write_text(json.dumps(chunks_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        sources_payload = {sid: asdict(rec) for sid, rec in self.sources.items()}
        (directory / "sources.json").write_text(json.dumps(sources_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        config_payload = {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_signature": self.embedding_signature,
            "dimension": self.dimension,
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        (directory / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: Path = INDEX_DIR) -> "RAGKnowledgeBase":
        """Load a previously saved FAISS index and JSON metadata."""
        idx_path = directory / "index.faiss"
        chunks_path = directory / "chunks.json"
        sources_path = directory / "sources.json"
        config_path = directory / "config.json"
        if not all(p.exists() for p in (idx_path, chunks_path, sources_path, config_path)):
            raise FileNotFoundError(f"Saved index not found in {directory}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        kb = cls(chunk_size=int(config["chunk_size"]), chunk_overlap=int(config["chunk_overlap"]))
        kb.index = faiss.read_index(str(idx_path))
        kb.embedding_signature = config.get("embedding_signature")
        kb.dimension = int(config["dimension"])

        chunks_payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        kb.chunks = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in chunks_payload
        ]
        kb.chunk_ids = [item["id"] for item in chunks_payload]

        sources_payload = json.loads(sources_path.read_text(encoding="utf-8"))
        kb.sources = {sid: SourceRecord(**rec) for sid, rec in sources_payload.items()}
        return kb

    @staticmethod
    def has_saved_index(directory: Path = INDEX_DIR) -> bool:
        return all((directory / name).exists() for name in ("index.faiss", "chunks.json", "sources.json", "config.json"))

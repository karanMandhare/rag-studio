# RAG Studio Architecture Reference

This document describes the **actual implementation** inspected in `karanMandhare/rag-studio` (`app.py`, `rag_engine.py`, `evaluator.py`, `requirements.txt`, and `.env.example`).

---

## High-Level Architecture

```mermaid
flowchart LR
    Web["Web URLs (http/https)"] --> Fetch["fetch_webpage() (requests + BS4 + lxml)"]
    PDF["PDF Uploads (.pdf)"] --> Parse["parse_pdf() (PyMuPDF / pypdf fallback)"]
    Fetch --> Split["split_documents() (Short-PDF intact or RecursiveCharacterTextSplitter)"]
    Parse --> Split
    Split --> Embed["get_embeddings() (Ollama CPU / Gemini / HuggingFace)"]
    Embed --> Normalize["L2 Normalize + Batch Embed"]
    Normalize --> FAISS["FAISS IndexFlatIP (cosine similarity)"]
    FAISS <--> Persist["vectorstore_data/ (index.faiss + JSON, no pickle)"]

    Q["User Question + Scope"] --> Retrieve["RAGKnowledgeBase.retrieve()"]
    FAISS --> Retrieve
    Retrieve --> Mode{"Exhaustive query?"}
    Mode -- "Yes (regex match)" --> FullDoc["Ordered chunks (up to 60)"]
    Mode -- "No" --> Hybrid["Hybrid: 0.65 cos + 0.35 lex + source boost"]
    FullDoc --> Prompt["Grounded System Prompt + last 6 history msgs"]
    Hybrid --> Prompt
    Prompt --> LLM["invoke_llm_with_fallback() (Gemini / ChatOllama)"]
    LLM --> UI["Streamlit UI (app.py — 4 tabs)"]

    Retrieve --> Eval["evaluator.py (Fast / LLM-as-a-Judge)"]
    LLM --> Eval
    UI --> Track["Session Activity & Tracking Logs"]
    Eval --> Track
```

---

## Module Breakdown

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit web application (`main()`), sidebar configuration, 4 tabs (`Ask & Sources`, `Knowledge Base`, `RAG Evaluation`, `Activity & Tracking`), Plotly charts, CSV/JSON downloads, session-state logging. |
| `rag_engine.py` | Web scraping (`fetch_webpage`), PDF parsing (`parse_pdf`), Ollama discovery/unload helpers, embedding/LLM factories (`get_embeddings`, `get_llm`), CUDA-to-CPU retry (`invoke_llm_with_fallback`), `RAGKnowledgeBase` (chunking, FAISS index, hybrid & exhaustive retrieval, grounded generation, safe persistence). |
| `evaluator.py` | Single-query evaluation (`evaluate_rag_response`), sentence-level grounding audit, TF-IDF and embedding similarity metrics, optional LLM-as-a-Judge (`_run_llm_judge`), and automated benchmark generation (`generate_eval_questions`). |
| `simpleapp.ipynb` | Original single-URL notebook prototype preserved for reference (not imported by `app.py`). |
| `requirements.txt` | Python package requirements (20 packages). Note: `langchain-community` is listed in `requirements.txt` though not directly imported by `app.py`, `rag_engine.py`, or `evaluator.py`. |
| `.env.example` | Blank template listing `GOOGLE_API_KEY`, `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, `LANGCHAIN_PROJECT`, and `USER_AGENT`. |

---

## 1. Document Ingestion

### Website Scraping (`rag_engine.py::fetch_webpage`)
- Validates URL scheme (`http` or `https`) and non-empty netloc via `is_valid_url()`.
- Fetches static HTML using `requests.get(clean_url, headers=headers, timeout=20)` with `USER_AGENT` from environment (defaults to `RAGAssistantStudio/1.0 (+https://github.com/portfolio-rag-assistant)`).
- Parses HTML with `BeautifulSoup(..., "lxml")`, falling back to `"html.parser"`.
- Strips boilerplate tags (`script`, `style`, `noscript`, `svg`, `iframe`, `nav`, `footer`, `header`, `aside`, `form`, `button`) and CSS selectors (`.mw-editsection`, `.reference`, `sup.reference`, `.catlinks`, `.navbox`, `.vertical-navbox`, `.sidebar`, `.mw-jump-link`, `.printfooter`, `.reflist`, `.refbegin`, `.metadata`, `.toc`, `.vector-page-toolbar`, `.vector-column-start`, `.vector-column-end`, `[role='navigation']`, `[aria-hidden='true']`).
- Prefers semantic content containers (`div#mw-content-text`, `article`, or `main`) when they contain more than 250 characters; otherwise falls back to `soup.body` or `soup`.
- Extracts block elements (`h1`–`h4`, `p`, `li`, `blockquote`, `pre`, `tr`), removes Wikipedia `[edit]` markers and `[n]` bracket citations, skips lines starting with `retrieved from `, `categories:`, `categories :`, or `hidden categories:`, and rejects pages yielding fewer than 40 characters.
- Assigns a deterministic `source_id`: first 12 hex characters of SHA-256 of `f"web::{clean_url}"`.
- **Not implemented:** JavaScript rendering, authenticated scraping, recursive crawling, or SSRF/private-IP filtering.

### PDF Parsing (`rag_engine.py::parse_pdf`)
- Accepts uploaded `.pdf` byte streams via Streamlit's `st.file_uploader(type=["pdf"], accept_multiple_files=True)`.
- Primary parser: `pymupdf` (imported as `fitz`), reading page-by-page with `page.get_text("text", sort=True)` to preserve reading order.
- Fallback parser: `pypdf.PdfReader` using `page.extract_text()`.
- Extracts title from PDF metadata if length > 2; otherwise derives it from the filename stem.
- Records 1-based `page` and `total_pages` in metadata.
- Raises `ValueError` if no selectable text is found (scanned/image-only or encrypted PDFs).
- Assigns a deterministic `source_id`: first 12 hex characters of SHA-256 of `f"pdf::{safe_name}::{len(file_bytes)}"`.
- **Not implemented:** OCR, DOCX/TXT/CSV/Markdown knowledge-base uploads, or table-structure extraction beyond text order.

---

## 2. Text Processing & Chunking

Implemented in `RAGKnowledgeBase.split_documents()`:

- **Default parameters:** `chunk_size=1000` characters (UI slider: 300–2000, step 100), `chunk_overlap=200` characters (UI slider: 0–500, step 50, clamped to `max(0, chunk_size - 100)`).
- **Short-PDF preservation rule:** If `source_type == "pdf"`, page count `<= 3`, and every page has `len(page_content) <= 4500`, each page is kept intact as a single chunk without splitting.
- **Standard splitting:** Otherwise uses LangChain's `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", ". ", " ", ""]`.
- **Deduplication:** Re-indexing a source with the same `source_id` removes its existing chunks first and rebuilds the FAISS index from the remaining chunks.

---

## 3. Embeddings & Vector Storage

### Embedding Backends (`rag_engine.py::get_embeddings`)
- **Ollama (Local):** `OllamaEmbeddings` — defaults to `num_gpu=0` (CPU) to prevent VRAM contention or CUDA crashes with the local chat LLM. UI prioritizes `qwen3-embedding` models if installed; fallback list is `["qwen3-embedding:8b", "nomic-embed-text:latest"]`.
- **Google Gemini:** `GoogleGenerativeAIEmbeddings` with `models/text-embedding-004` (requires `GOOGLE_API_KEY`).
- **HuggingFace (Local):** `HuggingFaceEmbeddings` defaulting to `sentence-transformers/all-MiniLM-L6-v2`.

Ollama model discovery (`list_ollama_models()`) queries `GET http://localhost:11434/api/tags` (2.5 s timeout) and classifies models whose names contain `embed`, `bge`, `e5`, or `minilm` as embedding models; all others are classified as chat models.

### Vector Store (`faiss.IndexFlatIP`)
- All document and query vectors are cast to `float32` and L2-normalized (`_normalize_vectors()`), so inner product (`IndexFlatIP`) equals exact cosine similarity.
- Batch embedding uses `batch_size=32` during ingestion/removal and `batch_size=16` during `reindex_all()`.
- Enforces an `embedding_signature` (`f"{emb_provider}::{emb_model}"`) and matching vector dimension (`self.dimension`). Mixing different embedding models raises `ValueError`; users must click **Re-Index Sources** or clear the index.
- Removing one source when other sources remain rebuilds the FAISS index by **re-embedding** the remaining chunks.

### Persistence (`save()` / `load()`)
Stored inside `vectorstore_data/` (sibling to `rag_engine.py`, gitignored) using **no pickle**:
- `index.faiss` — binary FAISS index
- `chunks.json` — plaintext chunk IDs, text (`page_content`), and metadata
- `sources.json` — serialized `SourceRecord` dictionary
- `config.json` — `chunk_size`, `chunk_overlap`, `embedding_signature`, `dimension`, and `saved_at` UTC timestamp

---

## 4. Retrieval (`RAGKnowledgeBase.retrieve`)

Retrieval supports two modes:

### Mode A: Exhaustive Full-Document Retrieval
Triggered when `is_exhaustive_query(query)` matches any regex in `EXHAUSTIVE_PATTERNS` (e.g., `list all`, `all the content`, `entire document`, `complete pdf`, `everything`, `analyze the pdf`, `summarize my resume`, `what is in the pdf`, `read the document`).
- Determines `target_sids` from: explicit `source_filter` if set; else top source boost if `>= 0.18`; else the sole PDF source if the query mentions `pdf`, `document`, `file`, `uploaded`, or `resume`.
- Still computes real cosine similarity for tracking (`score`), sets `hybrid_score=1.0`, and returns up to `max_chunks = 60` chunks in original stored/page order.
- Note: `min_score` is **not** applied in exhaustive mode.

### Mode B: Hybrid Search + Document-Intent Boosting
1. Searches a candidate pool of `min(index.ntotal, max(top_k * 5, 20))` vectors.
2. Filters candidates by `source_filter` (if provided) and `cos_score >= min_score`.
3. Computes lexical keyword overlap (`lex_cov`) between non-stopword query tokens and chunk text + title.
4. When no explicit `source_filter` is provided, `_detect_source_boosts()` adds:
   - Filename/title token overlap: `min(0.35, 0.18 * len(overlap))`
   - Resume/CV intent boost: `+0.35` if resume terms appear alongside personal/resume indicators (`my `, `resume`, `cv`, `profile`, `karan`, `education`, `cgpa`, `sgpa`, `internship`) and the source title/filename contains `resume`, `cv`, or `curriculum`
   - PDF mention boost: `+0.22` when `"pdf"` appears in the query and `source_type == "pdf"`
5. Hybrid score: `min(1.0, 0.65 * cos_score + 0.35 * lex_cov + boost)`.
6. **Strong source-targeting expansion:** If a source receives `top_boost >= 0.30`, all remaining chunks from that source are appended (with a placeholder `score=0.45` if not already in the candidate pool), sorted by `(page, chunk_index)`, and returned up to `max(top_k, len(targeted_only))`.

### Filtering Note in `app.py`
- **Ask & Sources tab** uses the in-tab **Query Scope** selector (`All Indexed Sources`, `PDFs Only`, `Websites Only`, or a specific document), which overrides the sidebar `Filter Sources` multiselect.
- **RAG Evaluation tab** (custom question and batch benchmark) uses the sidebar **Filter Sources (optional)** multiselect (shown when more than 1 source is indexed).

---

## 5. Answer Generation (`RAGKnowledgeBase.answer_question`)

- If no chunks are retrieved, returns an abstention message without invoking the LLM.
- Builds numbered context blocks formatted as:
  `[rank] Source: title (source | Page N) | Similarity: 0.xx` followed by chunk text, wrapped inside `<context>...</context>`.
- Uses a strict grounding system prompt instructing the model to rely only on provided context, preserve exact names/numbers/dates/terms, present clean Markdown, and admit missing facts. Appends an exhaustive instruction when `is_exhaustive_query(question)` is `True`.
- Includes up to the **last 6 chat messages** (`chat_history[-6:]`, i.e., 3 user/assistant turns).
- Supported LLM backends (`get_llm()`):
  - **Google Gemini:** `gemini-3.5-flash-lite` (`temperature` omitted to avoid fixed-sampling warnings), `gemini-2.5-flash`, `gemini-2.5-pro`.
  - **Ollama (Local):** Dynamically listed chat models (fallback options: `gemma:7b`, `llama3.2:3b`), default `num_ctx=2048` (slider: 1024, 2048, 3072, 4096), compute modes `Auto (GPU + CPU Fallback)`, `CPU Only (Stable)` (`num_gpu=0`), and `GPU (Default)`.
- **GPU-safe fallback:** `invoke_llm_with_fallback()` detects CUDA/OOM/`0xc0000409`/`llama-server` crash messages on `ChatOllama`, calls `unload_ollama_model()`, and retries once with `num_gpu=0`.
- **Citation tracking:** Runs `extract_citation_indices()` to find `[1]`, `[2]`, etc. Note that the system prompt does not explicitly instruct the model to insert `[n]` markers; when none are found, `used_citations` falls back to all retrieved chunk ranks (`[c.rank for c in retrieved]`).
- **Chat rendering note:** `app.py` defines a `render_sources()` HTML card helper, but the active chat loop renders clean Markdown answers only and logs source references and latency metrics inside **Activity & Tracking**.

---

## 6. Evaluation (`evaluator.py`)

### Fast Mode (`Fast (Embedding + Lexical)`)
- **Retrieval Quality:** `0.45 * top1_sim + 0.30 * mean_sim + 0.25 * keyword_cov`
- **Answer Relevance:** `0.72 * qa_sem + 0.28 * qa_kw` (uses embedding cosine similarity if available; otherwise `scikit-learn` TF-IDF cosine similarity)
- **Groundedness / Faithfulness:** Splits the answer into sentences (ignoring `< 4` words and explicit abstention phrases). Scores each sentence against retrieved chunks:
  - With embeddings: `support = 0.50 * lex_score + 0.50 * sem_score`
  - Without embeddings (TF-IDF fallback): `support = 0.65 * lex_score + 0.35 * tfidf_sim`
  - Classification: `Supported` (`support >= 0.58` or `lex >= 0.70`, weight `1.0`), `Partial` (`support >= 0.38` or `lex >= 0.45`, weight `0.6`), `Unsupported` (weight `0.0`).
  - If no evaluable sentences remain (e.g., abstention), defaults to `1.0`.
- **Optional metrics:**
  - `source_hit_at_k`: case-insensitive substring check of `expected_source` against `c.source` or `c.title`.
  - `expected_answer_match`: `0.55 * sem_ref + 0.45 * token_f1`.

### Hybrid Mode (`Hybrid (LLM-as-a-Judge + Signals)`)
When **Enable LLM-as-a-Judge** is toggled on:
- Sends the question, generated answer, and up to the **first 8 retrieved chunks** (`chunks[:8]`) to the active LLM expecting strict JSON (`retrieval_quality`, `answer_relevance`, `groundedness`, `supported_claims`, `unsupported_claims`, `rationale`).
- Blends retrieval: `final_ret = 0.6 * llm_ret + 0.4 * retrieval_score_fast`; replaces relevance and groundedness with the LLM judge's scores.
- Silently falls back to Fast Mode if JSON parsing or the LLM invocation fails.

### Overall Score
`overall = 0.30 * final_ret + 0.35 * final_rel + 0.35 * final_gnd`

### Auto-Generated Benchmarks (`generate_eval_questions`)
- Evenly samples across `kb.chunks` (at least 6, up to `num_questions * 2` chunks, first 700 chars each) and asks the active LLM for a JSON array of `{question, expected_answer, expected_source}`.
- UI range: `2–10` questions (default `4`).

# RAG Studio Troubleshooting Guide

Use these safe, non-destructive diagnostics when operating `karanMandhare/rag-studio`. Never ask users to paste API keys, `.env` contents, or private documents into logs or chats.

---

## 1. Installation & Dependency Errors

| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| `ModuleNotFoundError` (e.g., `streamlit`, `faiss`, `pymupdf`, `langchain_ollama`) | Wrong Python environment or packages not installed. | Confirm active interpreter (`python --version`, `which python` / `Get-Command python`), activate the virtual environment, and run `pip install -r requirements.txt`. |
| `faiss-cpu` install failure | Unsupported Python version or missing wheel. | Confirm Python **3.10–3.12** (64-bit) and upgrade `pip` inside the virtual environment (`python -m pip install --upgrade pip`) before reinstalling. |
| `lxml` build error on Windows | Missing C build tools for a newer Python version. | Use Python 3.10–3.12 where prebuilt wheels exist; note `fetch_webpage()` falls back to Python's built-in `html.parser` if `lxml` fails at runtime. |
| `streamlit: command not found` | Scripts folder not on `PATH`. | Launch via `python -m streamlit run app.py`. |

---

## 2. API Key & Environment Configuration Errors

| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| `GOOGLE_API_KEY is not set. Add it to your .env file and restart.` | Missing/empty key in `.env` (or wrong working directory). | Verify `.env` exists alongside `app.py` (do **not** print its contents) and contains `GOOGLE_API_KEY=...` with no stray quotes/spaces. Never put real keys in `.env.example`. |
| Gemini quota, 401/403, or model-not-found error | Invalid key, exhausted quota, or model unavailable for the API key/region. | Switch Gemini model (`gemini-2.5-flash` vs `gemini-3.5-flash-lite` vs `gemini-2.5-pro`) or switch to `Ollama (Local)`. Check key validity in Google AI Studio directly (do not share the key). |
| LangSmith tracing not recording | `LANGCHAIN_API_KEY` empty or `LANGCHAIN_TRACING_V2` not set to `true`. | Verify both variables are set in `.env`; `app.py` automatically sets `LANGCHAIN_TRACING_V2=false` if either condition is unmet. |

---

## 3. Ollama & GPU / VRAM Errors

| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| *"Ollama server not detected locally"* | Ollama app/service is not running on `http://localhost:11434`. | Start Ollama locally, verify with `ollama list`, then click **↻ Refresh Ollama Models** in the sidebar. |
| CUDA error / `0xc0000409` / `ggml_cuda` / `cublas` / `out of memory` / `llama-server process has terminated` | GPU VRAM exhaustion (common on 6 GB laptops). | RAG Studio runs Ollama embeddings on CPU (`num_gpu=0`) and retries `ChatOllama` once on CPU automatically. If it still fails, set **Ollama Compute Mode** to **`CPU Only (Stable)`** and lower **Ollama Context Window** to `1024` or `2048`. |
| Selected Ollama model fails or isn't listed | Model not pulled locally yet, or misclassified by name. | Check `ollama list`. RAG Studio classifies models as embedding models only if the name contains `embed`, `bge`, `e5`, or `minilm`. |
| Switching Ollama embedding model causes errors | Dimension mismatch (e.g., `nomic-embed-text` 768-dim vs `qwen3-embedding:8b` 4096-dim). | Click **🔄 Re-Index Sources with `<model>`** in the sidebar. Do not mix vectors from different embedding models. |

---

## 4. Document Ingestion Errors

### Website Scraping (`fetch_webpage`)
| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| `Invalid URL ... Include http:// or https://` | Missing URL scheme or typo. | Ensure URLs begin with `http://` or `https://` and have one URL per line. |
| HTTP `403`, `429`, or timeout after 20 s | Site blocks automated requests, rate-limits, or responds slowly. | Confirm the page is public and accessible. Do not attempt to bypass bot checks or logins; save the content manually as a selectable-text PDF or choose another source. |
| `Very little readable text could be extracted` (< 40 chars) | Page is JavaScript-rendered (SPA), login-gated, or mostly images. | RAG Studio uses static `requests` + `BeautifulSoup4` without a headless browser. Use a static HTML page or export the readable article to a text-based PDF. |

### PDF Processing (`parse_pdf`)
| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| `No selectable text found ... scanned/image-only or encrypted` | PDF contains raster images of text or password protection. | Run OCR externally or decrypt the PDF (if authorized) before uploading. RAG Studio does not perform OCR. |
| Garbled column order in PDF chunks | Complex multi-column layout or unusual font encoding. | Open **Knowledge Base → Inspect Indexed Chunks** to verify extraction. `PyMuPDF` uses `sort=True`, which works best on standard layouts; fallback `pypdf` may differ. |
| Updating a PDF with the same name didn't replace old version | Same filename + byte size produces the same `source_id`, whereas different byte size produces a **new** `source_id`. | Remove the older entry under **Knowledge Base → Remove Source** before keeping the updated upload. |

---

## 5. Retrieval & Generation Errors

| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| *"I could not find any relevant passages..."* | `Min Cosine Similarity` is too high, **Query Scope** excludes the target document, or extraction failed. | Lower `Min Cosine Similarity` to `0.0`, switch **Query Scope** to `All Indexed Sources`, and inspect chunks in **Knowledge Base**. |
| Unrelated website chunks crowd out a PDF answer | Ambiguous query with multiple indexed sources and no scope filter. | Select **`📄 PDFs Only`** or the exact PDF in **Query Scope** (Tab 1). Remember: Tab 1 uses **Query Scope**, not the sidebar **Filter Sources** multiselect. |
| Exhaustive prompt misses later sections | Very long document exceeds the 60-chunk cap (`max_chunks = 60`) or the LLM's context window (especially Ollama at `num_ctx=2048`). | Switch to a specific PDF in **Query Scope**, increase `Chunk Size` and re-index, or use a larger-context LLM (e.g., Gemini) for very large documents. |
| Answer omits `[1]`, `[2]` markers or cites all chunks in tracking | System prompt does not force inline `[n]` markers, so `used_citations` falls back to all retrieved chunk ranks when none appear. | Check the actual chunk count and `Top Match %` in **Activity & Tracking**, and run **Single-Query Audit** to inspect sentence-level support. |
| `Existing index uses embeddings '...'` / dimension mismatch | Embedding provider or model changed after indexing. | Click **🔄 Re-Index Sources with `<model>`** in the sidebar, or click **🗑️ Clear Index & Chat** before re-indexing. |
| `Embedding dimension mismatch` on load | `vectorstore_data/` was saved with a different embedding model than currently selected. | Look at the sidebar warning banner showing the active index's `embedding_signature` and either select that model or click **Re-Index Sources**. |

---

## 6. Evaluation & Persistence Issues

| Symptom | Likely Cause | Safe Diagnostic / Fix |
| --- | --- | --- |
| **LLM-as-a-Judge** still shows `Fast (Embedding + Lexical)` | LLM returned malformed JSON or timed out/errored; `_run_llm_judge()` falls back silently. | Try a stronger/more instruction-following model (e.g., `gemini-2.5-flash`) or keep `use_llm_judge=False` for fast deterministic scoring. |
| `Auto-Generate Q&A Set` warns *"did not return valid JSON"* | Local small model wrapped invalid JSON or truncated output. | Reduce question count (e.g., `2–4`), retry, switch chat model, or upload a CSV/JSON benchmark directly. |
| Groundedness seems low for a paraphrased answer | Fast mode mixes lexical overlap + embedding similarity (or TF-IDF fallback if embeddings fail). | Enable **LLM-as-a-Judge** for semantic verification, or check whether the answer added unsupported external facts. |
| `Saved index not found in vectorstore_data` / Load button disabled | Missing one of `index.faiss`, `chunks.json`, `sources.json`, or `config.json`. | Confirm all four files exist after clicking **💾 Save**. |
| Session logs disappeared after browser refresh | Query, evaluation, and activity logs live only in Streamlit session state. | Export CSV/JSON reports from **RAG Evaluation** and **Activity & Tracking** before refreshing or stopping the app. |

# RAG Studio Usage Guide

This guide documents how to operate the actual features implemented in **RAG Studio** (`app.py`, `rag_engine.py`, and `evaluator.py`).

---

## 1. Sidebar Controls

### 1. Models
- **LLM Provider:** `Google Gemini` or `Ollama (Local)`.
  - Gemini options: `gemini-3.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`.
  - Ollama options: populated from `http://localhost:11434/api/tags` (fallback defaults: `gemma:7b`, `llama3.2:3b`).
  - Ollama Compute Mode: `Auto (GPU + CPU Fallback)`, `CPU Only (Stable)`, or `GPU (Default)`.
  - Ollama Context Window: `1024`, `2048` (default), `3072`, or `4096`.
- **Temperature:** `0.0` (default, deterministic) to `1.0` (note: omitted automatically for `gemini-3.5-flash-lite`).
- **Embedding Provider:** `Ollama (Local)`, `Google Gemini` (`models/text-embedding-004`), or `HuggingFace (Local)` (default: `sentence-transformers/all-MiniLM-L6-v2`).
- **Re-Index Sources button:** Appears automatically when your active index uses a different `embedding_signature` than the currently selected embedding provider/model. Click **🔄 Re-Index Sources with `<model>`** to re-embed all stored chunks without re-uploading files.
- **↻ Refresh Ollama Models:** Re-queries the local Ollama server after pulling new models.

### 2. Retrieval & Chunking
- **Top-K Passages:** `1–10` (default `4`).
- **Min Cosine Similarity:** `0.0–0.85` (default `0.0`). Applied during hybrid search (not exhaustive mode).
- **Chunk Size (chars):** `300–2000` (default `1000`).
- **Chunk Overlap (chars):** `0–500` (default `200`, automatically capped at `chunk_size - 100`).
- **Filter Sources (optional):** Appears when more than 1 source is indexed. Used by **RAG Evaluation** (custom question & batch benchmark). Note that **Ask & Sources** uses its own in-tab **Query Scope** dropdown.

### 3. Vector Index Storage
- **💾 Save:** Writes `index.faiss`, `chunks.json`, `sources.json`, and `config.json` into `vectorstore_data/` (no pickle).
- **📂 Load:** Restores a saved index from `vectorstore_data/` without re-embedding.
- **🗑️ Clear Index & Chat:** Clears the in-memory index, chat transcript, and quick-audit results (does **not** delete saved files in `vectorstore_data/`).

---

## 2. Tab-by-Tab Walkthrough

### Tab 1: `💬 Ask & Sources`
- **Empty state:** Shows a welcome card and a **🚀 One-Click Demo: Index IBM Article** button that indexes `https://developer.ibm.com/articles/agentic-ml-tasks/` (requires internet access and a configured embedding backend).
- **Query Scope dropdown:** Filter queries to `All Indexed Sources`, `PDFs Only`, `Websites Only`, or a specific indexed document.
- **🧹 Clear Chat:** Clears only the chat transcript and inline quick-audit state while keeping indexed sources and tracking logs intact.
- **Starter questions:** Three suggested buttons appear when the chat is empty.
- **Quick-Audit:** On the latest assistant response, click **🧪 Quick-Audit This Answer** to run fast embedding + lexical evaluation (`use_llm_judge=False`).

### Tab 2: `📚 Knowledge Base`
- **🌐 Index Website URLs:** Paste one or more `http://` or `https://` URLs (one per line) and click **➕ Index Websites**. Click **Use Demo URL** to restore the default IBM article URL.
- **📄 Upload PDF Documents:** Drag and drop one or more selectable-text `.pdf` files and click **➕ Index Uploaded PDFs**.
  - Short PDFs (1–3 pages, ≤ 4,500 chars/page) remain intact per page so structured sections stay together.
- **Indexed Sources table:** Displays source ID, type, title, source URL/filename, pages, chunk count, character count, and UTC timestamp.
- **Remove Source:** Removes a selected source and rebuilds the FAISS index (re-embeds remaining chunks if > 1 source existed).
- **🔍 Inspect Indexed Chunks:** Filter chunks of the selected source by keyword (displays up to 15 matching chunks, first 900 chars each).

### Tab 3: `🧪 RAG Evaluation`
Toggle **Enable LLM-as-a-Judge** (default `False`) for deeper JSON-based claim verification using the active LLM (evaluates up to the first 8 retrieved chunks).

- **Sub-tab A — `🔬 Single-Query Audit`:**
  - Audit either a **Latest / previous chat answer** or **Ask & evaluate a custom question** (with optional `Expected source substring` for `Hit@K` and optional `Expected reference answer`).
  - Displays metrics (`Overall Score`, `Retrieval Quality`, `Answer Relevance`, `Groundedness`, `Top-1 Cosine Sim`, `Keyword Coverage`, `Source Hit@K`, `Reference Match`), a Plotly bar chart, optional LLM Judge rationale, generated answer, and a **Sentence-Level Grounding Audit** table (`Supported` / `Partial` / `Unsupported`).
- **Sub-tab B — `📊 Batch Benchmark`:**
  - **✨ Auto-Generate Q&A Set:** Generates `2–10` (default `4`) Q&A pairs from sampled indexed chunks using the active LLM.
  - **Upload CSV/JSON:** Load your own test cases containing `question` and optional `expected_answer` / `expected_source`.
    - Example JSON:
      ```json
      [
        {
          "question": "What are the main findings in section 2?",
          "expected_answer": "Key metric summaries reported in section 2.",
          "expected_source": "annual-report.pdf"
        }
      ]
      ```
  - Edit rows inline with the data editor, then click **▶ Run Full RAG Benchmark**.
  - View aggregate metrics, grouped Plotly bar chart, results table, and download **`rag_evaluation_report.csv`** or **`rag_evaluation_report.json`**.

### Tab 4: `📋 Activity & Tracking`
Session-scoped audit trail with four sections:
1. **Indexed Sources Registry**
2. **Query & Citation History** (exportable as `rag_query_log.csv` / `rag_query_log.json`)
3. **Evaluation History** (exportable as `rag_evaluation_history.csv`)
4. **Chronological Activity Log** (newest first) with **🧹 Clear Tracking Logs**

> **Note:** Query history, evaluation history, and activity logs live in Streamlit session state. Export CSV/JSON files before closing the session if you want to keep them.

---

## 3. Sample Prompts

### Inside RAG Studio (`Ask & Sources`)
- **Targeted question:** `"What technical skills and projects are listed in my resume?"`
- **Exhaustive full-document request:** `"List all the content from the uploaded PDF in structured order."`
- **Grounded comparison across sources:** `"Compare the key points mentioned across the indexed documents and note any facts that are missing."`
- **Strict verification check:** `"What is the publication date stated in the article? Say if it is not mentioned."`

### Prompts to Ask an AI Agent Using This Skill
- *"Guide me through setting up RAG Studio locally with Ollama so my PDFs stay offline."*
- *"My indexed PDF is 2 pages long—how does RAG Studio chunk it, and how should I ask for a complete breakdown?"*
- *"Help me interpret a 52% Groundedness score from the Single-Query Audit."*
- *"Walk me through creating a JSON benchmark file to test Hit@K across two indexed PDFs."*

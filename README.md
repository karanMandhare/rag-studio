# RAG Studio — Multi-Source AI Assistant with Evaluation & Tracking

A portfolio-ready **Retrieval-Augmented Generation (RAG)** web application that upgrades a simple notebook prototype ([`simpleapp.ipynb`](simpleapp.ipynb)) into a complete, multi-source AI knowledge workbench built with **Streamlit**, **LangChain**, **FAISS**, **Google Gemini**, and **Ollama**.

> **New here?** Read the full [User Guide (`USER_GUIDE.md`)](USER_GUIDE.md) for what this app does, why it was built, step-by-step usage, and troubleshooting.

---

## Why This Project Exists

The original prototype was a single-URL Jupyter notebook with no UI, no document management, no PDF support, and no way to measure answer quality. **RAG Studio** transforms it into a practical tool that lets you:

- Index **multiple websites and PDFs** in one clean web interface
- Get **accurate, structured answers** grounded strictly in your uploaded sources
- Trigger **full-document retrieval** automatically when asking to *"list all the content"* or *"analyze the PDF"*
- Quantitatively evaluate **retrieval quality**, **answer relevance**, and **groundedness**
- Track every source, query, citation, latency metric, evaluation run, and system event

---

## Key Features

- **Clean Streamlit Web UI (`app.py`)**
  - Four focused tabs: **Ask & Sources**, **Knowledge Base**, **RAG Evaluation**, and **Activity & Tracking**.
  - Supports **Google Gemini** (`gemini-3.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`) via `.env` and **local Ollama** (`gemma:7b`, `qwen3-embedding:8b`, `nomic-embed-text:latest`) with zero API keys exposed in the UI.
  - One-click **Query Scope** filter (`All Sources`, `PDFs Only`, `Websites Only`, or a specific document) and dedicated **Clear Chat** button.
  - One-click **Re-Index Sources** button when switching between embedding models (e.g., `nomic-embed-text` ↔ `qwen3-embedding:8b`).

- **Smart Multi-Source Ingestion & Retrieval (`rag_engine.py`)**
  - **Multi-URL Web Scraper:** Uses `requests` + `BeautifulSoup4` + `lxml` to strip navbars, footers, scripts, and Wikipedia `[edit]` / category clutter, extracting clean readable prose.
  - **Multi-PDF Loader:** Page-by-page extraction via `PyMuPDF` (`sort=True` reading order) with `pypdf` fallback; keeps short PDFs (1–3 pages, like resumes) intact per page.
  - **Hybrid Search + Intent Routing:** Combines exact cosine similarity (`FAISS IndexFlatIP`), lexical keyword overlap, and filename/intent boosting so unrelated website chunks never crowd out a targeted PDF.
  - **Exhaustive Full-Document Mode:** Automatically detects requests like *"list all the content"* or *"analyze the PDF"* and retrieves all chunks in exact page order.
  - **Safe Persistence:** Saves/loads `index.faiss` + JSON metadata with zero pickle deserialization.
  - **GPU-Safe Ollama Handling:** Runs local embeddings on CPU, sets a safe `num_ctx=2048` default, and automatically falls back to CPU if `llama-server` hits a CUDA error on 6 GB laptops.

- **RAG Evaluation Suite (`evaluator.py`)**
  - Measures **Retrieval Quality** (Top-1/mean cosine sim, keyword coverage, `Hit@K`), **Answer Relevance**, and **Groundedness / Faithfulness** (sentence-by-sentence `Supported` / `Partial` / `Unsupported` audit).
  - Optional **LLM-as-a-Judge** mode with rationale and unsupported claim breakdown.
  - Editable **Batch Benchmark**, one-click **Auto-Generate Q&A Set**, interactive **Plotly** charts, and **CSV/JSON export**.

- **Structured Activity & Tracking**
  - Tracks **Indexed Sources**, **Query & Citation History**, **Evaluation History**, and a **Chronological Activity Log** — all exportable as CSV/JSON.

---

## Architecture

```mermaid
flowchart LR
    Web["Websites (URLs)"] --> Ingest["Clean Ingestion (BS4 / PyMuPDF)"]
    PDF["PDF Uploads"] --> Ingest
    Ingest --> Split["Adaptive Chunker (Full-Page for Short PDFs)"]
    Split --> Embed["Embeddings (Qwen3-8B / Nomic / Gemini / HF)"]
    Embed --> FAISS["Cosine FAISS Index + JSON Metadata"]
    Q["User Question + Scope"] --> Route["Hybrid + Exhaustive Retrieval"]
    FAISS --> Route
    Route --> LLM["Gemini / Ollama (Grounded Prompt)"]
    LLM --> UI["Streamlit Clean Chat"]
    Route --> Eval["RAG Evaluation Suite"]
    LLM --> Eval
    UI --> Track["Activity & Tracking Log"]
    Eval --> Track
```

---

## Technologies Used

- **Frontend / App:** Streamlit, Plotly, Pandas
- **AI / RAG:** LangChain (`langchain-core`, `langchain-text-splitters`), Google Gemini (`langchain-google-genai`), Ollama (`langchain-ollama`), HuggingFace (`sentence-transformers`)
- **Vector Store:** FAISS (`faiss-cpu`) with L2-normalized cosine similarity
- **Ingestion:** `requests`, `beautifulsoup4`, `lxml`, `pymupdf`, `pypdf`
- **Evaluation:** `scikit-learn`, `numpy`, custom claim-grounding + LLM-as-a-Judge
- **Observability & Config:** LangSmith, `python-dotenv`

---

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment variables (optional if using Ollama only)
copy .env.example .env
# Add your GOOGLE_API_KEY (and optional LANGCHAIN_API_KEY) inside .env

# 3. Launch the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Project Structure

```text
.
├── app.py             # Streamlit web interface (4 tabs)
├── rag_engine.py      # Ingestion, chunking, FAISS index, hybrid/exhaustive retrieval, LLM fallback
├── evaluator.py       # Retrieval, relevance & groundedness evaluation + LLM judge + benchmark generator
├── simpleapp.ipynb    # Original notebook prototype (preserved for reference)
├── requirements.txt   # Python dependencies
├── .env.example       # Blank environment variable template (safe to commit)
├── .gitignore         # Ignores .env, vectorstore_data/, caches
├── USER_GUIDE.md      # Detailed beginner guide, motivation, and tech stack
└── README.md          # Project overview and quick start
```

---

## Security Note

Never commit your real `.env` file or API keys. `.env` and `vectorstore_data/` are excluded by [`.gitignore`](.gitignore).

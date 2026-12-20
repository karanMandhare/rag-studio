# User Guide — RAG Studio

Welcome to **RAG Studio**, a multi-source Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **LangChain**, **FAISS**, **Google Gemini**, and **Ollama**.

---

## 1. What This Project Does

RAG Studio lets you turn **websites** and **PDF documents** (resumes, reports, research papers, study notes, documentation) into a private, searchable AI knowledge base. Once indexed, you can:

- **Ask natural-language questions** across one or multiple sources and receive accurate, cleanly structured answers (headings, bullet points, tables).
- **Analyze complete PDFs** — asking things like *"list all the content"*, *"analyze the uploaded PDF"*, or *"give me structured details about my resume"* retrieves the entire document in exact page order so nothing is skipped.
- **Keep your chat focused** — filter queries to **All Sources**, **PDFs Only**, **Websites Only**, or a specific document, and clear the conversation at any time with **Clear Chat** without losing your indexed files.
- **Evaluate RAG quality** — measure **Retrieval Quality**, **Answer Relevance**, and **Groundedness / Faithfulness** (with optional **LLM-as-a-Judge** mode), run automated Q&A benchmarks, inspect Plotly charts, and export CSV/JSON reports.
- **Track everything in one place** — the **Activity & Tracking** tab logs every indexed source, query, cited document, match score, latency breakdown, evaluation score, and system event.
- **Persist safely** — save and reload your FAISS vector index locally using binary FAISS + JSON metadata (**no pickle deserialization**).

---

## 2. Why We Built It

This project started as a simple notebook prototype ([`simpleapp.ipynb`](simpleapp.ipynb)) that scraped a single hardcoded URL and answered questions in Python cells. We upgraded it into a complete portfolio-grade application to solve four real-world problems:

1. **Usability (Notebook → Web App):** Non-technical users shouldn't have to edit Python cells to paste a URL, upload a PDF, or ask a question. Streamlit turns the prototype into an intuitive browser interface.
2. **Trust & Grounding (Reducing Hallucinations):** Standard LLMs sometimes invent facts or mix unrelated information. By pairing strict context-grounded prompting, hybrid search, document-intent routing (e.g. targeting a resume PDF instead of unrelated web pages), and full-document retrieval for exhaustive questions, answers stay faithful to your actual files.
3. **Multi-Source Flexibility & Hardware Safety:** Real workflows combine PDFs and multiple webpages. Using local Ollama embeddings pinned to CPU prevents GPU out-of-memory / CUDA crashes on 6 GB laptops (like an RTX 4050) while letting you switch between **Google Gemini** (cloud) and **Ollama** (local) seamlessly — with one-click embedding model re-indexing (`qwen3-embedding:8b` or `nomic-embed-text:latest`).
4. **Measurable Quality (Evaluation & Tracking):** Building a RAG demo is easy; knowing *whether it works well* is what matters in production. The built-in evaluation suite and activity tracker turn subjective spot-checks into repeatable metrics.

---

## 3. Technologies Used

| Category | Technology | Purpose |
| --- | --- | --- |
| **Web Interface** | [Streamlit](https://streamlit.io/) | Interactive multi-tab web app (`Ask & Sources`, `Knowledge Base`, `RAG Evaluation`, `Activity & Tracking`) |
| **LLM Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`) | Document abstraction, recursive text chunking, message formatting, and LLM integrations |
| **Cloud LLM** | Google Gemini (`langchain-google-genai`) | Fast, high-context grounded answer generation (`gemini-3.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`) |
| **Local LLM & Embeddings** | Ollama (`langchain-ollama`) | Local private inference (`gemma:7b`) and local embeddings (`qwen3-embedding:8b`, `nomic-embed-text:latest`) with automatic CPU fallback |
| **Alternative Embeddings** | HuggingFace (`sentence-transformers`) | Optional local CPU embeddings (`all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS (`faiss-cpu`) | L2-normalized `IndexFlatIP` for exact cosine similarity search + safe binary/JSON persistence |
| **Web Scraping** | `requests` + `BeautifulSoup4` + `lxml` | Clean HTML extraction stripping boilerplate (`nav`, `footer`, scripts, Wikipedia `[edit]` / category clutter) |
| **PDF Parsing** | PyMuPDF (`pymupdf`) + `pypdf` fallback | Page-by-page text extraction preserving reading order (`sort=True`) and exact page metadata |
| **Evaluation & Metrics** | `scikit-learn` + `numpy` + LLM-as-a-Judge | Cosine similarity, TF-IDF fallback, token overlap, Hit@K, sentence-level grounding audits, and claim verification |
| **Data & Visualization** | `pandas` + `plotly` | Structured tracking tables, interactive evaluation charts, and CSV/JSON exports |
| **Observability** | LangSmith | Optional tracing of prompts, context, latency, and token usage via environment variables |
| **Config & Security** | `python-dotenv` | Loads secrets cleanly from `.env` with no API keys exposed in the UI |

---

## 4. Quick Setup for New Users

### Prerequisites
- Python **3.10+** (recommended: Conda virtual environment)
- *(Optional)* [Ollama](https://ollama.com/) installed locally if you want local embeddings/LLMs:
  ```powershell
  ollama pull qwen3-embedding:8b
  ollama pull nomic-embed-text
  ollama pull gemma:7b
  ```
- *(Optional)* A **Google Gemini API Key** from Google AI Studio if using Gemini models.

### Installation & Launch
```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
copy .env.example .env
# Edit .env and paste your GOOGLE_API_KEY (and optional LANGCHAIN_API_KEY)

# 4. Run the Streamlit app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 5. Step-by-Step Usage Walkthrough

1. **Choose Models in the Sidebar**
   - Pick **LLM Provider**: `Google Gemini` (cloud) or `Ollama (Local)` (offline).
   - Pick **Embedding Provider**: `Ollama (Local)` (defaults to `qwen3-embedding:8b` when installed), `Google Gemini`, or `HuggingFace (Local)`.
   - If you switch embedding models after indexing, click **`🔄 Re-Index Sources with <model>`** to re-embed all loaded sources in one click.

2. **Add Data Sources (`📚 Knowledge Base` tab)**
   - Paste one or more website URLs (one per line) and click **➕ Index Websites**.
   - Drag & drop one or more PDF files and click **➕ Index Uploaded PDFs**.
   - Short PDFs (1–3 pages, like resumes) are preserved intact per page so key sections are never split mid-sentence.
   - Use **Inspect Indexed Chunks** to verify clean extraction, or **Remove Source** to drop any file.

3. **Ask Questions (`💬 Ask & Sources` tab)**
   - Use the **Query Scope** dropdown to target **All Indexed Sources**, **PDFs Only**, **Websites Only**, or a specific document.
   - Ask targeted questions (e.g., *"What are the candidate's projects and technical skills?"*) or exhaustive ones (e.g., *"List all the content from the PDF"*).
   - Click **🧹 Clear Chat** anytime to start a fresh conversation without clearing your indexed sources.

4. **Verify Quality (`🧪 RAG Evaluation` tab)**
   - **Single-Query Audit:** Inspect **Retrieval Quality**, **Answer Relevance**, and **Groundedness** for any chat answer or custom question, with sentence-by-sentence support checks (`Supported` / `Partial` / `Unsupported`) and optional **LLM-as-a-Judge** rationale.
   - **Batch Benchmark:** Click **✨ Auto-Generate Q&A Set** (or upload a CSV/JSON test set), run the benchmark, view Plotly comparisons, and export CSV/JSON reports.

5. **Review Everything (`📋 Activity & Tracking` tab)**
   - Check the **Indexed Sources Registry**, **Query & Citation History**, **Evaluation History**, and **Chronological Activity Log** — with one-click CSV/JSON exports.

6. **Save & Reload Your Index**
   - In the sidebar under **Vector Index Storage**, click **💾 Save** to write `index.faiss` + JSON metadata to `vectorstore_data/`, and **📂 Load** later to restore instantly without re-embedding.

---

## 6. Troubleshooting & Notes

- **Scanned / Image-Only PDFs:** Text extraction works on selectable-text PDFs. Scanned images require OCR before uploading.
- **Switching Embedding Models:** Different embedding models output different vector dimensions (e.g., `768` vs `4096`), so FAISS cannot mix them. Use the sidebar **Re-Index** button or clear the index first.
- **GPU Memory on 6 GB Laptops:** Local Ollama embeddings automatically run on CPU (`num_gpu=0`) and chat models default to `num_ctx=2048` with automatic CPU fallback to prevent CUDA crashes.
- **API Key Safety:** Always store real keys in `.env` (gitignored) — never commit `.env` or paste real keys into `.env.example`.

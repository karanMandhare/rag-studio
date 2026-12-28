# RAG Studio Setup Guide

This guide covers actual installation, environment configuration, and startup steps for `https://github.com/karanMandhare/rag-studio`.

> **Security reminder:** Never commit `.env` files, never put real API keys in `.env.example`, and never paste API keys into chat messages or documentation.

---

## 1. Prerequisites

- **Python 3.10+** (virtual environment or Conda environment recommended)
- **Git** (if cloning from GitHub)
- **At least one model backend:**
  - **Option A — Google Gemini (Cloud):** A Gemini API key from Google AI Studio (`GOOGLE_API_KEY`). Requires internet access and sends prompts/chunks to Google's API.
  - **Option B — Ollama (Local / Offline):** [Ollama](https://ollama.com/) running locally on `http://localhost:11434`. Recommended for private documents.
  - **Option C — HuggingFace (Local Embeddings Only):** Uses `sentence-transformers/all-MiniLM-L6-v2` (downloaded automatically on first use from Hugging Face Hub; requires internet for initial download only). Pair with Gemini or Ollama for the chat LLM.

---

## 2. Clone the Repository & Create a Virtual Environment

```powershell
git clone https://github.com/karanMandhare/rag-studio.git
cd rag-studio

# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3. Install Python Dependencies

Install the exact dependencies specified in `requirements.txt` (do not upgrade/downgrade unless diagnosing a specific issue with user approval):

```powershell
pip install -r requirements.txt
```

Core packages installed:
- UI & analytics: `streamlit>=1.40.0`, `pandas>=2.0.0`, `plotly>=5.20.0`, `numpy>=1.24.0`, `scikit-learn>=1.3.0`
- Config & ingestion: `python-dotenv>=1.0.0`, `requests>=2.31.0`, `beautifulsoup4>=4.12.0`, `lxml>=4.9.0`, `pymupdf>=1.24.0`, `pypdf>=4.0.0`
- Vector store & LangChain: `faiss-cpu>=1.7.4`, `langchain>=0.3.0`, `langchain-core>=0.3.0`, `langchain-community>=0.3.0`, `langchain-text-splitters>=0.3.0`
- Model providers: `langchain-google-genai>=2.0.0`, `langchain-ollama>=0.2.0`, `langchain-huggingface>=0.1.0`, `sentence-transformers>=2.7.0`

---

## 4. Configure Environment Variables (`.env`)

Copy the provided template `.env.example` to `.env`:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

On macOS/Linux:

```bash
cp .env.example .env
```

Edit `.env` locally with your own values (placeholders shown below):

```env
# Required only when using Google Gemini LLM or Gemini Embeddings
GOOGLE_API_KEY=<YOUR_GEMINI_API_KEY>

# Optional: LangSmith tracing & observability
LANGCHAIN_API_KEY=<YOUR_LANGSMITH_API_KEY>
LANGCHAIN_TRACING_V2=false
LANGCHAIN_PROJECT=rag-assistant-studio

# Optional: Custom HTTP User-Agent for web scraping
USER_AGENT=RAGAssistantStudio/1.0 (Portfolio Project)
```

### Important Behavior Notes from `app.py`
- `.env` is listed in `.gitignore` and should stay untracked.
- `app.py` reloads `.env` dynamically when the sidebar renders (`load_dotenv(..., override=True)`), so updating `.env` takes effect on the next UI interaction/rerun.
- If `GOOGLE_API_KEY` is empty or missing in `.env`, `app.py` falls back to reading `.env.example`. **Never place real credentials inside `.env.example`.**
- LangSmith tracing is enabled automatically **only** when both `LANGCHAIN_API_KEY` is non-empty and `LANGCHAIN_TRACING_V2=true`.

---

## 5. Optional: Set Up Local Ollama Models

If running locally with Ollama, install and start Ollama, then pull the models you plan to use (verify disk space/RAM first):

```powershell
# Embedding models (pick one; qwen3-embedding:8b is heavier / 4096-dim, nomic-embed-text is lighter / 768-dim)
ollama pull qwen3-embedding:8b
ollama pull nomic-embed-text

# Chat model example
ollama pull gemma:7b
```

Verify available models:

```powershell
ollama list
```

After starting Ollama while Streamlit is already running, click **↻ Refresh Ollama Models** in the sidebar.

> **Hardware tip:** On laptops with 6 GB GPU VRAM, RAG Studio automatically runs Ollama embeddings on CPU (`num_gpu=0`), defaults chat `num_ctx=2048`, and retries chat generation on CPU if CUDA crashes. You can also select **CPU Only (Stable)** in the sidebar.

---

## 6. Run the Application

```powershell
streamlit run app.py
```

By default, Streamlit opens the interface at **http://localhost:8501**.

To verify Streamlit sees your environment without opening a browser immediately, you can run:

```powershell
streamlit run app.py --server.headless true
```

Stop the server anytime with `Ctrl+C` in the terminal.

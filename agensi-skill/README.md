# RAG Studio — Agensi-Compatible AI Agent Skill

**Version:** `1.0.0` · **License:** MIT · **Agensi Review Status:** Not yet submitted

A standalone, documentation-first AI agent skill package for operating, understanding, evaluating, and troubleshooting the **[RAG Studio](https://github.com/karanMandhare/rag-studio)** Streamlit application — without modifying any original project code.

---

## What This Skill Does

When loaded by a compatible AI agent, this skill equips the agent with accurate, code-verified knowledge of RAG Studio so it can:

- Guide installation, virtual environment setup, and safe `.env` configuration.
- Help users choose between **Google Gemini** (cloud), **Ollama** (local), and **HuggingFace** (local embeddings).
- Walk users through indexing static websites and selectable-text PDFs into a cosine-similarity **FAISS** index.
- Explain **hybrid search**, **document-intent boosting**, **exhaustive full-document mode**, and **safe non-pickle persistence**.
- Assist with **Single-Query Audits**, **Batch Benchmarks**, **LLM-as-a-Judge** evaluation, and CSV/JSON exports.
- Troubleshoot common installation, API, Ollama/CUDA, ingestion, and retrieval problems safely.

> **Important:** This package does **not** alter `app.py`, `rag_engine.py`, `evaluator.py`, or `requirements.txt`, and it has **not** yet been submitted to or certified by Agensi's automated security scan.

---

## Package Structure

```text
agensi-skill/
├── SKILL.md                  # Primary agent instructions & standard YAML frontmatter
├── README.md                 # Package overview, structure, usage, and limitations
├── CHANGELOG.md              # Skill package version history
├── LICENSE                   # MIT License
│
├── references/
│   ├── architecture.md       # Actual code architecture + Mermaid diagram
│   ├── setup-guide.md        # Installation, .env setup, Ollama, and launch commands
│   ├── usage-guide.md        # Practical guide to all 4 tabs & sample prompts
│   └── troubleshooting.md    # Safe diagnostics for common errors
│
├── scripts/
│   └── validate_skill.py     # Read-only package validator (structure, links, secrets)
│
└── examples/
    ├── example-1.md          # Indexing a PDF and asking grounded questions
    └── example-2.md          # Troubleshooting poor or missing retrieval results
```

---

## Prerequisites

- **RAG Studio repository:** `https://github.com/karanMandhare/rag-studio` (this skill operates on that existing codebase; it does not bundle the app code).
- **Python 3.10+** (required for both RAG Studio and `scripts/validate_skill.py`, which uses only the Python standard library).
- **Model backends (chat LLM and embedding providers configured separately):**
  - **Chat LLM:** Google Gemini API key configured in `.env` (never committed), or a local [Ollama](https://ollama.com/) server with a pulled chat model.
  - **Embeddings:** Local Ollama embedding model, Google Gemini (`models/text-embedding-004`), or HuggingFace `sentence-transformers` for local embeddings only (must be paired with Gemini or Ollama for chat generation).

---

## Installation & Usage

### Using the Skill Locally

1. Keep the `agensi-skill/` directory intact (all internal links are relative to `agensi-skill/`).
2. Point your AI agent or skill loader at `agensi-skill/SKILL.md`.
3. Ask the agent tasks such as:
   - *"Help me set up and launch RAG Studio using local Ollama models."*
   - *"Walk me through indexing a PDF resume and auditing the answer's groundedness."*
   - *"Why is RAG Studio returning low-similarity chunks for my question?"*

### Validating the Package

Run the included standalone validator from the repository root (read-only; modifies nothing):

```powershell
python agensi-skill/scripts/validate_skill.py
```

### Creating a Marketplace ZIP Archive

From the repository root:

```powershell
Compress-Archive -Path agensi-skill -DestinationPath agensi-skill.zip -Force
```

> **Note for Agensi upload:** Agensi's skill specification expects `name:` in `SKILL.md` frontmatter to match the top-level folder name (`agensi-skill`), and some preflight validators prefer file extensions on every file (e.g., `LICENSE.txt`). This package includes the MIT License in `LICENSE`.

---

## Known Limitations

- **No bundled application code:** This skill references `karanMandhare/rag-studio` rather than duplicating `app.py`, `rag_engine.py`, or `evaluator.py`.
- **Static web scraping only:** RAG Studio uses `requests` + `BeautifulSoup4` and does not execute JavaScript or bypass logins/bot checks.
- **Selectable-text PDFs only:** Scanned/image-only or encrypted PDFs require OCR before upload.
- **License scope:** `agensi-skill/LICENSE` contains the MIT License (`Copyright (c) 2026 Karan Mandhare`). Third-party dependencies remain governed by their respective licenses.
- **Not security-scanned by Agensi yet:** Passing the local `validate_skill.py` check does **not** mean the package has passed Agensi's marketplace security scan.

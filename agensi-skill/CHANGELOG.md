# Changelog

All notable changes to the `agensi-skill` package will be documented in this file.

This project uses a simple `MAJOR.MINOR.PATCH` versioning format.

## [1.0.0] - 2026-12-28

Initial `1.0.0` release of the standalone `agensi-skill` package for `karanMandhare/rag-studio`. This package has **not** been submitted to, approved by, or scanned by Agensi's official security scan.

### Added
- Initial standalone `agensi-skill/` package for `karanMandhare/rag-studio` without modifying any original repository files.
- `SKILL.md` (`metadata.version: "1.0.0"`) using standard Agent Skills / Agensi-compatible YAML frontmatter (`name`, `description`, `compatibility`, `metadata`), with:
  - Clear separation of chat LLM providers (Google Gemini, Ollama) and embedding providers (Ollama, Google Gemini, HuggingFace embeddings-only).
  - Step-by-step operating workflow for ingestion, querying, evaluation, activity tracking, and non-pickle FAISS persistence (`vectorstore_data/`).
  - Explicit caveat that exhaustive full-document retrieval is capped at `max_chunks = 60` and cannot guarantee complete coverage of very long documents.
  - Security guardrails covering SSRF risk in unfiltered URL fetching (user approval alone does not make a URL safe), indirect prompt injection inside `<context>`, plaintext `chunks.json` storage, external API data-transmission consent, `.env.example` fallback risk, and accurate Agensi scan status.
- `references/architecture.md` documenting the verified architecture, Mermaid diagram, static HTML scraping (`requests` + `BeautifulSoup4`), PDF parsing (`PyMuPDF` / `pypdf` fallback), chunking rules (including short-PDF full-page preservation), FAISS `IndexFlatIP`, hybrid/exhaustive retrieval, citation fallback, GPU-safe Ollama CPU retry, and evaluation formulas.
- `references/setup-guide.md` covering prerequisites, virtual environment setup, `requirements.txt` installation, `.env` configuration, Ollama setup, and launching Streamlit.
- `references/usage-guide.md` documenting all four tabs (`Ask & Sources`, `Knowledge Base`, `RAG Evaluation`, `Activity & Tracking`), sidebar controls, sample prompts, and CSV/JSON benchmark formats.
- `references/troubleshooting.md` covering safe diagnostics for installation, dependency, API, Ollama/CUDA, ingestion, retrieval, generation, and evaluation issues.
- `examples/example-1.md` demonstrating local PDF ingestion, targeted/exhaustive querying, and quick-audit workflow.
- `examples/example-2.md` demonstrating safe troubleshooting when retrieval returns weak or unrelated passages.
- `scripts/validate_skill.py` read-only stdlib validator checking structure, `SKILL.md` frontmatter, markdown readability, relative links, and obvious secret patterns (not equivalent to Agensi's official security scan).
- `README.md` (`Version: 1.0.0`) and `LICENSE` (MIT License).

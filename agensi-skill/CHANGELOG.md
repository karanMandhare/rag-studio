# Changelog

All notable changes to the `agensi-skill` package will be documented in this file.

This project uses a simple `MAJOR.MINOR.PATCH` versioning format.

## [1.0.0] - 2026-12-28

### Added
- Initial standalone `agensi-skill/` package for `karanMandhare/rag-studio` without modifying any original repository files.
- `SKILL.md` using standard Agent Skills / Agensi-compatible YAML frontmatter (`name`, `description`, `compatibility`, `metadata`).
- `references/architecture.md` documenting the verified architecture, Mermaid diagram, ingestion, chunking, FAISS index, hybrid/exhaustive retrieval, generation, and evaluation formulas.
- `references/setup-guide.md` covering prerequisites, installation, `.env` configuration, Ollama setup, and launching Streamlit.
- `references/usage-guide.md` documenting all four tabs, controls, sample prompts, and benchmark file formats.
- `references/troubleshooting.md` covering installation, dependency, API, Ollama/CUDA, ingestion, retrieval, generation, and evaluation issues.
- `examples/example-1.md` demonstrating PDF ingestion, querying, and quick-audit workflow.
- `examples/example-2.md` demonstrating safe troubleshooting when retrieval returns weak or irrelevant passages.
- `scripts/validate_skill.py` read-only validator checking structure, `SKILL.md`, markdown readability, relative links, and potential hardcoded secrets.
- `README.md` and `LICENSE` (MIT License).

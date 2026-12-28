# Example 1: Index a PDF Document and Ask Grounded Questions

This example demonstrates a complete workflow using **actual RAG Studio features** to process a selectable-text PDF (for example, a 2-page resume or project brief named `sample_profile.pdf`) and ask both targeted and exhaustive questions.

---

## Scenario

A user wants to ask accurate questions about a local 2-page PDF (`sample_profile.pdf`) without sending the file to a cloud API.

---

## Step-by-Step Workflow

### 1. Start RAG Studio Locally
With the virtual environment activated and Ollama running locally:

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

### 2. Choose Local Models (Sidebar → `1. Models`)
- **LLM Provider:** `Ollama (Local)`
- **Ollama Chat Model:** Select an installed chat model (for example, `gemma:7b`).
- **Ollama Compute Mode:** `Auto (GPU + CPU Fallback)` (use `CPU Only (Stable)` if your GPU has 6 GB VRAM and experiences crashes).
- **Ollama Context Window:** `2048` (default).
- **Embedding Provider:** `Ollama (Local)`
- **Ollama Embedding Model:** `nomic-embed-text:latest` (lighter, 768-dim) or `qwen3-embedding:8b` (4096-dim). Embeddings run on CPU (`num_gpu=0`) by default.
- **Temperature:** `0.0` (recommended for faithful extraction).

> **Privacy note:** Keeping both LLM and Embedding Provider on `Ollama (Local)` keeps document text local and avoids sending chunks to Google Gemini. Ensure `LANGCHAIN_TRACING_V2=false` in `.env` if you also want to avoid LangSmith tracing.

### 3. Upload & Index the PDF (`📚 Knowledge Base` Tab)
1. Under **📄 Upload PDF Documents**, drag and drop `sample_profile.pdf`.
2. Click **➕ Index Uploaded PDFs**.
3. Because `sample_profile.pdf` has **2 pages** (`<= 3` pages) and each page is under 4,500 characters, `RAGKnowledgeBase.split_documents()` preserves each page intact as a single chunk (`2` chunks total) instead of splitting mid-section.
4. Expand **🔍 Inspect Indexed Chunks** and confirm both Page 1 and Page 2 contain clean, readable text.

### 4. Ask a Targeted Question (`💬 Ask & Sources` Tab)
1. Set **Query Scope** to `📄 sample_profile.pdf (sample_profile.pdf)`.
2. Enter:
   ```text
   What technical skills and projects are listed in this PDF?
   ```
3. RAG Studio runs `retrieve()` with `source_filter` restricted to `sample_profile.pdf`, builds the grounded `<context>...</context>` block, invokes the local Ollama model, and displays a Markdown answer.

### 5. Ask an Exhaustive Full-Document Question
Enter:
```text
List all the content from the uploaded PDF in structured order.
```
- `is_exhaustive_query()` matches `list all` and `all the content`.
- Retrieval switches to **full-document ordered mode**, returning all chunks in page order (up to `max_chunks = 60`), and appends the exhaustive instruction so the model avoids skipping headings, dates, bullets, or facts.

### 6. Quick-Audit & Persist
1. Click **🧪 Quick-Audit This Answer** below the latest assistant message to inspect fast embedding + lexical scores (`Overall`, `Retrieval`, `Relevance`, `Groundedness`).
2. Open **📋 Activity & Tracking** to verify the indexed source record, `Top Match %`, latency breakdown (`Retrieval ms`, `Gen ms`, `Total ms`), and cited source labels.
3. In the sidebar under **3. Vector Index Storage**, click **💾 Save** to persist `index.faiss`, `chunks.json`, `sources.json`, and `config.json` into `vectorstore_data/` (note: `chunks.json` is stored as plaintext JSON).
4. Optional: Use **🧪 RAG Evaluation → Single-Query Audit** to inspect the sentence-level grounding table (`Supported` / `Partial` / `Unsupported`).

---

## Expected Result

- Clean Markdown answers strictly reflecting `sample_profile.pdf` with exact terms preserved.
- Two intact page-level chunks visible in **Inspect Indexed Chunks**.
- Session audit trail populated in **Activity & Tracking**, exportable as CSV or JSON.
- Note: RAG Studio does **not** render expandable inline source cards directly beneath each chat message; inspect chunk text in **Knowledge Base** and citation/match metrics in **Activity & Tracking**.

# PolicyRAG — Grounded QA over Company Policies

This repository implements a clean, intern-quality Retrieval-Augmented Generation (RAG) system focused on prompt quality, grounding, and evaluation rather than UI or scale. It runs as simple Python scripts over local policy documents.

## Setup
- Python 3.10+
- Install dependencies:
  - `pip install chromadb sentence-transformers openai anthropic pypdf`
- Optional: set model keys via environment variables if you want real LLM answers
  - `OPENAI_API_KEY` for OpenAI
  - `ANTHROPIC_API_KEY` for Anthropic
  - Choose backend: `LLM_BACKEND=openai|anthropic` (default: openai)
  - Embeddings: `EMBEDDING_BACKEND=openai|sentence-transformers` (default: sentence-transformers)
  - Offline mode: set `LLM_BACKEND=local` to run without any API keys.  
    In offline mode, the system composes a grounded, citation-style summary from retrieved chunks without calling an external LLM.

## Project Structure
- `data/` sample policy documents
  - Refund, Cancellation, Shipping, Privacy
- `src/` RAG pipeline
  - [data_prep.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/data_prep.py) — load, clean, chunk, export JSONL
  - [embeddings.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/embeddings.py) — OpenAI or Sentence-Transformers embeddings
  - [vector_store.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/vector_store.py) — Chroma persistent store, semantic retrieval
  - [prompts.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/prompts.py) — initial and improved prompt templates
  - [rag.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/rag.py) — orchestration: retrieve, prompt, generate
  - [rag_cli.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/rag_cli.py) — CLI interface
  - [eval.py](file:///c:/Users/Samaya/OneDrive/Desktop/pmt/src/eval.py) — evaluation questions and rubric

## RAG Flow
1. Data Preparation
   - Load `.md`, `.txt`, `.pdf` (PDF optional; requires `pypdf`)
   - Clean whitespace
   - Chunk by words: size 400, overlap 50
   - Export to `data/processed/chunks.jsonl`
2. Indexing
   - Embed chunks (default: `sentence-transformers/all-MiniLM-L6-v2`)
   - Persist in Chroma collection (`vector_store/`)
3. Retrieval
   - Top-k semantic search with cosine distance
4. Generation
   - Build strict prompt with citations and fallback behavior
   - Call LLM (OpenAI/Anthropic). If not configured, returns safe fallback message.

## Why 400-word chunks (+50 overlap)
- Balances retrieval specificity with enough policy context for accurate quotes.
- Keeps prompt size manageable while allowing multiple chunks in context.
- Overlap helps reduce boundary cuts that could lose important sentences.

## Usage
1) Prepare data
```
python -m src.data_prep
```
2) Build index
```
python -m src.build_index
```
3) Ask a question
```
python -m src.rag_cli "Are shipping fees refundable?" --k 5 --prompt improved
```
4) Run evaluation
```
python -m src.eval
```

If Chroma cannot be installed (Windows VC++ build tools missing), the system automatically falls back to a simple local vector store (NumPy-based cosine similarity) so everything still works end-to-end.

## Prompts
Initial prompt highlights:
- Answer only from context, avoid speculation.
- Provide citations ([#]).
- State when information is missing.

Improved prompt changes:
- Stronger constraints: “citation-first”, explicitly forbid external knowledge.
- Structured output: Summary, Details (bullets + citations), Final Answer.
- Encourages quoting exact policy language and noting conflicts.

Why improved is better:
- Tighter guardrails reduce hallucination.
- Clear structure improves clarity and evaluation consistency.
- Citations-first mindset nudges the model to ground every claim.

## Edge Cases
- No context retrieved: the assistant returns “The information is not available in the provided documents.”
- Out-of-scope questions (e.g., warranties): same safe response.
- Partial answers: the assistant explains limits and cites available fragments.

## Evaluation
- Questions include fully, partially, and unanswerable cases:
  - “What is the refund window for physical products?” → fully answerable (Refund Policy)
  - “Are shipping fees refundable?” → partially (Refund Policy: non-refundable unless damaged)
  - “Can I cancel a subscription mid-cycle and get a refund?” → partially (Cancellation Policy: prevents future billing; no refunds for past periods)
  - “How long are order records retained?” → fully (Privacy Policy: 7 years)
  - “Do you sell personal data?” → fully (Privacy Policy: No)
  - “What is the warranty period for electronics?” → unanswerable
  - “Can I cancel a customized order after production begins?” → fully (Cancellation Policy: cannot)
  - “Do you ship internationally and who pays customs?” → fully (Shipping Policy: recipient pays)

Rubric (per question):
- Accuracy: ✅ / ⚠️ / ❌
- Hallucination avoidance: ✅ / ⚠️
- Clarity: ✅ / ⚠️

Run `python -m src.eval` to produce a JSON report with scores using a simple heuristic:
- Requires citations for grounded claims
- Expects “not available…” for unanswerable questions
- Checks minimal length for clarity

## Trade-offs
- Chroma chosen for simplicity and local persistence; FAISS is excellent but heavier to set up cross-platform.
- Sentence-Transformers default for embeddings to avoid API keys; OpenAI embeddings optional for consistency.
- CLI-focused with minimal dependencies; no UI.
- Simple evaluation heuristics; real grading would require gold answers and automated comparison.

## Improvements with More Time
- Add JSON-schema validated outputs to enforce structure.
- Compare prompt versions side-by-side automatically in the evaluation.
- Better citation extraction (map exact lines, not just block indices).
- Integrate PDF table handling and richer cleaning.
- Add tests and CI, plus a `requirements.txt`.

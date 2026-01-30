import os
import re
from pathlib import Path
from typing import List, Dict, Tuple
from .vector_store import ChromaStore
from .prompts import format_context, render_prompt


class LLMClient:
    def __init__(self, backend: str | None = None):
        if backend:
            self.backend = backend
        else:
            env_backend = os.getenv("LLM_BACKEND")
            if env_backend:
                self.backend = env_backend
            else:
                if os.getenv("OPENAI_API_KEY"):
                    self.backend = "openai"
                elif os.getenv("ANTHROPIC_API_KEY"):
                    self.backend = "anthropic"
                else:
                    self.backend = "local"
        self._openai = None
        self._anthropic = None

    def _ensure_openai(self):
        if self._openai is None:
            from openai import OpenAI  # type: ignore
            self._openai = OpenAI()

    def _ensure_anthropic(self):
        if self._anthropic is None:
            import anthropic  # type: ignore
            self._anthropic = anthropic.Anthropic()

    def generate(self, prompt: str) -> str:
        try:
            if self.backend == "anthropic":
                self._ensure_anthropic()
                msg = self._anthropic.messages.create(
                    model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
                    max_tokens=800,
                    temperature=0,
                    messages=[{"role": "user", "content": prompt}],
                )
                return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
            else:
                self._ensure_openai()
                resp = self._openai.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    temperature=0,
                    messages=[{"role": "system", "content": "You are a careful assistant."}, {"role": "user", "content": prompt}],
                )
                return resp.choices[0].message.content
        except Exception:
            return "The information is not available in the provided documents."


def retrieve(store: ChromaStore, question: str, k: int) -> List[Tuple[str, Dict, float]]:
    hits = store.query(question, top_k=k)
    return hits


def _local_compose(question: str, hits: List[Tuple[str, Dict, float]]) -> str:
    tokens = [w.lower() for w in re.findall(r"\w+", question) if len(w) >= 5]
    parts = []
    overlap = 0
    for i, (text, meta, _) in enumerate(hits[:3]):
        snippet = text.strip()
        parts.append(f"- [{i+1}] {snippet[:300]}")
        snippet_words = set(re.findall(r"\w+", snippet.lower()))
        if any(t in snippet_words for t in tokens):
            overlap += 1
    summary = "Relevant excerpts from policy documents."
    if overlap == 0:
        final = "The information is not available in the provided documents."
    else:
        final = "Grounded in the cited policy excerpts [1..3]."
    details = "\n".join(parts)
    return f"Summary\n{summary}\n\nDetails\n{details}\n\nFinal Answer\n{final}"


def _detect_backend() -> str:
    env_backend = os.getenv("LLM_BACKEND")
    if env_backend:
        return env_backend
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "local"


def answer(question: str, version: str = "improved", k: int = 5) -> Dict:
    root = Path(__file__).resolve().parents[1]
    store = ChromaStore(persist_dir=root / "vector_store")
    hits = retrieve(store, question, k)
    if not hits:
        return {
            "question": question,
            "answer": "The information is not available in the provided documents.",
            "citations": [],
            "retrieved": [],
        }
    backend = _detect_backend()
    if backend == "local":
        out = _local_compose(question, hits)
    else:
        formatted_ctx = format_context(hits)
        prompt = render_prompt(question, formatted_ctx, version=version)
        llm = LLMClient()
        out = llm.generate(prompt)
    citations = [i + 1 for i in range(min(len(hits), 3))]
    return {"question": question, "answer": out, "citations": citations, "retrieved": hits}

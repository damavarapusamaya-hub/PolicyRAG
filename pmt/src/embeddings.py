from typing import List, Sequence
import os


class Embedder:
    def __init__(self, backend: str | None = None):
        self.backend = backend or os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
        self._st_model = None
        self._openai_client = None

    def _ensure_st(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def _ensure_openai(self):
        if self._openai_client is None:
            from openai import OpenAI  # type: ignore
            self._openai_client = OpenAI()

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if self.backend == "openai":
            self._ensure_openai()
            resp = self._openai_client.embeddings.create(model="text-embedding-3-small", input=list(texts))
            return [e.embedding for e in resp.data]
        else:
            self._ensure_st()
            vecs = self._st_model.encode(list(texts), normalize_embeddings=True)
            return [v.tolist() for v in vecs]

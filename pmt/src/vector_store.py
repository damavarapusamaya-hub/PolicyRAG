from typing import List, Dict, Tuple
from pathlib import Path
import json
import os
import numpy as np  # type: ignore
from .embeddings import Embedder


class ChromaStore:
    def __init__(self, persist_dir: Path):
        self.persist_dir = persist_dir
        self.embedder = Embedder()
        self._use_chroma = False
        try:
            import chromadb  # type: ignore
            self.client = chromadb.PersistentClient(path=str(persist_dir))
            self.collection = self.client.get_or_create_collection(name="policy_docs")
            self._use_chroma = True
        except Exception:
            self.client = None
            self.collection = None
            (self.persist_dir / "simple").mkdir(parents=True, exist_ok=True)
            self.simple_index = self.persist_dir / "simple" / "index.json"
            self.simple_emb = self.persist_dir / "simple" / "embeddings.npy"

    def build(self, chunks: List[Dict]) -> None:
        ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [{"doc_id": c["doc_id"], "source": c["source"]} for c in chunks]
        embeddings = self.embedder.embed(texts)
        if self._use_chroma:
            self.collection.add(ids=ids, metadatas=metadatas, documents=texts, embeddings=embeddings)
        else:
            data = [{"id": i, "text": t, "meta": m} for i, t, m in zip(ids, texts, metadatas)]
            self.simple_index.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            np.save(self.simple_emb, np.array(embeddings, dtype=np.float32))

    def query(self, question: str, top_k: int = 5) -> List[Tuple[str, Dict, float]]:
        q_emb = self.embedder.embed([question])[0]
        if self._use_chroma:
            results = self.collection.query(query_embeddings=[q_emb], n_results=top_k)
            hits = []
            for i in range(len(results["ids"][0])):
                hits.append(
                    (
                        results["documents"][0][i],
                        results["metadatas"][0][i],
                        float(results["distances"][0][i]),
                    )
                )
            return hits
        else:
            data = json.loads(self.simple_index.read_text(encoding="utf-8"))
            emb = np.load(self.simple_emb)
            q = np.array(q_emb, dtype=np.float32)
            emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
            q_norm = q / (np.linalg.norm(q) + 1e-12)
            sims = emb_norm @ q_norm
            order = np.argsort(-sims)[:top_k]
            hits = []
            for i in order.tolist():
                item = data[i]
                dist = float(1.0 - sims[i])
                hits.append((item["text"], item["meta"], dist))
            return hits

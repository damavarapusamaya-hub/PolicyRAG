import json
from pathlib import Path
from .vector_store import ChromaStore


def load_chunks(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def main():
    root = Path(__file__).resolve().parents[1]
    chunks_path = root / "data" / "processed" / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing {chunks_path}. Run data_prep.py first.")
    chunks = load_chunks(chunks_path)
    store = ChromaStore(persist_dir=root / "vector_store")
    store.build(chunks)
    print(f"Built index with {len(chunks)} chunks at {store.persist_dir}")


if __name__ == "__main__":
    main()

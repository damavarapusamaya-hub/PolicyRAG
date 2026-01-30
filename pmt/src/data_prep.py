import os
import json
from pathlib import Path
from typing import List, Dict, Iterable


def read_text_file(path: Path) -> str:
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".pdf":
        try:
            import pypdf  # type: ignore
        except Exception:
            return ""
        text = []
        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text)
    return ""


def clean_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def chunk_text(words: List[str], chunk_size: int = 400, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    n = len(words)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(" ".join(words[start:end]))
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def prepare_documents(data_dir: Path) -> List[Dict]:
    docs = []
    for path in sorted(data_dir.glob("*")):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        raw = read_text_file(path)
        if not raw:
            continue
        cleaned = clean_text(raw)
        words = cleaned.split()
        chunks = chunk_text(words)
        for idx, chunk in enumerate(chunks):
            docs.append(
                {
                    "doc_id": path.stem,
                    "chunk_id": f"{path.stem}-{idx}",
                    "source": str(path),
                    "text": chunk,
                }
            )
    return docs


def save_jsonl(items: Iterable[Dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    out_path = root / "data" / "processed" / "chunks.jsonl"
    docs = prepare_documents(data_dir)
    save_jsonl(docs, out_path)
    print(f"Prepared {len(docs)} chunks -> {out_path}")


if __name__ == "__main__":
    main()

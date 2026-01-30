from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from .rag import answer
from . import data_prep as dp
from . import build_index as bi

app = FastAPI()

def ensure_index() -> None:
    root = Path(__file__).resolve().parents[1]
    chunks = root / "data" / "processed" / "chunks.jsonl"
    idx_dir = root / "vector_store" / "simple"
    if not chunks.exists():
        dp.main()
    if not idx_dir.exists():
        bi.main()

@app.get("/ask")
def ask(q: str, k: int = 5, prompt: str = "improved"):
    ensure_index()
    res = answer(q, version=prompt, k=k)
    return JSONResponse(res)

@app.get("/")
def root():
    return {"status": "ok", "routes": ["/ask?q=...&k=5&prompt=improved"]}

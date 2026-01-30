import argparse
import json
from pathlib import Path
from .rag import answer


def main():
    parser = argparse.ArgumentParser(description="RAG-based QA over policy documents")
    parser.add_argument("question", type=str, help="User question")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval")
    parser.add_argument("--prompt", type=str, choices=["initial", "improved"], default="improved")
    args = parser.parse_args()
    result = answer(args.question, version=args.prompt, k=args.k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

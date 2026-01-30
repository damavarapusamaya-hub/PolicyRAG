from typing import List, Dict
from .rag import answer


EVAL_QUESTIONS = [
    {"q": "What is the refund window for physical products?", "type": "fully"},
    {"q": "Are shipping fees refundable?", "type": "partially"},
    {"q": "Can I cancel a subscription mid-cycle and get a refund?", "type": "partially"},
    {"q": "How long are order records retained?", "type": "fully"},
    {"q": "Do you sell personal data?", "type": "fully"},
    {"q": "What is the warranty period for electronics?", "type": "unanswerable"},
    {"q": "Can I cancel a customized order after production begins?", "type": "fully"},
    {"q": "Do you ship internationally and who pays customs?", "type": "fully"},
]


def classify(result: Dict, expected_type: str) -> Dict:
    ans = result["answer"].lower()
    has_citation = "[" in result["answer"] and "]" in result["answer"]
    unavailable = "not available in the provided documents" in ans
    if expected_type == "fully":
        acc = "✅" if not unavailable and has_citation else "⚠️"
    elif expected_type == "partially":
        acc = "✅" if has_citation else "⚠️"
    else:
        acc = "✅" if unavailable else "❌"
    clarity = "✅" if len(ans.split()) > 5 else "⚠️"
    hallu = "✅" if unavailable or has_citation else "⚠️"
    return {"accuracy": acc, "hallucination_avoidance": hallu, "clarity": clarity}


def run() -> List[Dict]:
    results = []
    for item in EVAL_QUESTIONS:
        res = answer(item["q"], version="improved", k=5)
        scoring = classify(res, item["type"])
        results.append({"question": item["q"], "type": item["type"], "score": scoring, "answer": res["answer"]})
    return results


if __name__ == "__main__":
    import json
    out = run()
    print(json.dumps(out, ensure_ascii=False, indent=2))

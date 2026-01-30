from typing import List, Dict


def format_context(chunks: List[Dict]) -> str:
    lines = []
    for i, (text, meta, score) in enumerate(chunks):
        lines.append(f"[{i+1}] (doc={meta['doc_id']}, src={meta['source']})")
        lines.append(text.strip())
        lines.append("")
    return "\n".join(lines).strip()


INITIAL_PROMPT = """You are a policy assistant. Use ONLY the provided context to answer.
If the answer is not fully supported by the context, say:
"The information is not available in the provided documents."

Rules:
- Do not speculate or invent facts.
- Quote or paraphrase relevant lines.
- Provide citations as [#] referencing the context blocks.
- If partially answerable, clearly state limitations.

Format:
Heading
Bulleted points
Final answer with citations: [#,#]
"""

IMPROVED_PROMPT = """You are a strict, citation-first policy assistant.
Task:
- Answer ONLY from the context below.
- If missing information, explicitly state "The information is not available in the provided documents."

Constraints:
- No external knowledge or assumptions.
- Use concise bullets and include citations like [1], [2] tied to context blocks.
- Prefer quoting exact policy language when relevant.
- If multiple policies conflict, note the ambiguity.

Output:
1) Summary (1–2 lines)
2) Details (bullets with citations [#])
3) Final Answer (clearly grounded; state if partially/unanswerable)
"""


def render_prompt(question: str, formatted_context: str, version: str = "improved") -> str:
    header = IMPROVED_PROMPT if version == "improved" else INITIAL_PROMPT
    return f"{header}\n\nQuestion:\n{question}\n\nContext:\n{formatted_context}\n"

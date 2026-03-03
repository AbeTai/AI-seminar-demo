from __future__ import annotations

import os
from typing import List


def build_context(chunks: List[str]) -> str:
    parts = []
    for i, c in enumerate(chunks):
        parts.append(f"[Chunk {i}]\n{c}")
    return "\n\n".join(parts)


def answer_extractive(question: str, chunks: List[str]) -> str:
    # A very naive extractive approach: return the most relevant sentences
    # For demo purpose: join top chunks trimmed.
    joined = " \n".join(chunks)
    # Trim to a reasonable length
    if len(joined) > 1200:
        joined = joined[:1200] + "..."
    return f"(Extractive demo) Based on context, here's a concise answer candidate:\n\n{joined}"


def answer_openai(question: str, context: str, model: str, system_prompt: str) -> str:
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    msg = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Use the context to answer concisely.\n\nContext:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
        max_tokens=400,
    )
    return msg.choices[0].message.content or ""


def answer_openai_system_only(system_content: str, model: str) -> str:
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    msg = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": "Answer concisely."},
        ],
        temperature=0.2,
        max_tokens=400,
    )
    return msg.choices[0].message.content or ""


def answer_gemini_system_only(system_content: str, model: str) -> str:
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    genai.configure(api_key=api_key)
    gmodel = genai.GenerativeModel(model)
    resp = gmodel.generate_content(system_content)
    try:
        return getattr(resp, "text", None) or (resp.candidates[0].content.parts[0].text if resp.candidates else "")
    except Exception:
        return ""

#!/usr/bin/env python3
"""Query rewrite (День 23): улучшаем запрос ПЕРЕД поиском.

Два метода (+ none):
  * expand — DeepSeek переформулирует вопрос в лаконичный поисковый запрос,
    добавляя ключевые термины/синонимы. Ищем по нему.
  * hyde  — DeepSeek генерирует короткий ГИПОТЕТИЧЕСКИЙ ответ; ищем по его
    эмбеддингу (Hypothetical Document Embeddings). Часто лучше на размытых
    вопросах: гипотетический ответ «похож» на реальный релевантный чанк.

Возвращаем текст, по которому НАДО ЭМБЕДДИТЬ запрос при поиске (search_text),
плюс инфо для отображения (что и как переписали).
"""

from __future__ import annotations

from llm_client import chat

_EXPAND_SYS = (
    "You rewrite a user's question into a concise search query for retrieving "
    "passages from a security textbook. Add key technical terms and synonyms. "
    "Return ONLY the rewritten query, one line, no explanations."
)

_HYDE_SYS = (
    "You are a security expert. Write a short, factual hypothetical answer "
    "(2-3 sentences) to the question, as it might appear in a textbook. "
    "Return ONLY the passage, no preamble."
)


def rewrite_query(question: str, method: str) -> dict:
    """Вернуть {method, original, search_text, generated}.
    search_text — то, по чему эмбеддить запрос при поиске."""
    method = (method or "none").lower()
    if method == "expand":
        rq = chat([{"role": "system", "content": _EXPAND_SYS},
                   {"role": "user", "content": question}],
                  label="rewrite:expand", max_tokens=120).strip()
        return {"method": "expand", "original": question,
                "search_text": rq or question, "generated": rq}
    if method == "hyde":
        hy = chat([{"role": "system", "content": _HYDE_SYS},
                   {"role": "user", "content": question}],
                  label="rewrite:hyde", max_tokens=200).strip()
        # ищем по гипотетическому ответу; если пусто — по вопросу
        return {"method": "hyde", "original": question,
                "search_text": hy or question, "generated": hy}
    return {"method": "none", "original": question,
            "search_text": question, "generated": ""}

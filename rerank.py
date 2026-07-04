#!/usr/bin/env python3
"""Второй этап RAG (День 23): реранк + фильтрация.

После поиска (этап 1 — bi-encoder, косинус по всему индексу) переупорядочиваем
и отсекаем нерелевантные чанки. Все методы дают нормированный скор в [0,1],
поэтому единый порог threshold работает одинаково.

Методы (переключаемы):
  * cross_encoder — модель ms-marco-MiniLM (fastembed) оценивает пару
    (запрос, чанк); logit → sigmoid → [0,1]. Точнее bi-encoder'а.
  * threshold     — без модели: берём косинус из поиска как скор (отсечка).
  * llm           — DeepSeek оценивает релевантность каждого чанка 0–10 → /10.

Возвращаем (kept, scored):
  scored — все чанки с проставленным rerank_score (для вида «до фильтра»);
  kept   — прошедшие порог, топ-k_after, перемаркированные [S1..Sn].
"""

from __future__ import annotations

import json
import math
import re

from config import CROSS_ENCODER_MODEL
from llm_client import chat

# Мини-стоп-слова (англ.+рус.), чтобы keyword-оверлап считал по значимым терминам.
_STOP = set((
    "the a an of to in on at for and or is are was were be been being with by "
    "as it its this that these those from into what which how does do can may "
    "you your we our they their he she его как что это для или под над при без "
    "если чтобы также этот эта эти то из по на в о и а но да не ну же ли бы"
).split())

_CE = None


def _cross_encoder():
    global _CE
    if _CE is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        _CE = TextCrossEncoder(CROSS_ENCODER_MODEL)
    return _CE


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _score_cross(query: str, texts: list[str]) -> list[float]:
    logits = list(_cross_encoder().rerank(query, texts))
    return [_sigmoid(float(x)) for x in logits]


def _score_llm(query: str, texts: list[str]) -> list[float]:
    numbered = "\n\n".join(f"[{i+1}] {t[:400]}" for i, t in enumerate(texts))
    sys = ("You rate how relevant each passage is to the question on a 0-10 "
           "scale. Return ONLY a JSON array of integers (one per passage, in "
           "order), e.g. [8,2,5].")
    user = f"Question: {query}\n\nPassages:\n{numbered}"
    raw = chat([{"role": "system", "content": sys},
                {"role": "user", "content": user}],
               label="rerank:llm", max_tokens=200).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("["):raw.rfind("]") + 1]
    try:
        arr = json.loads(raw)
        vals = [max(0.0, min(1.0, float(x) / 10.0)) for x in arr]
    except (json.JSONDecodeError, ValueError, TypeError):
        vals = []
    # выравниваем длину под число чанков
    if len(vals) < len(texts):
        vals += [0.0] * (len(texts) - len(vals))
    return vals[:len(texts)]


def _terms(s: str) -> set:
    return {w for w in re.findall(r"[a-zа-яё0-9]+", s.lower())
            if len(w) >= 3 and w not in _STOP}


def _score_keyword(query: str, texts: list[str]) -> list[float]:
    """Эвристика: доля УНИКАЛЬНЫХ значимых терминов запроса, встретившихся в
    чанке (query-term coverage) → [0,1]. Ловит точные термины/аббревиатуры,
    которые dense-поиск иногда упускает."""
    qt = _terms(query)
    if not qt:
        return [0.0] * len(texts)
    return [len(qt & _terms(t)) / len(qt) for t in texts]


def rerank(method: str, query: str, sources: list, k_after: int,
           threshold: float) -> tuple[list, list]:
    if not sources:
        return [], []
    texts = [s.text for s in sources]
    if method == "cross_encoder":
        scores = _score_cross(query, texts)
    elif method == "llm":
        scores = _score_llm(query, texts)
    elif method == "keyword":
        scores = _score_keyword(query, texts)
    else:  # threshold — берём косинус из поиска (clip в [0,1])
        scores = [max(0.0, min(1.0, s.score)) for s in sources]

    for s, sc in zip(sources, scores):
        s.rerank_score = round(float(sc), 3)

    scored = sorted(sources, key=lambda s: -(s.rerank_score or 0))
    kept = [s for s in scored if (s.rerank_score or 0) >= threshold][:k_after]
    for i, s in enumerate(kept, 1):     # перемаркировка прошедших
        s.label = f"S{i}"
    return kept, scored

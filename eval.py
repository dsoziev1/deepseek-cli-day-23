#!/usr/bin/env python3
"""Автоматический анализ (День 23): ТРИ режима — Без RAG / RAG / RAG+.

RAG+ = query rewrite → поиск K_before → реранк → фильтр по порогу → K_after.
Судья DeepSeek оценивает каждый из трёх ответов по осям корректность/полнота
(0–100) относительно эталонного ответа и выбирает лучший режим.
"""

from __future__ import annotations

import json

from rag import ask
from llm_client import chat
from config import (has_deepseek, DEFAULT_K_BEFORE, DEFAULT_K_AFTER,
                    DEFAULT_THRESHOLD, DEFAULT_RERANK_METHOD,
                    DEFAULT_REWRITE_METHOD)

_JUDGE_SYS = (
    "You are a strict examiner. You are given a question, the EXPECTED ANSWER, "
    "and THREE candidate answers (NO-RAG, RAG, RAG+). Rate EACH candidate on "
    "two axes from 0 to 100: correctness (factually right vs expected) and "
    "completeness (covers the key points). Then pick the best mode. Respond "
    'STRICTLY as JSON: {"norag_correct":int,"norag_complete":int,'
    '"rag_correct":int,"rag_complete":int,"ragplus_correct":int,'
    '"ragplus_complete":int,"best":"ragplus|rag|norag|equal","comment":"short"}.'
)

_INT_KEYS = ("norag_correct", "norag_complete", "rag_correct", "rag_complete",
             "ragplus_correct", "ragplus_complete")


def _grade(question, expected, norag, rag_answer, ragplus_answer) -> dict:
    user = (f"Question: {question}\n\nExpected answer: {expected}\n\n"
            f"NO-RAG answer:\n{norag[:1000]}\n\n"
            f"RAG answer:\n{rag_answer[:1000]}\n\n"
            f"RAG+ answer:\n{ragplus_answer[:1000]}")
    raw = chat([{"role": "system", "content": _JUDGE_SYS},
                {"role": "user", "content": user}], label="judge").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):raw.rfind("}") + 1]
    try:
        g = json.loads(raw)
        for kk in _INT_KEYS:
            g[kk] = int(g.get(kk, 0))
        return g
    except (json.JSONDecodeError, ValueError, TypeError):
        return {kk: 0 for kk in _INT_KEYS} | {"best": "equal",
                                              "comment": f"unparsed: {raw[:80]}"}


_RR_JUDGE_SYS = (
    "You are a strict examiner. You are given a question, the EXPECTED ANSWER, "
    "and several candidate answers, each labeled by the reranker method that "
    "produced it. Rate EACH candidate on correctness (0-100) and completeness "
    "(0-100) vs the expected answer, then pick the best method. Respond STRICTLY "
    'as JSON: {"scores":{"<label>":{"correctness":int,"completeness":int}},'
    '"best":"<label>","comment":"short reason"}.'
)


def grade_rerankers(question: str, expected: str, results: list) -> dict:
    """Оценить ответы всех реранкеров одним вызовом судьи. Мутирует results,
    дописывая correctness/completeness каждому; возвращает {best, comment}."""
    if not (has_deepseek() and expected):
        return {"best": None, "comment": "нет ключа/ожидания — оценка пропущена"}
    listing = "\n\n".join(f"[{r['method']}]\n{r['answer'][:900]}" for r in results)
    user = (f"Question: {question}\n\nExpected answer: {expected}\n\n"
            f"Candidate answers:\n{listing}")
    raw = chat([{"role": "system", "content": _RR_JUDGE_SYS},
                {"role": "user", "content": user}], label="judge:rerankers").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):raw.rfind("}") + 1]
    try:
        g = json.loads(raw)
        scores = g.get("scores", {})
    except (json.JSONDecodeError, ValueError, TypeError):
        g, scores = {"best": None, "comment": f"unparsed: {raw[:80]}"}, {}
    for r in results:
        sc = scores.get(r["method"], {})
        r["correctness"] = int(sc.get("correctness", 0)) if sc else None
        r["completeness"] = int(sc.get("completeness", 0)) if sc else None
    return {"best": g.get("best"), "comment": g.get("comment", "")}


def evaluate_one(q: dict, index_name: str, k: int = 5, cfg: dict | None = None) -> dict:
    cfg = cfg or {}
    res = ask(index_name, q["question"], "all", k, q.get("scope", ""),
              k_before=int(cfg.get("k_before", DEFAULT_K_BEFORE)),
              k_after=int(cfg.get("k_after", DEFAULT_K_AFTER)),
              threshold=float(cfg.get("threshold", DEFAULT_THRESHOLD)),
              rerank_method=cfg.get("rerank_method", DEFAULT_RERANK_METHOD),
              rewrite_method=cfg.get("rewrite_method", DEFAULT_REWRITE_METHOD))
    norag = res.get("norag", "")
    rag = res.get("rag", {})
    ragp = res.get("rag_plus", {})
    out = {
        "id": q.get("id"),
        "question": q["question"],
        "expected_answer": q.get("expected_answer", ""),
        "scope": q.get("scope", ""),
        "norag_answer": norag,
        "rag_answer": rag.get("answer", ""),
        "rag_sources": rag.get("sources", []),
        "ragplus_answer": ragp.get("answer", ""),
        "ragplus_sources": ragp.get("sources", []),
        "ragplus_scored": ragp.get("scored", []),
        "rewrite": ragp.get("rewrite", {}),
        "ragplus_meta": {"k_before": ragp.get("k_before"),
                         "k_after": ragp.get("k_after"),
                         "threshold": ragp.get("threshold"),
                         "rerank_method": ragp.get("rerank_method"),
                         "scope_applied": ragp.get("scope_applied")},
        "rag_system": rag.get("system", ""),
        "ragplus_prompt": ragp.get("prompt", ""),
        "ragplus_system": ragp.get("system", ""),
    }
    if has_deepseek() and q.get("expected_answer"):
        out["grade"] = _grade(q["question"], q["expected_answer"], norag,
                              rag.get("answer", ""), ragp.get("answer", ""))
    return out


if __name__ == "__main__":
    import argparse
    from questions import all_questions
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="cissp__structure__fastembed__p1-1361")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    for q in all_questions()[:3]:
        r = evaluate_one(q, args.index, args.k)
        g = r.get("grade", {})
        print(f"\nQ: {q['question']}")
        print(f"  norag {g.get('norag_correct')}/{g.get('norag_complete')} | "
              f"rag {g.get('rag_correct')}/{g.get('rag_complete')} | "
              f"rag+ {g.get('ragplus_correct')}/{g.get('ragplus_complete')} | "
              f"best={g.get('best')}")

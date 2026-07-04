#!/usr/bin/env python3
"""Ядро RAG (День 22): вопрос → поиск чанков → контекст → ответ LLM.

Два режима:
  * norag — вопрос напрямую в DeepSeek (ответ из «памяти» модели);
  * rag   — top-k чанков из индекса помечаются [S1..Sk], собираются в контекст,
            модель обязана отвечать ТОЛЬКО по ним и ставить inline-цитаты [Sn].

Источники цитирования (из метаданных чанка): source (книга), section (глава),
page_start/end (страница PDF), chunk_id (машинная трассируемость), сам текст.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, asdict

import numpy as np

from embeddings import Embedder
from index_io import load, LoadedIndex
from llm_client import chat
from rewrite import rewrite_query
from rerank import rerank
from config import (DEFAULT_K_BEFORE, DEFAULT_K_AFTER, DEFAULT_THRESHOLD,
                    DEFAULT_RERANK_METHOD, DEFAULT_REWRITE_METHOD,
                    RERANK_METHODS)

# --- кэш эмбеддеров и индексов (грузим один раз на процесс) ------------------
_EMBEDDERS: dict[str, Embedder] = {}
_INDEXES: dict[str, LoadedIndex] = {}


def get_index(name: str) -> LoadedIndex:
    if name not in _INDEXES:
        _INDEXES[name] = load(name)
    return _INDEXES[name]


def get_embedder(name: str) -> Embedder:
    if name not in _EMBEDDERS:
        _EMBEDDERS[name] = Embedder(name)
    return _EMBEDDERS[name]


@dataclass
class Source:
    label: str          # "S1"
    chunk_id: str
    source: str
    section: str | None
    page_start: int
    page_end: int
    score: float                       # косинус из поиска (этап 1)
    text: str
    rerank_score: float | None = None  # нормированный скор реранка (этап 2)

    def citation(self) -> str:
        """Короткая ссылка: CISSP · Chapter 16 · с.806."""
        sec = self.section or "—"
        pg = (f"с.{self.page_start}" if self.page_start == self.page_end
              else f"с.{self.page_start}-{self.page_end}")
        return f"{self.source} · {sec} · {pg}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation()
        return d


# --- поиск -----------------------------------------------------------------

def _match_scope(section: str | None, scope: str) -> bool:
    """Попадает ли раздел чанка в область поиска (глава). Пусто = вся книга."""
    if not scope:
        return True
    sec = (section or "").lower()
    sc = scope.strip().lower()
    m_scope = re.findall(r"chapter\s*(\d+)", sc)
    m_sec = re.findall(r"chapter\s*(\d+)", sec)
    if m_scope and m_sec and m_scope[0] == m_sec[0]:
        return True
    return sc in sec


def retrieve(index_name: str, question: str, k: int = 5,
             scope: str = "") -> tuple[list[Source], dict]:
    """Вернуть (источники, meta). scope — область поиска: имя главы/раздела
    (pre-filter по метаданным) или пусто = поиск по всему индексу.

    meta = {scope, scope_applied, n_candidates} — применился ли фильтр
    (на индексах без разделов, напр. fixed, section=null → фильтр невозможен,
    тихо ищем по всему и ставим scope_applied=False)."""
    idx = get_index(index_name)
    embedder = get_embedder(idx.manifest["embedder"])
    qv = embedder.embed_query(question)
    scope = (scope or "").strip()

    cand = None
    scope_applied = False
    if scope:
        cand = [i for i, r in enumerate(idx.rows)
                if _match_scope(r.get("section"), scope)]
        if cand:
            scope_applied = True
        else:
            cand = None  # ничего не подошло -> ищем по всему

    if cand is not None:                       # поиск ВНУТРИ выбранного раздела
        sub = idx.vectors[cand]
        sc = sub @ qv
        order = np.argsort(-sc)[:k]
        pairs = [(float(sc[j]), cand[int(j)]) for j in order]
    elif idx.faiss_index is not None:          # весь индекс через FAISS
        D, I = idx.faiss_index.search(qv.reshape(1, -1).astype(np.float32), k)
        pairs = [(float(D[0][j]), int(I[0][j]))
                 for j in range(len(I[0])) if I[0][j] != -1]
    else:                                       # весь индекс numpy-перебором
        scores = idx.vectors @ qv
        top = np.argsort(-scores)[:k]
        pairs = [(float(scores[i]), int(i)) for i in top]

    sources = []
    for n, (score, ridx) in enumerate(pairs, 1):
        r = idx.rows[ridx]
        sources.append(Source(
            label=f"S{n}", chunk_id=r["chunk_id"], source=r["source"],
            section=r.get("section"), page_start=r["page_start"],
            page_end=r["page_end"], score=round(score, 3), text=r["text"]))
    meta = {"scope": scope, "scope_applied": scope_applied,
            "n_candidates": len(cand) if cand is not None else len(idx.rows)}
    return sources, meta


def build_context(sources: list[Source]) -> str:
    """Контекст для LLM: каждый чанк с меткой [Sn] и краткой ссылкой."""
    blocks = []
    for s in sources:
        blocks.append(f"[{s.label}] ({s.citation()})\n{s.text}")
    return "\n\n".join(blocks)


# --- промпты ---------------------------------------------------------------

_NORAG_SYS = ("You are an information security (CISSP) expert. Answer the "
              "question concisely and to the point, using your own knowledge.")

_RAG_SYS = (
    "You answer the question STRICTLY from the provided sources. Rules:\n"
    "1) Use only facts from the blocks [S1], [S2], … — do not add anything.\n"
    "2) After each statement, add an inline citation of the source label, e.g. [S1].\n"
    "3) If the sources do not contain the answer, say honestly: "
    "\"The sources do not contain the answer.\"\n"
    "4) Answer in the language of the question, concisely and precisely."
)


# --- ответы ----------------------------------------------------------------

def answer_norag(question: str) -> str:
    return chat([{"role": "system", "content": _NORAG_SYS},
                 {"role": "user", "content": question}], label="norag")


def answer_rag(question: str, index_name: str, k: int = 5,
               scope: str = "") -> dict:
    sources, meta = retrieve(index_name, question, k, scope)
    context = build_context(sources)
    user = (f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer per the rules, with [Sn] citations.")
    ans = chat([{"role": "system", "content": _RAG_SYS},
                {"role": "user", "content": user}], label="rag")
    # context/prompt/system — для панели «RAG-данные» (что нашли и что отправили)
    return {"answer": ans, "sources": [s.to_dict() for s in sources],
            "context": context, "prompt": user, "system": _RAG_SYS,
            "scope": meta["scope"], "scope_applied": meta["scope_applied"],
            "n_candidates": meta["n_candidates"]}


def answer_rag_plus(question: str, index_name: str,
                    k_before: int = DEFAULT_K_BEFORE,
                    k_after: int = DEFAULT_K_AFTER,
                    threshold: float = DEFAULT_THRESHOLD,
                    rerank_method: str = DEFAULT_RERANK_METHOD,
                    rewrite_method: str = DEFAULT_REWRITE_METHOD,
                    scope: str = "") -> dict:
    """Улучшенный RAG: query rewrite → поиск K_before → реранк → фильтр по
    порогу → K_after → ответ. Возвращает и отфильтрованные источники, и все
    оценённые (для сравнения «до/после»), и текст переписанного запроса."""
    rw = rewrite_query(question, rewrite_method)
    pool, meta = retrieve(index_name, rw["search_text"], k_before, scope)
    kept, scored = rerank(rerank_method, question, pool, k_after, threshold)

    context = build_context(kept)
    user = (f"Sources:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer per the rules, with [Sn] citations.")
    ans = chat([{"role": "system", "content": _RAG_SYS},
                {"role": "user", "content": user}], label="rag_plus")
    return {"answer": ans,
            "sources": [s.to_dict() for s in kept],
            "scored": [s.to_dict() for s in scored],
            "context": context, "prompt": user, "system": _RAG_SYS,
            "rewrite": rw, "rerank_method": rerank_method,
            "k_before": len(pool), "k_after": len(kept), "threshold": threshold,
            "scope": meta["scope"], "scope_applied": meta["scope_applied"]}


def analyze_rerankers(question: str, index_name: str,
                      k_before: int = DEFAULT_K_BEFORE,
                      k_after: int = DEFAULT_K_AFTER,
                      threshold: float = DEFAULT_THRESHOLD,
                      rewrite_method: str = DEFAULT_REWRITE_METHOD,
                      scope: str = "", methods: list | None = None,
                      trace_buf: list | None = None) -> dict:
    """Прогнать ОДИН вопрос ВСЕМИ реранкерами на ОДНОМ И ТОМ ЖЕ найденном
    наборе (retrieval один раз) — сравнение отражает ТОЛЬКО разницу реранкеров.
    Ответы генерируются ПАРАЛЛЕЛЬНО (они независимы) → быстрее."""
    from concurrent.futures import ThreadPoolExecutor
    from llm_client import trace_bind
    methods = methods or list(RERANK_METHODS.keys())
    rw = rewrite_query(question, rewrite_method)
    pool, meta = retrieve(index_name, rw["search_text"], k_before, scope)

    def run(m):
        if trace_buf is not None:      # рабочий поток пишет в общий буфер трассы
            trace_bind(trace_buf)
        srcs = copy.deepcopy(pool)     # свежая копия под каждый метод
        kept, scored = rerank(m, question, srcs, k_after, threshold)
        context = build_context(kept)
        user = (f"Sources:\n{context}\n\n"
                f"Question: {question}\n\n"
                f"Answer per the rules, with [Sn] citations.")
        ans = chat([{"role": "system", "content": _RAG_SYS},
                    {"role": "user", "content": user}], label=f"rag_plus:{m}")
        return {"method": m, "answer": ans, "k_after": len(kept),
                "sources": [s.to_dict() for s in kept],
                "scored": [s.to_dict() for s in scored]}

    with ThreadPoolExecutor(max_workers=len(methods)) as ex:
        results = list(ex.map(run, methods))       # порядок сохраняется
    return {"question": question, "rewrite": rw, "k_before": len(pool),
            "k_after": k_after, "threshold": threshold, "scope": meta["scope"],
            "scope_applied": meta["scope_applied"], "results": results}


def ask(index_name: str, question: str, mode: str, k: int = 5, scope: str = "",
        *, k_before: int = DEFAULT_K_BEFORE, k_after: int = DEFAULT_K_AFTER,
        threshold: float = DEFAULT_THRESHOLD,
        rerank_method: str = DEFAULT_RERANK_METHOD,
        rewrite_method: str = DEFAULT_REWRITE_METHOD) -> dict:
    """Единая точка: mode in {norag, rag, rag_plus, all}."""
    out = {"question": question, "mode": mode, "index": index_name}
    if mode in ("norag", "all"):
        out["norag"] = answer_norag(question)
    if mode in ("rag", "all"):
        out["rag"] = answer_rag(question, index_name, k, scope)
    if mode in ("rag_plus", "all"):
        out["rag_plus"] = answer_rag_plus(
            question, index_name, k_before, k_after, threshold,
            rerank_method, rewrite_method, scope)
    return out

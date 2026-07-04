#!/usr/bin/env python3
"""Загрузка готовых индексов из общей папки (День 22).

Индексы собраны в дне 21 и лежат в SHARED_DIR как
    <corpus>__<strategy>__<embedder>__pA-B/
      vectors.npy, chunks.sqlite, chunks.jsonl, manifest.json, [index.faiss]

Здесь — только ЧТЕНИЕ (day22 индексы не строит), поэтому модуль лёгкий и не
тянет пайплайн извлечения/чанкинга.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import SHARED_DIR

_COLUMNS = ["chunk_id", "source", "file", "strategy", "section",
            "page_start", "page_end", "char_count", "text"]


@dataclass
class LoadedIndex:
    name: str
    vectors: np.ndarray
    rows: list[dict]
    manifest: dict
    faiss_index: object | None


def list_indexes() -> list[dict]:
    """Все доступные индексы в общей папке (для выпадающего списка в UI)."""
    out = []
    if not SHARED_DIR.is_dir():
        return out
    for d in sorted(SHARED_DIR.iterdir()):
        man = d / "manifest.json"
        if man.is_file():
            m = json.loads(man.read_text(encoding="utf-8"))
            out.append({
                "name": d.name,
                "corpus": m.get("corpus"),
                "strategy": m.get("strategy"),
                "embedder": m.get("embedder"),
                "pages": m.get("pages"),
                "num_chunks": m.get("num_chunks"),
                "dim": m.get("dim"),
            })
    return out


def load(name: str) -> LoadedIndex:
    d = SHARED_DIR / name
    man = d / "manifest.json"
    if not man.is_file():
        raise FileNotFoundError(f"Индекс не найден: {d}")
    manifest = json.loads(man.read_text(encoding="utf-8"))
    vectors = np.load(d / "vectors.npy")

    con = sqlite3.connect(d / "chunks.sqlite")
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            f"SELECT rowid, {', '.join(_COLUMNS)} FROM chunks ORDER BY rowid")]
    finally:
        con.close()

    faiss_index = None
    if manifest.get("use_faiss") and (d / "index.faiss").is_file():
        try:
            import faiss
            faiss_index = faiss.read_index(str(d / "index.faiss"))
        except ImportError:
            faiss_index = None
    return LoadedIndex(name=name, vectors=vectors, rows=rows,
                       manifest=manifest, faiss_index=faiss_index)

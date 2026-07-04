#!/usr/bin/env python3
"""Конфигурация пайплайна индексации (День 21).

Здесь собраны:
  * пути (где лежат исходные PDF, куда писать кэш и индексы);
  * дефолтные параметры chunking (размер окна, перекрытие);
  * доступ к DeepSeek (для опционального анализа стратегий LLM-судьёй).

Секреты берём из .env рядом с проектом (DEEPSEEK_API_KEY). Файл .env в
.gitignore, публикуется только .env.example с плейсхолдером.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv желателен, но не обязателен
    def load_dotenv(*_a, **_k):  # type: ignore
        return False


# Все относительные пути считаем от каталога этого файла, чтобы пайплайн
# работал при любом текущем каталоге запуска.
HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

# Исходные PDF лежат на уровень выше (в /home/denis), их дал пользователь.
DATA_DIR = HERE.parent
CACHE_DIR = HERE / "cache"     # извлечённый текст / OCR / эмбеддинги
INDEX_DIR = HERE / "index"     # локальные индексы (в day22 обычно не нужны)

# ОБЩАЯ папка индексов между днями (собраны в дне 21). RAG дня 22 читает
# готовые индексы отсюда: <corpus>__<strategy>__<embedder>__pA-B/
SHARED_DIR = Path(os.getenv("RAG_INDEX_DIR", "/home/denis/rag-indexes"))

CACHE_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# --- дефолтные параметры chunking ------------------------------------------
# Фиксированная стратегия: окно ~1000 символов с перекрытием 200 (20%).
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200
# Структурная стратегия: если раздел больше этого — дорезаем его окном,
# НЕ пересекая границу раздела.
DEFAULT_STRUCT_MAX = 1800

# --- эмбеддеры --------------------------------------------------------------
# Логическое имя -> (модуль-бэкенд, имя модели, размерность вектора).
# Бэкенды: "fastembed" (ONNX), "sentence_transformers" (torch),
#          "ollama" (локальный HTTP-сервер, крупные/мультиязычные модели).
EMBEDDERS = {
    "fastembed": ("fastembed", "BAAI/bge-small-en-v1.5", 384),
    "sentence-transformers": ("sentence_transformers", "all-MiniLM-L6-v2", 384),
    # Ollama: крупнее и мультиязычно. bge-m3 (567M, 1024) — многоязычный,
    # лечит французскую Кармен; mxbai-embed-large (335M, 1024) — сильный англ.;
    # nomic-embed-text (137M, 768) — лёгкий.
    "ollama-bge-m3": ("ollama", "bge-m3", 1024),
    "ollama-mxbai": ("ollama", "mxbai-embed-large", 1024),
    "ollama-nomic": ("ollama", "nomic-embed-text", 768),
}
DEFAULT_EMBEDDER = "fastembed"

# Адрес локального сервера Ollama (для бэкенда "ollama").
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").strip()

# --- День 23: второй этап (реранк/фильтр) и query rewrite -------------------
# Реранкеры (метод -> человекочит. описание). Все переключаемы в UI.
RERANK_METHODS = {
    "cross_encoder": "Cross-encoder (fastembed, ms-marco-MiniLM) — отдельная модель",
    "threshold": "Порог similarity (косинус) — фильтр",
    "llm": "LLM-реранкер (DeepSeek оценивает релевантность) — отдельная модель",
    "keyword": "Keyword overlap (доля терминов запроса) — heuristic",
}
DEFAULT_RERANK_METHOD = "cross_encoder"
CROSS_ENCODER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Query rewrite (метод -> описание). none / expand / hyde.
REWRITE_METHODS = {
    "none": "Без переписывания",
    "expand": "Расширение запроса (синонимы/термины)",
    "hyde": "HyDE (гипотетический ответ → эмбеддинг)",
}
DEFAULT_REWRITE_METHOD = "expand"

# Дефолты второго этапа.
DEFAULT_K_BEFORE = 20     # сколько достаём из индекса ДО фильтрации
DEFAULT_K_AFTER = 5       # сколько оставляем ПОСЛЕ реранка/фильтра
DEFAULT_THRESHOLD = 0.5   # порог отсечения (все скоры нормируем в [0,1])

# Порог релевантности (косинус). У bge-small косинусы «сжаты»: релевантное
# обычно >0.75, случайный текст ~0.60-0.63. Ниже порога считаем совпадение
# слабым и честно предупреждаем, что темы, скорее всего, нет в индексе.
SCORE_WARN = 0.70

# --- DeepSeek (опциональный LLM-судья) --------------------------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip()


def has_deepseek() -> bool:
    """Есть ли ключ, чтобы включать анализ стратегий через DeepSeek."""
    return bool(DEEPSEEK_API_KEY)

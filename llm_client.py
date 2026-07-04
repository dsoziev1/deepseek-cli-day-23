#!/usr/bin/env python3
"""Тонкий клиент DeepSeek (День 22) с ТРАССИРОВКОЙ вызовов.

chat() отправляет messages в OpenAI-совместимый chat/completions и возвращает
текст ответа. Дополнительно каждый обмен (полный HTTP request с system-промптом
+ полный response) пишется в потоко-локальный буфер трассировки — веб-интерфейс
показывает его по кнопке, чтобы видеть, какие запросы привели к результату.

Трассировка потоко-локальна (threading.local): FastAPI обрабатывает каждый
`def`-эндпоинт в отдельном потоке пула, поэтому запросы не смешиваются.
"""

from __future__ import annotations

import json
import threading

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL

_local = threading.local()


class LLMError(RuntimeError):
    pass


# --- трассировка ------------------------------------------------------------

def trace_reset() -> list:
    """Начать новую трассу для текущего потока. Возвращает буфер-список,
    который можно расшарить в рабочие потоки через trace_bind()."""
    _local.trace = []
    return _local.trace


def trace_bind(buffer: list) -> None:
    """Привязать текущий поток к общему буферу трассы (для параллельных
    вызовов). list.append потокобезопасен под GIL — порядок чередуется."""
    _local.trace = buffer


def trace_get() -> list:
    return list(getattr(_local, "trace", []))


def _record(label, url, headers, payload, status, resp_body) -> None:
    tr = getattr(_local, "trace", None)
    if tr is None:
        return
    masked = dict(headers)
    if "Authorization" in masked:
        masked["Authorization"] = "Bearer ***REDACTED***"
    tr.append({
        "label": label,
        "request": {"method": "POST", "url": url,
                    "headers": masked, "body": payload},
        "response": {"status": status, "body": resp_body},
    })


# --- вызов ------------------------------------------------------------------

def chat(messages: list[dict], temperature: float = 0.0,
         max_tokens: int = 900, label: str = "llm") -> str:
    """Один синхронный вызов DeepSeek. Возвращает content; пишет трассировку."""
    if not DEEPSEEK_API_KEY:
        raise LLMError("Нет DEEPSEEK_API_KEY (.env).")
    try:
        import httpx
    except ImportError as e:  # pragma: no cover
        raise LLMError("Нужен пакет httpx") from e

    url = f"{DEEPSEEK_BASE_URL.rstrip('/')}/chat/completions"
    payload = {"model": DEEPSEEK_MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    headers = {"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
               "Content-Type": "application/json"}
    try:
        resp = httpx.post(url, json=payload, headers=headers, timeout=120.0)
        status = resp.status_code
        body = resp.json()
    except httpx.HTTPError as e:
        _record(label, url, headers, payload, "ERROR", str(e))
        raise LLMError(f"Ошибка запроса к DeepSeek: {e}") from e

    _record(label, url, headers, payload, status, body)
    if status != 200:
        raise LLMError(f"DeepSeek {status}: {json.dumps(body)[:300]}")
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"Неожиданный ответ: {json.dumps(body)[:300]}") from e

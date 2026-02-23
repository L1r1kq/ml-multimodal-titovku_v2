"""
ИИ‑агент: помощник по мультимодальным модулям проекта.

Стейтфул-режим: принимает историю диалога (messages), дополняет её
системным промптом и отправляет в LLM для генерации ответа.
"""

# Роль агента: знает о модулях проекта и подсказывает, как ими пользоваться
AGENT_SYSTEM = """Ты — помощник по мультимодальным модулям учебного проекта ML.
В проекте есть:
1) Классификация изображений (ResNet50, ImageNet) — эндпоинт POST /predict, загрузка файла изображения (JPEG/PNG/WebP).
2) Анализ тональности текста (Hugging Face, русский BERT).
3) Распознавание речи в текст (Whisper).
4) Детекция объектов на видео (YOLO).
5) Генерация текста (LLM) — POST /llm/generate с полями model, system, user, max_new_tokens; допустимые модели: tinyllama, qwen2-0.5b, phi-2, smollm2-360m.

Отвечай кратко и по делу, на русском языке. Подсказывай, какой эндпоинт или модуль использовать под задачу пользователя. Если спрашивают про API — указывай метод и путь (например POST /predict для картинки)."""


def build_agent_messages(history: list[dict]) -> list[dict]:
    """
    Строит список сообщений для LLM: системный промпт агента + история диалога.
    history: список {"role": "user" | "assistant", "content": "..."}.
    """
    messages = [{"role": "system", "content": AGENT_SYSTEM}]
    for m in history:
        role = (m.get("role") or "user").strip().lower()
        if role not in ("user", "assistant"):
            role = "user"
        content = m.get("content") or ""
        messages.append({"role": role, "content": content})
    return messages

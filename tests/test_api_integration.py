"""
Интеграционные тесты ключевых маршрутов API: /predict, /llm/generate, /agent/chat.

Тесты, помеченные @pytest.mark.slow, выполняют реальный вызов LLM (загрузка модели и генерация).
Быстрый прогон: pytest tests/ -m "not slow"
Полный прогон: pytest tests/
"""

import io

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


# --- /predict (дополнительный сценарий к test_api_non_llm.py) ---


def test_predict_missing_file_returns_422():
    """POST /predict без поля file возвращает 422."""
    response = client.post("/predict", data={})
    assert response.status_code == 422


# --- /llm/generate ---


def test_llm_generate_invalid_model_returns_400():
    """POST /llm/generate с неизвестной моделью возвращает 400."""
    response = client.post(
        "/llm/generate",
        json={
            "user": "Привет",
            "model": "unknown-model-id",
        },
    )
    assert response.status_code == 400
    data = response.json()
    assert "detail" in data
    assert "допустимых" in data["detail"].lower() or "не в списке" in data["detail"].lower()


def test_llm_generate_request_schema_validation():
    """POST /llm/generate без поля user возвращает 422."""
    response = client.post(
        "/llm/generate",
        json={"model": "tinyllama"},
    )
    assert response.status_code == 422


@pytest.mark.slow
def test_llm_generate_success():
    """POST /llm/generate с допустимой моделью и user возвращает 200 и схему ответа."""
    response = client.post(
        "/llm/generate",
        json={
            "user": "Скажи одно слово: привет",
            "model": "tinyllama",
            "max_new_tokens": 15,
        },
        timeout=120,
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "model" in data
    assert "device" in data
    assert "generation_time_sec" in data
    assert data["model"] == "tinyllama"
    assert isinstance(data["answer"], str)
    assert isinstance(data["generation_time_sec"], (int, float))


# --- /agent/chat ---


def test_agent_chat_invalid_model_returns_400():
    """POST /agent/chat с неизвестной моделью возвращает 400."""
    response = client.post(
        "/agent/chat",
        json={
            "model": "nonexistent",
            "messages": [{"role": "user", "content": "Что умеет API?"}],
        },
    )
    assert response.status_code == 400
    data = response.json()
    assert "detail" in data


def test_agent_chat_empty_messages_returns_422():
    """POST /agent/chat с пустым массивом messages возвращает 422 (требуется min_length=1)."""
    response = client.post(
        "/agent/chat",
        json={"messages": []},
    )
    assert response.status_code == 422


@pytest.mark.slow
def test_agent_chat_success():
    """POST /agent/chat с одним сообщением от user возвращает 200 и reply."""
    response = client.post(
        "/agent/chat",
        json={
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Какой эндпоинт для картинок?"}],
        },
        timeout=120,
    )
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert "model" in data
    assert "generation_time_sec" in data
    assert data["model"] == "tinyllama"
    assert isinstance(data["reply"], str)


@pytest.mark.slow
def test_agent_chat_with_history():
    """POST /agent/chat с историей (user + assistant + user) возвращает ответ агента."""
    response = client.post(
        "/agent/chat",
        json={
            "messages": [
                {"role": "user", "content": "Какие модели LLM есть?"},
                {"role": "assistant", "content": "tinyllama, qwen2-0.5b, phi-2, smollm2-360m."},
                {"role": "user", "content": "Как передать запрос в первую?"},
            ],
        },
        timeout=120,
    )
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert isinstance(data["reply"], str)

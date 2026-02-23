import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from image_processing.image_classification import (
    _get_model_and_preprocess,
    predict as classify_image,
)
from llm_local.llama2_inference import generate_llm_response
from llm_local.models_config import (
    ALLOWED_ALIASES,
    ALLOWED_MODELS,
    DEFAULT_MODEL_ID,
    get_model_hf_name,
    resolve_model_id,
)

from api.agent import build_agent_messages


class PredictionResponse(BaseModel):
    """Схема ответа для эндпоинта /predict."""

    class_id: int
    class_name: str
    confidence: float
    filename: str | None = None


class LLMGenerateRequest(BaseModel):
    """Тело запроса для POST /llm/generate."""

    model: str | None = Field(
        default=None,
        description="Идентификатор или алиас модели из списка допустимых (например: tinyllama, qwen2-0.5b, phi-2, smollm2-360m). По умолчанию — tinyllama.",
    )
    system: str = Field(
        default="Ты дружелюбный ассистент, который отвечает на русском языке.",
        description="Системное сообщение (роль ассистента).",
    )
    user: str = Field(..., description="Сообщение пользователя (запрос).")
    max_new_tokens: int = Field(default=200, ge=1, le=4096, description="Максимум новых токенов.")
    temperature: float = Field(default=0.8, ge=0.0, le=2.0, description="Температура сэмплирования.")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling (top-p).")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "user": "Что такое машинное обучение? Ответь в одном предложении.",
                    "model": "tinyllama",
                    "max_new_tokens": 100,
                }
            ]
        }
    }


class LLMGenerateResponse(BaseModel):
    """Ответ эндпоинта /llm/generate."""

    answer: str = Field(..., description="Сгенерированный текст.")
    model: str = Field(..., description="Использованная модель.")
    device: str = Field(..., description="Устройство (cuda/mps/cpu).")
    generation_time_sec: float = Field(..., description="Время генерации в секундах.")


class ChatMessage(BaseModel):
    """Одно сообщение в истории диалога для /agent/chat."""

    role: str = Field(..., description="'user' или 'assistant'.")
    content: str = Field(..., description="Текст сообщения.")


class AgentChatRequest(BaseModel):
    """Тело запроса для POST /agent/chat (стейтфул-агент с историей)."""

    model: str | None = Field(
        default=None,
        description="Идентификатор или алиас модели (по умолчанию — из конфига).",
    )
    messages: list[ChatMessage] = Field(
        ...,
        min_length=1,
        description="История диалога: минимум одно сообщение. Список {role, content}. Последнее обычно от user.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "messages": [
                        {"role": "user", "content": "Как отправить картинку на классификацию?"}
                    ]
                }
            ]
        }
    }


class AgentChatResponse(BaseModel):
    """Ответ эндпоинта /agent/chat."""

    reply: str = Field(..., description="Ответ агента.")
    model: str = Field(..., description="Использованная модель.")
    generation_time_sec: float = Field(..., description="Время генерации в секундах.")


# Таймаут генерации LLM (секунды)
LLM_GENERATE_TIMEOUT = 600

# Потоковый пул для тяжёлого синхронного инференса LLM
_llm_executor = ThreadPoolExecutor(max_workers=1)


app = FastAPI(
    title="ML Multimodal API",
    description="FastAPI: классификация изображений (ResNet50), генерация текста (LLM), чат с ИИ‑агентом (/agent/chat).",
    version="1.0.0",
)


@app.on_event("startup")
def load_model_on_startup() -> None:
    """
    Инициализация модели при старте приложения.

    Благодаря _get_model_and_preprocess() веса ResNet50 и пайплайн препроцессинга
    загружаются один раз и переиспользуются для всех запросов.
    """
    _get_model_and_preprocess()


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Классификация изображения",
    tags=["classification"],
)
async def predict_endpoint(file: UploadFile = File(...)) -> PredictionResponse:
    """
    Эндпоинт для классификации изображения.

    Вход:
        multipart/form-data с полем `file` (UploadFile) — изображение (JPEG/PNG/WebP).

    Выход (JSON):
        {
          "class_id": int,
          "class_name": str,
          "confidence": float,
          "filename": str | null
        }
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Необходимо загрузить файл изображения.",
        )

    content_type = file.content_type or ""
    allowed_types = {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    }
    if content_type.lower() not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Неподдерживаемый тип файла: {content_type}. "
            f"Разрешены: {', '.join(sorted(allowed_types))}",
        )

    suffix = Path(file.filename).suffix or ".jpg"

    tmp_path: str | None = None
    try:
        # Читаем содержимое загруженного файла в память
        contents = await file.read()

        # Записываем во временный файл и передаём путь в функцию инференса
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        raw_result: Dict[str, Any] = classify_image(tmp_path)

        return PredictionResponse(
            class_id=int(raw_result["class_id"]),
            class_name=str(raw_result["class_name"]),
            confidence=float(raw_result["confidence"]),
            filename=file.filename,
        )
    except HTTPException:
        # HTTP-ошибки пробрасываем как есть
        raise
    except FileNotFoundError as e:
        # Проблемы с локальными файлами модели/классов
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        ) from e
    except Exception as e:  # noqa: BLE001
        # Любые другие ошибки маскируем как 500
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при обработке изображения: {e}",
        ) from e
    finally:
        # Аккуратно удаляем временный файл, если он был создан
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                # Если по какой-то причине удалить не удалось — просто игнорируем
                pass


@app.get(
    "/llm/models",
    summary="Список допустимых моделей",
    tags=["llm"],
)
def llm_list_models() -> Dict[str, Any]:
    """Возвращает допустимые идентификаторы моделей и алиасы для POST /llm/generate."""
    return {
        "default": DEFAULT_MODEL_ID,
        "models": dict(ALLOWED_MODELS),
        "aliases": dict(ALLOWED_ALIASES),
    }


@app.post(
    "/llm/generate",
    response_model=LLMGenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Генерация ответа LLM",
    tags=["llm"],
)
async def llm_generate_endpoint(body: LLMGenerateRequest) -> LLMGenerateResponse:
    """
    Генерация текста по системному и пользовательскому сообщениям.

    Вход (JSON): model (опционально), system, user, max_new_tokens, temperature, top_p.
    Выход (JSON): answer, model, device, generation_time_sec.

    Ошибки: 400 — некорректные параметры, неизвестная модель или недоступное устройство;
    403 — модель с ограниченным доступом (gated);
    504 — таймаут генерации.
    """
    try:
        model_id = resolve_model_id(body.model)
        model_name = get_model_hf_name(model_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    loop = asyncio.get_event_loop()

    def _run() -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = generate_llm_response(
            model_name=model_name,
            system=body.system,
            user=body.user,
            max_new_tokens=body.max_new_tokens,
            device="auto",
            temperature=body.temperature,
            top_p=body.top_p,
        )
        out["generation_time_sec"] = time.perf_counter() - t0
        return out

    try:
        raw = await asyncio.wait_for(
            loop.run_in_executor(_llm_executor, _run),
            timeout=LLM_GENERATE_TIMEOUT,
        )
        return LLMGenerateResponse(
            answer=raw["answer"],
            model=model_id,
            device=raw["device"],
            generation_time_sec=raw["generation_time_sec"],
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Генерация не завершилась за {LLM_GENERATE_TIMEOUT} с. Уменьшите max_new_tokens или попробуйте позже.",
        ) from None
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except OSError as e:
        msg = str(e).lower()
        if "403" in msg or "gated" in msg or "access" in msg or "authorization" in msg:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Модель с ограниченным доступом (gated). Авторизуйтесь в Hugging Face и примите условия использования модели.",
            ) from e
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Не удалось загрузить модель: {e}",
        ) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка генерации: {e}",
        ) from e


@app.post(
    "/agent/chat",
    response_model=AgentChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Чат с ИИ‑агентом (с историей диалога)",
    tags=["agent"],
)
async def agent_chat_endpoint(body: AgentChatRequest) -> AgentChatResponse:
    """
    Стейтфул-агент: принимает историю сообщений (user/assistant), возвращает новый ответ агента.

    Агент — помощник по мультимодальным модулям проекта (классификация изображений,
    тональность, речь в текст, детекция на видео, LLM). Подсказывает эндпоинты и формат запросов.

    Вход (JSON): model (опционально), messages — массив {role, content}.
    Выход (JSON): reply, model, generation_time_sec.
    """
    try:
        model_id = resolve_model_id(body.model)
        model_name = get_model_hf_name(model_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    history = [{"role": m.role, "content": m.content} for m in body.messages]
    messages = build_agent_messages(history)
    loop = asyncio.get_event_loop()

    def _run() -> Dict[str, Any]:
        t0 = time.perf_counter()
        out = generate_llm_response(
            model_name=model_name,
            messages=messages,
            max_new_tokens=300,
            device="auto",
            temperature=0.7,
            top_p=0.9,
        )
        out["generation_time_sec"] = time.perf_counter() - t0
        return out

    try:
        raw = await asyncio.wait_for(
            loop.run_in_executor(_llm_executor, _run),
            timeout=LLM_GENERATE_TIMEOUT,
        )
        return AgentChatResponse(
            reply=raw["answer"],
            model=model_id,
            generation_time_sec=raw["generation_time_sec"],
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Ответ агента не получен за {LLM_GENERATE_TIMEOUT} с.",
        ) from None
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except OSError as e:
        msg = str(e).lower()
        if "403" in msg or "gated" in msg or "access" in msg or "authorization" in msg:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Модель с ограниченным доступом (gated).",
            ) from e
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Не удалось загрузить модель: {e}",
        ) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка агента: {e}",
        ) from e


# Точка входа для локального запуска:
#   uvicorn api.main:app --reload


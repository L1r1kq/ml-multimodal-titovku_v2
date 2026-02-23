# Документация API (ML Multimodal)

Встроенная интерактивная документация: после запуска сервиса откройте **http://127.0.0.1:8000/docs** (Swagger UI) и **http://127.0.0.1:8000/redoc** (ReDoc).

---

## Запуск сервиса

### Установка зависимостей

Из корня репозитория:

```bash
pip install -r requirements.txt
```

Нужны: `fastapi`, `uvicorn[standard]`, `python-multipart`, а также зависимости для моделей (torch, torchvision, transformers и др. — см. `requirements.txt`).

### Команда запуска

```bash
uvicorn api.main:app --reload
```

- По умолчанию сервер слушает **http://127.0.0.1:8000**.
- Другой порт: `uvicorn api.main:app --reload --port 8001`.
- При первом запросе к `/predict` загружается модель классификации изображений; при первом запросе к LLM/агенту — выбранная LLM.

---

## Поддерживаемые LLM-модели

Список возвращает **GET /llm/models**. В запросах к **POST /llm/generate** и **POST /agent/chat** поле `model` может быть **идом** или **алиасом** из таблицы ниже.

| Идентификатор   | Алиасы  | Модель (Hugging Face)                    |
|-----------------|---------|------------------------------------------|
| `tinyllama`     | tiny    | TinyLlama/TinyLlama-1.1B-Chat-v1.0       |
| `qwen2-0.5b`    | qwen    | Qwen/Qwen2-0.5B-Instruct                 |
| `phi-2`         | phi     | microsoft/phi-2                          |
| `smollm2-360m`  | smollm  | HuggingFaceTB/SmolLM2-360M-Instruct      |

Модель по умолчанию: **tinyllama**. Произвольные строки не принимаются — при неизвестном `model` возвращается **400**.

---

## Примеры HTTP-запросов

Базовый URL: `http://127.0.0.1:8000` (если порт не меняли).

### GET /llm/models

Список допустимых моделей и алиасов.

```bash
curl -s http://127.0.0.1:8000/llm/models
```

Пример ответа:

```json
{
  "default": "tinyllama",
  "models": {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen2-0.5b": "Qwen/Qwen2-0.5B-Instruct",
    "phi-2": "microsoft/phi-2",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct"
  },
  "aliases": { "tiny": "tinyllama", "qwen": "qwen2-0.5b", "phi": "phi-2", "smollm": "smollm2-360m" }
}
```

---

### POST /predict — классификация изображения

**Content-Type:** `multipart/form-data`, поле **file** — изображение (JPEG/PNG/WebP).

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -F "file=@/path/to/image.jpg"
```

Пример ответа (200):

```json
{
  "class_id": 281,
  "class_name": "tabby cat",
  "confidence": 0.9734,
  "filename": "image.jpg"
}
```

В **Postman**: метод POST, Body → form-data, ключ `file`, тип File, выбрать файл.

---

### POST /llm/generate — генерация текста LLM

**Content-Type:** `application/json`.

```bash
curl -s -X POST http://127.0.0.1:8000/llm/generate \
  -H "Content-Type: application/json" \
  -d '{
    "user": "Что такое машинное обучение? Ответь в одном предложении.",
    "model": "tinyllama",
    "max_new_tokens": 100
  }'
```

Все поля кроме `user` опциональны. Пример ответа (200):

```json
{
  "answer": "Машинное обучение — это...",
  "model": "tinyllama",
  "device": "cpu",
  "generation_time_sec": 2.5
}
```

---

### POST /agent/chat — чат с ИИ-агентом (с историей)

**Content-Type:** `application/json`. Агент — помощник по мультимодальным модулям проекта.

**Один запрос (без истории):**

```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Как отправить картинку на классификацию?"}]
  }'
```

**Диалог (история user / assistant / user):**

```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama",
    "messages": [
      {"role": "user", "content": "Какие модели LLM доступны?"},
      {"role": "assistant", "content": "tinyllama, qwen2-0.5b, phi-2, smollm2-360m."},
      {"role": "user", "content": "Как передать системный промпт в /llm/generate?"}
    ]
  }'
```

Пример ответа (200):

```json
{
  "reply": "В теле запроса укажи поле system — туда передаётся системный промпт...",
  "model": "tinyllama",
  "generation_time_sec": 1.89
}
```

---

## Коды ответов и ошибки

| Код | Значение |
|-----|----------|
| 200 | Успех |
| 400 | Некорректные параметры или неизвестная модель |
| 403 | Модель с ограниченным доступом (gated) |
| 415 | Неподдерживаемый тип файла (/predict) |
| 422 | Ошибка валидации тела запроса |
| 500 | Внутренняя ошибка |
| 503 | Не удалось загрузить модель |
| 504 | Таймаут генерации LLM |

Тело ошибки: `{"detail": "текст сообщения"}`.

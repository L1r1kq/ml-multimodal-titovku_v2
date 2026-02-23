# ML Project: ПрИнж 25/26, Семестр 1, Серия 1 (с1сз1)

## Цель
Изучить возможности готовых моделей ML/AI для обработки текста, аудио, изображений и видео, а также развернуть локально LLM.

## Структура репозитория
- `text_analysis/` – анализ тональности текста (Hugging Face)
- `audio_processing/` – преобразование речи в текст (Whisper/TensorFlow)
- `image_processing/` – классификация изображений (PyTorch)
- `video_processing/` – детекция объектов на видео (YOLOv5)
- `llm_local/` – локальная генерация текста (лёгкие LLM: TinyLlama, Qwen2, Phi-2, SmolLM2)
- `llm_local/experiments/` – промпты и скрипт экспериментов по сравнению моделей
- `api/` – FastAPI‑приложение (классификация изображений, LLM, **ИИ‑агент**)
- `api/agent.py` – роль и сборка диалога агента (помощник по мультимодальным модулям)
- `docs/EXPERIMENTS_LLM.md` – эксперименты с лёгкими LLM и выбор модели
- `docs/API.md` – запуск сервиса, примеры curl, список LLM-моделей
- `docs/REPORT.md` – итоговый отчёт (флоу не‑LLM/LLM, агент)
- `tests/` – тесты API (в т.ч. интеграционные для /predict, /llm/generate, /agent/chat)
- `requirements.txt` – зависимости Python

## Пример запуска
```bash
pip install -r requirements.txt
python text_analysis/sentiment_analysis.py
python audio_processing/speech_to_text.py
python image_processing/image_classification.py
python video_processing/object_detection_video.py
python llm_local/llama2_inference.py
```

Для LLM в API допустимы только модели из конфига (`llm_local/models_config.py`): `tinyllama`, `qwen2-0.5b`, `phi-2`, `smollm2-360m` (и алиасы). Список: `GET /llm/models`.

## Эксперименты с лёгкими LLM

Запуск набора промптов по всем моделям (факты, рассуждение, русский язык, устойчивость к misleading):

```bash
python -m llm_local.experiments.run_experiments --max-tokens 200
```

Результаты сохраняются в `llm_local/experiments/results_<timestamp>.json`. Метрики и шаблон выбора модели для агента описаны в **`docs/EXPERIMENTS_LLM.md`**.

---

## ИИ‑агент (чат с историей)

Агент — **помощник по мультимодальным модулям проекта**: подсказывает, какой эндпоинт или модуль использовать (классификация изображений, тональность, речь в текст, детекция на видео, LLM), и в каком формате вызывать API. Один и тот же эндпоинт поддерживает **стейтлес** (один запрос — один ответ, `messages` из одного сообщения от user) и **стейтфул** (история диалога — массив user/assistant сообщений).

**Эндпоинт:** `POST /agent/chat`

**Тело запроса:** JSON с полями `model` (опционально) и `messages` — массив сообщений `{ "role": "user" | "assistant", "content": "..." }`. Ответ агента возвращается в поле `reply`.

### Пример 1: один вопрос (без истории)

Запрос:

```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Как отправить картинку на классификацию?"}]}'
```

Пример ответа:

```json
{
  "reply": "Загрузите изображение (JPEG/PNG/WebP) через POST /predict — передайте файл в поле file (multipart/form-data). В ответ придёт class_id, class_name и confidence.",
  "model": "tinyllama",
  "generation_time_sec": 2.34
}
```

### Пример 2: диалог (история из нескольких сообщений)

Запрос:

```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama",
    "messages": [
      {"role": "user", "content": "Какие модели LLM доступны?"},
      {"role": "assistant", "content": "Доступны: tinyllama, qwen2-0.5b, phi-2, smollm2-360m. Вызов: POST /llm/generate с полем model."},
      {"role": "user", "content": "Как передать туда свой системный промпт?"}
    ]
  }'
```

Пример ответа:

```json
{
  "reply": "В теле запроса к POST /llm/generate укажи поле system — туда строкой передаётся системный промпт (роль ассистента). Остальные поля: user (запрос), max_new_tokens, temperature, top_p.",
  "model": "tinyllama",
  "generation_time_sec": 1.89
}
```

### Пример 3: запрос про другой модуль

Запрос:

```bash
curl -s -X POST http://127.0.0.1:8000/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Как в этом проекте делается распознавание речи?"}]}'
```

Пример ответа (по смыслу):

```json
{
  "reply": "В проекте используется Whisper для речи в текст. Модуль в audio_processing/speech_to_text.py. Для API можно добавить эндпоинт загрузки аудио и вызов этой модели.",
  "model": "tinyllama",
  "generation_time_sec": 2.1
}
```

Сервер: `uvicorn api.main:app --reload`. Интерактивная документация: **http://127.0.0.1:8000/docs**.

### Тесты и отчёт

- **Тесты:** `pytest tests/` — все тесты; `pytest tests/ -m "not slow"` — без вызовов LLM (быстрый прогон). Маршруты: `/predict`, `/llm/generate`, `/agent/chat`.
- **Документация API:** установка, запуск, примеры запросов (curl), список моделей — **`docs/API.md`**.
- **Итоговый отчёт:** флоу не‑LLM и LLM, обоснование выбора модели, устройство агента — **`docs/REPORT.md`**.

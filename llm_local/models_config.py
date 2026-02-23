"""
Допустимые лёгкие LLM для локального запуска (CPU/MPS/CUDA).

API и CLI принимают только идентификатор из ALLOWED_MODELS или алиас из ALLOWED_ALIASES.
Все модели поддерживаются AutoModelForCausalLM и подходят для CPU/MPS.
"""

# Идентификатор -> полное имя на Hugging Face
ALLOWED_MODELS: dict[str, str] = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen2-0.5b": "Qwen/Qwen2-0.5B-Instruct",
    "phi-2": "microsoft/phi-2",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
}

# Алиасы: алиас -> идентификатор из ALLOWED_MODELS
ALLOWED_ALIASES: dict[str, str] = {
    "tiny": "tinyllama",
    "qwen": "qwen2-0.5b",
    "phi": "phi-2",
    "smollm": "smollm2-360m",
}

# Модель по умолчанию для API (ид из ALLOWED_MODELS)
DEFAULT_MODEL_ID = "tinyllama"


def resolve_model_id(model_input: str | None) -> str:
    """
    Преобразует переданное значение (алиас или id) в идентификатор из ALLOWED_MODELS.
    Если model_input уже ключ ALLOWED_MODELS — возвращает его.
    Если алиас — возвращает соответствующий id.
    Иначе выбрасывает ValueError.
    """
    if not model_input or not model_input.strip():
        return DEFAULT_MODEL_ID
    key = model_input.strip().lower()
    if key in ALLOWED_MODELS:
        return key
    if key in ALLOWED_ALIASES:
        return ALLOWED_ALIASES[key]
    allowed = ", ".join(sorted(set(ALLOWED_MODELS) | set(ALLOWED_ALIASES)))
    raise ValueError(
        f"Модель '{model_input}' не в списке допустимых. Допустимы: {allowed}."
    )


def get_model_hf_name(model_id: str) -> str:
    """Возвращает полное имя модели на Hugging Face по идентификатору."""
    if model_id not in ALLOWED_MODELS:
        raise ValueError(f"Неизвестный id модели: {model_id}")
    return ALLOWED_MODELS[model_id]

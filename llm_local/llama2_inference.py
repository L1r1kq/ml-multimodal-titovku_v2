import argparse
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_local.models_config import DEFAULT_MODEL_ID, get_model_hf_name, resolve_model_id


def _pick_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _ensure_device_available(device: str) -> None:
    """Проверяет доступность запрошенного устройства; при недоступности выбрасывает ValueError."""
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA недоступна (нет GPU или драйверов). Используйте device='cpu' или device='auto'."
        )
    if device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise ValueError(
            "MPS недоступна (только macOS с Apple Silicon). Используйте device='cpu' или device='auto'."
        )


def generate_llm_response(
    model_name: str,
    system: str = "",
    user: str = "",
    messages: List[Dict[str, str]] | None = None,
    max_new_tokens: int = 200,
    device: str = "auto",
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> Dict[str, Any]:
    """
    Генерация ответа LLM.

    Либо (system + user), либо messages должны быть заданы.
    messages — список {"role": "system"|"user"|"assistant", "content": "..."}
    для многотурнового диалога; модель допишет ответ ассистента.

    Возвращает:
        dict с полями: answer (str), model (str), device (str).
    """
    device_actual = _pick_device(device)
    _ensure_device_available(device_actual)

    torch_dtype = torch.float16 if device_actual in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
    model.to(device_actual)
    model.eval()

    if messages is not None and len(messages) > 0:
        # Многотурновый диалог
        if hasattr(tokenizer, "apply_chat_template"):
            chat_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(chat_prompt, return_tensors="pt").to(device_actual)
        else:
            parts = []
            for m in messages:
                r = m.get("role", "user")
                c = m.get("content", "")
                if r == "system":
                    parts.append(f"System: {c}")
                elif r == "assistant":
                    parts.append(f"Assistant: {c}")
                else:
                    parts.append(f"User: {c}")
            parts.append("Assistant:")
            text = "\n".join(parts)
            inputs = tokenizer(text, return_tensors="pt").to(device_actual)
    else:
        # Один тур: system + user
        if hasattr(tokenizer, "apply_chat_template"):
            msg_list = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            chat_prompt = tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(chat_prompt, return_tensors="pt").to(device_actual)
        else:
            inputs = tokenizer(user, return_tensors="pt").to(device_actual)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )

    generated_ids = output[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {
        "answer": text.strip(),
        "model": model_name,
        "device": device_actual,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help="Идентификатор или алиас модели из llm_local.models_config (например: tinyllama, qwen2-0.5b, phi-2, smollm2-360m).",
    )
    parser.add_argument(
        "--prompt",
        help="Простой режим: один строковый промпт (fallback, если нет чат-шаблона).",
        default="Напиши короткий рассказ про искусственный интеллект.",
    )
    parser.add_argument(
        "--system",
        help="Системное сообщение для чат-моделей (например, TinyLlama Chat).",
        default="Ты дружелюбный ассистент, который отвечает на русском языке.",
    )
    parser.add_argument(
        "--user",
        help="Сообщение пользователя для чат-моделей. Если не задано, используется --prompt.",
        default=None,
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    model_id = resolve_model_id(args.model)
    model_name = get_model_hf_name(model_id)

    user_text = args.user if args.user is not None else args.prompt
    result = generate_llm_response(
        model_name=model_name,
        system=args.system,
        user=user_text,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(result["answer"])


if __name__ == "__main__":
    main()
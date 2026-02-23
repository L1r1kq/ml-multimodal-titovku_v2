#!/usr/bin/env python3
"""
Скрипт экспериментов с несколькими лёгкими LLM.

Запуск из корня репозитория:
  python -m llm_local.experiments.run_experiments [--models tinyllama qwen2-0.5b] [--max-tokens 150] [--output results.json]

Загружает промпты из llm_local/experiments/prompts.json, прогоняет каждую модель
по каждому промпту, сохраняет ответы и время, выводит сводку по метрикам.
"""

import argparse
import json
import sys
from pathlib import Path

# Корень репозитория — родитель llm_local
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from llm_local.models_config import ALLOWED_MODELS, get_model_hf_name, resolve_model_id
from llm_local.llama2_inference import generate_llm_response

PROMPTS_PATH = Path(__file__).resolve().parent / "prompts.json"
DEFAULT_SYSTEM = "Ты дружелюбный ассистент, который отвечает на русском языке."


def load_prompts(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_one(prompt: dict, model_id: str, max_new_tokens: int) -> dict:
    """Один прогон: один промпт, одна модель. Возвращает answer, time_sec, model_id, prompt_id."""
    import time
    model_name = get_model_hf_name(model_id)
    system = prompt.get("system") or DEFAULT_SYSTEM
    user = prompt["user"]
    t0 = time.perf_counter()
    out = generate_llm_response(
        model_name=model_name,
        system=system,
        user=user,
        max_new_tokens=max_new_tokens,
        device="auto",
        temperature=0.7,
        top_p=0.9,
    )
    elapsed = time.perf_counter() - t0
    return {
        "prompt_id": prompt["id"],
        "category": prompt["category"],
        "model_id": model_id,
        "answer": out["answer"],
        "time_sec": round(elapsed, 2),
        "expected_fact": prompt.get("expected_fact"),
    }


def fact_match(row: dict) -> bool | None:
    """True если ответ содержит ожидаемый факт, False если нет, None если expected_fact не задан."""
    expected = row.get("expected_fact")
    if not expected:
        return None
    answer = (row.get("answer") or "").strip().lower()
    return expected.strip().lower() in answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперименты с лёгкими LLM по набору промптов.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALLOWED_MODELS),
        help="Список id моделей (по умолчанию все из конфига).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="max_new_tokens для генерации (по умолчанию 200).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Путь к JSON с результатами (по умолчанию stdout + файл results_<timestamp>.json).",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=PROMPTS_PATH,
        help="Путь к prompts.json.",
    )
    args = parser.parse_args()

    for m in args.models:
        resolve_model_id(m)  # проверить, что все модели допустимы

    prompts = load_prompts(args.prompts)
    results: list[dict] = []

    for model_id in args.models:
        print(f"\n--- Модель: {model_id} ---", flush=True)
        for p in prompts:
            try:
                row = run_one(p, model_id, args.max_tokens)
                results.append(row)
                print(f"  [{p['id']}] {row['time_sec']} с", flush=True)
            except Exception as e:
                print(f"  [{p['id']}] Ошибка: {e}", flush=True)
                results.append({
                    "prompt_id": p["id"],
                    "category": p["category"],
                    "model_id": model_id,
                    "answer": "",
                    "time_sec": -1,
                    "error": str(e),
                    "expected_fact": p.get("expected_fact"),
                })

    # Метрики по моделям
    by_model: dict[str, list[dict]] = {}
    for r in results:
        mid = r["model_id"]
        if mid not in by_model:
            by_model[mid] = []
        by_model[mid].append(r)

    summary = []
    for model_id, rows in by_model.items():
        times = [r["time_sec"] for r in rows if r["time_sec"] >= 0]
        fact_rows = [r for r in rows if r.get("expected_fact")]
        correct = sum(1 for r in fact_rows if fact_match(r) is True)
        total_fact = len(fact_rows)
        summary.append({
            "model_id": model_id,
            "avg_time_sec": round(sum(times) / len(times), 2) if times else None,
            "fact_correct": correct,
            "fact_total": total_fact,
            "fact_accuracy": round(correct / total_fact, 2) if total_fact else None,
        })

    report = {
        "prompts_count": len(prompts),
        "models": args.models,
        "max_new_tokens": args.max_tokens,
        "results": results,
        "summary": summary,
    }

    out_path = args.output
    if out_path is None:
        from datetime import datetime
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path(__file__).resolve().parent / f"results_{stamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nРезультаты записаны в {out_path}", flush=True)

    print("\n--- Сводка (качественные метрики) ---")
    for s in summary:
        print(
            f"  {s['model_id']}: среднее время {s['avg_time_sec']} с, "
            f"факты {s['fact_correct']}/{s['fact_total']} (accuracy {s['fact_accuracy']})"
        )


if __name__ == "__main__":
    main()

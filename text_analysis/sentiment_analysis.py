from transformers import pipeline


def main():
    # Создаем pipeline для анализа тональности
    classifier = pipeline("sentiment-analysis", model="blanchefort/rubert-base-cased-sentiment")

    texts = [
        "Я люблю учиться!",
        "Этот проект сложный и скучный.",
        "Сегодня отличный день!"
    ]

    results = classifier(texts)
    for text, res in zip(texts, results):
        print(f"Текст: {text}\nРезультат: {res}\n")


if __name__ == "__main__":
    main()
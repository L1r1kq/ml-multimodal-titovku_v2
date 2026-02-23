from ultralytics import YOLO

import argparse
from pathlib import Path


def _default_source() -> str | int:
    demo = Path(__file__).with_name("primer.mov")
    return str(demo) if demo.exists() else 0


def _default_model() -> str:
    local_weights = Path(__file__).with_name("yolov5su.pt")
    return str(local_weights) if local_weights.exists() else "yolov5s.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Обнаружение объектов на видео (Ultralytics YOLO).")
    parser.add_argument(
        "--source",
        default=None,
        help='Путь к видео/потоку или "0" для веб-камеры (по умолчанию: primer.mov если есть, иначе 0).',
    )
    parser.add_argument(
        "--model",
        default=_default_model(),
        help="Путь к весам YOLO (по умолчанию: локальный yolov5su.pt если есть, иначе yolov5s.pt).",
    )
    parser.add_argument("--save", action="store_true", help="Сохранить результат в папку runs/...")
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Показывать окно с детекцией (по умолчанию: да).",
    )

    args = parser.parse_args()

    source: str | int
    if args.source is None:
        source = _default_source()
    elif args.source.strip() == "0":
        source = 0
    else:
        source = args.source

    if isinstance(source, str) and not Path(source).exists():
        raise FileNotFoundError(
            f"Источник не найден: {source}\n"
            f"Подсказка: положите видео рядом со скриптом или запустите так:\n"
            f'  python3 object_detection_video.py --source "/path/to/video.mp4"\n'
            f'  python3 object_detection_video.py --source 0\n'
        )

    model = YOLO(args.model)
    model.predict(source, show=args.show, save=args.save)

if __name__ == "__main__":
    main()
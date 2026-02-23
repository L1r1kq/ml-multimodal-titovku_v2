import io
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app

# Реальное изображение из проекта для валидного запроса к /predict
REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = REPO_ROOT / "image_processing" / "images.jpeg"

client = TestClient(app)


def test_predict_success():
    # Используем реальное изображение из репозитория, иначе классификатор вернёт ошибку.
    if not SAMPLE_IMAGE.exists():
        import pytest
        pytest.skip("Нет файла image_processing/images.jpeg")
    file_content = SAMPLE_IMAGE.read_bytes()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", io.BytesIO(file_content), "image/jpeg")},
    )

    assert response.status_code == 200

    data = response.json()

    assert "class_id" in data
    assert "class_name" in data
    assert "confidence" in data
    assert "filename" in data

    assert isinstance(data["class_id"], int)
    assert isinstance(data["class_name"], str)
    assert isinstance(data["confidence"], float)
    assert data["filename"] == "test.jpg"


def test_predict_unsupported_media_type():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", io.BytesIO(b"not-an-image"), "text/plain")},
    )

    assert response.status_code == 415
    data = response.json()
    assert "detail" in data


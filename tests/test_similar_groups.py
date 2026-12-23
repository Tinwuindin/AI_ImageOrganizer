from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from app.context import AppContext
from app.engine.similar_groups import compute_signature, find_similar_groups, visual_similarity
from app.main import create_app
from app.services.jobs import JobContext, JobRunner
from tests.conftest import FakeFaceAnalyzer, make_face_detection

BASE_URL = "http://127.0.0.1:8765"


def make_scene(size: tuple[int, int] = (400, 300), variant: str = "mountains") -> Image.Image:
    """Genera una escena sintética con estructura clara para probar similitud y nitidez."""
    width, height = size
    image = Image.new("RGB", size, (40, 110, 200))
    draw = ImageDraw.Draw(image)
    if variant == "mountains":
        # Cielo, sol, montañas y cuadrícula fina para dar alta nitidez.
        draw.rectangle([0, int(height * 0.55), width, height], fill=(45, 130, 60))
        draw.polygon(
            [(0, int(height * 0.6)), (int(width * 0.35), int(height * 0.2)), (int(width * 0.7), int(height * 0.6))],
            fill=(90, 95, 110),
        )
        draw.polygon(
            [(int(width * 0.4), int(height * 0.65)), (int(width * 0.75), int(height * 0.15)), (width, int(height * 0.65))],
            fill=(70, 75, 90),
        )
        draw.ellipse([int(width * 0.78), int(height * 0.08), int(width * 0.90), int(height * 0.24)], fill=(250, 220, 70))
        for x in range(0, width, 16):
            draw.line([(x, int(height * 0.6)), (x, height)], fill=(30, 90, 40), width=1)
    else:
        # Escena completamente distinta: fondo cálido con franjas horizontales y círculo oscuro.
        draw.rectangle([0, 0, width, height], fill=(235, 190, 120))
        for y in range(0, height, 24):
            draw.rectangle([0, y, width, y + 10], fill=(170, 50, 40))
        draw.ellipse([int(width * 0.1), int(height * 0.15), int(width * 0.45), int(height * 0.75)], fill=(25, 25, 35))
    return image


@pytest.fixture
def client(context: AppContext) -> Iterator[TestClient]:
    with TestClient(create_app(context.config, context), base_url=BASE_URL) as test_client:
        yield test_client


def wait_for_job(client: TestClient, timeout: float = 30) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get("/api/pipeline/status").json()
        if status["state"] not in ("running", "cancelling"):
            return status
        time.sleep(0.02)
    raise AssertionError("La tarea no terminó a tiempo.")


# ------------------------------------------------------------------
# Firma perceptual y calidad
# ------------------------------------------------------------------


def test_similar_scenes_score_high_and_different_scenes_score_low() -> None:
    sharp = make_scene((400, 300), "mountains")
    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=3.0))
    different = make_scene((400, 300), "stripes")

    sig_sharp = compute_signature(sharp)
    sig_blurry = compute_signature(blurry)
    sig_diff = compute_signature(different)

    assert visual_similarity(sig_sharp, sig_blurry) > 0.92
    assert visual_similarity(sig_sharp, sig_diff) < 0.70
    assert sig_sharp.sharpness > sig_blurry.sharpness * 2.0


# ------------------------------------------------------------------
# Agrupación, selección de la mejor foto y eliminación segura
# ------------------------------------------------------------------


def test_find_similar_groups_picks_sharp_high_res_as_best(
    context: AppContext, tmp_path: Path
) -> None:
    root = tmp_path / "fotos"
    root.mkdir()

    # Misma escena en 3 calidades: original nítida HD, borrosa HD, y reducida baja calidad.
    best_img = make_scene((800, 600), "mountains")
    best_path = root / "mejor.png"
    best_img.save(best_path)

    blurry_path = root / "borrosa.jpg"
    best_img.filter(ImageFilter.GaussianBlur(radius=3.5)).save(blurry_path, quality=75)

    small_path = root / "pequena.jpg"
    best_img.resize((320, 240), Image.Resampling.BILINEAR).save(small_path, quality=65)

    # Otra foto totalmente distinta.
    other_path = root / "distinta.png"
    make_scene((600, 450), "stripes").save(other_path)

    runner = JobRunner()
    context.pipeline.run(JobContext(runner), [root])

    result = find_similar_groups(
        context.repository,
        context.vectors,
        context.config.thumbnails_dir,
        threshold=0.88,
    )

    assert result["total"] == 1
    assert result["proposed_delete_count"] == 2
    group = result["groups"][0]
    assert group["count"] == 3
    names_by_id = {m["id"]: m["filename"] for m in group["members"]}
    assert names_by_id[group["best_image_id"]] == "mejor.png"
    assert group["members"][0]["is_best"] is True
    assert group["members"][0]["recommended_action"] == "keep"
    assert all(m["recommended_action"] == "delete" for m in group["members"][1:])
    assert "distinta.png" not in names_by_id.values()


def test_similar_groups_api_dismiss_and_safe_delete(
    client: TestClient,
    context: AppContext,
    fake_face_analyzer: FakeFaceAnalyzer,
    tmp_path: Path,
) -> None:
    root = tmp_path / "album"
    root.mkdir()

    sharp = make_scene((640, 480), "mountains")
    sharp_path = root / "nitida.png"
    blurry_path = root / "movida.jpg"
    sharp.save(sharp_path)
    sharp.filter(ImageFilter.GaussianBlur(radius=3.0)).save(blurry_path, quality=70)

    # Agregamos un rostro en la borrosa para verificar que al borrarla también se limpian rostros.
    fake_face_analyzer.faces_by_name["movida.jpg"] = [make_face_detection((1.0, 0.0, 0.0))]

    assert client.post("/api/pipeline/start", json={"roots": [str(root)]}).status_code == 202
    assert wait_for_job(client)["state"] == "completed"
    assert client.post("/api/people/scan").status_code == 202
    assert wait_for_job(client)["state"] == "completed"
    assert client.get("/api/people").json()["total"] == 1

    # 1. Consultar grupos similares
    data = client.get("/api/images/similar-groups", params={"threshold": 0.88}).json()
    assert data["total"] == 1
    group = data["groups"][0]
    keep_id = group["best_image_id"]
    delete_ids = [m["id"] for m in group["members"] if m["id"] != keep_id]
    assert len(delete_ids) == 1

    # 2. Descartar grupo y luego restaurar descartados
    dismissed = client.post(
        "/api/images/similar-groups/dismiss",
        json={"image_ids": [m["id"] for m in group["members"]]},
    )
    assert dismissed.status_code == 200
    assert client.get("/api/images/similar-groups", params={"threshold": 0.88}).json()["total"] == 0

    assert client.post("/api/images/similar-groups/reset-dismissed").status_code == 200
    assert client.get("/api/images/similar-groups", params={"threshold": 0.88}).json()["total"] == 1

    # 3. Eliminar la foto propuesta y comprobar limpieza en disco, SQLite, FAISS y Personas
    deleted = client.post("/api/images/delete", json={"image_ids": delete_ids}).json()
    assert deleted["deleted"] == delete_ids
    assert deleted["failed"] == []
    assert deleted["freed_bytes"] > 0

    assert sharp_path.exists()
    assert not blurry_path.exists()
    assert client.get("/api/images").json()["total"] == 1
    assert len(context.vectors) == 1
    assert len(context.face_vectors) == 0
    assert client.get("/api/people").json()["total"] == 0
    assert client.get("/api/images/similar-groups", params={"threshold": 0.88}).json()["total"] == 0


def test_delete_is_rejected_while_a_job_runs(
    client: TestClient, context: AppContext
) -> None:
    release = threading.Event()
    context.jobs.start("prueba", lambda job: release.wait(5) and None)

    response = client.post("/api/images/delete", json={"image_ids": [1]})

    release.set()
    context.jobs.wait(5)
    assert response.status_code == 409

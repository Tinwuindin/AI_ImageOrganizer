from __future__ import annotations

import shutil
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.context import AppContext
from app.engine.duplicate_detector import detect_exact_duplicates, promote_copy
from app.engine.faces import cluster_face_embeddings, reconcile_face_vectors
from app.main import create_app
from app.models.face_model import (
    _ARCFACE_DST,
    _nms,
    align_face,
    estimate_similarity_transform,
    make_face_crop,
)
from app.services.jobs import JobContext, JobRunner
from tests.conftest import FakeFaceAnalyzer, make_face_detection, make_image

BASE_URL = "http://127.0.0.1:8765"

ANA_A = (1.0, 0.05, 0.0)
ANA_B = (0.98, 0.12, 0.02)
ANA_C = (0.96, 0.08, -0.05)
LUIS_A = (0.0, 1.0, 0.05)
LUIS_B = (0.04, 0.99, -0.04)
SOFIA_A = (0.0, 0.0, 1.0)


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


def run_analysis(context: AppContext, root: Path) -> None:
    runner = JobRunner()
    context.pipeline.run(JobContext(runner), [root])


def run_face_scan(context: AppContext) -> dict[str, int]:
    runner = JobRunner()
    return context.faces.scan(JobContext(runner))


# ------------------------------------------------------------------
# Utilidades geométricas y agrupación
# ------------------------------------------------------------------


def test_similarity_transform_recovers_scale_and_translation() -> None:
    src = _ARCFACE_DST * 2.0 + np.array([30.0, 40.0])
    matrix = estimate_similarity_transform(src, _ARCFACE_DST)
    assert matrix is not None
    hom = np.hstack([src, np.ones((5, 1))])
    projected = (matrix @ hom.T).T[:, :2]
    assert np.allclose(projected, _ARCFACE_DST, atol=1e-4)


def test_align_face_and_crop_produce_valid_images() -> None:
    image = Image.new("RGB", (400, 300), (120, 140, 160))
    landmarks = _ARCFACE_DST * 1.5 + np.array([60.0, 40.0])
    box = np.array([80.0, 50.0, 220.0, 210.0], dtype=np.float32)

    aligned = align_face(image, landmarks, box)
    crop = make_face_crop(image, box, 128)

    assert aligned.size == (112, 112)
    assert crop[:2] == b"\xff\xd8"


def test_nms_suppresses_overlapping_boxes() -> None:
    boxes = np.array(
        [
            [10, 10, 50, 50],
            [12, 12, 48, 48],
            [100, 100, 140, 140],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.80, 0.90], dtype=np.float32)

    assert _nms(boxes, scores, 0.4) == [0, 2]


def test_cluster_face_embeddings_groups_similar_and_separates_distinct() -> None:
    vectors = np.stack(
        [
            make_face_detection(ANA_A).embedding,
            make_face_detection(ANA_B).embedding,
            make_face_detection(LUIS_A).embedding,
            make_face_detection(LUIS_B).embedding,
            make_face_detection(SOFIA_A).embedding,
        ]
    )

    labels = cluster_face_embeddings(vectors, cluster_threshold=0.52)

    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert len({int(labels[0]), int(labels[2]), int(labels[4])}) == 3


# ------------------------------------------------------------------
# Motor de catálogo facial
# ------------------------------------------------------------------


def test_incremental_scan_groups_and_matches_new_photos(
    context: AppContext,
    fake_face_analyzer: FakeFaceAnalyzer,
    tmp_path: Path,
) -> None:
    root = tmp_path / "fotos"
    make_image(root / "ana_1.png", seed=1)
    make_image(root / "grupo.png", seed=2)
    make_image(root / "paisaje.png", seed=3)

    fake_face_analyzer.faces_by_name = {
        "ana_1.png": [make_face_detection(ANA_A, score=0.98)],
        "grupo.png": [
            make_face_detection(ANA_B, bbox=(0.1, 0.1, 0.4, 0.5), score=0.91),
            make_face_detection(LUIS_A, bbox=(0.5, 0.1, 0.8, 0.5), score=0.94),
        ],
        "paisaje.png": [],
    }

    run_analysis(context, root)
    first = run_face_scan(context)

    assert first["scanned"] == 3
    assert first["detected"] == 3
    assert first["new_people"] == 2
    assert len(context.face_vectors) == 3

    people = context.repository.list_people()
    assert len(people) == 2
    ana = max(people, key=lambda p: p["photo_count"])
    luis = min(people, key=lambda p: p["photo_count"])
    assert ana["photo_count"] == 2
    assert luis["photo_count"] == 1

    # Nombramos a Ana y agregamos una nueva foto suya: debe asociarse sin reescanear las previas.
    context.repository.update_person(ana["id"], name="Ana")
    make_image(root / "ana_nueva.png", seed=4)
    fake_face_analyzer.faces_by_name["ana_nueva.png"] = [make_face_detection(ANA_C, score=0.93)]
    fake_face_analyzer.analyzed.clear()

    run_analysis(context, root)
    second = run_face_scan(context)

    assert second["scanned"] == 1
    assert second["matched"] == 1
    assert second["new_people"] == 0
    assert [p.name for p in fake_face_analyzer.analyzed] == ["ana_nueva.png"]
    assert context.repository.get_person(ana["id"])["photo_count"] == 3


def test_reconcile_face_vectors_cleans_orphans_and_resets_lost(
    context: AppContext,
    fake_face_analyzer: FakeFaceAnalyzer,
    tmp_path: Path,
) -> None:
    root = tmp_path / "fotos"
    make_image(root / "solo.png", seed=10)
    fake_face_analyzer.faces_by_name["solo.png"] = [make_face_detection(ANA_A)]

    run_analysis(context, root)
    run_face_scan(context)

    face_id = context.repository.face_ids()[0]
    context.face_vectors.add([9999], make_face_detection(LUIS_A).embedding.reshape(1, -1))
    context.face_vectors.remove([face_id])

    reconcile_face_vectors(context.repository, context.face_vectors)

    assert 9999 not in context.face_vectors.ids().tolist()
    assert context.repository.face_ids() == []
    assert len(context.repository.ids_pending_face_scan()) == 1


def test_promoting_duplicate_transfers_faces(
    context: AppContext,
    fake_face_analyzer: FakeFaceAnalyzer,
    tmp_path: Path,
) -> None:
    root = tmp_path / "fotos"
    original = make_image(root / "a.png", seed=20)
    copy = root / "copia.png"
    shutil.copy(original, copy)
    fake_face_analyzer.faces_by_name = {
        "a.png": [make_face_detection(ANA_A)],
        "copia.png": [make_face_detection(ANA_A)],
    }

    run_analysis(context, root)
    run_face_scan(context)

    detect_exact_duplicates(context.repository)
    groups, _ = context.repository.duplicate_groups(10, 0)
    group = groups[0]
    other = next(m for m in group["members"] if m["id"] != group["canonical_image_id"])

    assert promote_copy(context.repository, context.vectors, group["id"], other["id"])
    assert len(context.repository.image_faces(other["id"])) == 1
    assert context.repository.list_people()[0]["photo_count"] == 1


# ------------------------------------------------------------------
# API de personas
# ------------------------------------------------------------------


def test_people_api_end_to_end(
    client: TestClient,
    context: AppContext,
    fake_face_analyzer: FakeFaceAnalyzer,
    tmp_path: Path,
) -> None:
    root = tmp_path / "album"
    make_image(root / "f1.png", seed=31)
    make_image(root / "f2.png", seed=32)
    make_image(root / "f3.png", seed=33)
    fake_face_analyzer.faces_by_name = {
        "f1.png": [make_face_detection(ANA_A, score=0.97)],
        "f2.png": [
            make_face_detection(ANA_B, bbox=(0.1, 0.1, 0.4, 0.5), score=0.92),
            make_face_detection(LUIS_A, bbox=(0.55, 0.1, 0.85, 0.5), score=0.95),
        ],
        "f3.png": [make_face_detection(SOFIA_A, score=0.90)],
    }

    assert client.post("/api/pipeline/start", json={"roots": [str(root)]}).status_code == 202
    assert wait_for_job(client)["state"] == "completed"

    info_before = client.get("/api/people/info").json()
    assert info_before["pending_images"] == 3
    assert info_before["people_count"] == 0

    assert client.post("/api/people/scan").status_code == 202
    job = wait_for_job(client)
    assert job["state"] == "completed"
    assert job["summary"]["faces"]["detected"] == 4

    catalog = client.get("/api/people").json()
    assert catalog["total"] == 3

    ana = catalog["people"][0]
    assert ana["photo_count"] == 2

    # Renombrar y buscar por nombre
    renamed = client.patch(f"/api/people/{ana['id']}", json={"name": "Ana María"}).json()
    assert renamed["name"] == "Ana María"
    filtered = client.get("/api/people", params={"q": "ana"}).json()
    assert [p["id"] for p in filtered["people"]] == [ana["id"]]

    # Ver fotos de Ana y verificar que los recortes faciales se sirven como JPEG
    photos = client.get(f"/api/people/{ana['id']}/photos").json()
    assert photos["total"] == 2
    assert {item["filename"] for item in photos["items"]} == {"f1.png", "f2.png"}

    crop = client.get(f"/api/people/faces/{ana['cover_face_id']}/crop")
    assert crop.status_code == 200
    assert crop.headers["content-type"] == "image/jpeg"
    assert crop.content[:2] == b"\xff\xd8"

    # Consultar rostros dentro de la foto grupal f2.png
    f2_id = next(item["id"] for item in photos["items"] if item["filename"] == "f2.png")
    in_image = client.get(f"/api/people/by-image/{f2_id}").json()["faces"]
    assert len(in_image) == 2

    # Fusionar las otras dos personas y comprobar que el conteo se suma
    others = [p for p in catalog["people"] if p["id"] != ana["id"]]
    merged = client.post(
        f"/api/people/{others[0]['id']}/merge",
        json={"target_person_id": others[1]["id"]},
    ).json()
    assert merged["photo_count"] == 2
    assert client.get(f"/api/people/{others[0]['id']}").status_code == 404

    # Separar un rostro del grupo fusionado en una persona nueva
    merged_faces = client.get(f"/api/people/{merged['id']}/faces").json()["faces"]
    split = client.patch(
        f"/api/people/faces/{merged_faces[0]['id']}",
        json={"create_new": True, "new_name": "Sofía"},
    ).json()
    assert split["person_id"] != merged["id"]
    assert client.get(f"/api/people/{split['person_id']}").json()["name"] == "Sofía"

    # Ocultar una persona y comprobar filtro include_hidden
    client.patch(f"/api/people/{split['person_id']}", json={"hidden": True})
    visible_ids = {p["id"] for p in client.get("/api/people").json()["people"]}
    all_ids = {p["id"] for p in client.get("/api/people", params={"include_hidden": True}).json()["people"]}
    assert split["person_id"] not in visible_ids
    assert split["person_id"] in all_ids

    # Ignorar el único rostro de Sofía elimina la persona vacía
    client.patch(f"/api/people/faces/{merged_faces[0]['id']}", json={"ignored": True})
    assert client.get(f"/api/people/{split['person_id']}").status_code == 404

    # Reagrupar sin nombre conserva a Ana María intacta
    reclustered = client.post("/api/people/recluster")
    assert reclustered.status_code == 200
    assert client.get(f"/api/people/{ana['id']}").json()["name"] == "Ana María"

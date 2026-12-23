from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.context import AppContext
from app.core.companions import companion_target_path, find_companions
from app.main import create_app
from app.services.jobs import JobContext, JobRunner
from tests.conftest import make_image

BASE_URL = "http://127.0.0.1:8765"


def test_find_companions_matches_raw_and_sidecars_case_insensitively(tmp_path: Path) -> None:
    jpg = make_image(tmp_path / "IMG_1024.JPG", seed=1)
    cr3 = tmp_path / "IMG_1024.CR3"
    xmp = tmp_path / "img_1024.xmp"
    double_xmp = tmp_path / "IMG_1024.JPG.xmp"
    cr3_xmp = tmp_path / "IMG_1024.CR3.xmp"
    other = tmp_path / "IMG_1025.CR3"
    for path in (cr3, xmp, double_xmp, cr3_xmp, other):
        path.write_bytes(b"raw-bytes")

    found = find_companions(jpg, (".cr3", ".xmp"))

    assert {p.name for p in found} == {
        "IMG_1024.CR3",
        "img_1024.xmp",
        "IMG_1024.JPG.xmp",
        "IMG_1024.CR3.xmp",
    }


def test_companion_target_preserves_disambiguated_stem_and_avoids_overwrite(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    dst_dir.mkdir()

    src_jpg = src_dir / "IMG_0001.JPG"
    src_cr3 = src_dir / "IMG_0001.CR3"
    dst_jpg = dst_dir / "IMG_0001_2.JPG"

    target = companion_target_path(src_cr3, src_jpg, dst_jpg)
    assert target == dst_dir / "IMG_0001_2.CR3"

    # Si ya existe en destino, genera un nombre libre sin sobrescribir.
    target.write_bytes(b"existing")
    target2 = companion_target_path(src_cr3, src_jpg, dst_jpg)
    assert target2 == dst_dir / "IMG_0001_2_2.CR3"


def test_organize_and_undo_move_cr3_and_xmp_companions(
    context: AppContext, tmp_path: Path
) -> None:
    root = tmp_path / "origen"
    dest = tmp_path / "ordenadas"
    jpg = make_image(root / "IMG_5500.JPG", color=(220, 40, 40), size=(64, 64), seed=5)
    cr3 = root / "IMG_5500.CR3"
    xmp = root / "IMG_5500.xmp"
    cr3.write_bytes(b"canon-cr3-data" * 100)
    xmp.write_text("<x:xmpmeta/>", encoding="utf-8")

    runner = JobRunner()
    context.pipeline.run(JobContext(runner), [root])

    plan_id = context.organization.create_plan(str(dest), "{category}")
    result = context.organization.execute(plan_id)

    assert result["moved"] == 1
    assert result["companions_moved"] == 2
    assert not jpg.exists()
    assert not cr3.exists()
    assert not xmp.exists()

    moved_jpg = next(dest.rglob("IMG_5500.JPG"))
    assert (moved_jpg.parent / "IMG_5500.CR3").read_bytes() == b"canon-cr3-data" * 100
    assert (moved_jpg.parent / "IMG_5500.xmp").read_text(encoding="utf-8") == "<x:xmpmeta/>"

    # Deshacer debe restaurar tanto el JPG como el CR3 y el XMP a su carpeta original.
    undone = context.organization.undo(plan_id)
    assert undone["restored"] == 1
    assert undone["companions_restored"] == 2
    assert jpg.exists()
    assert cr3.exists()
    assert xmp.exists()
    assert not list(dest.rglob("*"))


def test_delete_trashes_cr3_companion_when_no_other_image_shares_stem(
    context: AppContext, tmp_path: Path
) -> None:
    root = tmp_path / "fotos"
    jpg = make_image(root / "IMG_8800.JPG", seed=8)
    cr3 = root / "IMG_8800.CR3"
    cr3.write_bytes(b"raw" * 500)

    runner = JobRunner()
    context.pipeline.run(JobContext(runner), [root])

    with TestClient(create_app(context.config, context), base_url=BASE_URL) as client:
        image_id = client.get("/api/images").json()["items"][0]["id"]
        resp = client.post("/api/images/delete", json={"image_ids": [image_id]}).json()

    assert resp["deleted"] == [image_id]
    assert resp["companions_deleted"] == 1
    assert not jpg.exists()
    assert not cr3.exists()


def test_delete_keeps_cr3_companion_if_another_active_image_shares_stem(
    context: AppContext, tmp_path: Path
) -> None:
    root = tmp_path / "fotos"
    jpg = make_image(root / "IMG_9900.JPG", seed=9)
    png = make_image(root / "IMG_9900.PNG", seed=10)
    cr3 = root / "IMG_9900.CR3"
    cr3.write_bytes(b"keep-raw")

    runner = JobRunner()
    context.pipeline.run(JobContext(runner), [root])

    with TestClient(create_app(context.config, context), base_url=BASE_URL) as client:
        items = client.get("/api/images").json()["items"]
        jpg_id = next(item["id"] for item in items if item["filename"] == "IMG_9900.JPG")
        resp = client.post("/api/images/delete", json={"image_ids": [jpg_id]}).json()

    assert resp["deleted"] == [jpg_id]
    assert resp["companions_deleted"] == 0
    assert not jpg.exists()
    assert png.exists()
    assert cr3.exists()

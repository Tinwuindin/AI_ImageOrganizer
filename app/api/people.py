"""Catálogo de personas detectadas en las fotos."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.images import context
from app.models.face_model import face_crop_path
from app.services.jobs import JobBusyError, JobContext

router = APIRouter(prefix="/api/people", tags=["personas"])

_LONG_CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}


class PersonUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    hidden: bool | None = None
    cover_face_id: int | None = None


class MergeRequest(BaseModel):
    target_person_id: int


class FaceUpdate(BaseModel):
    person_id: int | None = None
    create_new: bool = False
    new_name: str = Field(default="", max_length=80)
    ignored: bool | None = None


@router.get("/info")
def people_info(request: Request) -> dict[str, Any]:
    """Disponibilidad de modelos faciales y estadísticas del catálogo."""
    ctx = context(request)
    config = ctx.config
    items = {
        "Detector facial (SCRFD)": config.resolve(config.faces.detector_path),
        "Reconocimiento facial (ArcFace)": config.resolve(config.faces.recognizer_path),
    }
    missing = [name for name, path in items.items() if not path.exists()]
    return {
        "ready": not missing,
        "missing": missing,
        **ctx.repository.face_stats(),
    }


@router.post("/scan", status_code=202)
def scan_faces(request: Request) -> dict[str, Any]:
    """Inicia la detección incremental de rostros en las imágenes analizadas."""
    ctx = context(request)

    def run(job: JobContext) -> dict[str, int]:
        return ctx.faces.scan(job)

    try:
        ctx.jobs.start("faces", run)
    except JobBusyError as error:
        raise HTTPException(409, str(error)) from error
    return ctx.jobs.snapshot()


@router.post("/recluster")
def recluster_people(request: Request) -> dict[str, int]:
    """Reagrupa los rostros sin confirmar de personas sin nombre."""
    ctx = context(request)
    if ctx.jobs.is_busy:
        raise HTTPException(409, "Espera a que termine la tarea en curso.")
    return ctx.faces.recluster_unnamed()


@router.get("")
def list_people(
    request: Request,
    include_hidden: bool = False,
    min_photos: int = Query(1, ge=1, le=1000),
    q: str | None = None,
) -> dict[str, Any]:
    people = context(request).repository.list_people(
        include_hidden=include_hidden,
        min_photos=min_photos,
        query=q,
    )
    return {"people": people, "total": len(people)}


@router.get("/by-image/{image_id}")
def faces_in_image(image_id: int, request: Request) -> dict[str, Any]:
    ctx = context(request)
    if ctx.repository.get_image(image_id) is None:
        raise HTTPException(404, "La imagen no existe.")
    return {"faces": ctx.repository.image_faces(image_id)}


@router.get("/faces/{face_id}/crop")
def face_crop(face_id: int, request: Request) -> FileResponse:
    ctx = context(request)
    if ctx.repository.get_face(face_id) is None:
        raise HTTPException(404, "El rostro no existe.")
    path = face_crop_path(ctx.config.face_crops_dir, face_id)
    if not path.exists():
        raise HTTPException(404, "El rostro no tiene recorte.")
    return FileResponse(path, media_type="image/jpeg", headers=_LONG_CACHE)


@router.patch("/faces/{face_id}")
def update_face(face_id: int, body: FaceUpdate, request: Request) -> dict[str, Any]:
    ctx = context(request)
    if ctx.jobs.is_busy:
        raise HTTPException(409, "Espera a que termine la tarea en curso.")
    try:
        updated = ctx.repository.reassign_face(
            face_id,
            person_id=body.person_id,
            create_new=body.create_new,
            new_name=body.new_name,
            ignored=body.ignored,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if updated is None:
        raise HTTPException(404, "El rostro no existe.")
    return updated


@router.get("/{person_id}")
def person_detail(person_id: int, request: Request) -> dict[str, Any]:
    person = context(request).repository.get_person(person_id)
    if person is None:
        raise HTTPException(404, "La persona no existe.")
    return person


@router.get("/{person_id}/photos")
def person_photos(
    person_id: int,
    request: Request,
    sort: str = "date_desc",
    page: int = Query(1, ge=1),
    page_size: int = Query(60, ge=1, le=200),
) -> dict[str, Any]:
    ctx = context(request)
    if ctx.repository.get_person(person_id) is None:
        raise HTTPException(404, "La persona no existe.")
    items, total = ctx.repository.list_person_photos(
        person_id, page_size, (page - 1) * page_size, sort
    )
    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/{person_id}/faces")
def person_faces(
    person_id: int,
    request: Request,
    page: int = Query(1, ge=1),
    page_size: int = Query(60, ge=1, le=200),
) -> dict[str, Any]:
    ctx = context(request)
    if ctx.repository.get_person(person_id) is None:
        raise HTTPException(404, "La persona no existe.")
    items, total = ctx.repository.list_person_faces(person_id, page_size, (page - 1) * page_size)
    return {"faces": items, "total": total, "page": page, "page_size": page_size}


@router.patch("/{person_id}")
def update_person(person_id: int, body: PersonUpdate, request: Request) -> dict[str, Any]:
    ctx = context(request)
    try:
        updated = ctx.repository.update_person(
            person_id,
            name=body.name,
            hidden=body.hidden,
            cover_face_id=body.cover_face_id,
        )
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if updated is None:
        raise HTTPException(404, "La persona no existe.")
    return updated


@router.post("/{person_id}/merge")
def merge_people(person_id: int, body: MergeRequest, request: Request) -> dict[str, Any]:
    ctx = context(request)
    if ctx.jobs.is_busy:
        raise HTTPException(409, "Espera a que termine la tarea en curso.")
    if person_id == body.target_person_id:
        raise HTTPException(422, "Elige otra persona distinta para fusionar.")
    merged = ctx.repository.merge_people(person_id, body.target_person_id)
    if merged is None:
        raise HTTPException(404, "Alguna de las personas no existe.")
    return merged

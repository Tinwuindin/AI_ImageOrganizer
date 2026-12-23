"""Eliminación segura de imágenes (envío a la Papelera de reciclaje en Windows)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.core.companions import find_companions
from app.core.thumbnails import thumbnail_path
from app.database.repository import Repository
from app.database.vector_index import VectorIndex
from app.models.face_model import face_crop_path

logger = logging.getLogger(__name__)

TrashCallable = Callable[[Path], None]


def send_to_trash(path: Path) -> None:
    """Envía un archivo a la Papelera de reciclaje de Windows (recuperable)."""
    resolved = path.resolve()
    if not resolved.exists():
        return
    if sys.platform != "win32":
        resolved.unlink()
        return

    import ctypes
    from ctypes import wintypes

    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_uint16),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", wintypes.LPVOID),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    fo_delete = 0x0003
    fof_silent = 0x0004
    fof_noconfirmation = 0x0010
    fof_allowundo = 0x0040
    fof_noerrorui = 0x0400

    shell32 = ctypes.windll.shell32
    shell32.SHFileOperationW.argtypes = (ctypes.POINTER(_SHFILEOPSTRUCTW),)
    shell32.SHFileOperationW.restype = ctypes.c_int

    op = _SHFILEOPSTRUCTW()
    op.wFunc = fo_delete
    op.pFrom = f"{resolved}\0\0"
    op.fFlags = fof_allowundo | fof_noconfirmation | fof_silent | fof_noerrorui

    code = int(shell32.SHFileOperationW(ctypes.byref(op)))
    if code != 0 or op.fAnyOperationsAborted:
        raise OSError(f"No se pudo enviar {resolved.name} a la papelera (código {code}).")


def delete_images_safely(
    repository: Repository,
    vectors: VectorIndex,
    face_vectors: VectorIndex,
    thumbnails_dir: Path,
    face_crops_dir: Path,
    image_ids: Sequence[int],
    trash_fn: TrashCallable = send_to_trash,
    companion_extensions: Sequence[str] = (),
) -> dict[str, Any]:
    """Envía a la papelera los archivos elegidos (y sus acompañantes) y limpia sus índices."""
    unique_ids = list(dict.fromkeys(int(identifier) for identifier in image_ids))
    records = repository.get_images(unique_ids)

    deleted: list[int] = []
    companions_deleted = 0
    failed: list[dict[str, Any]] = []
    freed_bytes = 0
    removed_face_ids: list[int] = []

    for image_id in unique_ids:
        record = records.get(image_id)
        if record is None:
            failed.append({"id": image_id, "error": "La imagen no existe."})
            continue
        file_path = Path(record.path)
        companions = (
            find_companions(file_path, companion_extensions)
            if companion_extensions
            and not repository.has_other_image_with_stem(
                file_path.parent, file_path.stem, image_id
            )
            else []
        )
        try:
            if file_path.exists():
                trash_fn(file_path)
        except OSError as error:
            logger.warning("No se pudo eliminar %s: %s", file_path, error)
            failed.append({"id": image_id, "error": str(error)})
            continue

        for companion in companions:
            try:
                comp_size = companion.stat().st_size if companion.exists() else 0
                if companion.exists():
                    trash_fn(companion)
                    companions_deleted += 1
                    freed_bytes += comp_size
            except OSError as error:
                logger.warning("No se pudo eliminar el acompañante %s: %s", companion, error)

        face_ids, orphan_sha = repository.delete_image_record(image_id)
        deleted.append(image_id)
        freed_bytes += record.size
        removed_face_ids.extend(face_ids)
        for face_id in face_ids:
            face_crop_path(face_crops_dir, face_id).unlink(missing_ok=True)
        if orphan_sha:
            thumbnail_path(thumbnails_dir, orphan_sha).unlink(missing_ok=True)

    if deleted:
        vectors.remove(deleted)
        vectors.save()
    if removed_face_ids:
        face_vectors.remove(removed_face_ids)
        face_vectors.save()

    return {
        "deleted": deleted,
        "companions_deleted": companions_deleted,
        "failed": failed,
        "freed_bytes": freed_bytes,
    }

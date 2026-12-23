"""Localización de archivos acompañantes (RAW como .CR3 y sidecars como .XMP)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path


def find_companions(image_path: Path, companion_extensions: Sequence[str]) -> list[Path]:
    """Devuelve archivos acompañantes en la misma carpeta que comparten el nombre base.

    Cubre tanto ``IMG_0001.CR3`` / ``IMG_0001.xmp`` como sidecars dobles del tipo
    ``IMG_0001.JPG.xmp`` o ``IMG_0001.CR3.xmp``.
    """
    if not companion_extensions:
        return []
    parent = image_path.parent
    if not parent.is_dir():
        return []

    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in companion_extensions}
    stem_lower = image_path.stem.casefold()
    image_name_lower = image_path.name.casefold()
    image_key = os.path.normcase(str(image_path))

    matches: list[Path] = []
    try:
        entries = list(parent.iterdir())
    except OSError:
        return []

    for entry in entries:
        if not entry.is_file():
            continue
        if os.path.normcase(str(entry)) == image_key:
            continue
        suffix_lower = entry.suffix.casefold()
        if suffix_lower not in allowed:
            continue
        entry_stem_lower = entry.stem.casefold()
        # Coincide exactamente con el stem (IMG_0001.CR3, IMG_0001.xmp)
        # o con nombre completo + sidecar (IMG_0001.JPG.xmp, IMG_0001.CR3.xmp).
        if entry_stem_lower == stem_lower or entry_stem_lower == image_name_lower:
            matches.append(entry)
        elif "." in entry_stem_lower:
            base, inner_ext = entry_stem_lower.rsplit(".", 1)
            if base == stem_lower and f".{inner_ext}" in allowed:
                matches.append(entry)

    matches.sort(key=lambda path: path.name.casefold())
    return matches


def companion_target_path(
    companion: Path,
    source_image: Path,
    target_image: Path,
) -> Path:
    """Calcula la ruta destino de un acompañante preservando su sufijo relativo."""
    source_stem = source_image.stem
    target_stem = target_image.stem
    name = companion.name
    if name.casefold().startswith(source_image.name.casefold()):
        suffix = name[len(source_image.name):]
        desired = f"{target_image.name}{suffix}"
    elif name.casefold().startswith(source_stem.casefold()):
        suffix = name[len(source_stem):]
        desired = f"{target_stem}{suffix}"
    else:
        desired = name

    candidate = target_image.parent / desired
    if not os.path.lexists(candidate):
        return candidate
    stem, ext = os.path.splitext(desired)
    counter = 2
    while True:
        alt = target_image.parent / f"{stem}_{counter}{ext}"
        if not os.path.lexists(alt):
            return alt
        counter += 1

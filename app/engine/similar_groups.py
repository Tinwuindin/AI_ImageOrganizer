"""Detección de imágenes visualmente muy similares y selección de la mejor.

Combina dos capas para evitar falsos positivos:

1. Recuperación rápida de candidatas con el índice FAISS (EmbeddingGemma 2).
2. Verificación perceptual sobre las miniaturas mediante dHash de 128 bits
   (gradientes horizontal y vertical) y correlación estructural RGB (16×16).

Para evitar el encadenamiento en grupos grandes, cada componente conexo de 3 o
más imágenes se refina con ``AgglomerativeClustering`` (enlace promedio). Dentro
de cada grupo se evalúa resolución, nitidez (varianza del Laplaciano), tamaño de
archivo, exposición equilibrada y presencia de EXIF para proponer la mejor foto.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.cluster import AgglomerativeClustering

from app.core.thumbnails import open_normalized, thumbnail_path
from app.database.models import ImageRecord
from app.database.repository import Repository
from app.database.vector_index import VectorIndex

logger = logging.getLogger(__name__)

_MIN_EMBEDDING_SIM = 0.80
_SHARPNESS_SIDE = 256


@dataclass(frozen=True)
class ImageSignature:
    """Firma perceptual y métricas de calidad visual calculadas desde la miniatura."""

    dhash: np.ndarray  # 128 bits booleanos (64 horizontales + 64 verticales)
    struct: np.ndarray  # Vector RGB 16×16 normalizado (768 floats)
    sharpness: float  # Varianza del Laplaciano (mayor = más nítida)
    exposure: float  # Equilibrio de exposición en [0, 1]


def compute_signature(image: Image.Image) -> ImageSignature:
    """Calcula dHash de 128 bits, vector estructural RGB, nitidez y exposición."""
    rgb = image.convert("RGB")
    gray = rgb.convert("L")

    h_grid = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    h_bits = (h_grid[:, 1:] > h_grid[:, :-1]).reshape(-1)
    v_grid = np.asarray(gray.resize((8, 9), Image.Resampling.BILINEAR), dtype=np.int16)
    v_bits = (v_grid[1:, :] > v_grid[:-1, :]).reshape(-1)
    dhash = np.concatenate([h_bits, v_bits])

    small = np.asarray(rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    centered = small - float(small.mean())
    norm = float(np.linalg.norm(centered))
    if norm < 1e-6:
        raw = small + 1.0
        struct = raw / max(float(np.linalg.norm(raw)), 1e-12)
    else:
        struct = centered / norm

    sharp_img = gray.copy()
    sharp_img.thumbnail((_SHARPNESS_SIDE, _SHARPNESS_SIDE), Image.Resampling.BILINEAR)
    arr = np.asarray(sharp_img, dtype=np.float32)
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        sharpness = float(lap.var())
    else:
        sharpness = 0.0

    # Exposición: penaliza zonas quemadas/empastadas y brillo extremo.
    clipped = float(np.mean((arr < 8.0) | (arr > 247.0)))
    mean_luma = float(arr.mean()) / 255.0
    brightness_balance = max(0.0, 1.0 - abs(mean_luma - 0.5) * 1.6)
    exposure = float(np.clip(1.0 - 0.65 * clipped - 0.35 * (1.0 - brightness_balance), 0.0, 1.0))

    return ImageSignature(dhash=dhash, struct=struct, sharpness=sharpness, exposure=exposure)


def _load_signature(record: ImageRecord, thumbnails_dir: Path) -> ImageSignature | None:
    thumb = thumbnail_path(thumbnails_dir, record.sha256) if record.sha256 else None
    if thumb is not None and thumb.exists():
        try:
            with Image.open(thumb) as image:
                return compute_signature(image)
        except (OSError, ValueError, UnidentifiedImageError):
            pass
    original = Path(record.path)
    if original.exists():
        try:
            return compute_signature(open_normalized(original, 384))
        except (OSError, ValueError, UnidentifiedImageError) as error:
            logger.debug("No se pudo calcular firma visual de %s: %s", original, error)
    return None


def visual_similarity(sig_a: ImageSignature, sig_b: ImageSignature) -> float:
    """Similitud visual combinada en ``[0, 1]`` entre dos firmas perceptuales."""
    dhash_sim = 1.0 - float(np.count_nonzero(sig_a.dhash != sig_b.dhash)) / len(sig_a.dhash)
    struct_sim = max(0.0, float(sig_a.struct @ sig_b.struct))
    if dhash_sim < 0.70 or struct_sim < 0.70:
        return min(dhash_sim, struct_sim)
    return 0.55 * dhash_sim + 0.45 * struct_sim


def _connected_components(edges: dict[tuple[int, int], float]) -> list[list[int]]:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    visited: set[int] = set()
    components: list[list[int]] = []
    for node in sorted(adjacency):
        if node in visited:
            continue
        component: list[int] = []
        queue = deque([node])
        visited.add(node)
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return components


def _refine_component(
    component: list[int],
    signatures: dict[int, ImageSignature],
    threshold: float,
) -> list[list[int]]:
    """Evita encadenamiento en componentes de 3+ imágenes usando enlace promedio."""
    if len(component) <= 2:
        return [component]
    count = len(component)
    distances = np.zeros((count, count), dtype=np.float64)
    for i in range(count):
        for j in range(i + 1, count):
            sim = visual_similarity(signatures[component[i]], signatures[component[j]])
            dist = max(0.0, 1.0 - sim)
            distances[i, j] = distances[j, i] = dist
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=max(0.005, 1.0 - threshold),
    ).fit_predict(distances)
    grouped: dict[int, list[int]] = defaultdict(list)
    for image_id, label in zip(component, labels):
        grouped[int(label)].append(image_id)
    return [sorted(members) for members in grouped.values() if len(members) >= 2]


def _winner_reason(
    best: ImageRecord,
    best_sig: ImageSignature,
    others: Sequence[tuple[ImageRecord, ImageSignature]],
) -> str:
    best_pixels = (best.width or 0) * (best.height or 0)
    max_other_pixels = max(((r.width or 0) * (r.height or 0) for r, _ in others), default=0)
    max_other_sharp = max((s.sharpness for _, s in others), default=0.0)
    max_other_size = max((r.size for r, _ in others), default=0)
    max_other_exp = max((s.exposure for _, s in others), default=0.0)

    higher_res = best_pixels > max_other_pixels * 1.08
    sharper = best_sig.sharpness > max_other_sharp * 1.12 and best_sig.sharpness > 15.0
    better_exp = best_sig.exposure > max_other_exp + 0.08
    larger = best.size > max_other_size * 1.15

    if higher_res and sharper:
        return "Mayor resolución y más nítida"
    if higher_res:
        return "Mayor resolución"
    if sharper:
        return "Más nítida"
    if better_exp:
        return "Mejor exposición"
    if larger:
        return "Mejor calidad de archivo"
    return "Mejor calidad general"


def _score_group(
    member_ids: Sequence[int],
    records: dict[int, ImageRecord],
    signatures: dict[int, ImageSignature],
    library_items: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    pixels = {i: (records[i].width or 0) * (records[i].height or 0) for i in member_ids}
    sharp_log = {i: math.log1p(max(signatures[i].sharpness, 0.0)) for i in member_ids}
    sizes = {i: records[i].size for i in member_ids}

    max_pixels = max(pixels.values()) or 1
    max_sharp = max(sharp_log.values()) or 1.0
    max_size = max(sizes.values()) or 1

    scores: dict[int, float] = {}
    for image_id in member_ids:
        sig = signatures[image_id]
        record = records[image_id]
        score = (
            35.0 * (pixels[image_id] / max_pixels)
            + 35.0 * (sharp_log[image_id] / max_sharp)
            + 15.0 * (sizes[image_id] / max_size)
            + 10.0 * sig.exposure
            + (5.0 if record.date_taken else 0.0)
        )
        scores[image_id] = round(score, 1)

    ordered = sorted(
        member_ids,
        key=lambda i: (
            -scores[i],
            -pixels[i],
            -signatures[i].sharpness,
            -records[i].size,
            len(records[i].path),
            i,
        ),
    )
    best_id = ordered[0]
    best_sig = signatures[best_id]
    others = [(records[i], signatures[i]) for i in ordered[1:]]
    reason = _winner_reason(records[best_id], best_sig, others)

    similarities = [
        visual_similarity(best_sig, signatures[image_id]) for image_id in ordered[1:]
    ]
    avg_similarity = sum(similarities) / len(similarities) if similarities else 1.0

    members = []
    for image_id in ordered:
        item = library_items.get(image_id)
        if item is None:
            continue
        is_best = image_id == best_id
        sim = 1.0 if is_best else visual_similarity(best_sig, signatures[image_id])
        members.append({
            **item,
            "is_best": is_best,
            "recommended_action": "keep" if is_best else "delete",
            "quality_score": scores[image_id],
            "sharpness": round(signatures[image_id].sharpness, 1),
            "similarity": round(sim, 4),
        })

    recoverable_bytes = sum(records[i].size for i in ordered[1:])
    return {
        "best_image_id": best_id,
        "best_reason": reason,
        "count": len(members),
        "avg_similarity": round(avg_similarity, 4),
        "recoverable_bytes": recoverable_bytes,
        "members": members,
    }


def find_similar_groups(
    repository: Repository,
    vectors: VectorIndex,
    thumbnails_dir: Path,
    *,
    threshold: float = 0.90,
    neighbors: int = 20,
) -> dict[str, Any]:
    """Encuentra grupos de imágenes visualmente muy similares y propone la mejor."""
    ids = repository.embedded_active_ids()
    dismissed = repository.dismissed_similar_pairs()
    if len(ids) < 2 or len(vectors) < 2:
        return {
            "groups": [],
            "total": 0,
            "threshold": threshold,
            "recoverable_bytes": 0,
            "proposed_delete_count": 0,
            "dismissed_count": len(dismissed),
        }

    records = repository.get_images(ids)
    active_set = set(records.keys())
    candidate_pairs: set[tuple[int, int]] = set()
    query_limit = min(neighbors + 1, len(vectors))

    for image_id in ids:
        vector = vectors.get(image_id)
        if vector is None:
            continue
        rec_a = records[image_id]
        for other_id, emb_sim in vectors.search(vector, query_limit):
            if other_id == image_id or other_id not in active_set:
                continue
            if emb_sim < _MIN_EMBEDDING_SIM:
                break
            pair = (image_id, other_id) if image_id < other_id else (other_id, image_id)
            if pair in candidate_pairs or pair in dismissed:
                continue
            rec_b = records[other_id]
            # Los duplicados byte por byte tienen su propia sección.
            if rec_a.sha256 and rec_a.sha256 == rec_b.sha256:
                continue
            candidate_pairs.add(pair)

    if not candidate_pairs:
        return {
            "groups": [],
            "total": 0,
            "threshold": threshold,
            "recoverable_bytes": 0,
            "proposed_delete_count": 0,
            "dismissed_count": len(dismissed),
        }

    candidate_ids = {image_id for pair in candidate_pairs for image_id in pair}
    signatures: dict[int, ImageSignature] = {}
    for image_id in candidate_ids:
        sig = _load_signature(records[image_id], thumbnails_dir)
        if sig is not None:
            signatures[image_id] = sig

    verified_edges: dict[tuple[int, int], float] = {}
    for a, b in candidate_pairs:
        if a not in signatures or b not in signatures:
            continue
        sim = visual_similarity(signatures[a], signatures[b])
        if sim >= threshold:
            verified_edges[(a, b)] = sim

    raw_components = _connected_components(verified_edges)
    clusters: list[list[int]] = []
    for component in raw_components:
        clusters.extend(_refine_component(component, signatures, threshold))

    all_member_ids = [image_id for cluster in clusters for image_id in cluster]
    library_items = repository.library_items(all_member_ids)

    groups = [
        _score_group(cluster, records, signatures, library_items)
        for cluster in clusters
    ]
    groups = [group for group in groups if group["count"] >= 2]
    groups.sort(key=lambda g: (-g["recoverable_bytes"], -g["avg_similarity"], g["best_image_id"]))

    return {
        "groups": groups,
        "total": len(groups),
        "threshold": threshold,
        "recoverable_bytes": sum(group["recoverable_bytes"] for group in groups),
        "proposed_delete_count": sum(group["count"] - 1 for group in groups),
        "dismissed_count": len(dismissed),
    }

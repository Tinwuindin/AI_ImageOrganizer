"""Detección incremental de rostros y agrupación en un catálogo de personas.

El flujo protege siempre las ediciones manuales:

1. Solo escanea imágenes activas que aún no han pasado por la detección facial.
2. Cada rostro nuevo intenta asociarse primero a las personas ya existentes
   comparando su vector con el centroide de cada persona.
3. Los rostros sin asignar se agrupan entre sí por similitud coseno con enlace
   promedio (``AgglomerativeClustering``), que evita el encadenamiento entre
   personas distintas y funciona igual con grupos grandes o de una sola foto.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import UnidentifiedImageError
from sklearn.cluster import AgglomerativeClustering

from app.core.config import AppConfig
from app.database.repository import Repository
from app.database.vector_index import VectorIndex
from app.models.face_model import FaceAnalyzerProtocol, save_face_crop
from app.services.jobs import JobContext

logger = logging.getLogger(__name__)

STAGE_FACE_DETECT = "face_detect"
STAGE_FACE_CLUSTER = "face_cluster"


def reconcile_face_vectors(repository: Repository, face_vectors: VectorIndex) -> None:
    """Corrige diferencias entre SQLite y el índice FAISS de rostros."""
    registered = set(repository.face_ids())
    indexed = {int(identifier) for identifier in face_vectors.ids()}
    orphans = sorted(indexed - registered)
    lost = sorted(registered - indexed)
    if orphans:
        face_vectors.remove(orphans)
        face_vectors.save()
    if lost:
        logger.warning("%d vectores faciales no están en FAISS: se reescanearán.", len(lost))
        repository.reset_faces_by_ids(lost)


def cluster_face_embeddings(vectors: np.ndarray, cluster_threshold: float) -> np.ndarray:
    """Agrupa vectores faciales normalizados por similitud coseno promedio."""
    count = len(vectors)
    if count == 0:
        return np.empty((0,), dtype=np.int64)
    if count == 1:
        return np.array([0], dtype=np.int64)

    distance_threshold = max(0.01, min(1.99, 1.0 - cluster_threshold))
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_threshold,
    ).fit_predict(vectors)
    return labels.astype(np.int64)


def _unit_mean(matrix: np.ndarray) -> np.ndarray:
    centroid = matrix.mean(axis=0).astype(np.float32)
    norm = float(np.linalg.norm(centroid))
    return centroid / max(norm, 1e-12)


class FaceCatalogService:
    def __init__(
        self,
        config: AppConfig,
        repository: Repository,
        face_vectors: VectorIndex,
        analyzer: FaceAnalyzerProtocol,
    ) -> None:
        self._config = config
        self._repository = repository
        self._vectors = face_vectors
        self._analyzer = analyzer

    def scan(self, job: JobContext) -> dict[str, int]:
        """Escanea imágenes pendientes y actualiza el catálogo de personas."""
        reconcile_face_vectors(self._repository, self._vectors)
        pending = self._repository.ids_pending_face_scan()
        job.stage(STAGE_FACE_DETECT, len(pending))

        scanned = 0
        detected = 0
        failed = 0
        unsaved = 0

        if pending:
            records = self._repository.get_images(pending)
            self._analyzer.load()
            try:
                for image_id in pending:
                    if job.cancelled:
                        break
                    record = records[image_id]
                    try:
                        faces = self._analyzer.analyze(Path(record.path))
                    except (OSError, ValueError, UnidentifiedImageError) as error:
                        failed += 1
                        logger.warning("No se pudo detectar rostros en %s: %s", record.path, error)
                        scanned += 1
                        job.advance(scanned)
                        continue

                    if faces:
                        saved_ids = self._repository.save_detected_faces(
                            image_id,
                            self._analyzer.model_name,
                            [(face.bbox, face.score) for face in faces],
                        )
                        embeddings = np.stack([face.embedding for face in faces])
                        self._vectors.add(saved_ids, embeddings)
                        for face_id, face in zip(saved_ids, faces):
                            save_face_crop(self._config.face_crops_dir, face_id, face.crop_jpeg)
                        detected += len(saved_ids)
                        unsaved += len(saved_ids)
                    else:
                        self._repository.mark_face_scan(image_id, self._analyzer.model_name, 0)

                    scanned += 1
                    job.advance(scanned)
                    if unsaved >= self._config.faces.checkpoint_every:
                        self._vectors.save()
                        unsaved = 0
            finally:
                self._vectors.save()
                self._analyzer.unload()

        job.stage(STAGE_FACE_CLUSTER)
        grouped = self.assign_and_cluster()
        summary = {
            "scanned": scanned,
            "detected": detected,
            "failed": failed,
            **grouped,
        }
        job.note("faces", summary)
        return summary

    def assign_and_cluster(self) -> dict[str, int]:
        """Asigna rostros pendientes a personas existentes o crea grupos nuevos."""
        unassigned = self._repository.unassigned_faces()
        if not unassigned:
            return {"matched": 0, "new_people": 0}

        unassigned_ids = [face["id"] for face in unassigned]
        unassigned_vectors = self._vectors.matrix(unassigned_ids)

        matched = 0
        remaining_indices: list[int] = []

        centroids = self._existing_centroids()
        if centroids:
            person_ids = list(centroids.keys())
            centroid_matrix = np.stack([centroids[pid] for pid in person_ids])
            similarities = unassigned_vectors @ centroid_matrix.T
            assignments: list[tuple[int, int]] = []
            for row, face_id in enumerate(unassigned_ids):
                best_col = int(np.argmax(similarities[row]))
                best_sim = float(similarities[row, best_col])
                if best_sim >= self._config.faces.match_threshold:
                    assignments.append((face_id, person_ids[best_col]))
                else:
                    remaining_indices.append(row)
            if assignments:
                self._repository.assign_faces_bulk(assignments, confirmed=False)
                matched = len(assignments)
        else:
            remaining_indices = list(range(len(unassigned)))

        new_people = 0
        if remaining_indices:
            rem_faces = [unassigned[i] for i in remaining_indices]
            rem_vectors = unassigned_vectors[remaining_indices]
            labels = cluster_face_embeddings(rem_vectors, self._config.faces.cluster_threshold)
            clusters: dict[int, list[dict[str, object]]] = {}
            for face, label in zip(rem_faces, labels):
                clusters.setdefault(int(label), []).append(face)

            for members in clusters.values():
                if len(members) < self._config.faces.min_cluster_size:
                    continue
                cover = max(
                    members,
                    key=lambda f: (
                        float(f["score"]),
                        (float(f["x2"]) - float(f["x1"])) * (float(f["y2"]) - float(f["y1"])),
                    ),
                )
                self._repository.create_person_for_faces(
                    [int(f["id"]) for f in members],
                    cover_face_id=int(cover["id"]),
                )
                new_people += 1

        self._repository.cleanup_empty_people()
        return {"matched": matched, "new_people": new_people}

    def recluster_unnamed(self) -> dict[str, int]:
        """Reagrupa los rostros sin confirmar de personas sin nombre."""
        reconcile_face_vectors(self._repository, self._vectors)
        self._repository.unassign_unnamed_unconfirmed_faces()
        return self.assign_and_cluster()

    def _existing_centroids(self) -> dict[int, np.ndarray]:
        grouped = self._repository.assigned_face_ids_by_person()
        centroids: dict[int, np.ndarray] = {}
        for person_id, face_ids in grouped.items():
            valid: Sequence[int] = [fid for fid in face_ids if self._vectors.get(fid) is not None]
            if not valid:
                continue
            centroids[person_id] = _unit_mean(self._vectors.matrix(valid))
        return centroids

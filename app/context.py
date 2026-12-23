"""Componentes compartidos de la aplicación.

Se construyen en un solo lugar para que las pruebas puedan sustituir los modelos
por dobles sin GPU.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace

from app.core.config import AppConfig, GemmaConfig
from app.core.thumbnails import configure_pillow
from app.database.repository import Repository
from app.database.vector_index import VectorIndex
from app.engine.categorizer import ImageClassifier
from app.engine.faces import FaceCatalogService, reconcile_face_vectors
from app.engine.indexing import ImageEncoderProtocol, IndexingPipeline, reconcile_vectors
from app.models.embedding_model import ImageEncoder, QueryEncoder
from app.models.face_model import FaceAnalyzer, FaceAnalyzerProtocol
from app.models.gemma_classifier import GemmaClassifier
from app.services.deletion import TrashCallable, send_to_trash
from app.services.jobs import JobRunner
from app.services.organization import OrganizationService
from app.services.search_service import QueryEncoderProtocol, SearchService


@dataclass
class AppContext:
    config: AppConfig
    repository: Repository
    vectors: VectorIndex
    face_vectors: VectorIndex
    jobs: JobRunner
    pipeline: IndexingPipeline
    faces: FaceCatalogService
    search: SearchService
    organization: OrganizationService
    classifier: ImageClassifier
    trash_file: TrashCallable = send_to_trash

    def reset(self) -> None:
        """Borra todos los datos del organizador para empezar desde cero.

        No toca ninguna imagen original del disco: solo limpia la base de datos,
        los índices FAISS, las miniaturas y los recortes de rostros generados.
        """
        self.jobs.reset()
        self.classifier.unload()
        self.vectors.clear()
        self.face_vectors.clear()
        self.repository.reset_all()
        shutil.rmtree(self.config.thumbnails_dir, ignore_errors=True)
        shutil.rmtree(self.config.face_crops_dir, ignore_errors=True)
        (self.config.data_dir / "llama-server.log").unlink(missing_ok=True)


def build_context(
    config: AppConfig,
    image_encoder: ImageEncoderProtocol | None = None,
    query_encoder: QueryEncoderProtocol | None = None,
    classifier: ImageClassifier | None = None,
    face_analyzer: FaceAnalyzerProtocol | None = None,
    trash_file: TrashCallable = send_to_trash,
) -> AppContext:
    configure_pillow(config.scanner.max_image_pixels)
    repository = Repository(config.database_path)
    vectors = VectorIndex(config.vector_index_path, config.embedding.dimension)
    reconcile_vectors(repository, vectors)
    face_vectors = VectorIndex(config.face_index_path, config.faces.dimension)
    reconcile_face_vectors(repository, face_vectors)

    gemma = classifier or GemmaClassifier(
        _resolved_gemma(config),
        config.resolve(config.paths.llama_server),
        config.data_dir / "llama-server.log",
    )
    pipeline = IndexingPipeline(
        config=config,
        repository=repository,
        vectors=vectors,
        image_encoder=image_encoder or ImageEncoder(config),
        classifier=gemma,
    )
    faces = FaceCatalogService(
        config=config,
        repository=repository,
        face_vectors=face_vectors,
        analyzer=face_analyzer or FaceAnalyzer(config),
    )
    organization = OrganizationService(repository, config.organization)
    organization.recover_interrupted()
    return AppContext(
        config=config,
        repository=repository,
        vectors=vectors,
        face_vectors=face_vectors,
        jobs=JobRunner(),
        pipeline=pipeline,
        faces=faces,
        search=SearchService(
            repository, vectors, query_encoder or QueryEncoder(config), config.search
        ),
        organization=organization,
        classifier=gemma,
        trash_file=trash_file,
    )


def _resolved_gemma(config: AppConfig) -> GemmaConfig:
    return replace(
        config.gemma,
        model_path=config.resolve(config.gemma.model_path),
        mmproj_path=config.resolve(config.gemma.mmproj_path),
    )

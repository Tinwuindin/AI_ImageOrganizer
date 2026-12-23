"""Acceso a SQLite.

Cada hilo usa su propia conexión. WAL permite que la interfaz lea mientras el
análisis escribe, y todas las escrituras pasan por transacciones explícitas.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.database.models import (
    ACTIVE_STATUSES,
    DEFAULT_CATEGORIES,
    OP_DONE,
    OP_FAILED,
    OP_PLANNED,
    OP_UNDONE,
    PLAN_DRAFT,
    SCHEMA,
    SOURCE_MANUAL,
    STATUS_CLASSIFIED,
    STATUS_DUPLICATE,
    STATUS_EMBEDDED,
    STATUS_ERROR,
    STATUS_MISSING,
    STATUS_SCANNED,
    Category,
    Classification,
    CompanionOperation,
    ImageFilters,
    ImageRecord,
    NewOperation,
    Operation,
    Plan,
    ScannedFile,
)

# SQLite limita los parámetros por sentencia: las listas largas van por tramos.
_CHUNK_SIZE = 900

_SORT_COLUMNS = {
    "date_desc": "COALESCE(i.date_taken, datetime(i.mtime, 'unixepoch')) DESC, i.id DESC",
    "date_asc": "COALESCE(i.date_taken, datetime(i.mtime, 'unixepoch')) ASC, i.id ASC",
    "name": "i.filename COLLATE NOCASE ASC, i.id ASC",
    "size": "i.size DESC, i.id ASC",
    "confidence": "c.confidence ASC, i.id ASC",
}

_LIBRARY_COLUMNS = """
    i.id, i.path, i.sha256, i.filename, i.extension, i.width, i.height, i.size,
    i.mtime, i.date_taken, i.status, i.error, i.cluster_id,
    c.category, c.subcategory, c.description, c.tags, c.ocr_text, c.confidence,
    c.model_version, c.source
"""

# El estado se deduce de lo que ya existe, así nunca se repite trabajo hecho.
_DERIVED_STATUS = f"""
    CASE
        WHEN id IN (SELECT image_id FROM classifications) THEN '{STATUS_CLASSIFIED}'
        WHEN id IN (SELECT image_id FROM image_embeddings) THEN '{STATUS_EMBEDDED}'
        ELSE '{STATUS_SCANNED}'
    END
"""


def _chunks(items: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), _CHUNK_SIZE):
        yield items[start:start + _CHUNK_SIZE]


def _placeholders(count: int) -> str:
    return ",".join("?" * count)


def _to_image(row: sqlite3.Row) -> ImageRecord:
    return ImageRecord(**dict(row))


def _to_classification(row: sqlite3.Row) -> Classification:
    data = dict(row)
    data["tags"] = tuple(json.loads(data["tags"]))
    return Classification(**data)


def _to_operation(row: sqlite3.Row) -> Operation:
    data = dict(row)
    data["included"] = bool(data["included"])
    return Operation(**data)


def _library_item(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["tags"] = json.loads(item["tags"]) if item["tags"] else []
    return item


def _extension_of(path: str) -> str:
    return Path(path).suffix.lower()


class Repository:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._local = threading.local()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection.executescript(SCHEMA)
        self._seed_categories()

    @property
    def connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self._path, timeout=30, isolation_level=None)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA foreign_keys=ON")
            self._local.connection = connection
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connection
        if connection.in_transaction:
            yield connection
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            yield connection
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")

    def _seed_categories(self) -> None:
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM categories LIMIT 1").fetchone():
                return
            connection.executemany(
                "INSERT INTO categories (name, description, position) VALUES (?, ?, ?)",
                [(name, text, index) for index, (name, text) in enumerate(DEFAULT_CATEGORIES)],
            )

    def reset_all(self) -> None:
        """Elimina todo el contenido indexado y restaura las categorías iniciales."""
        with self.transaction() as connection:
            for table in (
                "companion_operations",
                "operations",
                "organization_plans",
                "duplicate_groups",
                "dismissed_similar_pairs",
                "faces",
                "face_scans",
                "people",
                "classifications",
                "image_embeddings",
                "image_search",
                "images",
                "categories",
            ):
                connection.execute(f"DELETE FROM {table}")
            has_sequence = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence'"
            ).fetchone()
            if has_sequence:
                connection.execute("DELETE FROM sqlite_sequence")
        self._seed_categories()
        try:
            self.connection.execute("VACUUM")
            self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass

    # ------------------------------------------------------------------
    # Imágenes
    # ------------------------------------------------------------------

    def get_image(self, image_id: int) -> ImageRecord | None:
        row = self.connection.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        return _to_image(row) if row else None

    def get_images(self, ids: Sequence[int]) -> dict[int, ImageRecord]:
        records: dict[int, ImageRecord] = {}
        for chunk in _chunks(list(ids)):
            rows = self.connection.execute(
                f"SELECT * FROM images WHERE id IN ({_placeholders(len(chunk))})", chunk
            )
            records.update({row["id"]: _to_image(row) for row in rows})
        return records

    def all_images(self) -> dict[str, ImageRecord]:
        """Todas las imágenes registradas, indexadas por ruta."""
        rows = self.connection.execute("SELECT * FROM images")
        return {row["path"]: _to_image(row) for row in rows}

    def find_by_sha256(self, sha256: str) -> list[ImageRecord]:
        rows = self.connection.execute("SELECT * FROM images WHERE sha256 = ?", (sha256,))
        return [_to_image(row) for row in rows]

    def insert_image(self, file: ScannedFile) -> int:
        status = STATUS_ERROR if file.error else STATUS_SCANNED
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT INTO images (path, sha256, filename, extension, width, height, size,
                                    mtime, date_taken, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file.path, file.sha256, Path(file.path).name, _extension_of(file.path),
                    file.width, file.height, file.size, file.mtime, file.date_taken,
                    status, file.error,
                ),
            )
            image_id = int(cursor.lastrowid)
            self._reindex(connection, image_id)
        return image_id

    def update_image_content(self, image_id: int, file: ScannedFile) -> None:
        """Registra que el archivo cambió de contenido: su análisis ya no vale."""
        status = STATUS_ERROR if file.error else STATUS_SCANNED
        with self.transaction() as connection:
            connection.execute("DELETE FROM classifications WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM image_embeddings WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM faces WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM face_scans WHERE image_id = ?", (image_id,))
            connection.execute(
                """
                UPDATE images
                SET sha256 = ?, width = ?, height = ?, size = ?, mtime = ?, date_taken = ?,
                    status = ?, error = ?, cluster_id = NULL
                WHERE id = ?
                """,
                (
                    file.sha256, file.width, file.height, file.size, file.mtime,
                    file.date_taken, status, file.error, image_id,
                ),
            )
            self._reindex(connection, image_id)

    def touch_image(self, image_id: int, mtime: float) -> None:
        """El archivo se tocó pero su contenido es el mismo."""
        with self.transaction() as connection:
            connection.execute("UPDATE images SET mtime = ? WHERE id = ?", (mtime, image_id))

    def relocate_image(self, image_id: int, path: str, mtime: float) -> None:
        """Actualiza la ruta de una imagen conservando todo su análisis."""
        with self.transaction() as connection:
            connection.execute(
                "UPDATE images SET path = ?, filename = ?, extension = ?, mtime = ? WHERE id = ?",
                (path, Path(path).name, _extension_of(path), mtime, image_id),
            )
            self._reindex(connection, image_id)

    def set_status(self, ids: Sequence[int], status: str, error: str | None = None) -> None:
        with self.transaction() as connection:
            for chunk in _chunks(list(ids)):
                connection.execute(
                    f"UPDATE images SET status = ?, error = ? "
                    f"WHERE id IN ({_placeholders(len(chunk))})",
                    (status, error, *chunk),
                )

    def record_error(self, image_id: int, error: str) -> None:
        """Anota un fallo pasajero: la imagen se reintenta en el siguiente análisis."""
        with self.transaction() as connection:
            connection.execute("UPDATE images SET error = ? WHERE id = ?", (error, image_id))

    def restore_status(self, ids: Sequence[int]) -> None:
        """Devuelve imágenes al flujo, en la etapa que les corresponda."""
        with self.transaction() as connection:
            for chunk in _chunks(list(ids)):
                connection.execute(
                    f"UPDATE images SET status = {_DERIVED_STATUS}, error = NULL "
                    f"WHERE id IN ({_placeholders(len(chunk))})",
                    chunk,
                )

    def ids_pending_embedding(self) -> list[int]:
        rows = self.connection.execute(
            f"""
            SELECT id FROM images
            WHERE status IN ({_placeholders(len(ACTIVE_STATUSES))})
              AND id NOT IN (SELECT image_id FROM image_embeddings)
            ORDER BY id
            """,
            ACTIVE_STATUSES,
        )
        return [row["id"] for row in rows]

    def embedded_active_ids(self) -> list[int]:
        """Imágenes con vector que participan en agrupación y clasificación."""
        rows = self.connection.execute(
            f"""
            SELECT i.id FROM images i
            JOIN image_embeddings e ON e.image_id = i.id
            WHERE i.status IN ({_placeholders(len(ACTIVE_STATUSES))})
            ORDER BY i.id
            """,
            ACTIVE_STATUSES,
        )
        return [row["id"] for row in rows]

    def set_clusters(self, assignments: Iterable[tuple[int, int | None]]) -> None:
        with self.transaction() as connection:
            connection.executemany(
                "UPDATE images SET cluster_id = ? WHERE id = ?",
                [(cluster, image_id) for image_id, cluster in assignments],
            )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def save_embeddings(self, ids: Sequence[int], model: str) -> None:
        with self.transaction() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO image_embeddings (image_id, vector_id, model) "
                "VALUES (?, ?, ?)",
                [(image_id, image_id, model) for image_id in ids],
            )
            for chunk in _chunks(list(ids)):
                connection.execute(
                    f"UPDATE images SET status = '{STATUS_EMBEDDED}' "
                    f"WHERE status = '{STATUS_SCANNED}' "
                    f"AND id IN ({_placeholders(len(chunk))})",
                    chunk,
                )

    def embedding_ids(self) -> list[int]:
        rows = self.connection.execute("SELECT vector_id FROM image_embeddings")
        return [row["vector_id"] for row in rows]

    def delete_embeddings(self, ids: Sequence[int]) -> None:
        with self.transaction() as connection:
            for chunk in _chunks(list(ids)):
                connection.execute(
                    f"DELETE FROM image_embeddings WHERE image_id IN ({_placeholders(len(chunk))})",
                    chunk,
                )

    # ------------------------------------------------------------------
    # Clasificaciones
    # ------------------------------------------------------------------

    def get_classification(self, image_id: int) -> Classification | None:
        row = self.connection.execute(
            "SELECT * FROM classifications WHERE image_id = ?", (image_id,)
        ).fetchone()
        return _to_classification(row) if row else None

    def get_classifications(self, ids: Sequence[int]) -> dict[int, Classification]:
        result: dict[int, Classification] = {}
        for chunk in _chunks(list(ids)):
            rows = self.connection.execute(
                f"SELECT * FROM classifications WHERE image_id IN ({_placeholders(len(chunk))})",
                chunk,
            )
            result.update({row["image_id"]: _to_classification(row) for row in rows})
        return result

    def save_classifications(self, items: Sequence[Classification]) -> None:
        with self.transaction() as connection:
            for item in items:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO classifications
                        (image_id, category, subcategory, description, tags, ocr_text,
                         confidence, model_version, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.image_id, item.category, item.subcategory, item.description,
                        json.dumps(list(item.tags), ensure_ascii=False), item.ocr_text,
                        item.confidence, item.model_version, item.source,
                    ),
                )
                connection.execute(
                    f"UPDATE images SET status = '{STATUS_CLASSIFIED}', error = NULL "
                    f"WHERE id = ? AND status IN ('{STATUS_SCANNED}', '{STATUS_EMBEDDED}', "
                    f"'{STATUS_ERROR}')",
                    (item.image_id,),
                )
                self._reindex(connection, item.image_id)

    def set_manual_category(self, image_id: int, category: str, subcategory: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                f"""
                INSERT INTO classifications
                    (image_id, category, subcategory, confidence, model_version, source)
                VALUES (?, ?, ?, 1.0, '{SOURCE_MANUAL}', '{SOURCE_MANUAL}')
                ON CONFLICT(image_id) DO UPDATE SET
                    category = excluded.category,
                    subcategory = excluded.subcategory,
                    confidence = 1.0,
                    source = '{SOURCE_MANUAL}'
                """,
                (image_id, category, subcategory),
            )
            connection.execute(
                f"UPDATE images SET status = '{STATUS_CLASSIFIED}' WHERE id = ?", (image_id,)
            )
            self._reindex(connection, image_id)

    def subcategory_names(self) -> list[tuple[str, str]]:
        rows = self.connection.execute(
            "SELECT DISTINCT category, subcategory FROM classifications WHERE subcategory != ''"
        )
        return [(row["category"], row["subcategory"]) for row in rows]

    def _reindex(self, connection: sqlite3.Connection, image_id: int) -> None:
        """Mantiene sincronizado el índice de texto completo de una imagen."""
        row = connection.execute(
            """
            SELECT i.filename, c.category, c.subcategory, c.description, c.tags, c.ocr_text
            FROM images i LEFT JOIN classifications c ON c.image_id = i.id
            WHERE i.id = ?
            """,
            (image_id,),
        ).fetchone()
        connection.execute("DELETE FROM image_search WHERE rowid = ?", (image_id,))
        if row is None:
            return
        tags = " ".join(json.loads(row["tags"])) if row["tags"] else ""
        connection.execute(
            """
            INSERT INTO image_search
                (rowid, filename, category, subcategory, description, tags, ocr_text)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image_id, row["filename"], row["category"] or "", row["subcategory"] or "",
                row["description"] or "", tags, row["ocr_text"] or "",
            ),
        )

    # ------------------------------------------------------------------
    # Búsqueda y biblioteca
    # ------------------------------------------------------------------

    def search_text(self, match_expression: str, limit: int) -> list[int]:
        """Identificadores que coinciden en el índice de texto, del mejor al peor."""
        rows = self.connection.execute(
            "SELECT rowid FROM image_search WHERE image_search MATCH ? ORDER BY rank LIMIT ?",
            (match_expression, limit),
        )
        return [row["rowid"] for row in rows]

    def library_items(self, ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        """Datos de presentación de las imágenes indicadas que siguen disponibles."""
        items: dict[int, dict[str, Any]] = {}
        for chunk in _chunks(list(ids)):
            rows = self.connection.execute(
                f"""
                SELECT {_LIBRARY_COLUMNS}
                FROM images i LEFT JOIN classifications c ON c.image_id = i.id
                WHERE i.id IN ({_placeholders(len(chunk))})
                  AND i.status IN ({_placeholders(len(ACTIVE_STATUSES))})
                """,
                (*chunk, *ACTIVE_STATUSES),
            )
            items.update({row["id"]: _library_item(row) for row in rows})
        return items

    def library_item(self, image_id: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            f"""
            SELECT {_LIBRARY_COLUMNS}
            FROM images i LEFT JOIN classifications c ON c.image_id = i.id
            WHERE i.id = ?
            """,
            (image_id,),
        ).fetchone()
        return _library_item(row) if row else None

    def list_images(
        self,
        filters: ImageFilters,
        limit: int,
        offset: int,
        sort: str = "date_desc",
    ) -> tuple[list[dict[str, Any]], int]:
        conditions: list[str] = []
        parameters: list[Any] = []
        if filters.status:
            conditions.append("i.status = ?")
            parameters.append(filters.status)
        else:
            conditions.append(f"i.status IN ({_placeholders(len(ACTIVE_STATUSES))})")
            parameters.extend(ACTIVE_STATUSES)
        if filters.category:
            conditions.append("c.category = ?")
            parameters.append(filters.category)
        if filters.subcategory is not None:
            conditions.append("c.subcategory = ?")
            parameters.append(filters.subcategory)
        if filters.source:
            conditions.append("c.source = ?")
            parameters.append(filters.source)
        if filters.max_confidence is not None:
            conditions.append("c.confidence < ?")
            parameters.append(filters.max_confidence)
        where = " AND ".join(conditions)
        order = _SORT_COLUMNS.get(sort, _SORT_COLUMNS["date_desc"])
        base = f"FROM images i LEFT JOIN classifications c ON c.image_id = i.id WHERE {where}"
        total = self.connection.execute(f"SELECT COUNT(*) {base}", parameters).fetchone()[0]
        rows = self.connection.execute(
            f"SELECT {_LIBRARY_COLUMNS} {base} ORDER BY {order} LIMIT ? OFFSET ?",
            (*parameters, limit, offset),
        )
        return [_library_item(row) for row in rows], total

    def category_tree(self) -> list[dict[str, Any]]:
        """Categorías con sus subcategorías y conteos."""
        counts = self.connection.execute(
            f"""
            SELECT c.category, c.subcategory, COUNT(*) AS total
            FROM classifications c JOIN images i ON i.id = c.image_id
            WHERE i.status IN ({_placeholders(len(ACTIVE_STATUSES))})
            GROUP BY c.category, c.subcategory
            """,
            ACTIVE_STATUSES,
        ).fetchall()
        tree: dict[str, dict[str, Any]] = {
            category.name: {
                "id": category.id,
                "name": category.name,
                "description": category.description,
                "total": 0,
                "subcategories": [],
            }
            for category in self.list_categories()
        }
        for row in counts:
            node = tree.setdefault(
                row["category"],
                {"id": None, "name": row["category"], "description": "", "total": 0,
                 "subcategories": []},
            )
            node["total"] += row["total"]
            if row["subcategory"]:
                node["subcategories"].append({"name": row["subcategory"], "total": row["total"]})
        for node in tree.values():
            node["subcategories"].sort(key=lambda item: (-item["total"], item["name"]))
        return list(tree.values())

    def stats(self) -> dict[str, Any]:
        statuses = {
            row["status"]: row["total"]
            for row in self.connection.execute(
                "SELECT status, COUNT(*) AS total FROM images GROUP BY status"
            )
        }
        sources = {
            row["source"]: row["total"]
            for row in self.connection.execute(
                "SELECT source, COUNT(*) AS total FROM classifications GROUP BY source"
            )
        }
        clusters = self.connection.execute(
            "SELECT COUNT(DISTINCT cluster_id) FROM images WHERE cluster_id IS NOT NULL"
        ).fetchone()[0]
        return {
            "total": sum(statuses.values()),
            "library": sum(statuses.get(status, 0) for status in ACTIVE_STATUSES),
            "statuses": statuses,
            "sources": sources,
            "clusters": clusters,
            "duplicate_groups": self.connection.execute(
                "SELECT COUNT(*) FROM duplicate_groups"
            ).fetchone()[0],
        }

    # ------------------------------------------------------------------
    # Categorías
    # ------------------------------------------------------------------

    def list_categories(self) -> list[Category]:
        rows = self.connection.execute("SELECT * FROM categories ORDER BY position, name")
        return [Category(**dict(row)) for row in rows]

    def get_category(self, category_id: int) -> Category | None:
        row = self.connection.execute(
            "SELECT * FROM categories WHERE id = ?", (category_id,)
        ).fetchone()
        return Category(**dict(row)) if row else None

    def create_category(self, name: str, description: str) -> Category:
        """Agrega una categoría al inicio: las propias suelen ser las más específicas."""
        with self.transaction() as connection:
            position = connection.execute(
                "SELECT COALESCE(MIN(position), 1) - 1 FROM categories"
            ).fetchone()[0]
            cursor = connection.execute(
                "INSERT INTO categories (name, description, position) VALUES (?, ?, ?)",
                (name, description, position),
            )
            return Category(int(cursor.lastrowid), name, description, position)

    def update_category(self, category_id: int, name: str, description: str) -> None:
        current = self.get_category(category_id)
        if current is None:
            return
        with self.transaction() as connection:
            connection.execute(
                "UPDATE categories SET name = ?, description = ? WHERE id = ?",
                (name, description, category_id),
            )
            if name != current.name:
                self._move_classifications(connection, current.name, name)

    def delete_category(self, category_id: int, reassign_to: str) -> None:
        current = self.get_category(category_id)
        if current is None:
            return
        with self.transaction() as connection:
            self._move_classifications(connection, current.name, reassign_to)
            connection.execute("DELETE FROM categories WHERE id = ?", (category_id,))

    def _move_classifications(
        self, connection: sqlite3.Connection, source: str, target: str
    ) -> None:
        ids = [
            row["image_id"]
            for row in connection.execute(
                "SELECT image_id FROM classifications WHERE category = ?", (source,)
            )
        ]
        connection.execute(
            "UPDATE classifications SET category = ? WHERE category = ?", (target, source)
        )
        for image_id in ids:
            self._reindex(connection, image_id)

    # ------------------------------------------------------------------
    # Duplicados
    # ------------------------------------------------------------------

    def duplicate_candidates(self) -> dict[str, list[ImageRecord]]:
        """Copias presentes de cada contenido que aparece más de una vez."""
        excluded = (STATUS_MISSING, STATUS_ERROR)
        rows = self.connection.execute(
            f"""
            SELECT * FROM images
            WHERE status NOT IN ({_placeholders(len(excluded))})
              AND sha256 IN (
                  SELECT sha256 FROM images
                  WHERE status NOT IN ({_placeholders(len(excluded))})
                  GROUP BY sha256 HAVING COUNT(*) > 1
              )
            ORDER BY sha256, id
            """,
            (*excluded, *excluded),
        )
        groups: dict[str, list[ImageRecord]] = {}
        for row in rows:
            groups.setdefault(row["sha256"], []).append(_to_image(row))
        return groups

    def replace_duplicate_groups(self, groups: Sequence[tuple[str, int]]) -> None:
        """Sustituye los grupos por ``(sha256, id_canónico)``."""
        with self.transaction() as connection:
            connection.execute("DELETE FROM duplicate_groups")
            connection.executemany(
                "INSERT INTO duplicate_groups (sha256, canonical_image_id) VALUES (?, ?)", groups
            )

    def orphaned_duplicates(self) -> list[int]:
        """Imágenes marcadas como copia cuyo grupo ya no existe."""
        rows = self.connection.execute(
            f"""
            SELECT id FROM images
            WHERE status = '{STATUS_DUPLICATE}'
              AND sha256 NOT IN (SELECT sha256 FROM duplicate_groups)
            """
        )
        return [row["id"] for row in rows]

    def duplicate_groups(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        total = self.connection.execute("SELECT COUNT(*) FROM duplicate_groups").fetchone()[0]
        groups = self.connection.execute(
            """
            SELECT g.id, g.sha256, g.canonical_image_id, i.size,
                   (SELECT COUNT(*) FROM images m
                    WHERE m.sha256 = g.sha256 AND m.status != ?) AS copies
            FROM duplicate_groups g JOIN images i ON i.id = g.canonical_image_id
            ORDER BY copies * i.size DESC, g.id
            LIMIT ? OFFSET ?
            """,
            (STATUS_MISSING, limit, offset),
        ).fetchall()
        result = []
        for group in groups:
            members = self.connection.execute(
                """
                SELECT id, path, filename, width, height, size, date_taken, status
                FROM images WHERE sha256 = ? AND status != ? ORDER BY path
                """,
                (group["sha256"], STATUS_MISSING),
            ).fetchall()
            result.append({
                "id": group["id"],
                "sha256": group["sha256"],
                "canonical_image_id": group["canonical_image_id"],
                "size": group["size"],
                "copies": group["copies"],
                "members": [dict(member) for member in members],
            })
        return result, total

    def duplicate_recoverable_bytes(self) -> int:
        """Espacio que ocupan las copias sobrantes."""
        row = self.connection.execute(
            f"SELECT COALESCE(SUM(size), 0) FROM images WHERE status = '{STATUS_DUPLICATE}'"
        ).fetchone()
        return int(row[0])

    def duplicate_group(self, group_id: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM duplicate_groups WHERE id = ?", (group_id,)
        ).fetchone()
        return dict(row) if row else None

    def set_canonical(self, group_id: int, image_id: int) -> bool:
        """Cambia la copia que se conserva; el análisis acompaña a la canónica."""
        with self.transaction() as connection:
            group = connection.execute(
                "SELECT sha256, canonical_image_id FROM duplicate_groups WHERE id = ?", (group_id,)
            ).fetchone()
            target = self.get_image(image_id)
            if group is None or target is None or target.sha256 != group["sha256"]:
                return False
            if target.status == STATUS_MISSING:
                return False
            previous = group["canonical_image_id"]
            if previous == image_id:
                return True
            cluster = connection.execute(
                "SELECT cluster_id FROM images WHERE id = ?", (previous,)
            ).fetchone()["cluster_id"]
            connection.execute(
                "UPDATE classifications SET image_id = ? WHERE image_id = ?", (image_id, previous)
            )
            connection.execute(
                "UPDATE image_embeddings SET image_id = ?, vector_id = ? WHERE image_id = ?",
                (image_id, image_id, previous),
            )
            connection.execute(
                "UPDATE faces SET image_id = ? WHERE image_id = ?", (image_id, previous)
            )
            connection.execute(
                "UPDATE face_scans SET image_id = ? WHERE image_id = ?", (image_id, previous)
            )
            connection.execute(
                "UPDATE images SET status = ?, cluster_id = NULL WHERE id = ?",
                (STATUS_DUPLICATE, previous),
            )
            connection.execute(
                f"UPDATE images SET status = {_DERIVED_STATUS}, cluster_id = ? WHERE id = ?",
                (cluster, image_id),
            )
            connection.execute(
                "UPDATE duplicate_groups SET canonical_image_id = ? WHERE id = ?",
                (image_id, group_id),
            )
            self._reindex(connection, previous)
            self._reindex(connection, image_id)
        return True

    # ------------------------------------------------------------------
    # Planes de organización
    # ------------------------------------------------------------------

    def organizable_images(self) -> list[dict[str, Any]]:
        """Imágenes clasificadas que pueden entrar en un plan."""
        rows = self.connection.execute(
            f"""
            SELECT {_LIBRARY_COLUMNS}
            FROM images i JOIN classifications c ON c.image_id = i.id
            WHERE i.status = '{STATUS_CLASSIFIED}'
            ORDER BY i.id
            """
        )
        return [_library_item(row) for row in rows]

    def duplicate_copies(self) -> list[ImageRecord]:
        rows = self.connection.execute(
            f"SELECT * FROM images WHERE status = '{STATUS_DUPLICATE}' ORDER BY id"
        )
        return [_to_image(row) for row in rows]

    def create_plan(
        self, destination: str, template: str, operations: Sequence[NewOperation]
    ) -> int:
        with self.transaction() as connection:
            cursor = connection.execute(
                "INSERT INTO organization_plans (destination, template, status) VALUES (?, ?, ?)",
                (destination, template, PLAN_DRAFT),
            )
            plan_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO operations
                    (plan_id, image_id, source_path, target_path, folder, reason, included)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        plan_id, item.image_id, item.source_path, item.target_path,
                        item.folder, item.reason, int(item.included),
                    )
                    for item in operations
                ],
            )
        return plan_id

    def get_plan(self, plan_id: int) -> Plan | None:
        row = self.connection.execute(
            "SELECT * FROM organization_plans WHERE id = ?", (plan_id,)
        ).fetchone()
        return Plan(**dict(row)) if row else None

    def list_plans(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT p.*,
                   COUNT(o.id) AS total,
                   SUM(o.included) AS included,
                   SUM(o.status = ?) AS done,
                   SUM(o.status = ?) AS failed,
                   SUM(o.status = ?) AS undone
            FROM organization_plans p LEFT JOIN operations o ON o.plan_id = p.id
            GROUP BY p.id ORDER BY p.id DESC LIMIT ?
            """,
            (OP_DONE, OP_FAILED, OP_UNDONE, limit),
        )
        return [dict(row) for row in rows]

    def set_plan_status(self, plan_id: int, status: str, executed: bool = False) -> None:
        with self.transaction() as connection:
            if executed:
                connection.execute(
                    "UPDATE organization_plans SET status = ?, "
                    "executed_at = datetime('now', 'localtime') WHERE id = ?",
                    (status, plan_id),
                )
            else:
                connection.execute(
                    "UPDATE organization_plans SET status = ? WHERE id = ?", (status, plan_id)
                )

    def delete_plan(self, plan_id: int) -> None:
        with self.transaction() as connection:
            connection.execute("DELETE FROM organization_plans WHERE id = ?", (plan_id,))

    def plan_folders(self, plan_id: int) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT folder, COUNT(*) AS total, SUM(included) AS included,
                   SUM(status = ?) AS done, SUM(status = ?) AS failed,
                   SUM(reason = 'low_confidence') AS low_confidence
            FROM operations WHERE plan_id = ?
            GROUP BY folder ORDER BY folder COLLATE NOCASE
            """,
            (OP_DONE, OP_FAILED, plan_id),
        ).fetchall()
        folders = []
        for row in rows:
            samples = self.connection.execute(
                "SELECT image_id FROM operations WHERE plan_id = ? AND folder = ? LIMIT 6",
                (plan_id, row["folder"]),
            )
            folders.append({**dict(row), "sample_ids": [item["image_id"] for item in samples]})
        return folders

    def plan_operations(
        self,
        plan_id: int,
        folder: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Operation]:
        query = "SELECT * FROM operations WHERE plan_id = ?"
        parameters: list[Any] = [plan_id]
        if folder is not None:
            query += " AND folder = ?"
            parameters.append(folder)
        query += " ORDER BY id"
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            parameters.extend([limit, offset])
        return [_to_operation(row) for row in self.connection.execute(query, parameters)]

    def plan_targets(self, plan_id: int) -> set[str]:
        rows = self.connection.execute(
            "SELECT target_path FROM operations WHERE plan_id = ?", (plan_id,)
        )
        return {row["target_path"] for row in rows}

    def get_operation(self, operation_id: int) -> Operation | None:
        row = self.connection.execute(
            "SELECT * FROM operations WHERE id = ?", (operation_id,)
        ).fetchone()
        return _to_operation(row) if row else None

    def set_operation_included(self, operation_id: int, included: bool) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET included = ? WHERE id = ? AND status = ?",
                (int(included), operation_id, OP_PLANNED),
            )

    def set_folder_included(self, plan_id: int, folder: str, included: bool) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET included = ? "
                "WHERE plan_id = ? AND folder = ? AND status = ?",
                (int(included), plan_id, folder, OP_PLANNED),
            )

    def retarget_operation(self, operation_id: int, target_path: str, folder: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET target_path = ?, folder = ? WHERE id = ? AND status = ?",
                (target_path, folder, operation_id, OP_PLANNED),
            )

    def finish_operation(
        self,
        operation: Operation,
        new_path: str,
        new_mtime: float,
        status: str,
    ) -> None:
        """Registra en una sola transacción el movimiento y la nueva ruta."""
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET status = ?, error = NULL, "
                "executed_at = datetime('now', 'localtime') WHERE id = ?",
                (status, operation.id),
            )
            self.relocate_image(operation.image_id, new_path, new_mtime)

    def fail_operation(self, operation_id: int, error: str) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET status = ?, error = ? WHERE id = ?",
                (OP_FAILED, error, operation_id),
            )

    def note_operation_error(self, operation_id: int, error: str) -> None:
        """Anota un error sin cambiar el estado: el archivo sigue donde estaba."""
        with self.transaction() as connection:
            connection.execute(
                "UPDATE operations SET error = ? WHERE id = ?", (error, operation_id)
            )

    def record_companion_operation(
        self,
        operation_id: int,
        source_path: str,
        target_path: str,
        sha256: str = "",
        status: str = OP_DONE,
        error: str | None = None,
    ) -> int:
        with self.transaction() as connection:
            cursor = connection.execute(
                """
                INSERT INTO companion_operations
                    (operation_id, source_path, target_path, sha256, status, error)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (operation_id, source_path, target_path, sha256, status, error),
            )
            return int(cursor.lastrowid)

    def companion_operations(self, operation_id: int) -> list[CompanionOperation]:
        rows = self.connection.execute(
            "SELECT * FROM companion_operations WHERE operation_id = ? ORDER BY id",
            (operation_id,),
        )
        return [CompanionOperation(**dict(row)) for row in rows]

    def update_companion_operation(
        self, companion_id: int, status: str, error: str | None = None
    ) -> None:
        with self.transaction() as connection:
            connection.execute(
                "UPDATE companion_operations SET status = ?, error = ? WHERE id = ?",
                (status, error, companion_id),
            )

    def has_other_image_with_stem(
        self, directory: Path, stem: str, exclude_image_id: int
    ) -> bool:
        """Indica si otra imagen activa en la misma carpeta comparte el nombre base."""
        prefix = str(directory).rstrip("\\/")
        active = _placeholders(len(ACTIVE_STATUSES))
        rows = self.connection.execute(
            f"""
            SELECT path FROM images
            WHERE id != ? AND status IN ({active})
            """,
            (exclude_image_id, *ACTIVE_STATUSES),
        )
        dir_key = Path(prefix)
        target_stem = stem.casefold()
        for row in rows:
            candidate = Path(row["path"])
            if candidate.parent == dir_key and candidate.stem.casefold() == target_stem:
                return True
        return False

    # ------------------------------------------------------------------
    # Personas y rostros
    # ------------------------------------------------------------------

    def ids_pending_face_scan(self) -> list[int]:
        rows = self.connection.execute(
            f"""
            SELECT id FROM images
            WHERE status IN ({_placeholders(len(ACTIVE_STATUSES))})
              AND id NOT IN (SELECT image_id FROM face_scans)
            ORDER BY id
            """,
            ACTIVE_STATUSES,
        )
        return [row["id"] for row in rows]

    def face_ids(self) -> list[int]:
        rows = self.connection.execute("SELECT id FROM faces")
        return [row["id"] for row in rows]

    def reset_faces_by_ids(self, ids: Sequence[int]) -> None:
        """Borra rostros sin vector y marca sus imágenes para reescaneo."""
        with self.transaction() as connection:
            image_ids: set[int] = set()
            for chunk in _chunks(list(ids)):
                rows = connection.execute(
                    f"SELECT DISTINCT image_id FROM faces WHERE id IN ({_placeholders(len(chunk))})",
                    chunk,
                )
                image_ids.update(row["image_id"] for row in rows)
                connection.execute(
                    f"DELETE FROM faces WHERE id IN ({_placeholders(len(chunk))})",
                    chunk,
                )
            for chunk in _chunks(sorted(image_ids)):
                connection.execute(
                    f"DELETE FROM face_scans WHERE image_id IN ({_placeholders(len(chunk))})",
                    chunk,
                )
            self._cleanup_empty_people(connection)

    def save_detected_faces(
        self,
        image_id: int,
        model: str,
        detections: Sequence[tuple[tuple[float, float, float, float], float]],
    ) -> list[int]:
        saved: list[int] = []
        with self.transaction() as connection:
            connection.execute("DELETE FROM faces WHERE image_id = ?", (image_id,))
            for (x1, y1, x2, y2), score in detections:
                cursor = connection.execute(
                    """
                    INSERT INTO faces (image_id, x1, y1, x2, y2, score)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (image_id, x1, y1, x2, y2, score),
                )
                saved.append(int(cursor.lastrowid))
            connection.execute(
                """
                INSERT OR REPLACE INTO face_scans (image_id, model, face_count)
                VALUES (?, ?, ?)
                """,
                (image_id, model, len(saved)),
            )
        return saved

    def mark_face_scan(self, image_id: int, model: str, face_count: int) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO face_scans (image_id, model, face_count)
                VALUES (?, ?, ?)
                """,
                (image_id, model, face_count),
            )

    def unassigned_faces(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            f"""
            SELECT f.*
            FROM faces f JOIN images i ON i.id = f.image_id
            WHERE f.person_id IS NULL
              AND f.ignored = 0
              AND i.status IN ({_placeholders(len(ACTIVE_STATUSES))})
            ORDER BY f.id
            """,
            ACTIVE_STATUSES,
        )
        return [dict(row) for row in rows]

    def assigned_face_ids_by_person(self) -> dict[int, list[int]]:
        rows = self.connection.execute(
            f"""
            SELECT f.person_id, f.id
            FROM faces f JOIN images i ON i.id = f.image_id
            WHERE f.person_id IS NOT NULL
              AND f.ignored = 0
              AND i.status IN ({_placeholders(len(ACTIVE_STATUSES))})
            ORDER BY f.person_id, f.id
            """,
            ACTIVE_STATUSES,
        )
        grouped: dict[int, list[int]] = {}
        for row in rows:
            grouped.setdefault(int(row["person_id"]), []).append(int(row["id"]))
        return grouped

    def assign_faces_bulk(
        self, assignments: Sequence[tuple[int, int]], confirmed: bool = False
    ) -> None:
        with self.transaction() as connection:
            connection.executemany(
                "UPDATE faces SET person_id = ?, confirmed = CASE WHEN ? THEN 1 ELSE confirmed END "
                "WHERE id = ?",
                [(person_id, int(confirmed), face_id) for face_id, person_id in assignments],
            )

    def create_person_for_faces(
        self,
        face_ids: Sequence[int],
        name: str = "",
        cover_face_id: int | None = None,
        confirmed: bool = False,
    ) -> int:
        cover = cover_face_id if cover_face_id is not None else (face_ids[0] if face_ids else None)
        with self.transaction() as connection:
            cursor = connection.execute(
                "INSERT INTO people (name, cover_face_id) VALUES (?, ?)",
                (name.strip(), cover),
            )
            person_id = int(cursor.lastrowid)
            if face_ids:
                connection.executemany(
                    "UPDATE faces SET person_id = ?, ignored = 0, "
                    "confirmed = CASE WHEN ? THEN 1 ELSE confirmed END WHERE id = ?",
                    [(person_id, int(confirmed), face_id) for face_id in face_ids],
                )
            return person_id

    def unassign_unnamed_unconfirmed_faces(self) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE faces
                SET person_id = NULL
                WHERE confirmed = 0
                  AND ignored = 0
                  AND person_id IN (
                      SELECT id FROM people WHERE TRIM(name) = '' AND hidden = 0
                  )
                """
            )
            self._cleanup_empty_people(connection)

    def cleanup_empty_people(self) -> None:
        with self.transaction() as connection:
            self._cleanup_empty_people(connection)

    def _cleanup_empty_people(self, connection: sqlite3.Connection) -> None:
        """Elimina personas sin rostros activos y repara portadas huérfanas."""
        active = _placeholders(len(ACTIVE_STATUSES))
        connection.execute(
            f"""
            DELETE FROM people
            WHERE id NOT IN (
                SELECT DISTINCT f.person_id
                FROM faces f JOIN images i ON i.id = f.image_id
                WHERE f.person_id IS NOT NULL
                  AND f.ignored = 0
                  AND i.status IN ({active})
            )
            """,
            ACTIVE_STATUSES,
        )
        broken = connection.execute(
            f"""
            SELECT p.id
            FROM people p
            WHERE p.cover_face_id IS NULL
               OR p.cover_face_id NOT IN (
                   SELECT f.id FROM faces f JOIN images i ON i.id = f.image_id
                   WHERE f.person_id = p.id
                     AND f.ignored = 0
                     AND i.status IN ({active})
               )
            """,
            ACTIVE_STATUSES,
        ).fetchall()
        for row in broken:
            best = connection.execute(
                f"""
                SELECT f.id
                FROM faces f JOIN images i ON i.id = f.image_id
                WHERE f.person_id = ?
                  AND f.ignored = 0
                  AND i.status IN ({active})
                ORDER BY f.score DESC, (f.x2 - f.x1) * (f.y2 - f.y1) DESC, f.id ASC
                LIMIT 1
                """,
                (row["id"], *ACTIVE_STATUSES),
            ).fetchone()
            if best is not None:
                connection.execute(
                    "UPDATE people SET cover_face_id = ? WHERE id = ?",
                    (best["id"], row["id"]),
                )

    def face_stats(self) -> dict[str, int]:
        active = _placeholders(len(ACTIVE_STATUSES))
        scanned = self.connection.execute(
            f"""
            SELECT COUNT(*) FROM face_scans fs
            JOIN images i ON i.id = fs.image_id
            WHERE i.status IN ({active})
            """,
            ACTIVE_STATUSES,
        ).fetchone()[0]
        library = self.connection.execute(
            f"SELECT COUNT(*) FROM images WHERE status IN ({active})",
            ACTIVE_STATUSES,
        ).fetchone()[0]
        total_faces = self.connection.execute(
            f"""
            SELECT COUNT(*) FROM faces f
            JOIN images i ON i.id = f.image_id
            WHERE f.ignored = 0 AND i.status IN ({active})
            """,
            ACTIVE_STATUSES,
        ).fetchone()[0]
        people_count = self.connection.execute(
            "SELECT COUNT(*) FROM people WHERE hidden = 0"
        ).fetchone()[0]
        named_count = self.connection.execute(
            "SELECT COUNT(*) FROM people WHERE hidden = 0 AND TRIM(name) != ''"
        ).fetchone()[0]
        hidden_count = self.connection.execute(
            "SELECT COUNT(*) FROM people WHERE hidden = 1"
        ).fetchone()[0]
        return {
            "scanned_images": int(scanned),
            "pending_images": max(0, int(library) - int(scanned)),
            "total_faces": int(total_faces),
            "people_count": int(people_count),
            "named_people_count": int(named_count),
            "hidden_people_count": int(hidden_count),
        }

    def list_people(
        self,
        include_hidden: bool = False,
        min_photos: int = 1,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        active = _placeholders(len(ACTIVE_STATUSES))
        conditions: list[str] = []
        parameters: list[Any] = list(ACTIVE_STATUSES)
        if not include_hidden:
            conditions.append("p.hidden = 0")
        if query and query.strip():
            conditions.append("p.name LIKE ? COLLATE NOCASE")
            parameters.append(f"%{query.strip()}%")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self.connection.execute(
            f"""
            SELECT p.id, p.name, p.cover_face_id, p.hidden, p.created_at,
                   COUNT(DISTINCT f.image_id) AS photo_count,
                   COUNT(f.id) AS face_count
            FROM people p
            JOIN faces f ON f.person_id = p.id AND f.ignored = 0
            JOIN images i ON i.id = f.image_id AND i.status IN ({active})
            {where}
            GROUP BY p.id
            HAVING COUNT(DISTINCT f.image_id) >= ?
            ORDER BY
                CASE WHEN TRIM(p.name) != '' THEN 0 ELSE 1 END,
                photo_count DESC,
                p.name COLLATE NOCASE ASC,
                p.id ASC
            """,
            (*parameters, min_photos),
        )
        return [{**dict(row), "hidden": bool(row["hidden"])} for row in rows]

    def get_person(self, person_id: int) -> dict[str, Any] | None:
        active = _placeholders(len(ACTIVE_STATUSES))
        row = self.connection.execute(
            f"""
            SELECT p.id, p.name, p.cover_face_id, p.hidden, p.created_at,
                   COUNT(DISTINCT i.id) AS photo_count,
                   COUNT(i.id) AS face_count
            FROM people p
            LEFT JOIN faces f ON f.person_id = p.id AND f.ignored = 0
            LEFT JOIN images i ON i.id = f.image_id AND i.status IN ({active})
            WHERE p.id = ?
            GROUP BY p.id
            """,
            (*ACTIVE_STATUSES, person_id),
        ).fetchone()
        if row is None:
            return None
        return {**dict(row), "hidden": bool(row["hidden"])}

    def list_person_photos(
        self,
        person_id: int,
        limit: int,
        offset: int,
        sort: str = "date_desc",
    ) -> tuple[list[dict[str, Any]], int]:
        active = _placeholders(len(ACTIVE_STATUSES))
        order = _SORT_COLUMNS.get(sort, _SORT_COLUMNS["date_desc"])
        base = f"""
            FROM images i
            LEFT JOIN classifications c ON c.image_id = i.id
            WHERE i.status IN ({active})
              AND EXISTS (
                  SELECT 1 FROM faces f
                  WHERE f.image_id = i.id AND f.person_id = ? AND f.ignored = 0
              )
        """
        parameters: list[Any] = [*ACTIVE_STATUSES, person_id]
        total = self.connection.execute(f"SELECT COUNT(*) {base}", parameters).fetchone()[0]
        rows = self.connection.execute(
            f"SELECT {_LIBRARY_COLUMNS} {base} ORDER BY {order} LIMIT ? OFFSET ?",
            (*parameters, limit, offset),
        )
        return [_library_item(row) for row in rows], int(total)

    def list_person_faces(
        self, person_id: int, limit: int, offset: int
    ) -> tuple[list[dict[str, Any]], int]:
        active = _placeholders(len(ACTIVE_STATUSES))
        base = f"""
            FROM faces f
            JOIN images i ON i.id = f.image_id
            JOIN people p ON p.id = f.person_id
            WHERE f.person_id = ?
              AND f.ignored = 0
              AND i.status IN ({active})
        """
        parameters: list[Any] = [person_id, *ACTIVE_STATUSES]
        total = self.connection.execute(f"SELECT COUNT(*) {base}", parameters).fetchone()[0]
        rows = self.connection.execute(
            f"""
            SELECT f.id, f.image_id, f.person_id, f.x1, f.y1, f.x2, f.y2,
                   f.score, f.confirmed, i.filename, i.date_taken,
                   (p.cover_face_id = f.id) AS is_cover
            {base}
            ORDER BY f.score DESC, f.id DESC
            LIMIT ? OFFSET ?
            """,
            (*parameters, limit, offset),
        )
        items = [
            {**dict(row), "confirmed": bool(row["confirmed"]), "is_cover": bool(row["is_cover"])}
            for row in rows
        ]
        return items, int(total)

    def get_face(self, face_id: int) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM faces WHERE id = ?", (face_id,)).fetchone()
        if row is None:
            return None
        return {**dict(row), "confirmed": bool(row["confirmed"]), "ignored": bool(row["ignored"])}

    def image_faces(self, image_id: int) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT f.id, f.image_id, f.person_id, f.x1, f.y1, f.x2, f.y2,
                   f.score, f.confirmed,
                   p.name AS person_name, p.cover_face_id, p.hidden AS person_hidden
            FROM faces f
            LEFT JOIN people p ON p.id = f.person_id
            WHERE f.image_id = ? AND f.ignored = 0
            ORDER BY f.x1 ASC, f.id ASC
            """,
            (image_id,),
        )
        return [
            {
                **dict(row),
                "confirmed": bool(row["confirmed"]),
                "person_hidden": bool(row["person_hidden"]) if row["person_hidden"] is not None else False,
            }
            for row in rows
        ]

    def update_person(
        self,
        person_id: int,
        *,
        name: str | None = None,
        hidden: bool | None = None,
        cover_face_id: int | None = None,
    ) -> dict[str, Any] | None:
        with self.transaction() as connection:
            existing = connection.execute(
                "SELECT id FROM people WHERE id = ?", (person_id,)
            ).fetchone()
            if existing is None:
                return None
            if name is not None:
                connection.execute(
                    "UPDATE people SET name = ? WHERE id = ?", (name.strip(), person_id)
                )
            if hidden is not None:
                connection.execute(
                    "UPDATE people SET hidden = ? WHERE id = ?", (int(hidden), person_id)
                )
            if cover_face_id is not None:
                valid = connection.execute(
                    "SELECT 1 FROM faces WHERE id = ? AND person_id = ? AND ignored = 0",
                    (cover_face_id, person_id),
                ).fetchone()
                if valid is None:
                    raise ValueError("El rostro no pertenece a esta persona.")
                connection.execute(
                    "UPDATE people SET cover_face_id = ? WHERE id = ?",
                    (cover_face_id, person_id),
                )
        return self.get_person(person_id)

    def merge_people(self, source_person_id: int, target_person_id: int) -> dict[str, Any] | None:
        if source_person_id == target_person_id:
            return self.get_person(target_person_id)
        with self.transaction() as connection:
            source = connection.execute(
                "SELECT id, name, cover_face_id FROM people WHERE id = ?", (source_person_id,)
            ).fetchone()
            target = connection.execute(
                "SELECT id, name, cover_face_id FROM people WHERE id = ?", (target_person_id,)
            ).fetchone()
            if source is None or target is None:
                return None
            connection.execute(
                "UPDATE faces SET person_id = ?, confirmed = 1 WHERE person_id = ?",
                (target_person_id, source_person_id),
            )
            new_name = target["name"] if target["name"].strip() else source["name"]
            new_cover = target["cover_face_id"] or source["cover_face_id"]
            connection.execute(
                "UPDATE people SET name = ?, cover_face_id = ?, hidden = 0 WHERE id = ?",
                (new_name, new_cover, target_person_id),
            )
            connection.execute("DELETE FROM people WHERE id = ?", (source_person_id,))
            self._cleanup_empty_people(connection)
        return self.get_person(target_person_id)

    def reassign_face(
        self,
        face_id: int,
        *,
        person_id: int | None = None,
        create_new: bool = False,
        new_name: str = "",
        ignored: bool | None = None,
    ) -> dict[str, Any] | None:
        with self.transaction() as connection:
            face = connection.execute(
                "SELECT id, person_id FROM faces WHERE id = ?", (face_id,)
            ).fetchone()
            if face is None:
                return None
            if ignored is True:
                connection.execute(
                    "UPDATE faces SET ignored = 1, person_id = NULL, confirmed = 1 WHERE id = ?",
                    (face_id,),
                )
            elif create_new:
                cursor = connection.execute(
                    "INSERT INTO people (name, cover_face_id) VALUES (?, ?)",
                    (new_name.strip(), face_id),
                )
                created_id = int(cursor.lastrowid)
                connection.execute(
                    "UPDATE faces SET person_id = ?, ignored = 0, confirmed = 1 WHERE id = ?",
                    (created_id, face_id),
                )
            elif person_id is not None:
                target = connection.execute(
                    "SELECT id FROM people WHERE id = ?", (person_id,)
                ).fetchone()
                if target is None:
                    raise ValueError("La persona de destino no existe.")
                connection.execute(
                    "UPDATE faces SET person_id = ?, ignored = 0, confirmed = 1 WHERE id = ?",
                    (person_id, face_id),
                )
            elif ignored is False:
                connection.execute(
                    "UPDATE faces SET ignored = 0 WHERE id = ?", (face_id,)
                )
            self._cleanup_empty_people(connection)
        return self.get_face(face_id)

    # ------------------------------------------------------------------
    # Imágenes visualmente similares y eliminación
    # ------------------------------------------------------------------

    def dismissed_similar_pairs(self) -> set[tuple[int, int]]:
        rows = self.connection.execute(
            "SELECT image_a, image_b FROM dismissed_similar_pairs"
        )
        return {(int(row["image_a"]), int(row["image_b"])) for row in rows}

    def dismiss_similar_group(self, image_ids: Sequence[int]) -> int:
        unique = sorted({int(identifier) for identifier in image_ids})
        pairs = [
            (unique[i], unique[j])
            for i in range(len(unique))
            for j in range(i + 1, len(unique))
        ]
        if not pairs:
            return 0
        with self.transaction() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO dismissed_similar_pairs (image_a, image_b) VALUES (?, ?)",
                pairs,
            )
        return len(pairs)

    def clear_dismissed_similar(self) -> None:
        with self.transaction() as connection:
            connection.execute("DELETE FROM dismissed_similar_pairs")

    def delete_image_record(self, image_id: int) -> tuple[list[int], str | None]:
        """Elimina una imagen y sus dependencias de la base de datos.

        Devuelve ``(face_ids_eliminados, sha256_huerfano_o_None)``.
        """
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT sha256 FROM images WHERE id = ?", (image_id,)
            ).fetchone()
            if row is None:
                return [], None
            sha256 = str(row["sha256"])
            face_ids = [
                int(face["id"])
                for face in connection.execute(
                    "SELECT id FROM faces WHERE image_id = ?", (image_id,)
                )
            ]
            connection.execute("DELETE FROM operations WHERE image_id = ?", (image_id,))
            connection.execute("DELETE FROM image_search WHERE rowid = ?", (image_id,))
            connection.execute("DELETE FROM images WHERE id = ?", (image_id,))
            remaining = connection.execute(
                "SELECT COUNT(*) FROM images WHERE sha256 = ?", (sha256,)
            ).fetchone()[0]
            if remaining <= 1:
                connection.execute("DELETE FROM duplicate_groups WHERE sha256 = ?", (sha256,))
                if remaining == 1:
                    connection.execute(
                        f"UPDATE images SET status = {_DERIVED_STATUS} "
                        f"WHERE sha256 = ? AND status = '{STATUS_DUPLICATE}'",
                        (sha256,),
                    )
            self._cleanup_empty_people(connection)
            return face_ids, (sha256 if remaining == 0 and sha256 else None)

"""Detección y reconocimiento facial local con modelos ONNX (InsightFace buffalo_l).

Solo este módulo conoce ``onnxruntime``, SCRFD (``det_10g.onnx``) y ArcFace
(``w600k_r50.onnx``). El resto de la aplicación opera sobre ``FaceAnalyzerProtocol``
y vectores normalizados de 512 dimensiones.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from app.core.config import AppConfig, FacesConfig
from app.core.thumbnails import encode_jpeg, open_normalized

logger = logging.getLogger(__name__)

_ANALYZE_MAX_SIDE = 1600
_NMS_IOU_THRESHOLD = 0.4
_CROP_MARGIN = 0.35
_STRIDES = (8, 16, 32)
_NUM_ANCHORS = 2

# Puntos de referencia estándar de ArcFace sobre un recorte de 112×112 px:
# ojo izquierdo, ojo derecho, nariz, comisura izquierda y comisura derecha.
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


class FaceError(RuntimeError):
    """El modelo de detección o reconocimiento facial no está disponible."""


@dataclass(frozen=True)
class DetectedFace:
    """Rostro detectado en una imagen con coordenadas normalizadas ``[0, 1]``."""

    bbox: tuple[float, float, float, float]
    score: float
    embedding: np.ndarray
    crop_jpeg: bytes


class FaceAnalyzerProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def analyze(self, image_path: Path) -> list[DetectedFace]: ...


def face_crop_path(crops_dir: Path, face_id: int) -> Path:
    """Ruta en disco para el recorte JPEG de un rostro."""
    return crops_dir / f"{face_id // 1000:04d}" / f"{face_id}.jpg"


def save_face_crop(crops_dir: Path, face_id: int, jpeg_bytes: bytes) -> Path:
    """Guarda el recorte del rostro de forma atómica."""
    target = face_crop_path(crops_dir, face_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_bytes(jpeg_bytes)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Supresión de no máximos clásica en NumPy."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[current], x1[rest])
        yy1 = np.maximum(y1[current], y1[rest])
        xx2 = np.minimum(x2[current], x2[rest])
        yy2 = np.minimum(y2[current], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(areas[current] + areas[rest] - inter, 1e-12)
        order = rest[iou <= iou_threshold]
    return keep


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Transformación de similitud 2D (Umeyama) que lleva ``src`` a ``dst`` (3×3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    covariance = (dst_demean.T @ src_demean) / num
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(covariance) < 0:
        d[1] = -1.0

    u, singular, vt = np.linalg.svd(covariance)
    rank = int(np.linalg.matrix_rank(covariance))
    if rank == 0:
        return None
    if rank == 1:
        if np.linalg.det(u) * np.linalg.det(vt) > 0:
            rotation = u @ vt
        else:
            d_fixed = d.copy()
            d_fixed[1] = -1.0
            rotation = u @ np.diag(d_fixed) @ vt
    else:
        rotation = u @ np.diag(d) @ vt

    variance = float((src_demean ** 2).sum() / num)
    if variance < 1e-12:
        return None
    scale = float((singular @ d) / variance)
    translation = dst_mean - scale * (rotation @ src_mean)

    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = scale * rotation
    matrix[:2, 2] = translation
    return matrix


def align_face(image: Image.Image, landmarks: np.ndarray, box: np.ndarray) -> Image.Image:
    """Alinea el rostro a 112×112 según sus 5 puntos faciales (con respaldo al recorte)."""
    transform = estimate_similarity_transform(landmarks, _ARCFACE_DST)
    if transform is not None:
        try:
            inverse = np.linalg.inv(transform)
            coeffs = tuple(float(v) for v in inverse[:2, :].reshape(-1))
            return image.transform(
                (112, 112), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC
            )
        except np.linalg.LinAlgError:
            pass
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    crop = image.crop((max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)))
    return crop.resize((112, 112), Image.Resampling.BICUBIC)


def make_face_crop(image: Image.Image, box: np.ndarray, size: int) -> bytes:
    """Recorte cuadrado con margen alrededor del rostro para mostrar como avatar."""
    x1, y1, x2, y2 = (float(v) for v in box)
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    side = max(width, height) * (1.0 + 2.0 * _CROP_MARGIN)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    left = max(0, int(round(cx - side / 2.0)))
    top = max(0, int(round(cy - side / 2.0)))
    right = min(image.width, int(round(cx + side / 2.0)))
    bottom = min(image.height, int(round(cy + side / 2.0)))
    if right <= left or bottom <= top:
        crop = image.copy()
    else:
        crop = image.crop((left, top, right, bottom))
    crop.thumbnail((size, size), Image.Resampling.LANCZOS)
    return encode_jpeg(crop, quality=84)


def _anchor_centers(det_size: int, stride: int) -> np.ndarray:
    grid_h = det_size // stride
    grid_w = det_size // stride
    centers = np.stack(np.mgrid[:grid_h, :grid_w][::-1], axis=-1).astype(np.float32)
    centers = (centers * stride).reshape(-1, 2)
    return np.stack([centers] * _NUM_ANCHORS, axis=1).reshape(-1, 2)


class FaceAnalyzer:
    """Detector SCRFD + extractor de embeddings ArcFace mediante ``onnxruntime``."""

    def __init__(self, config: AppConfig) -> None:
        self._app_config = config
        self._config: FacesConfig = config.faces
        self._detector: Any = None
        self._recognizer: Any = None
        self._det_input_name = ""
        self._rec_input_name = ""
        self._anchors: dict[int, np.ndarray] = {}

    @property
    def model_name(self) -> str:
        return self._config.model_name

    def load(self) -> None:
        if self._detector is not None and self._recognizer is not None:
            return
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise FaceError(
                "Falta onnxruntime. Instala las dependencias con: "
                "pip install -r requirements.txt"
            ) from error

        detector_path = self._app_config.resolve(self._config.detector_path)
        recognizer_path = self._app_config.resolve(self._config.recognizer_path)
        for path in (detector_path, recognizer_path):
            if not path.exists():
                raise FaceError(
                    f"No se encontró {path}. Ejecuta: python scripts/download_models.py"
                )

        options = ort.SessionOptions()
        options.intra_op_num_threads = self._config.threads
        available = ort.get_available_providers()
        providers = [
            provider
            for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if provider in available
        ] or ["CPUExecutionProvider"]

        logger.info("Cargando modelos faciales (%s)", providers[0])
        self._detector = ort.InferenceSession(
            str(detector_path), sess_options=options, providers=providers
        )
        self._recognizer = ort.InferenceSession(
            str(recognizer_path), sess_options=options, providers=providers
        )
        self._det_input_name = self._detector.get_inputs()[0].name
        self._rec_input_name = self._recognizer.get_inputs()[0].name
        self._anchors = {
            stride: _anchor_centers(self._config.det_size, stride) for stride in _STRIDES
        }

    def unload(self) -> None:
        self._detector = None
        self._recognizer = None

    def analyze(self, image_path: Path) -> list[DetectedFace]:
        self.load()
        image = open_normalized(image_path, _ANALYZE_MAX_SIDE)
        boxes, scores, keypoints = self._detect(image)
        if len(boxes) == 0:
            return []

        aligned = [align_face(image, kps, box) for kps, box in zip(keypoints, boxes)]
        embeddings = self._embed(aligned)

        width = float(max(image.width, 1))
        height = float(max(image.height, 1))
        results: list[DetectedFace] = []
        for box, score, embedding in zip(boxes, scores, embeddings):
            x1 = float(np.clip(box[0] / width, 0.0, 1.0))
            y1 = float(np.clip(box[1] / height, 0.0, 1.0))
            x2 = float(np.clip(box[2] / width, 0.0, 1.0))
            y2 = float(np.clip(box[3] / height, 0.0, 1.0))
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    score=float(score),
                    embedding=embedding,
                    crop_jpeg=make_face_crop(image, box, self._config.crop_size),
                )
            )
        return results

    def _detect(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        det_size = self._config.det_size
        im_ratio = image.height / max(image.width, 1)
        if im_ratio > 1.0:
            new_height = det_size
            new_width = max(1, int(round(new_height / im_ratio)))
        else:
            new_width = det_size
            new_height = max(1, int(round(new_width * im_ratio)))
        scale = new_height / max(image.height, 1)

        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (det_size, det_size), (0, 0, 0))
        canvas.paste(resized, (0, 0))

        blob = (np.asarray(canvas, dtype=np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self._detector.run(None, {self._det_input_name: blob})
        fmc = len(_STRIDES)
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for index, stride in enumerate(_STRIDES):
            scores = np.asarray(outputs[index], dtype=np.float32).reshape(-1)
            bbox_preds = np.asarray(outputs[index + fmc], dtype=np.float32).reshape(-1, 4) * stride
            kps_preds = np.asarray(outputs[index + fmc * 2], dtype=np.float32).reshape(-1, 10) * stride
            centers = self._anchors[stride]

            keep = np.where(scores >= self._config.det_threshold)[0]
            if keep.size == 0:
                continue

            c = centers[keep]
            b = bbox_preds[keep]
            decoded_boxes = np.stack(
                [c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]],
                axis=1,
            )
            k = kps_preds[keep].reshape(-1, 5, 2)
            decoded_kps = k + c[:, np.newaxis, :]

            all_boxes.append(decoded_boxes)
            all_scores.append(scores[keep])
            all_kps.append(decoded_kps)

        if not all_boxes:
            empty_b = np.empty((0, 4), dtype=np.float32)
            empty_s = np.empty((0,), dtype=np.float32)
            empty_k = np.empty((0, 5, 2), dtype=np.float32)
            return empty_b, empty_s, empty_k

        boxes = np.concatenate(all_boxes, axis=0) / scale
        scores_arr = np.concatenate(all_scores, axis=0)
        kps_arr = np.concatenate(all_kps, axis=0) / scale

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(image.width))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(image.height))

        keep_indices = _nms(boxes, scores_arr, _NMS_IOU_THRESHOLD)
        boxes = boxes[keep_indices]
        scores_arr = scores_arr[keep_indices]
        kps_arr = kps_arr[keep_indices]

        min_side = float(self._config.min_face_size)
        large_enough = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) >= min_side
        return boxes[large_enough], scores_arr[large_enough], kps_arr[large_enough]

    def _embed(self, aligned_faces: list[Image.Image]) -> np.ndarray:
        tensors = [
            np.transpose((np.asarray(face, dtype=np.float32) - 127.5) / 127.5, (2, 0, 1))
            for face in aligned_faces
        ]
        batch_dim = self._recognizer.get_inputs()[0].shape[0]
        if batch_dim == 1 and len(tensors) > 1:
            rows = [
                self._recognizer.run(None, {self._rec_input_name: tensor[np.newaxis, ...]})[0][0]
                for tensor in tensors
            ]
            return _normalize(np.stack(rows, axis=0))
        batch = np.stack(tensors, axis=0)
        raw = self._recognizer.run(None, {self._rec_input_name: batch})[0]
        return _normalize(raw)

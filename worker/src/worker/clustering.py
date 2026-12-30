from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from .faces import (
    FACE_EMBEDDING_DIM,
    FaceError,
    FilteredFaceDetection,
    l2_normalize_face_embedding,
)

FACE_CENTROID_MIN_COSINE: float = 0.55
DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE: int = 2
DEFAULT_HDBSCAN_MIN_SAMPLES: int | None = 1
DEFAULT_HDBSCAN_CLUSTER_SELECTION_EPSILON: float = 0.45


class ClusteringErrorCode(StrEnum):
    INVALID_CONFIG = "INVALID_CONFIG"
    INVALID_CENTROID = "INVALID_CENTROID"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"
    CLUSTERING_FAILED = "CLUSTERING_FAILED"


@dataclass(frozen=True, slots=True)
class ClusteringError(RuntimeError):
    code: ClusteringErrorCode
    message: str

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, str(self))

    def __str__(self) -> str:
        return f"{self.code.value}: {self.message}"


class PersonState(StrEnum):
    NAMED = "named"
    UNREVIEWED = "unreviewed"
    IGNORED = "ignored"


@dataclass(frozen=True, slots=True)
class ExistingPersonCentroid:
    person_id: int
    state: PersonState
    centroid: np.ndarray

    @classmethod
    def from_ipc_dict(cls, raw: Mapping[str, Any]) -> ExistingPersonCentroid:
        if not isinstance(raw, Mapping):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message="Payload IPC de centróide de pessoa deve ser um dicionário.",
            )

        person_id = raw.get("person_id")
        if isinstance(person_id, bool) or not isinstance(person_id, int) or person_id <= 0:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"person_id inválido no centróide IPC: {person_id!r}.",
            )

        raw_state = raw.get("state")
        if not isinstance(raw_state, str):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"state inválido no centróide IPC para person_id={person_id}: {raw_state!r}.",
            )
        try:
            state = PersonState(raw_state)
        except ValueError as exc:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"state desconhecido para person_id={person_id}: {raw_state!r}.",
            ) from exc

        if "centroid_f32" not in raw or raw["centroid_f32"] is None:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"Campo obrigatório 'centroid_f32' em falta para person_id={person_id}.",
            )

        centroid = _normalize_512_vector(
            raw["centroid_f32"],
            code=ClusteringErrorCode.INVALID_CENTROID,
            context=f"Centróide IPC inválido para person_id={person_id}",
        )
        return cls(person_id=person_id, state=state, centroid=centroid)


@dataclass(frozen=True, slots=True)
class ClusteringConfig:
    centroid_min_cosine: float = FACE_CENTROID_MIN_COSINE
    min_cluster_size: int = DEFAULT_HDBSCAN_MIN_CLUSTER_SIZE
    min_samples: int | None = DEFAULT_HDBSCAN_MIN_SAMPLES
    cluster_selection_epsilon: float = DEFAULT_HDBSCAN_CLUSTER_SELECTION_EPSILON
    allow_single_cluster: bool = True

    def __post_init__(self) -> None:
        _validate_clustering_config(self)


@dataclass(frozen=True, slots=True)
class FaceAssignment:
    detection: FilteredFaceDetection
    person_id: int | None
    cluster_id: int | None
    similarity: float | None
    suppressed_ignored: bool

    def to_ipc_dict(self) -> dict[str, Any]:
        return self.detection.to_ipc_dict(
            person_id=self.person_id,
            cluster_id=self.cluster_id,
            suppressed_ignored=self.suppressed_ignored,
        )


@dataclass(frozen=True, slots=True)
class NewPersonCluster:
    cluster_id: int
    centroid: np.ndarray
    member_indices: tuple[int, ...]
    member_count: int

    def to_ipc_dict(self) -> dict[str, Any]:
        vec = np.asarray(self.centroid, dtype=np.float32)
        return {
            "cluster_temp_id": int(self.cluster_id),
            "centroid_f32": vec.tolist(),
        }


@dataclass(frozen=True, slots=True)
class ClusteringResult:
    assignments: tuple[FaceAssignment, ...]
    suppressed_count: int
    assigned_existing_count: int
    clustered_new_count: int
    noise_count: int
    new_clusters: tuple[NewPersonCluster, ...]


def _validate_clustering_config(config: ClusteringConfig) -> None:
    if (
        isinstance(config.centroid_min_cosine, bool)
        or not isinstance(config.centroid_min_cosine, (int, float))
        or not math.isfinite(float(config.centroid_min_cosine))
        or float(config.centroid_min_cosine) < -1.0
        or float(config.centroid_min_cosine) > 1.0
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"centroid_min_cosine inválido: {config.centroid_min_cosine!r}.",
        )
    if (
        isinstance(config.min_cluster_size, bool)
        or not isinstance(config.min_cluster_size, int)
        or config.min_cluster_size < 2
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"min_cluster_size inválido (esperado inteiro >= 2): {config.min_cluster_size!r}.",
        )
    if config.min_samples is not None and (
        isinstance(config.min_samples, bool)
        or not isinstance(config.min_samples, int)
        or config.min_samples < 1
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"min_samples inválido (esperado None ou inteiro >= 1): {config.min_samples!r}.",
        )
    if (
        isinstance(config.cluster_selection_epsilon, bool)
        or not isinstance(config.cluster_selection_epsilon, (int, float))
        or not math.isfinite(float(config.cluster_selection_epsilon))
        or float(config.cluster_selection_epsilon) < 0.0
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"cluster_selection_epsilon inválido: {config.cluster_selection_epsilon!r}.",
        )
    if not isinstance(config.allow_single_cluster, bool):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"allow_single_cluster deve ser bool, obtido {config.allow_single_cluster!r}.",
        )


def _normalize_512_vector(
    vector: Any,
    *,
    code: ClusteringErrorCode,
    context: str,
) -> np.ndarray:
    try:
        return l2_normalize_face_embedding(np.asarray(vector))
    except FaceError as exc:
        raise ClusteringError(
            code=code,
            message=f"{context}: {exc.message}",
        ) from exc


def validate_centroids(
    centroids: Sequence[ExistingPersonCentroid],
) -> list[ExistingPersonCentroid]:
    validated: list[ExistingPersonCentroid] = []
    seen_person_ids: set[int] = set()

    for idx, item in enumerate(centroids):
        if not isinstance(item, ExistingPersonCentroid):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=(
                    f"Centróide no índice {idx} deve ser ExistingPersonCentroid, "
                    f"obtido {type(item).__name__}."
                ),
            )
        if (
            isinstance(item.person_id, bool)
            or not isinstance(item.person_id, int)
            or item.person_id <= 0
        ):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"person_id inválido no índice {idx}: {item.person_id!r}.",
            )
        if item.person_id in seen_person_ids:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"person_id duplicado nos centróides existentes: {item.person_id}.",
            )
        if not isinstance(item.state, str):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"state inválido para person_id={item.person_id}: {item.state!r}.",
            )
        try:
            state = PersonState(item.state)
        except ValueError as exc:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CENTROID,
                message=f"state inválido para person_id={item.person_id}: {item.state!r}.",
            ) from exc

        normed_centroid = _normalize_512_vector(
            item.centroid,
            code=ClusteringErrorCode.INVALID_CENTROID,
            context=f"Centróide inválido para person_id={item.person_id}",
        )
        seen_person_ids.add(item.person_id)
        validated.append(
            ExistingPersonCentroid(
                person_id=item.person_id,
                state=state,
                centroid=normed_centroid,
            )
        )

    return validated


def compute_normalized_centroid(
    embeddings: Sequence[np.ndarray] | np.ndarray,
) -> np.ndarray:
    if isinstance(embeddings, np.ndarray) and (
        embeddings.ndim != 2 or embeddings.shape[1] != FACE_EMBEDDING_DIM
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_EMBEDDING,
            message=(
                f"Matriz de embeddings deve ter forma (N, {FACE_EMBEDDING_DIM}), "
                f"obtido {embeddings.shape!r}."
            ),
        )
    if len(embeddings) == 0:
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_EMBEDDING,
            message="Não é possível calcular centróide a partir de 0 embeddings.",
        )

    rows = [
        _normalize_512_vector(
            vec,
            code=ClusteringErrorCode.INVALID_EMBEDDING,
            context=f"Embedding inválido no índice {i}",
        ).astype(np.float64)
        for i, vec in enumerate(embeddings)
    ]

    mean_vec = np.mean(np.stack(rows, axis=0), axis=0)
    return _normalize_512_vector(
        mean_vec,
        code=ClusteringErrorCode.INVALID_EMBEDDING,
        context="Centróide médio inválido",
    )


def assign_faces_to_centroids(
    detections: Sequence[FilteredFaceDetection],
    existing_centroids: Sequence[ExistingPersonCentroid],
    *,
    min_cosine: float = FACE_CENTROID_MIN_COSINE,
) -> tuple[list[FaceAssignment], list[int]]:
    if (
        isinstance(min_cosine, bool)
        or not isinstance(min_cosine, (int, float))
        or not math.isfinite(float(min_cosine))
        or float(min_cosine) < -1.0
        or float(min_cosine) > 1.0
    ):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"min_cosine inválido: {min_cosine!r}.",
        )

    validated_centroids = validate_centroids(existing_centroids)
    if not detections:
        return [], []

    det_vectors = [
        _normalize_512_vector(
            det.embedding,
            code=ClusteringErrorCode.INVALID_EMBEDDING,
            context=f"Embedding facial inválido na deteção {idx}",
        ).astype(np.float64)
        for idx, det in enumerate(detections)
    ]

    if not validated_centroids:
        assignments = [
            FaceAssignment(
                detection=det,
                person_id=None,
                cluster_id=None,
                similarity=None,
                suppressed_ignored=False,
            )
            for det in detections
        ]
        return assignments, list(range(len(detections)))

    # Ordenar por person_id ascendente garante desempate determinístico pelo menor person_id em np.argmax.
    ordered_centroids = sorted(validated_centroids, key=lambda c: c.person_id)
    det_matrix = np.stack(det_vectors, axis=0)
    centroid_matrix = np.stack(
        [c.centroid.astype(np.float64) for c in ordered_centroids],
        axis=0,
    )
    similarities = det_matrix @ centroid_matrix.T
    threshold = float(min_cosine)

    assignments = []
    candidate_indices: list[int] = []
    for idx, det in enumerate(detections):
        best_col = int(np.argmax(similarities[idx]))
        best_sim = float(np.clip(similarities[idx, best_col], -1.0, 1.0))
        best_centroid = ordered_centroids[best_col]

        if best_sim >= threshold:
            if best_centroid.state == PersonState.IGNORED:
                assignments.append(
                    FaceAssignment(
                        detection=det,
                        person_id=None,
                        cluster_id=None,
                        similarity=best_sim,
                        suppressed_ignored=True,
                    )
                )
            else:
                assignments.append(
                    FaceAssignment(
                        detection=det,
                        person_id=best_centroid.person_id,
                        cluster_id=None,
                        similarity=best_sim,
                        suppressed_ignored=False,
                    )
                )
        else:
            assignments.append(
                FaceAssignment(
                    detection=det,
                    person_id=None,
                    cluster_id=None,
                    similarity=None,
                    suppressed_ignored=False,
                )
            )
            candidate_indices.append(idx)

    return assignments, candidate_indices


def cluster_unassigned_faces(
    detections: Sequence[FilteredFaceDetection],
    candidate_indices: Sequence[int],
    *,
    config: ClusteringConfig,
) -> tuple[dict[int, int], list[NewPersonCluster]]:
    if not isinstance(config, ClusteringConfig):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"config deve ser ClusteringConfig, obtido {type(config).__name__}.",
        )

    total_detections = len(detections)
    ordered_candidates: list[int] = []
    seen_indices: set[int] = set()
    for idx in candidate_indices:
        if (
            isinstance(idx, bool)
            or not isinstance(idx, int)
            or idx < 0
            or idx >= total_detections
        ):
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CONFIG,
                message=f"Índice candidato fora dos limites [0, {total_detections}): {idx!r}.",
            )
        if idx in seen_indices:
            raise ClusteringError(
                code=ClusteringErrorCode.INVALID_CONFIG,
                message=f"Índice candidato duplicado para clustering HDBSCAN: {idx}.",
            )
        seen_indices.add(idx)
        ordered_candidates.append(idx)

    if not ordered_candidates:
        return {}, []

    candidate_vectors = [
        _normalize_512_vector(
            detections[det_idx].embedding,
            code=ClusteringErrorCode.INVALID_EMBEDDING,
            context=f"Embedding facial inválido na deteção candidata {det_idx}",
        ).astype(np.float64)
        for det_idx in ordered_candidates
    ]

    if len(ordered_candidates) < config.min_cluster_size:
        return {}, []

    emb = np.stack(candidate_vectors, axis=0)
    dist = np.clip(1.0 - (emb @ emb.T), 0.0, 2.0).astype(np.float64, copy=False)
    dist = np.ascontiguousarray(0.5 * (dist + dist.T), dtype=np.float64)
    np.fill_diagonal(dist, 0.0)

    try:
        import hdbscan
    except ImportError as exc:
        raise ClusteringError(
            code=ClusteringErrorCode.CLUSTERING_FAILED,
            message=f"Biblioteca hdbscan indisponível no ambiente: {exc}",
        ) from exc

    try:
        clusterer = hdbscan.HDBSCAN(
            metric="precomputed",
            min_cluster_size=config.min_cluster_size,
            min_samples=config.min_samples,
            cluster_selection_epsilon=config.cluster_selection_epsilon,
            allow_single_cluster=config.allow_single_cluster,
        )
        labels = clusterer.fit_predict(dist)
    except Exception as exc:
        raise ClusteringError(
            code=ClusteringErrorCode.CLUSTERING_FAILED,
            message=f"Falha durante agrupamento HDBSCAN: {exc}",
        ) from exc

    grouped_positions: dict[int, list[int]] = {}
    for pos, raw_label in enumerate(labels):
        label = int(raw_label)
        if label < 0:
            continue
        grouped_positions.setdefault(label, []).append(pos)

    if not grouped_positions:
        return {}, []

    min_cohesion = float(config.centroid_min_cosine)
    raw_clusters: list[tuple[tuple[int, ...], np.ndarray]] = []
    for pos_list in grouped_positions.values():
        if len(pos_list) < config.min_cluster_size:
            continue
        # HDBSCAN não impõe teto absoluto de distância; filtra outliers e clusters espúrios de desconhecidos.
        sub_emb = emb[pos_list]
        pair_cos = sub_emb @ sub_emb.T
        np.fill_diagonal(pair_cos, -np.inf)
        cohesive_pos = [
            pos
            for pos, max_neighbor in zip(pos_list, np.max(pair_cos, axis=1), strict=True)
            if float(max_neighbor) >= min_cohesion
        ]
        if len(cohesive_pos) < config.min_cluster_size:
            continue
        cohesive_emb = emb[cohesive_pos]
        m = len(cohesive_pos)
        mean_pair_cos = (float(np.sum(cohesive_emb @ cohesive_emb.T)) - m) / (m * (m - 1))
        if mean_pair_cos < min_cohesion:
            continue

        member_indices = tuple(sorted(ordered_candidates[pos] for pos in cohesive_pos))
        centroid = compute_normalized_centroid(cohesive_emb)
        raw_clusters.append((member_indices, centroid))

    if not raw_clusters:
        return {}, []

    raw_clusters.sort(key=lambda item: (-len(item[0]), item[0][0]))

    index_to_cluster_id: dict[int, int] = {}
    new_clusters: list[NewPersonCluster] = []
    for cluster_id, (member_indices, centroid) in enumerate(raw_clusters):
        for det_idx in member_indices:
            index_to_cluster_id[det_idx] = cluster_id
        new_clusters.append(
            NewPersonCluster(
                cluster_id=cluster_id,
                centroid=centroid,
                member_indices=member_indices,
                member_count=len(member_indices),
            )
        )

    return index_to_cluster_id, new_clusters


def assign_and_cluster_faces(
    detections: Sequence[FilteredFaceDetection],
    existing_centroids: Sequence[ExistingPersonCentroid],
    *,
    config: ClusteringConfig | None = None,
) -> ClusteringResult:
    cfg = ClusteringConfig() if config is None else config
    if not isinstance(cfg, ClusteringConfig):
        raise ClusteringError(
            code=ClusteringErrorCode.INVALID_CONFIG,
            message=f"config deve ser ClusteringConfig, obtido {type(cfg).__name__}.",
        )

    base_assignments, candidate_indices = assign_faces_to_centroids(
        detections,
        existing_centroids,
        min_cosine=cfg.centroid_min_cosine,
    )
    cluster_map, new_clusters = cluster_unassigned_faces(
        detections,
        candidate_indices,
        config=cfg,
    )

    final_assignments: list[FaceAssignment] = []
    suppressed_count = 0
    assigned_existing_count = 0
    clustered_new_count = 0
    noise_count = 0

    for idx, base in enumerate(base_assignments):
        if idx in cluster_map:
            assignment = FaceAssignment(
                detection=base.detection,
                person_id=None,
                cluster_id=cluster_map[idx],
                similarity=None,
                suppressed_ignored=False,
            )
            clustered_new_count += 1
        elif base.suppressed_ignored:
            assignment = base
            suppressed_count += 1
        elif base.person_id is not None:
            assignment = base
            assigned_existing_count += 1
        else:
            assignment = base
            noise_count += 1
        final_assignments.append(assignment)

    return ClusteringResult(
        assignments=tuple(final_assignments),
        suppressed_count=suppressed_count,
        assigned_existing_count=assigned_existing_count,
        clustered_new_count=clustered_new_count,
        noise_count=noise_count,
        new_clusters=tuple(new_clusters),
    )

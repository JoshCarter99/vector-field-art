"""Convex solid intersection and conservative separation certificates.

All base vertices and the apex participate in the broad phase. The narrow phase uses
both sets of face normals and every nonparallel pair of edge directions. A
positive SAT projection gap is a lower bound on Euclidean separation, not the
distance itself. Failure to certify a requested clearance is therefore reported
separately from an actual intersection.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from .models import Artwork, Pyramid

PairStatus = Literal["overlap", "contact", "unresolved", "clearance_unconfirmed"]

_ABS_TOLERANCE_MM = 1e-8
_REL_TOLERANCE = 1e-10
_FLOAT_EPS = np.finfo(np.float64).eps


@dataclass(frozen=True)
class PairIssue:
    piece_a_id: str
    piece_b_id: str
    status: PairStatus
    separation_lower_bound_mm: float
    message: str = ""


@dataclass(frozen=True)
class CollisionReport:
    """Results for candidate pairs; omitted pairs have certified separation.

    ``checked_pairs`` counts narrow-phase SAT checks, not all possible pairs.
    Invalid individual shapes produce an unresolved issue with the same ID on
    both sides. ``passed`` concerns geometry and the requested clearance only;
    it does not certify a cardstock or fabrication process.
    """

    checked_pairs: int
    issues: tuple[PairIssue, ...]
    completed: bool = True
    incomplete_reason: str | None = None

    @property
    def overlap_count(self) -> int:
        return sum(issue.status == "overlap" for issue in self.issues)

    @property
    def contact_count(self) -> int:
        return sum(issue.status == "contact" for issue in self.issues)

    @property
    def clearance_unconfirmed_count(self) -> int:
        return sum(issue.status == "clearance_unconfirmed" for issue in self.issues)

    @property
    def unresolved_count(self) -> int:
        return sum(issue.status == "unresolved" for issue in self.issues)

    @property
    def passed(self) -> bool:
        return self.completed and not self.issues


@dataclass(frozen=True)
class _PreparedPyramid:
    id: str
    vertices: np.ndarray
    normals: np.ndarray
    edge_directions: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    tolerance_mm: float


def _prepare(pyramid: Pyramid) -> _PreparedPyramid:
    vertices = np.asarray(pyramid.vertices, dtype=np.float64)
    if vertices.shape not in ((5, 3), (7, 3)) or not np.isfinite(vertices).all():
        raise ValueError("A pyramid must contain four or six finite 3D base vertices and one apex.")
    base_side_count = len(vertices) - 1
    apex_index = base_side_count
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    scale = max(1.0, float(np.linalg.norm(upper - lower)))
    coordinate_scale = max(1.0, float(np.max(np.abs(vertices))))
    tolerance = max(
        _ABS_TOLERANCE_MM,
        _REL_TOLERANCE * scale,
        64 * _FLOAT_EPS * coordinate_scale,
    )

    edge_indices = np.array(
        [(i, (i + 1) % base_side_count) for i in range(base_side_count)]
        + [(i, apex_index) for i in range(base_side_count)],
        dtype=int,
    )
    edges = vertices[edge_indices[:, 1]] - vertices[edge_indices[:, 0]]
    edge_lengths = np.linalg.norm(edges, axis=1)
    if np.any(edge_lengths <= tolerance):
        raise ValueError("A pyramid has a zero-length or numerically degenerate edge.")

    normals: list[np.ndarray] = []
    centroid = vertices.mean(axis=0)
    for face in pyramid.faces:
        a, b, c = vertices[list(face[:3])]
        normal = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(normal))
        if norm <= tolerance * max(float(np.linalg.norm(b - a)), 1.0):
            raise ValueError("A pyramid has a zero-area or numerically degenerate face.")
        normal /= norm
        if np.dot(normal, centroid - a) > 0:
            normal = -normal
        if np.any(np.abs((vertices[list(face)] - a) @ normal) > tolerance):
            raise ValueError("A pyramid has a nonplanar face.")
        if np.any((vertices - a) @ normal > tolerance):
            raise ValueError("Pyramid faces do not enclose a convex solid.")
        normals.append(normal)

    # A flat collection of individually valid polygons is not a solid.
    base_normal = normals[0]
    if abs(float(np.dot(vertices[apex_index] - vertices[0], base_normal))) <= tolerance:
        raise ValueError("A pyramid has zero or numerically unresolved height.")

    return _PreparedPyramid(
        id=pyramid.id,
        vertices=vertices,
        normals=np.asarray(normals),
        edge_directions=edges / edge_lengths[:, None],
        lower=lower,
        upper=upper,
        tolerance_mm=tolerance,
    )


def _check_pair(a: _PreparedPyramid, b: _PreparedPyramid, clearance_mm: float) -> PairIssue | None:
    tolerance = max(a.tolerance_mm, b.tolerance_mm)
    cross_axes = np.cross(a.edge_directions[:, None, :], b.edge_directions[None, :, :])
    cross_axes = cross_axes.reshape(-1, 3)
    norms = np.linalg.norm(cross_axes, axis=1)
    # Parallel edges contribute no separating axis. Very small cross-products
    # have unreliable directions; omitting them can only make certification
    # more conservative. Face axes remain available for parallel faces.
    usable = norms > 64 * _FLOAT_EPS
    cross_axes = cross_axes[usable] / norms[usable, None]
    axes = np.concatenate((a.normals, b.normals, cross_axes), axis=0)

    # Translate before projecting to reduce cancellation for distant origins.
    origin = a.vertices[0]
    projection_a = (a.vertices - origin) @ axes.T
    projection_b = (b.vertices - origin) @ axes.T
    gaps = np.maximum(
        projection_b.min(axis=0) - projection_a.max(axis=0),
        projection_a.min(axis=0) - projection_b.max(axis=0),
    )
    best_gap = float(gaps.max())
    if not np.isfinite(best_gap):
        return PairIssue(a.id, b.id, "unresolved", 0.0, "Non-finite SAT calculation.")

    lower_bound = max(0.0, best_gap - tolerance)
    if best_gap > tolerance:
        if lower_bound >= clearance_mm:
            return None
        return PairIssue(
            a.id,
            b.id,
            "clearance_unconfirmed",
            lower_bound,
            "The solids are separated, but SAT does not certify the requested clearance. "
            "The lower bound is not their measured distance.",
        )
    if best_gap < -tolerance:
        return PairIssue(a.id, b.id, "overlap", 0.0, "Pyramid interiors intersect.")

    projection_scale = max(
        1.0, float(np.max(np.abs(projection_a))), float(np.max(np.abs(projection_b)))
    )
    contact_tolerance = min(tolerance, max(1e-12, 64 * _FLOAT_EPS * projection_scale))
    if abs(best_gap) <= contact_tolerance:
        return PairIssue(
            a.id,
            b.id,
            "contact",
            0.0,
            "Pyramids touch within floating-point precision. No positive clearance is certified.",
        )
    return PairIssue(
        a.id,
        b.id,
        "unresolved",
        lower_bound,
        "Separation or penetration lies within the numerical tolerance.",
    )


def validate_artwork(
    artwork: Artwork,
    clearance_mm: float = 0.5,
    *,
    max_candidate_pairs: int = 100_000,
    max_seconds: float = 15.0,
) -> CollisionReport:
    """Check all potentially interacting solids without assuming grid adjacency.

    A sweep over complete vertex bounds excludes only pairs with a certified
    AABB separation greater than the requested clearance plus numerical margin.
    Contact remains an issue even when zero clearance is requested: this API
    deliberately has no implicit exemption for neighbouring bases.
    """

    if not np.isfinite(clearance_mm) or clearance_mm < 0:
        raise ValueError("Clearance must be a finite nonnegative distance in millimetres.")
    if (
        isinstance(max_candidate_pairs, bool)
        or not isinstance(max_candidate_pairs, int)
        or max_candidate_pairs < 1
    ):
        raise ValueError("The candidate pair budget must be a positive integer.")
    if not np.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("The time budget must be finite and positive.")
    deadline = perf_counter() + max_seconds

    prepared: list[_PreparedPyramid] = []
    issues: list[PairIssue] = []
    checked_pairs = 0

    def result(reason: str | None = None) -> CollisionReport:
        issues.sort(key=lambda issue: (issue.piece_a_id, issue.piece_b_id, issue.status))
        return CollisionReport(
            checked_pairs=checked_pairs,
            issues=tuple(issues),
            completed=reason is None,
            incomplete_reason=reason,
        )

    for pyramid in artwork.pyramids:
        if perf_counter() >= deadline:
            return result(f"The {max_seconds:g}-second geometry check budget was reached.")
        try:
            prepared.append(_prepare(pyramid))
        except (ValueError, IndexError, FloatingPointError) as error:
            issues.append(PairIssue(pyramid.id, pyramid.id, "unresolved", 0.0, str(error)))

    # The global margin makes removal from the active set safe even if the next
    # pyramid has a larger scale-dependent tolerance than earlier pyramids.
    tolerance = max((p.tolerance_mm for p in prepared), default=_ABS_TOLERANCE_MM)
    padding = clearance_mm + tolerance
    prepared.sort(key=lambda p: (float(p.lower[0]), p.id))
    active: list[_PreparedPyramid] = []
    for current in prepared:
        if perf_counter() >= deadline:
            return result(f"The {max_seconds:g}-second geometry check budget was reached.")
        active = [p for p in active if current.lower[0] - p.upper[0] <= padding]
        for previous in active:
            axis_gaps = np.maximum(
                0.0, np.maximum(current.lower - previous.upper, previous.lower - current.upper)
            )
            if float(np.dot(axis_gaps, axis_gaps)) > padding * padding:
                continue
            if checked_pairs >= max_candidate_pairs:
                return result(
                    f"The {max_candidate_pairs:,}-pair geometry check budget was reached."
                )
            if perf_counter() >= deadline:
                return result(f"The {max_seconds:g}-second geometry check budget was reached.")
            checked_pairs += 1
            issue = _check_pair(previous, current, clearance_mm)
            if issue is not None:
                issues.append(issue)
        active.append(current)

    return result()

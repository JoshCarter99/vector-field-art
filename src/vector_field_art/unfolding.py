"""Metric-preserving, single-pyramid calibration nets.

The lateral triangles form a fan, with a complete square or hexagonal base
hinged to one triangle. Each remaining seam receives a glue tab. We try every fan
seam and base hinge; some extreme pyramids have no usable net in this family.
Such a failure is reported, never repaired by changing the pyramid's shape.
This is a geometric calibration aid, not a material/assembly certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .models import Pyramid

_LENGTH_TOL = 1e-6
_AREA_TOL = 1e-7
_UNION_GRID = 1e-8
# Bump when geometry or validation rules change; the UI includes this in its
# net cache key so an older algorithm's result cannot survive a code upgrade.
NET_ALGORITHM_VERSION = "2-folded-tab-interference"


class UnfoldingError(ValueError):
    """The pyramid cannot produce a valid net under the requested tab limits."""


@dataclass(frozen=True)
class Net:
    """All coordinates are millimetres; outline excludes its repeated last point.

    ``faces`` contains ``base`` and one ``side_i`` per base edge. The associated
    source vertex indices are recorded in metadata for metric verification.
    Tabs are keyed by cut seam; score_segments includes face and tab hinges.
    ``outline`` is the single closed cut boundary, represented without a
    repeated endpoint. Exporters close it explicitly.
    """

    faces: dict[str, np.ndarray]
    tabs: dict[str, np.ndarray]
    score_segments: tuple[tuple[np.ndarray, np.ndarray], ...]
    outline: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _Tab:
    points: np.ndarray
    polygon: Polygon
    hinge: tuple[np.ndarray, np.ndarray]
    width: float
    host: str
    receiver: str
    folded_polygon: Polygon

    @property
    def hinge_length(self) -> float:
        return float(np.linalg.norm(self.hinge[1] - self.hinge[0]))

    @property
    def average_depth(self) -> float:
        """Glue area per millimetre of attachment, not just the deepest point."""
        return float(self.polygon.area / self.hinge_length)


@dataclass(frozen=True)
class _Receiver:
    """Allowed seam-local region and its transform to one shared face frame."""

    region: Polygon
    face_transform: np.ndarray

    def fold(self, local: np.ndarray) -> Polygon:
        # All tabs landing on this face use the same origin and basis, even
        # when their attachment seams start at different vertices/directions.
        points = np.column_stack((np.ones(len(local)), local)) @ self.face_transform
        return Polygon(points)


def _signed_area(points: np.ndarray) -> float:
    return float(
        np.sum(points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1))
        / 2
    )


def _joined_polygon(polygons: list[Polygon]) -> Polygon | None:
    # Snap only the derived cut boundary, not the true face/hinge coordinates.
    joined = unary_union([set_precision(p, _UNION_GRID) for p in polygons])
    if not isinstance(joined, Polygon) or not joined.is_valid or joined.interiors:
        return None
    return joined


def _receiver_region(
    vertices: np.ndarray,
    start_index: int,
    end_index: int,
    face_indices: list[int],
    clearance_mm: float,
) -> _Receiver:
    """Inset every receiving-face edge except the shared fold seam.

    Clip by inward offset supporting lines rather than buffering the entire
    polygon: buffering would also remove the edge that must join the tab.
    """
    origin = vertices[start_index]
    along = vertices[end_index] - origin
    along /= np.linalg.norm(along)
    other = next(index for index in face_indices if index not in (start_index, end_index))
    inward = vertices[other] - origin
    inward -= np.dot(inward, along) * along
    inward /= np.linalg.norm(inward)
    relative = vertices[face_indices] - origin
    face = np.column_stack((relative @ along, relative @ inward))
    # This basis depends only on the receiving face, never on the tab seam.
    face_origin = vertices[face_indices[0]]
    face_along = vertices[face_indices[1]] - face_origin
    face_along /= np.linalg.norm(face_along)
    face_inward = (vertices[face_indices] - face_origin).mean(axis=0)
    face_inward -= np.dot(face_inward, face_along) * face_along
    face_inward /= np.linalg.norm(face_inward)
    basis = np.column_stack((face_along, face_inward))
    transform = np.vstack((origin - face_origin, along, inward)) @ basis
    clipped = face.copy()
    centre = face.mean(axis=0)
    for i, start_id in enumerate(face_indices):
        j = (i + 1) % len(face_indices)
        if {start_id, face_indices[j]} == {start_index, end_index}:
            continue
        a, b = face[i], face[j]
        delta = b - a
        normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        if np.dot(centre - a, normal) < 0:
            normal *= -1
        output = []
        for k, p in enumerate(clipped):
            q = clipped[(k + 1) % len(clipped)]
            dp = float(np.dot(p - a, normal) - clearance_mm)
            dq = float(np.dot(q - a, normal) - clearance_mm)
            if dp >= 0:
                output.append(p)
            if (dp >= 0) != (dq >= 0):
                output.append(p + dp / (dp - dq) * (q - p))
        if len(output) < 3:
            return _Receiver(Polygon(), transform)
        clipped = np.asarray(output)
    return _Receiver(set_precision(Polygon(clipped), _UNION_GRID), transform)


def _tab_options(
    face_name: str,
    face: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    widths: list[float],
    minimum: float,
    core: Polygon,
    receiver_name: str,
    receiver_region: _Receiver,
) -> list[_Tab]:
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= _LENGTH_TOL:
        return []
    direction = delta / length
    outward = np.array([direction[1], -direction[0]])
    if _signed_area(face) < 0:
        outward *= -1
    choices = []
    for width in widths:
        trim = min(width * 0.5, length * 0.15)
        taper = min(width * 0.4, length * 0.15)
        if length - 2 * (trim + taper) < minimum:
            continue
        template = Polygon(
            [
                (trim, 0),
                (length - trim, 0),
                (length - trim - taper, width),
                (trim + taper, width),
            ]
        )
        # Keep the tab inside the inset receiving face. At acute corners this
        # also shortens its hinge, so derive the score from the resulting tab.
        fitted = template.intersection(receiver_region.region, grid_size=_UNION_GRID)
        if not isinstance(fitted, Polygon) or fitted.is_empty:
            continue
        local = np.asarray(fitted.exterior.coords[:-1])
        effective_width = float(np.max(local[:, 1]))
        if effective_width < minimum - _LENGTH_TOL:
            continue
        fold = fitted.intersection(LineString([(0.0, 0.0), (length, 0.0)]), grid_size=_UNION_GRID)
        if not isinstance(fold, LineString) or fold.length < 2 * minimum - _LENGTH_TOL:
            continue
        useful_section = fitted.intersection(
            LineString([(-length, minimum), (2 * length, minimum)]), grid_size=_UNION_GRID
        )
        if not isinstance(useful_section, LineString) or useful_section.is_empty:
            continue
        # Both template and receiver are convex. A common x interval at the
        # fold and at the minimum depth guarantees a rectangular glue patch
        # throughout that depth, not merely a narrow tip or a large total area.
        patch_left = max(fold.bounds[0], useful_section.bounds[0])
        patch_right = min(fold.bounds[2], useful_section.bounds[2])
        if patch_right - patch_left < 2 * minimum - _LENGTH_TOL:
            continue
        hinge_x = np.asarray(fold.coords)[:, 0]
        points = start + np.outer(local[:, 0], direction) + np.outer(local[:, 1], outward)
        left, right = start + hinge_x.min() * direction, start + hinge_x.max() * direction
        polygon = Polygon(points)
        hinge = LineString([left, right])
        # Only the intended hinge may contact the existing net. This also
        # rejects tabs that just touch another face at a remote point.
        contact = polygon.intersection(core, grid_size=_UNION_GRID)
        if (
            not polygon.is_valid
            or polygon.area <= _AREA_TOL
            or contact.area > _AREA_TOL
            or not contact.difference(hinge.buffer(_LENGTH_TOL)).is_empty
        ):
            continue
        # Reject a disconnected cut boundary before combination search. Tiny
        # rounding gaps on a rotated hinge must not consume the search budget
        # with thousands of unusable combinations of an otherwise good tab.
        if _joined_polygon([core, polygon]) is None:
            continue
        choices.append(
            _Tab(
                points,
                polygon,
                (left, right),
                effective_width,
                face_name,
                receiver_name,
                receiver_region.fold(local),
            )
        )
    return choices


def _quality(measures: list[tuple[float, float, float]]) -> tuple[float, ...]:
    """Prioritise the weakest tab, then the rest, before layout compactness.

    Measures are peak depth, glue area / hinge length, and glue area. Rounding
    prevents floating-point noise deciding between physically equal layouts.
    """
    depths, averages, areas = zip(*measures)
    return tuple(
        round(value, 6)
        for value in (min(averages), min(depths), sum(averages), sum(depths), sum(areas))
    )


def _tab_quality(tabs: list[_Tab]) -> tuple[float, ...]:
    return _quality([(t.width, t.average_depth, float(t.polygon.area)) for t in tabs])


def _tabs_conflict(first: _Tab, second: _Tab) -> bool:
    """Keep tabs separate in both the cutting net and their final face placement.

    Tabs are contained in faces of a convex pyramid. Distinct non-coplanar
    faces have disjoint interiors, so folded area overlap is possible only on
    a shared receiving face. This checks ideal zero-thickness placement, not
    the folding motion or material/adhesive buildup. Touching tabs on the same
    face are rejected too; the tolerance is numerical, not a stock allowance.
    """
    return first.polygon.distance(second.polygon) <= _LENGTH_TOL or (
        first.receiver == second.receiver
        and first.folded_polygon.distance(second.folded_polygon) <= _LENGTH_TOL
    )


def _choose_tabs(
    options: dict[str, list[_Tab]], core_faces: list[Polygon]
) -> dict[str, _Tab] | None:
    if any(not candidates for candidates in options.values()):
        return None
    seams = sorted(options, key=lambda key: (len(options[key]), key))
    chosen: dict[str, _Tab] = {}
    best: dict[str, _Tab] | None = None
    best_quality: tuple[float, ...] | None = None
    visited = 0
    # Independent maxima provide an optimistic bound for each unchosen seam.
    maxima = [
        (
            max(t.width for t in options[seam]),
            max(t.average_depth for t in options[seam]),
            max(float(t.polygon.area) for t in options[seam]),
        )
        for seam in seams
    ]

    def visit(index: int) -> None:
        nonlocal visited, best, best_quality
        visited += 1
        if visited > 2000:
            return
        measures = [(t.width, t.average_depth, float(t.polygon.area)) for t in chosen.values()]
        if best_quality is not None and _quality(measures + maxima[index:]) <= best_quality:
            return
        if index == len(seams):
            # A feasible combination must also produce one valid cut outline.
            # Keep searching if a candidate creates a disconnected boundary;
            # it must not hide a slightly lower-ranked, usable combination.
            if _joined_polygon(core_faces + [t.polygon for t in chosen.values()]) is None:
                return
            best = chosen.copy()
            best_quality = _quality(measures)
            return
        name = seams[index]
        for candidate in options[name]:
            if any(_tabs_conflict(candidate, other) for other in chosen.values()):
                continue
            chosen[name] = candidate
            visit(index + 1)
            del chosen[name]
            if visited >= 2000:
                break

    visit(0)
    return best


def unfold_pyramid(
    pyramid: Pyramid,
    tab_width_mm: float | None = None,
    min_tab_width_mm: float = 3.0,
    *,
    tab_edge_clearance_mm: float = 2.0,
) -> Net:
    """Return a nonoverlapping square or hexagonal pyramid net with glue tabs.

    None chooses a target depth of 20% of the median base edge, bounded to
    6–12 mm (or a larger explicitly requested minimum). An explicit depth uses
    manual sizing. These defaults are design heuristics, not glue-strength certification.
    Side lengths are calculated from the original 3D vertices. Each tab must
    contain a rectangular glue patch against its fold, at least
    ``min_tab_width_mm`` deep and twice that long. The entire folded tab stays
    ``tab_edge_clearance_mm`` from every receiving-face edge except its hinge.
    Tabs sharing a receiving face cannot overlap or touch after folding into
    their final positions. Paper thickness and folding motion are not modelled.
    A bounded search checks
    16 square or 36 hexagonal fan/base-hinge layouts. ``UnfoldingError`` means no usable layout was
    found in this family, not that every possible unfolding is impossible.
    """
    if (
        not np.isfinite(min_tab_width_mm)
        or min_tab_width_mm <= 0
        or (
            tab_width_mm is not None
            and (not np.isfinite(tab_width_mm) or tab_width_mm < min_tab_width_mm)
        )
    ):
        raise UnfoldingError("Tab widths must be finite and requested width >= minimum > 0.")
    if not np.isfinite(tab_edge_clearance_mm) or tab_edge_clearance_mm < 0:
        raise UnfoldingError("Tab edge clearance must be finite and nonnegative.")
    vertices = np.asarray(pyramid.vertices, dtype=float)
    if vertices.shape not in ((5, 3), (7, 3)) or not np.isfinite(vertices).all():
        raise UnfoldingError(
            "A pyramid must contain four or six finite base vertices and one apex."
        )
    side_count = len(vertices) - 1
    apex_index = side_count
    base_shape = "square" if side_count == 4 else "hexagon"
    if np.ptp(vertices[:-1, 2]) > _LENGTH_TOL:
        raise UnfoldingError("The base vertices must lie on one horizontal plane.")
    if vertices[apex_index, 2] - vertices[0, 2] <= _LENGTH_TOL:
        raise UnfoldingError("The apex must be above the base plane.")
    source_base = vertices[:-1, :2]
    base_polygon = Polygon(source_base)
    if (
        not base_polygon.is_valid
        or base_polygon.area <= _AREA_TOL
        or _signed_area(source_base) <= 0
        or base_polygon.convex_hull.area - base_polygon.area > _AREA_TOL
    ):
        raise UnfoldingError("The base must be a convex counterclockwise polygon.")

    radii = np.linalg.norm(vertices[:-1] - vertices[apex_index], axis=1)
    edges = np.linalg.norm(np.roll(vertices[:-1], -1, axis=0) - vertices[:-1], axis=1)
    if np.min(edges) <= _LENGTH_TOL:
        raise UnfoldingError("A base edge has zero length.")
    sizing = "auto" if tab_width_mm is None else "manual"
    if tab_width_mm is None:
        tab_width_mm = max(min_tab_width_mm, float(np.clip(0.2 * np.median(edges), 6.0, 12.0)))
    cosines = (radii**2 + np.roll(radii, -1) ** 2 - edges**2) / (2 * radii * np.roll(radii, -1))
    angles = np.arccos(np.clip(cosines, -1, 1))
    if np.min(angles) <= 1e-10 or np.sum(angles) >= 2 * np.pi - 1e-10:
        raise UnfoldingError("The pyramid is too flat or degenerate to unfold reliably.")
    widths = sorted(
        {
            max(min_tab_width_mm, tab_width_mm * fraction)
            for fraction in (1.0, 0.85, 0.65, 0.5, 0.0)
        },
        reverse=True,
    )

    best: Net | None = None
    best_rank: tuple[float, ...] | None = None
    for seam in range(side_count):
        order = [(seam + step) % side_count for step in range(side_count)]
        fan_points = [np.array([radii[seam], 0.0])]
        angle = 0.0
        for side in order:
            angle += angles[side]
            next_vertex = (side + 1) % side_count
            fan_points.append(radii[next_vertex] * np.array([np.cos(angle), np.sin(angle)]))
        side_faces = {
            f"side_{side}": np.array([np.zeros(2), fan_points[k], fan_points[k + 1]])
            for k, side in enumerate(order)
        }

        for attached_side in range(side_count):
            face = side_faces[f"side_{attached_side}"]
            start, end = face[1], face[2]
            source_start = source_base[attached_side]
            source_end = source_base[(attached_side + 1) % side_count]
            source_direction = (source_end - source_start) / edges[attached_side]
            source_left = np.array([-source_direction[1], source_direction[0]])
            target_direction = (end - start) / edges[attached_side]
            target_right = np.array([target_direction[1], -target_direction[0]])
            relative = source_base - source_start
            unfolded_base = (
                start
                + np.outer(relative @ source_direction, target_direction)
                + np.outer(relative @ source_left, target_right)
            )
            unfolded_base[attached_side] = start
            unfolded_base[(attached_side + 1) % side_count] = end
            faces = {**side_faces, "base": unfolded_base}
            polygons = [Polygon(points) for points in faces.values()]
            if any(
                a.intersection(b, grid_size=_UNION_GRID).area > _AREA_TOL
                for a, b in combinations(polygons, 2)
            ):
                continue
            core = _joined_polygon(polygons)
            if core is None:
                continue

            options: dict[str, list[_Tab]] = {}
            first_name, last_name = f"side_{seam}", f"side_{(seam - 1) % side_count}"
            first, last = faces[first_name], faces[last_name]
            options[f"apex_{seam}"] = _tab_options(
                first_name,
                first,
                first[0],
                first[1],
                widths,
                min_tab_width_mm,
                core,
                last_name,
                _receiver_region(
                    vertices,
                    apex_index,
                    seam,
                    [apex_index, (seam - 1) % side_count, seam],
                    tab_edge_clearance_mm,
                ),
            ) + _tab_options(
                last_name,
                last,
                last[2],
                last[0],
                widths,
                min_tab_width_mm,
                core,
                first_name,
                _receiver_region(
                    vertices,
                    seam,
                    apex_index,
                    [apex_index, seam, (seam + 1) % side_count],
                    tab_edge_clearance_mm,
                ),
            )
            for side in range(side_count):
                if side == attached_side:
                    continue
                name = f"side_{side}"
                side_face = faces[name]
                options[f"base_{side}"] = _tab_options(
                    "base",
                    unfolded_base,
                    unfolded_base[side],
                    unfolded_base[(side + 1) % side_count],
                    widths,
                    min_tab_width_mm,
                    core,
                    name,
                    _receiver_region(
                        vertices,
                        side,
                        (side + 1) % side_count,
                        [apex_index, side, (side + 1) % side_count],
                        tab_edge_clearance_mm,
                    ),
                ) + _tab_options(
                    name,
                    side_face,
                    side_face[1],
                    side_face[2],
                    widths,
                    min_tab_width_mm,
                    core,
                    "base",
                    _receiver_region(
                        vertices,
                        side,
                        (side + 1) % side_count,
                        list(range(side_count)),
                        tab_edge_clearance_mm,
                    ),
                )
            # Search the most usable glue regions first on either possible host.
            for candidates in options.values():
                candidates.sort(key=lambda candidate: _tab_quality([candidate]), reverse=True)
            tabs = _choose_tabs(options, polygons)
            if tabs is None:
                continue
            complete = _joined_polygon(polygons + [tab.polygon for tab in tabs.values()])
            if complete is None:
                continue
            bounds = complete.bounds
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            rank = (*_tab_quality(list(tabs.values())), -round(width * height, 6))
            if best_rank is not None and rank <= best_rank:
                continue
            scores = [(np.zeros(2), fan_points[k]) for k in range(1, side_count)]
            scores.append((start.copy(), end.copy()))
            scores.extend(tab.hinge for tab in tabs.values())
            source_indices = {
                f"side_{i}": [apex_index, i, (i + 1) % side_count] for i in range(side_count)
            }
            source_indices["base"] = list(range(side_count))
            best = Net(
                faces=faces,
                tabs={name: tab.points for name, tab in tabs.items()},
                score_segments=tuple(scores),
                outline=np.asarray(complete.exterior.coords[:-1], dtype=float),
                metadata={
                    "piece_id": pyramid.id,
                    "base_shape": base_shape,
                    "base_side_count": side_count,
                    "purpose": "calibration_only",
                    "physical_assembly_verified": False,
                    "folded_tab_fit_verified": True,
                    "folded_tab_interference_verified": True,
                    "folded_tab_interference_scope": "ideal_final_face_placement",
                    "variant": f"fan-seam-{seam}-base-hinge-{attached_side}",
                    "face_vertex_indices": source_indices,
                    "base_hinge_side": attached_side,
                    "apex_seam_vertex": seam,
                    "requested_tab_width_mm": tab_width_mm,
                    "tab_sizing": sizing,
                    "minimum_tab_width_mm": min_tab_width_mm,
                    "tab_edge_clearance_mm": tab_edge_clearance_mm,
                    "tab_edge_clearance_verified": True,
                    "tab_widths_mm": {name: tab.width for name, tab in tabs.items()},
                    "tab_average_depths_mm": {
                        name: tab.average_depth for name, tab in tabs.items()
                    },
                    "tab_hinge_lengths_mm": {name: tab.hinge_length for name, tab in tabs.items()},
                    "tab_areas_mm2": {name: float(tab.polygon.area) for name, tab in tabs.items()},
                    "reduced_tab_seams": [
                        name for name, tab in tabs.items() if tab.width < tab_width_mm - _LENGTH_TOL
                    ],
                    "tab_hosts": {name: tab.host for name, tab in tabs.items()},
                    "tab_receivers": {name: tab.receiver for name, tab in tabs.items()},
                    "width_mm": width,
                    "height_mm": height,
                    "area_mm2": complete.area,
                    "cut_length_mm": complete.length,
                    "score_length_mm": sum(float(np.linalg.norm(b - a)) for a, b in scores),
                    "cut_outline_count": 1,
                    "score_segment_count": len(scores),
                    "units": "mm",
                },
            )
            best_rank = rank
    if best is None:
        raise UnfoldingError(
            f"No nonoverlapping fan net with a complete base and {side_count} usable tabs "
            f"was found with {tab_edge_clearance_mm:g} mm receiving-edge clearance "
            f"and {min_tab_width_mm:g} mm minimum usable tab depth, "
            "while keeping tabs separate in their folded positions. "
            "Try a taller or less tilted pyramid, larger base, or smaller allowed tab width. "
            "The requested clearance has not been reduced. "
            "Other net topologies may still be possible."
        )
    return best

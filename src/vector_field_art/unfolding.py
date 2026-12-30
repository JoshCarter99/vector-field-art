"""Metric-preserving, single-pyramid calibration nets.

The lateral triangles form a fan, with a complete square or hexagonal base
hinged to one triangle. Each remaining seam receives a glue tab. We try the shortest
lateral seam and every base hinge; some extreme pyramids have no usable net in this family.
Such a failure is reported, never repaired by changing the pyramid's shape.
This is a geometric calibration aid, not a material/assembly certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from shapely import set_precision, snap, union_all
from shapely.geometry import LineString, MultiPoint, Polygon, box

from . import jigsaw
from .models import DEFAULT_TIP_TRIM_MM, Pyramid

_LENGTH_TOL = 1e-6
_AREA_TOL = 1e-7
_UNION_GRID = 1e-8
# Bump when geometry or validation rules change; the UI includes this in its
# net cache key so an older algorithm's result cannot survive a code upgrade.
NET_ALGORITHM_VERSION = "6-jigsaw-brace"


class UnfoldingError(ValueError):
    """The pyramid cannot produce a valid net under the requested tab limits."""


@dataclass(frozen=True)
class Net:
    """All coordinates are millimetres; outline excludes its repeated last point.

    ``faces`` contains ``base`` and one ``side_i`` per base edge. The associated
    source vertex indices are recorded in metadata for metric verification.
    Faces preserve the ideal source apex, even if the card is trimmed.
    Use material_faces for the physical net. Score lines can be shorter
    than the full hinges where the wheel stops before the tip.
    ``outline`` is the single closed cut boundary, represented without a
    repeated endpoint. Exporters close it explicitly.
    """

    faces: dict[str, np.ndarray]
    tabs: dict[str, np.ndarray]
    score_segments: tuple[tuple[np.ndarray, np.ndarray], ...]
    outline: np.ndarray
    metadata: dict[str, Any]

    @property
    def material_faces(self) -> dict[str, np.ndarray]:
        faces = _trim_faces(self.faces, self.metadata.get("tip_trim_mm", 0.0))
        if inset := self.metadata.get("base_inset_mm"):
            faces = dict(
                faces, base=inset_panel(faces["base"], self.metadata["base_hinge_side"], inset)
            )
        return faces


def inset_panel(base: np.ndarray, hinge: int, inset: float) -> np.ndarray:
    """Intersect neighbouring parallel offsets, preserving the hinge line."""
    if not inset:
        return base
    edges = np.roll(base, -1, axis=0) - base
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    normals *= np.sign(_signed_area(base)) / np.linalg.norm(edges, axis=1)[:, None]
    offsets = np.full(len(base), float(inset))
    offsets[hinge] = 0
    return base + np.array(
        [np.linalg.solve(normals[[i - 1, i]], offsets[[i - 1, i]]) for i in range(len(base))]
    )


def _trim_faces(faces: dict[str, np.ndarray], trim: float) -> dict[str, np.ndarray]:
    """Join equal-distance marks on each pair of sloping edges with a cut."""
    if not trim:
        return faces
    trimmed = {}
    for name, face in faces.items():
        if name == "base":
            trimmed[name] = face
            continue
        apex, a, b = face
        edges = face[1:] - apex
        ends = apex + trim * edges / np.linalg.norm(edges, axis=1)[:, None]
        trimmed[name] = np.array([ends[0], a, b, ends[1]])
    return trimmed


def _radial_score(a: np.ndarray, b: np.ndarray, setback: float) -> tuple[np.ndarray, np.ndarray]:
    """Shorten a radial score from the fan origin, preserving its direction."""
    start, end = np.linalg.norm(a), np.linalg.norm(b)
    if min(start, end) >= setback:
        return a, b
    if max(start, end) <= setback + _LENGTH_TOL:
        raise UnfoldingError("Score setback consumes an entire fold. Reduce the score setback.")
    if start < end:
        return b * (setback / end), b
    return a, a * (setback / start)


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
    sides: int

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


def _joined_polygon(
    polygons: list[Polygon], expected_length: float | None = None
) -> Polygon | None:
    # Snap only the derived cut boundary, not the true face/hinge coordinates.
    def usable(joined: Polygon) -> bool:
        return (
            isinstance(joined, Polygon)
            and joined.is_valid
            and not joined.interiors
            and (expected_length is None or abs(joined.length - expected_length) < 1e-5)
        )

    joined = union_all(polygons, grid_size=_UNION_GRID)
    if usable(joined):
        return joined
    # Rounding a rotated seam and its short hinge independently can create
    # a microscopic slit. Insert coincident hinge vertices before retrying.
    rounded = [set_precision(p, _UNION_GRID) for p in polygons]
    vertices = MultiPoint(
        np.unique(np.vstack([np.asarray(p.exterior.coords[:-1]) for p in rounded]), axis=0)
    )
    joined = union_all(
        [snap(p, vertices, _LENGTH_TOL / 10) for p in rounded], grid_size=_UNION_GRID
    )
    return joined if usable(joined) else None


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
            return _Receiver(Polygon(), transform, len(face_indices))
        clipped = np.asarray(output)
    return _Receiver(set_precision(Polygon(clipped), _UNION_GRID), transform, len(face_indices))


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
    tip_setback_mm: float | None = None,
    reach_base: bool = False,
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
        if receiver_name == "base":
            # Mitre the corners so neighbouring tabs can wrap onto the same
            # base without meeting, even at full depth on square pieces.
            slope = 1.0 if receiver_region.sides == 4 else 1 / np.sqrt(3)
            taper = max(taper, slope * width + 0.5 - trim)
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
        if tip_setback_mm is not None:
            # Extend only the lateral tongue. Its useful glue rectangle was
            # already proved inside the full inset. A straight taper from that
            # body to a point on the seam stays inside the convex receiver.
            tip_x = (
                tip_setback_mm if np.linalg.norm(start) < _LENGTH_TOL else length - tip_setback_mm
            )
            if not (0 <= tip_x <= length):
                continue
            local = np.asarray(
                MultiPoint(np.vstack((local, [tip_x, 0.0]))).convex_hull.exterior.coords[:-1]
            )
            if reach_base:
                corner = length if np.linalg.norm(start) < _LENGTH_TOL else 0.0
                local = np.asarray(
                    MultiPoint(np.vstack((local, [corner, 0.0]))).convex_hull.exterior.coords[:-1]
                )
        hinge_x = local[np.abs(local[:, 1]) < _LENGTH_TOL, 0]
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


def _only_shared_corners(a: Polygon, b: Polygon, corners: np.ndarray) -> bool:
    """Allow meeting at a common fold endpoint, never a shared cut or area."""
    if a.distance(b) > _LENGTH_TOL:
        return True
    contact = a.intersection(b, grid_size=_UNION_GRID)
    return (
        contact.area <= _AREA_TOL
        and contact.length <= _LENGTH_TOL
        and all(
            np.linalg.norm(corners - np.array(point.coords[0]), axis=1).min() <= _LENGTH_TOL
            for point in getattr(contact, "geoms", [contact])
            if not point.is_empty
        )
    )


def _jigsaw_tabs(
    faces: dict[str, np.ndarray],
    vertices: np.ndarray,
    seam: int,
    tip: float,
    minimum: float,
    target: float,
    clearance: float,
    inset: float,
) -> dict[str, _Tab] | None:
    parts = jigsaw.brace_parts(vertices, seam, tip, minimum, target, clearance)
    if parts is None:
        return None
    hinge = (seam + 2) % 6
    base = vertices[:6, :2]
    result: dict[str, _Tab] = {}
    for key, (side, template) in jigsaw.pattern(hinge).items():
        host = f"side_{side}"
        start, end = faces[host][1:]
        length = np.linalg.norm(end - start)
        local = template * (length / jigsaw.SIDE)
        unit = (end - start) / length
        edge = (base[(side + 1) % 6] - base[side]) / length
        pts = start + local @ np.array([unit, [unit[1], -unit[0]]])
        landing = Polygon(base[side] + local @ np.array([edge, [-edge[1], edge[0]]]))
        if not Polygon(base).buffer(1e-6).covers(landing) or any(
            not _only_shared_corners(landing, other.folded_polygon, base)
            for other in result.values()
        ):
            return None
        # The usable strip starts beyond the inner panel's inset.
        patch = 2.0 if key.startswith("support") else minimum
        required = 2.0 if key.startswith("support") else 2 * minimum
        x0, x1 = local[0, 0], local[-1, 0]
        if (
            Polygon(local)
            .intersection(LineString([(x0, patch + inset), (x1, patch + inset)]))
            .length
            < required - 1e-6
        ):
            return None
        result[key] = _Tab(
            pts, Polygon(pts), (pts[0], pts[-1]), float(local[:, 1].max()), host, "base", landing
        )

    duplicate = f"apex_{seam}"
    first = parts[duplicate]
    web = parts["partition"]
    foot = parts["brace_foot"]
    folds = {
        duplicate: (first[0], first[1], f"side_{seam}", f"side_{(seam - 1) % 6}"),
        "partition": (web[0], web[1], duplicate, "interior"),
        "brace_foot": (foot[-1], foot[0], "partition", f"side_{hinge}"),
    }
    for name, (a, b, host, receiver) in folds.items():
        points = parts[name]
        u = (b - a) / np.linalg.norm(b - a)
        depth = float(np.max(np.abs((points - a) @ np.array([u[1], -u[0]]))))
        result[name] = _Tab(points, Polygon(points), (a, b), depth, host, receiver, Polygon(points))
    return result


def _mounting_tabs(
    faces: dict[str, np.ndarray],
    vertices: np.ndarray,
    hinge: int,
    minimum: float,
    inset: float,
    panels: list[Polygon],
    seam_options: list[_Tab],
    seam: int,
) -> dict[str, _Tab] | None:
    """Divide a regular base into sectors. Only their outer vertices may meet.

    Two stops flank the opposite wrap. On each hinge neighbour, put a
    single stop at its far end (the 90-degree corner on a hexagon).
    """
    n = len(faces)
    base = vertices[:-1, :2]
    centre = base.mean(axis=0)
    corners = np.vstack([f[1:] for f in faces.values()])
    core = union_all(panels, grid_size=_UNION_GRID)
    wraps: dict[str, _Tab] = {}
    folded: list[Polygon] = []
    for i in range(n):
        if i == hinge:
            continue
        j = (i + 1) % n
        host = f"side_{i}"
        start, end = faces[host][1:]
        length = float(np.linalg.norm(end - start))
        along = (end - start) / length
        basis = np.array([along, [along[1], -along[0]]])
        # Stop just short of the common centre so tips cannot stack up.
        apothem = float(np.linalg.norm((base[i] + base[j]) / 2 - centre))
        depth = apothem - 1.3
        slope = length / (2 * apothem)
        if depth < minimum + inset:
            return None
        # Ease the mitre away from its neighbour within the first 2 mm.
        shoulder = min(depth / 2, 2.0)
        bevel = slope * shoulder + 0.45
        sector = Polygon(
            [
                (0, 0),
                (length, 0),
                (length - bevel, shoulder),
                (length / 2, depth),
                (bevel, shoulder),
            ]
        )
        slot = 0.6
        ear = min(5.5, (length - 2 * minimum - 2 * slot) / 2)
        lo, hi = 0.0, length
        parts = []
        if ear >= 2.1 + slope * (2 + inset) + 0.45 and depth >= 4:
            position = (i - hinge) % n
            # Keep the paired stops symmetric. Small bases use intact wraps.
            if position in (n // 2, n - 1):
                name = "support_left" if position == n // 2 else "support_near_left"
                parts.append((name, 0.0, ear, min(4.0, depth)))
                lo = ear + slot
            if position in (n // 2, 1):
                name = "support_right" if position == n // 2 else "support_near_right"
                parts.append((name, length - ear, length, min(4.0, depth)))
                hi = length - ear - slot
        parts.append((f"base_{i}", lo, hi, depth))
        for key, left, right, height in parts:
            clipped = sector.intersection(box(left, 0, right, height))
            patch = 2.0 if key.startswith("support_") else minimum
            required = patch if key.startswith("support_") else 2 * minimum
            section = clipped.intersection(
                LineString([(left, patch + inset), (right, patch + inset)])
            )
            if section.length < required - _LENGTH_TOL or not isinstance(clipped, Polygon):
                return None
            local = np.asarray(clipped.exterior.coords[:-1])
            points = start + local @ basis
            poly = Polygon(points)
            edge = (base[j] - base[i]) / length
            landing = Polygon(base[i] + local @ np.array([edge, [-edge[1], edge[0]]]))
            if not Polygon(base).buffer(_LENGTH_TOL).covers(landing):
                return None
            if any(not _only_shared_corners(landing, p, base) for p in folded):
                return None
            if any(not _only_shared_corners(poly, t.polygon, corners) for t in wraps.values()):
                return None
            ends = (start + left * along, start + right * along)
            contact = poly.intersection(core, grid_size=_UNION_GRID)
            if not contact.difference(LineString(ends).buffer(_LENGTH_TOL)).is_empty:
                return None
            folded.append(landing)
            wraps[key] = _Tab(points, poly, ends, float(local[:, 1].max()), host, "base", landing)
    for tongue in seam_options:
        if not _only_shared_corners(tongue.polygon, panels[-1], corners):
            continue
        if all(_only_shared_corners(tongue.polygon, t.polygon, corners) for t in wraps.values()):
            return {**wraps, f"apex_{seam}": tongue}
    return None


def _split_anchor(
    tab: _Tab, start: np.ndarray, receiver: _Receiver, minimum: float
) -> list[_Tab] | None:
    """Keep the centre for glue and leave two short, dry internal base stops.

    Clip only within an already checked tab. Slots are open to the perimeter,
    with independent hinges so that neither ear is scored across a cut.
    """
    length = tab.hinge_length
    slot = 0.7
    middle = max(2 * minimum + 0.1, 0.45 * length)
    ear = min(6.0, (length - middle) / 2 - slot)
    if ear < 3.5:
        return None
    origin, end = tab.hinge
    along = (end - origin) / length
    outward = np.array([along[1], -along[0]])
    basis = np.array([along, outward])
    local = Polygon((tab.points - origin) @ basis.T)
    depth = min(4.0, tab.width)
    parts: list[_Tab] = []
    for left, right, height, patch in [
        (ear + slot, length - ear - slot, tab.width, 2 * minimum),
        (0.0, ear, depth, 2.0),
        (length - ear, length, depth, 2.0),
    ]:
        clipped = local.intersection(box(left, 0, right, height), grid_size=_UNION_GRID)
        if not isinstance(clipped, Polygon) or clipped.is_empty:
            return None
        check_depth = minimum if not parts else 2.0
        section = clipped.intersection(
            LineString([(left, check_depth), (right, check_depth)]), grid_size=_UNION_GRID
        )
        if section.length < patch - _LENGTH_TOL:
            return None
        coords = np.asarray(clipped.exterior.coords[:-1])
        points = origin + coords @ basis
        parts.append(
            _Tab(
                points,
                Polygon(points),
                (origin + left * along, origin + right * along),
                float(coords[:, 1].max()),
                tab.host,
                tab.receiver,
                receiver.fold(coords + [np.dot(origin - start, along), 0]),
            )
        )
    return parts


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


def glue_depths(net: Net) -> dict[str, float]:
    """The two dry registration ears do not contribute any glue area."""
    return {
        key: depth
        for key, depth in net.metadata["tab_widths_mm"].items()
        if not key.startswith("support_") and key != "partition"
    }


def unfold_pyramid(
    pyramid: Pyramid,
    tab_width_mm: float | None = None,
    min_tab_width_mm: float = 3.0,
    *,
    tab_edge_clearance_mm: float = 2.0,
    tip_setback_mm: float = 0.0,
    score_setback_mm: float = 0.75,
    tip_trim_mm: float = DEFAULT_TIP_TRIM_MM,
    base_style: str = "classic",
    base_inset_mm: float = 0.0,
) -> Net:
    """Return a nonoverlapping square or hexagonal pyramid net with glue tabs.

    None chooses a target depth of 20% of the median base edge, bounded to
    6–12 mm (or a larger explicitly requested minimum). An explicit depth uses
    manual sizing. These defaults are design heuristics, not glue-strength certification.
    Side lengths are calculated from the original 3D vertices. Each tab must
    contain a rectangular glue patch against its fold, at least
    ``min_tab_width_mm`` deep and twice that long.
    The lateral tab has a tapered extension into the receiving-edge
    clearance near the apex. Base tabs wrap onto the outside of the base.
    Classic wraps can fit two dry supports. Pointed mounting wraps
    can fit four and may share base vertices, with no material overlap.
    The inset moves the free edges of the physical base panel only.
    Tab, wheel and cut distances are measured along an edge from the
    original apex. Neither the tab nor the wheel can extend past the cut.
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
    if not np.isfinite(tip_setback_mm) or not 0 <= tip_setback_mm <= 1:
        raise UnfoldingError("Tip tab setback must be between 0 and 1 mm.")
    if not np.isfinite(score_setback_mm) or not 0 <= score_setback_mm <= 5:
        raise UnfoldingError("Score setback must be between 0 and 5 mm.")
    if not np.isfinite(tip_trim_mm) or not 0 <= tip_trim_mm <= 2:
        raise UnfoldingError("Physical tip trim must be between 0 and 2 mm.")
    braced = base_style == "jigsaw"
    if base_style not in ("classic", "mounting", "jigsaw"):
        raise UnfoldingError("Unknown base tab style.")
    if not np.isfinite(base_inset_mm) or not 0 <= base_inset_mm <= 1:
        raise UnfoldingError("Base panel inset must be between 0 and 1 mm.")
    mounting = base_style == "mounting"
    tab_start = max(tip_trim_mm, tip_setback_mm)
    score_start = max(tip_trim_mm, score_setback_mm)
    vertices = np.asarray(pyramid.vertices, dtype=float)
    if vertices.shape not in ((5, 3), (7, 3)) or not np.isfinite(vertices).all():
        raise UnfoldingError(
            "A pyramid must contain four or six finite base vertices and one apex."
        )
    side_count = len(vertices) - 1
    if braced and side_count != 6:
        raise UnfoldingError(
            "The braced jigsaw base needs a hexagon. Select pointed or classic tabs for squares."
        )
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
    if tip_trim_mm and radii.min() <= tip_trim_mm + _LENGTH_TOL:
        raise UnfoldingError("Physical tip trim reaches the base. Reduce the trim.")
    edges = np.linalg.norm(np.roll(vertices[:-1], -1, axis=0) - vertices[:-1], axis=1)
    if np.min(edges) <= _LENGTH_TOL:
        raise UnfoldingError("A base edge has zero length.")
    sizing = "auto" if tab_width_mm is None else "manual"
    if tab_width_mm is None:
        tab_width_mm = max(
            min_tab_width_mm, 5.0 if braced else float(np.clip(0.2 * np.median(edges), 6.0, 12.0))
        )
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
    for seam in np.flatnonzero(radii <= radii.min() + _LENGTH_TOL).tolist():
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

        material_sides = _trim_faces(side_faces, tip_trim_mm)
        fan = _joined_polygon([Polygon(p) for p in material_sides.values()])
        if fan is None:
            continue
        fan_options: dict[str, list[_Tab]] = {}
        first_name, last_name = f"side_{seam}", f"side_{(seam - 1) % side_count}"
        first, last = side_faces[first_name], side_faces[last_name]
        fan_options[f"apex_{seam}"] = (
            []
            if braced
            else _tab_options(
                first_name,
                first,
                first[0],
                first[1],
                widths,
                min_tab_width_mm,
                fan,
                last_name,
                _receiver_region(
                    vertices,
                    apex_index,
                    seam,
                    [apex_index, (seam - 1) % side_count, seam],
                    tab_edge_clearance_mm,
                ),
                tab_start,
                reach_base=mounting,
            )
            + _tab_options(
                last_name,
                last,
                last[2],
                last[0],
                widths,
                min_tab_width_mm,
                fan,
                first_name,
                _receiver_region(
                    vertices,
                    seam,
                    apex_index,
                    [apex_index, seam, (seam + 1) % side_count],
                    tab_edge_clearance_mm,
                ),
                tab_start,
                reach_base=mounting,
            )
        )
        for side in range(0 if mounting or braced else side_count):
            name = f"side_{side}"
            side_face = side_faces[name]
            fan_options[f"base_{side}"] = _tab_options(
                name,
                side_face,
                side_face[1],
                side_face[2],
                widths,
                min_tab_width_mm,
                fan,
                "base",
                _receiver_region(
                    vertices,
                    side,
                    (side + 1) % side_count,
                    list(range(side_count)),
                    tab_edge_clearance_mm,
                ),
            )
        # Search the most usable glue regions first.
        for candidates in fan_options.values():
            candidates.sort(key=lambda candidate: _tab_quality([candidate]), reverse=True)

        for attached_side in [(seam + 2) % 6] if braced else range(side_count):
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
            panel_points = inset_panel(unfolded_base, attached_side, base_inset_mm)
            polygons = [Polygon(points) for points in material_sides.values()] + [
                Polygon(panel_points)
            ]
            if any(
                a.intersection(b, grid_size=_UNION_GRID).area > _AREA_TOL
                for a, b in combinations(polygons, 2)
            ):
                continue
            if _joined_polygon(polygons) is None:
                continue

            # The fan is fixed. Only the hinged panel changes and can
            # obstruct an otherwise valid tab in this layout.
            panel = polygons[-1]
            opposite = (attached_side + side_count // 2) % side_count
            tabs: dict[str, _Tab] | None
            if braced:
                tabs = _jigsaw_tabs(
                    side_faces,
                    vertices,
                    seam,
                    tab_start,
                    min_tab_width_mm,
                    tab_width_mm,
                    tab_edge_clearance_mm,
                    base_inset_mm,
                )
                if tabs is None:
                    continue
            elif mounting:
                tabs = _mounting_tabs(
                    side_faces,
                    vertices,
                    attached_side,
                    min_tab_width_mm,
                    base_inset_mm,
                    polygons,
                    fan_options[f"apex_{seam}"],
                    seam,
                )
                if tabs is None:
                    continue
            else:
                options = {
                    name: [tab for tab in candidates if tab.polygon.distance(panel) > _LENGTH_TOL]
                    for name, candidates in fan_options.items()
                    if name != f"base_{attached_side}"
                }
                tabs = _choose_tabs(options, polygons)
                if tabs is None:
                    continue
                anchor = f"base_{opposite}"
                split = _split_anchor(
                    tabs[anchor],
                    faces[f"side_{opposite}"][1],
                    _receiver_region(
                        vertices,
                        opposite,
                        (opposite + 1) % side_count,
                        list(range(side_count)),
                        tab_edge_clearance_mm,
                    ),
                    min_tab_width_mm,
                )
                if split:
                    candidate = {
                        **tabs,
                        anchor: split[0],
                        "support_left": split[1],
                        "support_right": split[2],
                    }
                    if (
                        _joined_polygon(polygons + [tab.polygon for tab in candidate.values()])
                        is not None
                    ):
                        tabs = candidate
            # A microscopic slit along a partial hinge can leave a valid
            # polygon but cut through the fold twice. Check the perimeter.
            panel_hinge = (
                panel_points[attached_side].copy(),
                panel_points[(attached_side + 1) % side_count].copy(),
            )
            perimeter = (
                fan.length
                + panel.length
                - 2 * float(np.linalg.norm(panel_hinge[1] - panel_hinge[0]))
                + sum(tab.polygon.length - 2 * tab.hinge_length for tab in tabs.values())
            )
            complete = _joined_polygon(polygons + [tab.polygon for tab in tabs.values()], perimeter)
            if complete is None:
                continue
            bounds = complete.bounds
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            glue_tabs = [
                tab
                for name, tab in tabs.items()
                if not name.startswith("support_") and name != "partition"
            ]
            rank = (
                float(len(tabs) - side_count),
                *_tab_quality(glue_tabs),
                -round(width * height, 6),
            )
            if best_rank is not None and rank <= best_rank:
                continue
            scores = [_radial_score(np.zeros(2), p, score_start) for p in fan_points[1:-1]]
            scores.append(panel_hinge)
            scores.extend(
                _radial_score(*tab.hinge, score_start) if name.startswith("apex_") else tab.hinge
                for name, tab in tabs.items()
            )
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
                    "apex_seam_length_mm": float(radii[seam]),
                    "tip_setback_mm": tip_setback_mm,
                    "score_setback_mm": score_setback_mm,
                    "tip_trim_mm": tip_trim_mm,
                    "tab_start_mm": tab_start,
                    "fan_score_start_mm": score_start,
                    "seam_score_start_mm": max(tab_start, score_start),
                    "tab_edge_clearance_scope": "brace_foot_body"
                    if braced
                    else "side_seam_body"
                    if mounting
                    else "except_shared_hinges_and_apex_taper",
                    "base_closure": "external_wrap",
                    "base_anchor_side": opposite,
                    "split_anchor": "support_left" in tabs,
                    "side_supports": "support_near_left" in tabs,
                    "base_style": base_style,
                    **(
                        {
                            "brace_extension_mm": 0.0,
                            "partition_start_fraction": jigsaw.START,
                            "full_repeated_face": True,
                            "pen_host": f"base_{opposite}",
                            "wide_tab_clearance_mm": round(0.55 * edges[opposite] / jigsaw.SIDE, 4),
                        }
                        if braced
                        else {}
                    ),
                    "base_inset_mm": base_inset_mm,
                    "mounting_area_mm2": sum(
                        t.polygon.area for k, t in tabs.items() if k.startswith("base_")
                    ),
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
                        name
                        for name, tab in tabs.items()
                        if not name.startswith("support_")
                        and name != "partition"
                        and tab.width < tab_width_mm - _LENGTH_TOL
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
        if braced:
            raise UnfoldingError(
                "The wide tab and diagonal brace cannot fit this net with the selected clearances. Try larger bases or pointed mounting tabs."
            )
        raise UnfoldingError(
            f"No nonoverlapping fan net with the shortest seam, wraparound base and {side_count} usable glue tabs "
            f"was found with {tab_edge_clearance_mm:g} mm receiving-edge clearance "
            f"and {min_tab_width_mm:g} mm minimum usable tab depth, "
            "while keeping tabs separate in their folded positions. "
            "Try a taller or less tilted pyramid, larger base, or smaller allowed tab width. "
            "The full clearance is required outside the tip taper. "
            "Other net topologies may still be possible."
        )
    return best

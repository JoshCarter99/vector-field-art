"""Deterministic, conservative packing of complete nets into usable sheet areas.

Packing uses tab-inclusive bounding rectangles. Every returned layout is then
checked using the actual cut polygons and score paths. Coordinates remain Y-up
millimetres; the exporter alone converts them to SVG's Y-down convention.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from shapely import union_all
from shapely.geometry import LineString, Polygon, box

from .unfolding import Net

_TOLERANCE_MM = 1e-6


class PackingError(ValueError):
    """A complete, unscaled and nonoverlapping layout could not be produced."""


class SheetSettings(BaseModel):
    """Actual usable cardstock, bounded by the Maker 4 12 × 24 inch mat area."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    width_mm: float = Field(default=292.1, gt=0, le=292.1)
    height_mm: float = Field(default=596.9, gt=0, le=596.9)
    margin_mm: float = Field(default=3.0, ge=0, le=50)
    spacing_mm: float = Field(default=3.0, ge=0.5, le=50)
    allow_rotate: bool = Field(default=True, strict=True)

    @model_validator(mode="after")
    def usable_area(self) -> SheetSettings:
        if 2 * self.margin_mm >= min(self.width_mm, self.height_mm):
            raise ValueError("The sheet margin leaves no usable area.")
        return self


@dataclass(frozen=True)
class SheetPlacement:
    piece_id: str
    net: Net
    sheet_index: int
    rotation_deg: int
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float

    def transform(self, points: np.ndarray) -> np.ndarray:
        """Rigidly rotate, then place the outline's lower-left bounding corner."""
        if self.rotation_deg not in (0, 90):
            raise PackingError("Sheet placements support only 0° or 90° rotations.")
        rotation = _rotation(self.rotation_deg)
        minimum = (np.asarray(self.net.outline, dtype=float) @ rotation.T).min(axis=0)
        return np.asarray(points, dtype=float) @ rotation.T - minimum + [self.x_mm, self.y_mm]


@dataclass(frozen=True)
class SheetLayout:
    settings: SheetSettings
    placements: tuple[SheetPlacement, ...]
    sheet_count: int

    def for_sheet(self, index: int) -> tuple[SheetPlacement, ...]:
        return tuple(p for p in self.placements if p.sheet_index == index)


def _rotation(degrees: int) -> np.ndarray:
    return np.eye(2) if degrees == 0 else np.array([[0.0, -1.0], [1.0, 0.0]])


def _points(value: object, count: int = 3) -> np.ndarray | None:
    try:
        points = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return None
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < count
        or not np.isfinite(points).all()
    ):
        return None
    return points


def _net_errors(net: Net) -> list[str]:
    errors: list[str] = []
    outline = _points(net.outline)
    if outline is None:
        return ["cut outline must contain finite 2D coordinates"]
    polygon = Polygon(outline)
    if not polygon.is_valid or polygon.area <= _TOLERANCE_MM**2:
        return ["cut outline must be a valid, positive-area polygon"]
    if not net.faces or "base" not in net.faces:
        return ["net must contain its complete base and faces"]
    parts = []
    for name, coordinates in [*net.material_faces.items(), *net.tabs.items()]:
        points = _points(coordinates)
        if points is None:
            errors.append(f"{name} must contain finite 2D coordinates")
            continue
        part = Polygon(points)
        if not part.is_valid or part.area <= _TOLERANCE_MM**2:
            errors.append(f"{name} must be a valid, positive-area polygon")
            continue
        parts.append(part)
        if not polygon.buffer(_TOLERANCE_MM).covers(part):
            errors.append(f"{name} extends outside its cut outline")
    if parts and not errors:
        joined = union_all(parts, grid_size=1e-8)
        area_tolerance = max(1e-6, polygon.area * 1e-8)
        if polygon.symmetric_difference(joined).area > area_tolerance:
            errors.append("cut outline does not match the union of the faces and tabs")
        if sum(part.area for part in parts) - joined.area > area_tolerance:
            errors.append("face or tab interiors overlap in the flat net")
    for index, segment in enumerate(net.score_segments):
        points = _points(segment, count=2)
        if points is None or len(points) != 2:
            errors.append(f"score {index + 1} must be a finite two-point segment")
        elif np.linalg.norm(points[1] - points[0]) <= _TOLERANCE_MM:
            errors.append(f"score {index + 1} has no usable length")
        elif not polygon.buffer(_TOLERANCE_MM).covers(LineString(points)):
            errors.append(f"score {index + 1} extends outside its cut outline")
    return errors


# Free rectangles use (x, y, width, height). Padding is reserved to the right
# and top of every placement, with the outermost padding allowed beyond the
# sheet's usable edge. This leaves full spacing between pieces and still
# accepts a single net exactly matching the usable sheet dimensions.
Rectangle = tuple[float, float, float, float]


def _split_free_rectangles(free: list[Rectangle], used: Rectangle) -> list[Rectangle]:
    ux, uy, uw, uh = used
    result = []
    for rectangle in free:
        x, y, width, height = rectangle
        if ux >= x + width or ux + uw <= x or uy >= y + height or uy + uh <= y:
            result.append(rectangle)
            continue
        if ux > x:
            result.append((x, y, ux - x, height))
        if ux + uw < x + width:
            result.append((ux + uw, y, x + width - ux - uw, height))
        if uy > y:
            result.append((x, y, width, uy - y))
        if uy + uh < y + height:
            result.append((x, uy + uh, width, y + height - uy - uh))
    result = sorted(set(r for r in result if min(r[2:]) > _TOLERANCE_MM))
    # MaxRects split regions may overlap. Remove contained regions, retaining
    # useful alternatives; later subtraction removes every occupied region.
    return [
        rectangle
        for i, rectangle in enumerate(result)
        if not any(
            i != j
            and rectangle[0] >= other[0]
            and rectangle[1] >= other[1]
            and rectangle[0] + rectangle[2] <= other[0] + other[2]
            and rectangle[1] + rectangle[3] <= other[1] + other[3]
            for j, other in enumerate(result)
        )
    ]


def pack_nets(nets: list[Net], settings: SheetSettings) -> SheetLayout:
    """Pack every input exactly once, without shrinking, reflection or splitting."""
    seen: set[str] = set()
    prepared = []
    failures = []
    usable = np.array([settings.width_mm, settings.height_mm]) - 2 * settings.margin_mm
    for net in nets:
        piece_id = net.metadata.get("piece_id")
        if not isinstance(piece_id, str) or not piece_id.strip():
            failures.append("A net has no valid piece ID.")
            continue
        if piece_id in seen:
            failures.append(f"Duplicate piece ID: {piece_id}.")
            continue
        seen.add(piece_id)
        errors = _net_errors(net)
        if errors:
            failures.extend(f"{piece_id}: {error}." for error in errors)
            continue
        span = np.ptp(net.outline, axis=0)
        fits = np.all(span <= usable + _TOLERANCE_MM) or (
            settings.allow_rotate and np.all(span[::-1] <= usable + _TOLERANCE_MM)
        )
        if not fits:
            failures.append(
                f"{piece_id}: net requires {span[0]:.3f} × {span[1]:.3f} mm; available "
                f"area is {usable[0]:.3f} × {usable[1]:.3f} mm"
                + (
                    ", even after a quarter-turn."
                    if settings.allow_rotate
                    else "; rotation is off."
                )
            )
        prepared.append((piece_id, net, float(span[0]), float(span[1])))
    if failures:
        raise PackingError("\n".join(failures) + "\nNo pieces were omitted or scaled down.")
    prepared.sort(key=lambda item: (-item[2] * item[3], item[0]))
    sheets: list[list[Rectangle]] = []
    placements = []
    gap = settings.spacing_mm
    for piece_id, net, width, height in prepared:
        orientations = [(0, width, height)]
        if settings.allow_rotate and abs(width - height) > _TOLERANCE_MM:
            orientations.append((90, height, width))
        best = None
        for sheet_index, free_rectangles in enumerate(sheets):
            for x, y, free_width, free_height in free_rectangles:
                for rotation, w, h in orientations:
                    dx, dy = free_width - w - gap, free_height - h - gap
                    if min(dx, dy) < -_TOLERANCE_MM:
                        continue
                    candidate = (min(dx, dy), max(dx, dy), sheet_index, y, x, rotation, w, h)
                    if best is None or candidate < best:
                        best = candidate
        if best is None:
            sheet_index = len(sheets)
            sheets.append(
                [
                    (
                        settings.margin_mm,
                        settings.margin_mm,
                        float(usable[0] + gap),
                        float(usable[1] + gap),
                    )
                ]
            )
            options = [
                (
                    min(usable[0] - w, usable[1] - h),
                    max(usable[0] - w, usable[1] - h),
                    sheet_index,
                    settings.margin_mm,
                    settings.margin_mm,
                    rotation,
                    w,
                    h,
                )
                for rotation, w, h in orientations
                if w <= usable[0] + _TOLERANCE_MM and h <= usable[1] + _TOLERANCE_MM
            ]
            best = min(options)
        _, _, sheet_index, y, x, rotation, w, h = best
        placements.append(SheetPlacement(piece_id, net, sheet_index, rotation, x, y, w, h))
        sheets[sheet_index] = _split_free_rectangles(sheets[sheet_index], (x, y, w + gap, h + gap))
    layout = SheetLayout(settings, tuple(placements), len(sheets))
    errors = validate_layout(layout, [net.metadata["piece_id"] for net in nets])
    if errors:
        raise PackingError("The packed layout failed validation:\n" + "\n".join(errors))
    return layout


def validate_layout(layout: SheetLayout, expected_ids: Iterable[str]) -> list[str]:
    """Recheck coverage, rigid placements, actual polygons and all score paths."""
    errors: list[str] = []
    expected = list(expected_ids)
    actual = [placement.piece_id for placement in layout.placements]
    if len(set(expected)) != len(expected):
        errors.append("Expected piece IDs are not unique.")
    if Counter(actual) != Counter(expected):
        errors.append("Sheet placements do not contain every expected piece exactly once.")
    if len(set(actual)) != len(actual):
        errors.append("A piece appears more than once in the sheet layout.")
    if (
        isinstance(layout.sheet_count, bool)
        or not isinstance(layout.sheet_count, int)
        or layout.sheet_count < 0
    ):
        return errors + ["Sheet count must be a nonnegative integer."]
    settings = layout.settings
    region = box(
        settings.margin_mm,
        settings.margin_mm,
        settings.width_mm - settings.margin_mm,
        settings.height_mm - settings.margin_mm,
    )
    polygons: dict[int, list[tuple[str, Polygon]]] = {}
    for placement in layout.placements:
        prefix = f"{placement.piece_id}: "
        if placement.piece_id != placement.net.metadata.get("piece_id"):
            errors.append(prefix + "placement and net piece IDs disagree.")
        if (
            isinstance(placement.sheet_index, bool)
            or not isinstance(placement.sheet_index, int)
            or not 0 <= placement.sheet_index < layout.sheet_count
        ):
            errors.append(prefix + "sheet index is outside the declared sheet count.")
            continue
        if placement.rotation_deg not in (0, 90) or (
            placement.rotation_deg != 0 and not settings.allow_rotate
        ):
            errors.append(prefix + "rotation is not allowed by the sheet settings.")
            continue
        dimensions = [placement.x_mm, placement.y_mm, placement.width_mm, placement.height_mm]
        if not np.isfinite(dimensions).all() or min(dimensions[2:]) <= 0:
            errors.append(prefix + "placement dimensions must be finite and positive.")
            continue
        net_errors = _net_errors(placement.net)
        if net_errors:
            errors.extend(prefix + issue + "." for issue in net_errors)
            continue
        transformed = placement.transform(placement.net.outline)
        bounds = np.ptp(transformed, axis=0)
        if not np.allclose(bounds, dimensions[2:], atol=_TOLERANCE_MM, rtol=0):
            errors.append(
                prefix + "declared bounding dimensions do not match the rigidly placed net."
            )
        polygon = Polygon(transformed)
        if not region.buffer(_TOLERANCE_MM).covers(polygon):
            errors.append(prefix + "cut outline extends beyond the usable sheet margin.")
        # Revalidate transformed geometry, not just stored bounding rectangles.
        for name, coordinates in [
            *placement.net.material_faces.items(),
            *placement.net.tabs.items(),
        ]:
            part = Polygon(placement.transform(coordinates))
            if not region.buffer(_TOLERANCE_MM).covers(part):
                errors.append(prefix + f"{name} extends beyond the usable sheet margin.")
        for segment in placement.net.score_segments:
            score = LineString(placement.transform(np.asarray(segment)))
            if not polygon.buffer(_TOLERANCE_MM).covers(score):
                errors.append(prefix + "a placed score path extends outside its own cut outline.")
        polygons.setdefault(placement.sheet_index, []).append((placement.piece_id, polygon))
    if set(polygons) != set(range(layout.sheet_count)):
        errors.append("Declared sheet count contains empty or invalid sheets.")
    for sheet_index, pieces in polygons.items():
        for (a_id, a), (b_id, b) in combinations(pieces, 2):
            if a.distance(b) < settings.spacing_mm - _TOLERANCE_MM:
                errors.append(
                    f"Sheet {sheet_index + 1}: {a_id} and {b_id} overlap or leave less than "
                    f"{settings.spacing_mm:g} mm cut spacing."
                )
    return errors


def layout_fingerprint(layout: SheetLayout) -> str:
    """Bind reports to exact nets, operation coordinates and sheet settings."""
    payload = {
        "settings": layout.settings.model_dump(),
        "sheet_count": layout.sheet_count,
        "placements": [
            {
                "piece_id": p.piece_id,
                "sheet_index": p.sheet_index,
                "rotation_deg": p.rotation_deg,
                "x_mm": p.x_mm,
                "y_mm": p.y_mm,
                "width_mm": p.width_mm,
                "height_mm": p.height_mm,
                "outline": p.net.outline.tolist(),
                "faces": {name: points.tolist() for name, points in p.net.faces.items()},
                "tabs": {name: points.tolist() for name, points in p.net.tabs.items()},
                "score_segments": np.asarray(p.net.score_segments).tolist(),
                "metadata": p.net.metadata,
            }
            for p in layout.placements
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

"""Canonical closed pyramids and measurements in physical millimetres."""

from __future__ import annotations

import math

import numpy as np

from .fields import FieldExpressionError, evaluate_expression
from .grid import generate_grid
from .models import Artwork, Grid, Project, Pyramid

MAX_EXTENT_MM = 1_000_000.0


def _piece_list(ids: tuple[str, ...], indices: np.ndarray | tuple[int, ...]) -> str:
    selected = [ids[int(i)] for i in indices]
    return ", ".join(selected[:10]) + (
        f" (and {len(selected) - 10} more)" if len(selected) > 10 else ""
    )


def _surface_area(pyramid: Pyramid) -> float:
    triangles = pyramid.vertices[np.asarray(pyramid.triangles)]
    areas = (
        np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
        )
        / 2
    )
    return float(areas.sum())


def _regular_base_area(radius_mm: float, side_count: int) -> float:
    return side_count * radius_mm**2 * math.sin(2 * math.pi / side_count) / 2


def _tip_vectors(project: Project, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    if project.tips_mm is not None:
        if len(project.tips_mm) != len(grid.ids):
            raise ValueError(
                f"Fixed design has {len(project.tips_mm)} tips for {len(grid.ids)} grid positions."
            )
        tips = np.asarray(project.tips_mm)
        return tips, tips

    x = 2 * grid.centres[:, 0] / project.board_width_mm - 1
    y = 2 * grid.centres[:, 1] / project.board_height_mm - 1
    aspect = project.board_width_mm / project.board_height_mm
    components = []
    for name, expression in (("Fx", project.fx), ("Fy", project.fy), ("Fz", project.fz)):
        try:
            components.append(evaluate_expression(expression, x, y, aspect=aspect))
        except FieldExpressionError as exc:
            affected = (
                f" Affected pieces: {_piece_list(grid.ids, exc.indices)}." if exc.indices else ""
            )
            raise ValueError(f"{name}: {exc}{affected}") from exc
    raw = np.column_stack(components)
    displacement = raw * np.array(
        [project.horizontal_scale_mm, project.horizontal_scale_mm, project.height_scale_mm]
    )
    displacement[:, 2] += project.height_offset_mm
    return raw, displacement


def build_artwork(project: Project) -> Artwork:
    """Construct every piece from fixed tips or a sampled field."""
    grid = generate_grid(project)
    raw, displacement = _tip_vectors(project, grid)
    invalid_heights = np.flatnonzero(displacement[:, 2] < project.min_height_mm)
    if invalid_heights.size:
        raise ValueError(
            f"Pyramid height is below the {project.min_height_mm:g} mm minimum for "
            f"{_piece_list(grid.ids, invalid_heights)}."
            + (" Change Fz, height scale or offset." if project.tips_mm is None else "")
        )
    if not np.all(np.isfinite(displacement)) or np.any(np.abs(displacement) > MAX_EXTENT_MM):
        raise ValueError(
            f"Physical offsets must be finite and no larger than {MAX_EXTENT_MM:g} mm."
        )
    side_count = project.base_side_count
    if project.base_shape == "hexagon":
        angles = np.deg2rad(30 + 60 * np.arange(side_count))
        base_offsets = grid.radius_mm * np.column_stack(
            (np.cos(angles), np.sin(angles), np.zeros(side_count))
        )
        base_width = math.sqrt(3) * grid.radius_mm
    else:
        half_side = grid.radius_mm / math.sqrt(2)
        base_offsets = half_side * np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])
        base_width = 2 * half_side
    side_triangles = np.asarray([(j, (j + 1) % side_count, side_count) for j in range(side_count)])
    pyramids = []
    for i, centre in enumerate(grid.centres):
        vertices = np.vstack((centre + base_offsets, centre + displacement[i]))
        sides = vertices[side_triangles]
        doubled_areas = np.linalg.norm(
            np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0]), axis=1
        )
        longest_edges = np.maximum.reduce(
            [np.linalg.norm(sides[:, a] - sides[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))]
        )
        if np.any(doubled_areas / longest_edges < 1e-6):
            raise ValueError(f"{grid.ids[i]} has a numerically degenerate side face.")
        pyramids.append(
            Pyramid(
                id=grid.ids[i],
                row=int(grid.row_indices[i]),
                column=int(grid.column_indices[i]),
                centre=centre.copy(),
                vertices=vertices,
                raw_vector=raw[i].copy(),
            )
        )
    all_vertices = np.vstack([p.vertices for p in pyramids])
    lower, upper = all_vertices.min(axis=0), all_vertices.max(axis=0)
    heights = displacement[:, 2]
    lean = np.rad2deg(np.arctan2(np.linalg.norm(displacement[:, :2], axis=1), heights))
    base_area = _regular_base_area(grid.radius_mm, side_count)
    metrics = {
        "piece_count": len(pyramids),
        "row_count": grid.row_count,
        "columns": project.columns,
        "base_shape": project.base_shape,
        "base_side_count": side_count,
        "base_radius_mm": grid.radius_mm,
        "base_flat_width_mm": base_width,
        "base_area_mm2": base_area,
        "pitch_mm": grid.pitch_mm,
        "row_spacing_mm": grid.row_spacing_mm,
        "min_height_mm": float(heights.min()),
        "mean_height_mm": float(heights.mean()),
        "max_height_mm": float(heights.max()),
        "max_height_id": grid.ids[int(heights.argmax())],
        "bounds_min_mm": lower.tolist(),
        "bounds_max_mm": upper.tolist(),
        "width_mm": float(upper[0] - lower[0]),
        "depth_mm": float(upper[1] - lower[1]),
        "height_mm": float(upper[2] - lower[2]),
        "max_lean_deg": float(lean.max()),
        "max_lean_id": grid.ids[int(lean.argmax())],
        "volume_mm3": float(base_area * heights.sum() / 3),
        "total_surface_area_mm2": sum(_surface_area(p) for p in pyramids),
        "overhang_left_mm": max(0.0, float(-lower[0])),
        "overhang_right_mm": max(0.0, float(upper[0] - project.board_width_mm)),
        "overhang_bottom_mm": max(0.0, float(-lower[1])),
        "overhang_top_mm": max(0.0, float(upper[1] - project.board_height_mm)),
    }
    for axis, values in (("dx", displacement[:, 0]), ("dy", displacement[:, 1])):
        for prefix, index in (
            ("min", int(values.argmin())),
            ("max", int(values.argmax())),
            ("max_abs", int(np.abs(values).argmax())),
        ):
            metrics[f"{prefix}_{axis}_mm"] = float(
                abs(values[index]) if prefix == "max_abs" else values[index]
            )
            metrics[f"{prefix}_{axis}_id"] = grid.ids[index]
    return Artwork(project=project, grid=grid, pyramids=pyramids, metrics=metrics)


def piece_records(artwork: Artwork) -> list[dict]:
    """Flat per-piece records, with one-based row/column numbers for display/CSV."""
    records = []
    base_area = _regular_base_area(artwork.grid.radius_mm, artwork.project.base_side_count)
    for pyramid in artwork.pyramids:
        dx, dy, height = map(float, pyramid.displacement)
        apex = pyramid.apex
        records.append(
            {
                "id": pyramid.id,
                "row": pyramid.row + 1,
                "column": pyramid.column + 1,
                "base_shape": artwork.project.base_shape,
                "base_side_count": pyramid.base_side_count,
                "centre_x_mm": float(pyramid.centre[0]),
                "centre_y_mm": float(pyramid.centre[1]),
                "apex_x_mm": float(apex[0]),
                "apex_y_mm": float(apex[1]),
                "apex_z_mm": float(apex[2]),
                "fx": float(pyramid.raw_vector[0]),
                "fy": float(pyramid.raw_vector[1]),
                "fz": float(pyramid.raw_vector[2]),
                "dx_mm": dx,
                "dy_mm": dy,
                "height_mm": height,
                "length_mm": math.sqrt(dx * dx + dy * dy + height * height),
                "lean_deg": math.degrees(math.atan2(math.hypot(dx, dy), height)),
                "azimuth_deg": math.degrees(math.atan2(dy, dx)) if dx or dy else None,
                "base_radius_mm": artwork.grid.radius_mm,
                "base_area_mm2": base_area,
                "volume_mm3": base_area * height / 3,
                "surface_area_mm2": _surface_area(pyramid),
            }
        )
    return records

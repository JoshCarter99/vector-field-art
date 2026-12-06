"""Whole regular hexagonal or square bases fitted to a rectangular board."""

from __future__ import annotations

import math

import numpy as np

from .models import Grid, Project

MAX_PIECES = 5000
MIN_RADIUS_MM = 0.1


def generate_grid(project: Project) -> Grid:
    """Fit hexagonal staggered rows or square aligned rows without distorting bases."""
    width = project.board_width_mm - 2 * project.margin_mm
    height = project.board_height_mm - 2 * project.margin_mm
    n = project.columns
    staggered = project.base_shape == "hexagon"
    if staggered:
        radius = (width - (n - 1) * project.base_gap_mm) / (math.sqrt(3) * n)
        base_width = math.sqrt(3) * radius
        base_height = 2 * radius
        pitch = base_width + project.base_gap_mm
        row_spacing = math.sqrt(3) * pitch / 2
    else:
        base_width = (width - (n - 1) * project.base_gap_mm) / n
        base_height = base_width
        radius = base_width / math.sqrt(2)
        pitch = base_width + project.base_gap_mm
        row_spacing = pitch
    if not math.isfinite(radius) or radius < MIN_RADIUS_MM:
        raise ValueError(
            f"The computed {project.base_shape} radius must be at least {MIN_RADIUS_MM} mm."
        )
    if height < base_height - 1e-9:
        raise ValueError(
            f"The board is too short for one complete {project.base_shape} row. "
            "Increase columns or height."
        )
    row_count = max(1, math.floor((height - base_height) / row_spacing + 1e-10) + 1)
    piece_count = row_count * n - (row_count // 2 if staggered else 0)
    if piece_count > MAX_PIECES:
        raise ValueError(
            f"This layout creates {piece_count:,} pieces; the limit is {MAX_PIECES:,}."
        )
    occupied_height = base_height + (row_count - 1) * row_spacing
    first_y = (project.board_height_mm - occupied_height) / 2 + base_height / 2
    first_x = project.margin_mm + base_width / 2
    centres, ids, rows, columns = [], [], [], []
    for row in range(row_count):
        inset = row % 2 if staggered else 0
        offset = inset * pitch / 2
        for column in range(n - inset):
            centres.append((first_x + offset + column * pitch, first_y + row * row_spacing, 0.0))
            ids.append(f"R{row + 1:03d}-C{column + 1:03d}")
            rows.append(row)
            columns.append(column)
    return Grid(
        centres=np.asarray(centres, dtype=float),
        ids=tuple(ids),
        row_indices=np.asarray(rows, dtype=int),
        column_indices=np.asarray(columns, dtype=int),
        radius_mm=radius,
        pitch_mm=pitch,
        row_spacing_mm=row_spacing,
        row_count=row_count,
    )

"""Shared units, saved-project schema and canonical geometric data."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

MM_PER_INCH = 25.4
DEFAULT_TIP_TRIM_MM = 0.3


class Project(BaseModel):
    """Only physical millimetres are persisted; display units are a UI preference."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    schema_version: Literal[1] = 1
    name: str = Field(default="Portrait swirl", min_length=1, max_length=100)
    display_units: Literal["inches", "mm"] = "inches"
    board_width_mm: float = Field(default=889.0, gt=0, le=10000)
    board_height_mm: float = Field(default=1270.0, gt=0, le=10000)
    columns: int = Field(default=21, ge=2, le=150, strict=True)
    base_shape: Literal["hexagon", "square"] = "hexagon"
    margin_mm: float = Field(default=12.7, ge=0, le=1000)
    base_gap_mm: float = Field(default=1.0, ge=0, le=100)
    # One (dx, dy, height) per grid centre, in grid order, for fixed artworks.
    tips_mm: tuple[tuple[float, float, float], ...] | None = Field(
        default=None, min_length=1, max_length=5000
    )
    fx: str = Field(default="-y", min_length=1, max_length=500)
    fy: str = Field(default="x", min_length=1, max_length=500)
    fz: str = Field(default="0.7 + 0.3*cos(pi*x)*cos(pi*y)", min_length=1, max_length=500)
    horizontal_scale_mm: float = Field(default=40.0, ge=0, le=2000)
    height_scale_mm: float = Field(default=100.0, ge=0, le=2000)
    height_offset_mm: float = Field(default=0.0, ge=-2000, le=2000)
    min_height_mm: float = Field(default=2.0, gt=0, le=500)
    clearance_mm: float = Field(default=0.5, ge=0, le=50)
    tab_width_mm: float = Field(default=4.0, ge=1.5, le=20)
    tab_sizing: Literal["auto", "manual"] = "auto"
    min_tab_width_mm: float = Field(default=3.0, ge=1.5, le=20)
    tab_edge_clearance_mm: float = Field(default=2.0, ge=2.0, le=20)
    # Older saved projects use the original short wraps.
    base_style: Literal["classic", "mounting", "jigsaw"] = "classic"
    base_inset_mm: float = Field(default=0.0, ge=0, le=1)
    draw_sample_ids: bool = True
    tip_setback_mm: float = Field(default=0.0, ge=0, le=1)
    score_setback_mm: float = Field(default=0.75, ge=0, le=5)
    tip_trim_mm: float = Field(default=DEFAULT_TIP_TRIM_MM, ge=0, le=2)
    allow_overhang: bool = False

    @property
    def base_side_count(self) -> int:
        return 6 if self.base_shape == "hexagon" else 4

    @model_validator(mode="after")
    def usable_dimensions(self) -> Project:
        if self.tab_sizing == "manual" and self.tab_width_mm < self.min_tab_width_mm:
            raise ValueError("Target tab depth must be at least the minimum usable tab depth.")
        width = self.board_width_mm - 2 * self.margin_mm
        height = self.board_height_mm - 2 * self.margin_mm
        if width <= 0 or height <= 0:
            raise ValueError("The edge margin leaves no room for artwork.")
        if width <= (self.columns - 1) * self.base_gap_mm:
            raise ValueError("The base gaps use all available width. Reduce the gap or columns.")
        return self

    def geometry_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json(exclude_none=True).encode("utf-8")).hexdigest()[
            :16
        ]


@dataclass(frozen=True)
class Grid:
    centres: np.ndarray
    ids: tuple[str, ...]
    row_indices: np.ndarray
    column_indices: np.ndarray
    radius_mm: float
    pitch_mm: float
    row_spacing_mm: float
    row_count: int


@dataclass(frozen=True)
class Pyramid:
    id: str
    row: int
    column: int
    centre: np.ndarray
    vertices: np.ndarray
    raw_vector: np.ndarray

    @property
    def base_side_count(self) -> int:
        return len(self.vertices) - 1

    @property
    def apex_index(self) -> int:
        return self.base_side_count

    @property
    def apex(self) -> np.ndarray:
        return self.vertices[-1]

    @property
    def base_vertices(self) -> np.ndarray:
        return self.vertices[:-1]

    def tip_rim(self, trim_mm: float) -> np.ndarray:
        """Points on the sloping edges, measured from the original apex."""
        rays = self.base_vertices - self.apex
        return self.apex + trim_mm * rays / np.linalg.norm(rays, axis=1)[:, None]

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        n = self.base_side_count
        return tuple((i, (i + 1) % n) for i in range(n)) + tuple((i, n) for i in range(n))

    @property
    def faces(self) -> tuple[tuple[int, ...], ...]:
        n = self.base_side_count
        return (tuple(range(n - 1, -1, -1)),) + tuple((i, (i + 1) % n, n) for i in range(n))

    @property
    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        n = self.base_side_count
        return tuple((i, (i + 1) % n, n) for i in range(n)) + tuple(
            (0, i + 1, i) for i in range(1, n - 1)
        )

    @property
    def displacement(self) -> np.ndarray:
        return self.apex - self.centre


@dataclass(frozen=True)
class Artwork:
    project: Project
    grid: Grid
    pyramids: list[Pyramid]
    metrics: dict

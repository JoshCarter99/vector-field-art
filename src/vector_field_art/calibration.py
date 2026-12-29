"""User-recorded physical trials, separate from ideal geometry validation.

A passing trial describes one exact net and material setup. It never approves
other pieces, a whole artwork, or production export.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4
from xml.etree import ElementTree as ET

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import Artwork
from .svg_export import export_net_svg
from .unfolding import NET_ALGORITHM_VERSION, Net, glue_depths

CheckResult = Literal["Not checked", "Pass", "Fail"]


class _RecordModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, frozen=True, str_strip_whitespace=True
    )


class MaterialProfile(_RecordModel):
    name: str = Field(default="Untitled material", min_length=1, max_length=100)
    thickness_mm: float | None = Field(default=None, gt=0, le=20)
    scoring_tool: str = Field(default="", max_length=200)
    material_setting: str = Field(default="", max_length=300)
    adhesive: str = Field(default="", max_length=200)
    blade: str = Field(default="", max_length=200)
    mat: str = Field(default="", max_length=200)
    grain_or_finish: str = Field(default="", max_length=300)
    score_side: Literal["Not set", "Front", "Back"] = "Not set"
    # The generated SVG is unmirrored. This records a manual, single mirror
    # applied to the complete attached design in Design Space, if needed.
    mirrored: bool = Field(default=False, strict=True)
    notes: str = Field(default="", max_length=4000)


class Measurements(_RecordModel):
    """Blank measurements remain unknown; expected values are never substituted."""

    import_width_mm: float | None = Field(default=None, gt=0, le=10000)
    import_height_mm: float | None = Field(default=None, gt=0, le=10000)
    base_edge_mm: float | None = Field(default=None, gt=0, le=10000)
    height_mm: float | None = Field(default=None, gt=0, le=10000)
    dx_mm: float | None = Field(default=None, ge=-10000, le=10000)
    dy_mm: float | None = Field(default=None, ge=-10000, le=10000)


class PhysicalChecks(_RecordModel):
    cut_clean: CheckResult = "Not checked"
    scores_fold_clean: CheckResult = "Not checked"
    tabs_accessible: CheckResult = "Not checked"
    base_flat: CheckResult = "Not checked"
    tip_and_seams: CheckResult = "Not checked"
    direction_correct: CheckResult = "Not checked"


class SampleSnapshot(_RecordModel):
    project_hash: str = Field(pattern=r"^[0-9a-f]{16}$")
    net_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    net_algorithm_version: str = Field(min_length=1, max_length=100)
    piece_id: str = Field(min_length=1, max_length=100)
    base_shape: Literal["hexagon", "square"]
    import_width_mm: float = Field(gt=0, le=10000)
    import_height_mm: float = Field(gt=0, le=10000)
    base_edge_mm: float = Field(gt=0, le=10000)
    height_mm: float = Field(gt=0, le=10000)
    dx_mm: float = Field(ge=-10000, le=10000)
    dy_mm: float = Field(ge=-10000, le=10000)
    lean_deg: float = Field(ge=0, lt=90)
    tab_min_depth_mm: float = Field(gt=0, le=100)
    tab_max_depth_mm: float = Field(gt=0, le=100)
    sheet_width_mm: float = Field(gt=0, le=10000)
    sheet_height_mm: float = Field(gt=0, le=10000)
    margin_mm: float = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def consistent_bounds(self) -> SampleSnapshot:
        if self.tab_min_depth_mm > self.tab_max_depth_mm:
            raise ValueError("Minimum tab depth cannot exceed maximum tab depth.")
        if 2 * self.margin_mm >= min(self.sheet_width_mm, self.sheet_height_mm):
            raise ValueError("The sheet margin leaves no usable area.")
        if (
            self.import_width_mm > self.sheet_width_mm - 2 * self.margin_mm + 1e-6
            or self.import_height_mm > self.sheet_height_mm - 2 * self.margin_mm + 1e-6
        ):
            raise ValueError("The sample drawing does not fit its recorded sheet.")
        return self


class CalibrationRecord(_RecordModel):
    id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=100)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    material: MaterialProfile
    sample: SampleSnapshot
    measurements: Measurements = Field(default_factory=Measurements)
    checks: PhysicalChecks = Field(default_factory=PhysicalChecks)
    tolerance_mm: float = Field(default=0.5, gt=0, le=10)
    notes: str = Field(default="", max_length=4000)

    @field_validator("recorded_at")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Calibration timestamps must include a timezone.")
        return value


class CalibrationBook(_RecordModel):
    schema_version: Literal[1] = 1
    material: MaterialProfile = Field(default_factory=MaterialProfile)
    records: list[CalibrationRecord] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def unique_record_ids(self) -> CalibrationBook:
        if len({record.id for record in self.records}) != len(self.records):
            raise ValueError("Calibration record IDs must be unique.")
        return self


@dataclass(frozen=True)
class Assessment:
    status: Literal["Incomplete", "Needs attention", "Sample passed"]
    issues: tuple[str, ...]
    production_ready: Literal[False] = False


@dataclass(frozen=True)
class SampleRecommendation:
    index: int
    piece_id: str
    reasons: tuple[str, ...]


_DIMENSIONS = {
    "import_width_mm": "Imported drawing width",
    "import_height_mm": "Imported drawing height",
    "base_edge_mm": "Cut base edge",
    "height_mm": "Folded relief height",
    "dx_mm": "Tip X offset",
    "dy_mm": "Tip Y offset",
}
_CHECKS = {
    "cut_clean": "Clean cuts",
    "scores_fold_clean": "Clean folds without cracking",
    "tabs_accessible": "Tab coverage and glue access",
    "base_flat": "Flat base",
    "tip_and_seams": "Tip and seam closure",
    "direction_correct": "Tip direction and handedness",
}


def assess_record(record: CalibrationRecord) -> Assessment:
    """Derive the result from measurements, never from an imported pass flag."""
    missing: list[str] = []
    failed: list[str] = []
    material = record.material
    if material.thickness_mm is None:
        missing.append("Record measured cardstock thickness.")
    for name, label in (
        ("scoring_tool", "scoring tool"),
        ("material_setting", "machine material setting"),
        ("adhesive", "adhesive"),
    ):
        if not getattr(material, name):
            missing.append(f"Record the {label}.")
    if material.score_side == "Not set":
        missing.append("Record which face was scored.")
    for name, label in _DIMENSIONS.items():
        measured = getattr(record.measurements, name)
        if measured is None:
            if name not in ("dx_mm", "dy_mm"):
                missing.append(f"Measure {label.lower()}.")
            continue
        expected = getattr(record.sample, name)
        difference = measured - expected
        # Decimal input at an exact tolerance boundary may round in binary.
        if abs(difference) > record.tolerance_mm + 1e-9:
            failed.append(
                f"{label}: {difference:+.3f} mm from target "
                f"(tolerance ±{record.tolerance_mm:g} mm)."
            )
    for name, label in _CHECKS.items():
        value = getattr(record.checks, name)
        if value == "Fail":
            failed.append(f"{label}: failed.")
        elif value == "Not checked":
            missing.append(f"Check {label.lower()}.")
    status: Literal["Incomplete", "Needs attention", "Sample passed"] = (
        "Needs attention" if failed else "Incomplete" if missing else "Sample passed"
    )
    return Assessment(status, tuple(failed + missing))


def record_matches(
    record: CalibrationRecord, material: MaterialProfile, sample: SampleSnapshot
) -> bool:
    """Exact matching prevents an old trial from approving changed setup or nets."""
    return record.material == material and record.sample == sample


def recommend_samples(artwork: Artwork) -> list[SampleRecommendation]:
    if not artwork.pyramids:
        return []
    displacements = np.array([piece.displacement for piece in artwork.pyramids])
    heights = displacements[:, 2]
    leans = np.arctan2(np.linalg.norm(displacements[:, :2], axis=1), heights)
    candidates = (
        (int(np.argmin(leans)), "Least lean"),
        (int(np.argmin(heights)), "Shortest"),
        (int(np.argmax(heights)), "Tallest"),
        (int(np.argmax(leans)), "Most leaning"),
    )
    reasons: dict[int, list[str]] = {}
    for index, reason in candidates:
        reasons.setdefault(index, []).append(reason)
    return [
        SampleRecommendation(index, artwork.pyramids[index].id, tuple(labels))
        for index, labels in reasons.items()
    ]


def make_sample(
    artwork: Artwork,
    net: Net,
    sheet_width_mm: float = 292.1,
    sheet_height_mm: float = 596.9,
    margin_mm: float = 3.0,
) -> SampleSnapshot:
    """Snapshot actual exported bounds, including any quarter-turn needed to fit."""
    piece = next((p for p in artwork.pyramids if p.id == net.metadata["piece_id"]), None)
    if piece is None or piece.base_side_count != net.metadata["base_side_count"]:
        raise ValueError("The calibration net must belong to the current artwork.")
    svg = export_net_svg(
        net, sheet_width_mm, sheet_height_mm, margin_mm, draw_ids=artwork.project.draw_sample_ids
    )
    element = ET.fromstring(svg).find("{http://www.w3.org/2000/svg}metadata")
    if element is None or element.text is None:
        raise ValueError("Calibration SVG is missing its expected dimensions.")
    metadata = json.loads(element.text)
    fingerprint_data = {
        "algorithm": NET_ALGORITHM_VERSION,
        "project_hash": artwork.project.geometry_hash(),
        "vertices": piece.vertices.tolist(),
        "faces": {key: points.tolist() for key, points in net.faces.items()},
        "tabs": {key: points.tolist() for key, points in net.tabs.items()},
        "outline": net.outline.tolist(),
        "score_segments": np.asarray(net.score_segments).tolist(),
        "metadata": net.metadata,
        "svg": svg,
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_data, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    dx, dy, height = (float(v) for v in piece.displacement)
    if trim := net.metadata["tip_trim_mm"]:
        # Equal setbacks on a leaning piece need not produce a level rim.
        rim = piece.tip_rim(trim) - piece.centre
        dx, dy = rim[:, :2].mean(axis=0)
        height = float(rim[:, 2].max())
    depths = glue_depths(net).values()
    panel = net.material_faces["base"]
    opposite = net.metadata["base_anchor_side"]
    return SampleSnapshot(
        project_hash=artwork.project.geometry_hash(),
        net_fingerprint=fingerprint,
        net_algorithm_version=NET_ALGORITHM_VERSION,
        piece_id=piece.id,
        base_shape=artwork.project.base_shape,
        import_width_mm=metadata["drawing_width_mm"],
        import_height_mm=metadata["drawing_height_mm"],
        base_edge_mm=float(np.linalg.norm(panel[(opposite + 1) % len(panel)] - panel[opposite])),
        height_mm=height,
        dx_mm=dx,
        dy_mm=dy,
        lean_deg=math.degrees(math.atan2(math.hypot(dx, dy), height)),
        tab_min_depth_mm=min(depths),
        tab_max_depth_mm=max(depths),
        sheet_width_mm=sheet_width_mm,
        sheet_height_mm=sheet_height_mm,
        margin_mm=margin_mm,
    )

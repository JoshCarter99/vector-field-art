"""Bundled editable fields and fixed reliefs with one stored tip per grid position."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from math import sqrt

from vector_field_art.models import Project

DESIGN_FIELDS = (
    "name",
    "base_shape",
    "tips_mm",
    "fx",
    "fy",
    "fz",
    "horizontal_scale_mm",
    "height_scale_mm",
    "height_offset_mm",
)


@dataclass(frozen=True)
class FieldPreset:
    project: Project
    description: str
    keep_name_and_shape: bool = False
    physics: str = ""
    source: str = ""
    data_note: str = ""

    def apply(self, current: Project) -> Project:
        """Fixed maps load their grid and can opt into deliberate tip overhang."""
        fields = (
            tuple(field for field in DESIGN_FIELDS if field not in {"name", "base_shape"})
            if self.keep_name_and_shape
            else DESIGN_FIELDS
        )
        if self.project.tips_mm is not None:
            fields += ("board_width_mm", "board_height_mm", "columns", "margin_mm", "base_gap_mm")
            if self.project.allow_overhang:
                fields += ("allow_overhang",)
        updates = self.project.model_dump(include=set(fields))
        return Project.model_validate(current.model_dump() | updates)


def _relief_presets() -> tuple[FieldPreset, FieldPreset]:
    """Compose editable field expressions at their final physical scales."""
    # Express both axes in board-width units so dx/dy = tan(30°) in millimetres.
    # Expand the phase to keep the repeated terms within the expression budget.
    diagonal = f"5.05*x-{5.05 / sqrt(3)}*y/aspect+0.606"
    swell = f"0.29-0.71*cos({diagonal})"
    turn = f"x*(1.38-0.53*y)+0.09+0.85*sin({diagonal})"
    # Only the crests fan out. The signed trough offset follows the downward
    # tangent, so tapering the crest at an edge cannot turn a trough tip.
    crest = f"maximum(0,{swell})"
    trough_gain = 1.95
    # Limit the whole vector together near the left and bottom edges. The
    # coefficients project the available distance on a 50-inch-high board
    # onto the trough tangent, rounded down for a small edge allowance.
    edge = "minimum(7.7*aspect*(1+x),4.45*(1+y))"
    trough = f"maximum(-{edge},minimum(0,{swell}))"
    # An even function of x rounds the U and varies its curvature with y.
    # Horizontal lean follows height, while vertical lean turns between extrema.
    cascade = "5.75*(y+0.4-(2.70+0.68*y*(1-x*x))*(sqrt(x*x+0.1296)-0.36))"
    # Shorten both components together where the steeper arms crowd the tips.
    reach = "(0.83+0.17*exp(-14*x*x))"
    return (
        FieldPreset(
            Project(
                name="Diagonal Swell",
                fx=f"{crest}*sin({turn})*(1-x**6)+{trough}*{trough_gain / 2}",
                fy=f"{crest}*cos({turn})*(1-y**8)+{trough}*{trough_gain * sqrt(3) / 2}",
                fz=f"0.5-0.5*cos({diagonal})",
                horizontal_scale_mm=84,
                height_scale_mm=56,
                height_offset_mm=33,
            ),
            "Straight crests run 30° from vertical. The trough tips lean strongly "
            "down and left, easing back at the board edges.",
        ),
        FieldPreset(
            Project(
                name="Chevron Cascade",
                fx=f"((0.27+0.60*cos({cascade}))*(1-0.70*x*x)-0.20*x*x)*{reach}",
                fy=f"-(0.78-0.15*y)*sin({cascade})*(1-y**8)*(1-0.57*x*x)*{reach}",
                fz=f"0.5+0.5*cos({cascade})",
                horizontal_scale_mm=86,
                height_scale_mm=55,
                height_offset_mm=34,
            ),
            "Closely spaced, symmetric U-shaped waves change width down the board. Tips turn "
            "left in the troughs and right along the crests.",
        ),
    )


def _load_presets() -> dict[str, FieldPreset]:
    presets = {
        "Swirl": FieldPreset(
            Project(),
            "A simple rotating field with a gently varying height. Applies equations and default lean/height settings.",
            keep_name_and_shape=True,
        )
    }
    records = []
    for filename in ("design_presets.json", "physics_presets.json", "evolving_presets.json"):
        source = files("vector_field_art").joinpath(filename)
        records.extend(json.loads(source.read_text(encoding="utf-8")))
    for record in records:
        values = dict(record["project"])
        # Catalogue files retain their original geometry/check records. The app
        # starts at twice their X/Y lean and complete relief (including offset).
        for field in ("horizontal_scale_mm", "height_scale_mm", "height_offset_mm"):
            values[field] *= 2
        project = Project.model_validate(values)
        presets[project.name] = FieldPreset(
            project,
            record["description"],
            physics=record.get("physics", ""),
            source=record.get("source", ""),
        )
    for preset in _relief_presets():
        presets[preset.project.name] = preset
    fixed = files("vector_field_art").joinpath("fixed_presets.json")
    for record in json.loads(fixed.read_text(encoding="utf-8")):
        project = Project(
            name=record["name"],
            board_width_mm=889,
            board_height_mm=1397,
            columns=20,
            margin_mm=12.7,
            base_gap_mm=1,
            allow_overhang=record.get("allow_overhang", False),
            tips_mm=record["tips_mm"],
            fx="0",
            fy="0",
            fz="0",
            horizontal_scale_mm=1,
            height_scale_mm=1,
        )
        presets[project.name] = FieldPreset(
            project,
            record["description"],
            source=record.get("source", ""),
            data_note=record.get("data_note", ""),
        )
    return presets


FIELD_PRESETS = _load_presets()

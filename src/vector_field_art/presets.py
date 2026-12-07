"""Bundled starting designs, independent of the example/export directories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files

from vector_field_art.models import Project

DESIGN_FIELDS = (
    "name",
    "base_shape",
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

    def apply(self, current: Project) -> Project:
        """Keep the user's board, grid spacing and fabrication settings."""
        fields = (
            tuple(field for field in DESIGN_FIELDS if field not in {"name", "base_shape"})
            if self.keep_name_and_shape
            else DESIGN_FIELDS
        )
        updates = self.project.model_dump(include=set(fields))
        return Project.model_validate(current.model_dump() | updates)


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
    return presets


FIELD_PRESETS = _load_presets()

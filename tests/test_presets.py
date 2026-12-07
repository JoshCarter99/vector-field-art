"""Keep bundled field designs faithful to the saved catalogue projects."""

from pathlib import Path

import numpy as np
import pytest

from vector_field_art.fields import evaluate_expression
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.presets import FIELD_PRESETS

SAVED_DESIGNS = [
    p
    for p in sorted((Path(__file__).parents[1] / "examples" / "design_library").glob("*.json"))
    if p.stem in {"01-orbit", "05-eddy-garden", "08-woven-currents"}
]


@pytest.mark.parametrize("path", SAVED_DESIGNS, ids=lambda path: path.stem)
def test_preset_matches_saved_design_and_keeps_user_setup(path):
    saved = Project.model_validate_json(path.read_text(encoding="utf-8"))
    saved = saved.model_copy(
        update={
            field: 2 * getattr(saved, field)
            for field in ("horizontal_scale_mm", "height_scale_mm", "height_offset_mm")
        }
    )
    current = Project(
        name="My board",
        display_units="mm",
        board_width_mm=610,
        board_height_mm=914,
        columns=7,
        margin_mm=20,
        base_gap_mm=3,
        tab_sizing="manual",
        tab_width_mm=9,
        min_tab_width_mm=4,
        tab_edge_clearance_mm=3,
        clearance_mm=1.5,
        allow_overhang=True,
    )
    applied = FIELD_PRESETS[saved.name].apply(current)
    design_fields = {
        "name",
        "base_shape",
        "fx",
        "fy",
        "fz",
        "horizontal_scale_mm",
        "height_scale_mm",
        "height_offset_mm",
    }
    assert applied.model_dump(include=design_fields) == saved.model_dump(include=design_fields)
    assert applied.model_dump(exclude=design_fields) == current.model_dump(exclude=design_fields)
    assert build_artwork(applied).pyramids


def test_swirl_applies_doubled_defaults_and_preserves_name_and_shape():
    current = Project(name="Custom square", base_shape="square", fx="1", height_offset_mm=20)
    applied = FIELD_PRESETS["Swirl"].apply(current)
    assert (applied.fx, applied.fy, applied.fz) == ("-y", "x", "0.7 + 0.3*cos(pi*x)*cos(pi*y)")
    assert (applied.horizontal_scale_mm, applied.height_scale_mm, applied.height_offset_mm) == (
        40,
        100,
        0,
    )
    assert applied.name == current.name
    assert applied.base_shape == current.base_shape
    assert FIELD_PRESETS["Swirl"].apply(applied) == applied


@pytest.mark.parametrize("name", list(FIELD_PRESETS))
def test_all_presets_build_and_reapply_without_compounding(name):
    preset = FIELD_PRESETS[name]
    project = preset.apply(Project())
    artwork = build_artwork(project)
    assert len(artwork.pyramids) == 697
    assert preset.apply(project) == project


@pytest.mark.parametrize(
    "name, multiplier",
    [
        ("Quantum Probability", 1),
        ("Resonant Membrane", 4),
        ("Crossing Seas", 4),
        ("Electric Dipole", -1 / 0.12),
    ],
)
def test_physical_gradient_mappings(name, multiplier):
    project = FIELD_PRESETS[name].project
    x, y = np.array([-0.73, 0.12, 0.51]), np.array([0.21, -0.35, 0.69])
    step = 1e-6
    dx = (
        evaluate_expression(project.fz, x + step, y) - evaluate_expression(project.fz, x - step, y)
    ) / (2 * step)
    dy = (
        evaluate_expression(project.fz, x, y + step) - evaluate_expression(project.fz, x, y - step)
    ) / (2 * step)
    np.testing.assert_allclose(evaluate_expression(project.fx, x, y), multiplier * dx, atol=1e-6)
    np.testing.assert_allclose(evaluate_expression(project.fy, x, y), multiplier * dy, atol=1e-6)


def test_double_slit_central_bright_fringe_and_quantum_boundary_nodes():
    y = np.linspace(-1, 1, 33)
    fringe = FIELD_PRESETS["Double Slit"].project.fz
    np.testing.assert_allclose(evaluate_expression(fringe, np.zeros_like(y), y), 1)
    np.testing.assert_allclose(
        evaluate_expression(fringe, y, y), evaluate_expression(fringe, -y, y)
    )
    density = FIELD_PRESETS["Quantum Probability"].project.fz
    np.testing.assert_allclose(evaluate_expression(density, np.ones_like(y), y), 0, atol=1e-28)


def test_wavefront_variant_uses_superposition_for_height_and_lean():
    project = FIELD_PRESETS["Double Slit - Wavefronts"].project
    x, y = np.array([-0.7, -0.2, 0.3, 0.8]), np.array([0.2, -0.5, 0.65, -0.3])
    k = 5 * np.pi

    def amplitude(x, y):
        return np.cos(k * np.sqrt((x + 0.42) ** 2 + y * y + 0.025)) + np.cos(
            k * np.sqrt((x - 0.42) ** 2 + y * y + 0.025) + 0.7
        )

    h = 1e-6
    np.testing.assert_allclose(evaluate_expression(project.fz, x, y), amplitude(x, y) ** 2 / 4)
    np.testing.assert_allclose(
        evaluate_expression(project.fx, x, y),
        (amplitude(x + h, y) - amplitude(x - h, y)) / (2 * h * k),
        atol=1e-8,
    )
    np.testing.assert_allclose(
        evaluate_expression(project.fy, x, y),
        (amplitude(x, y + h) - amplitude(x, y - h)) / (2 * h * k),
        atol=1e-8,
    )

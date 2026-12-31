"""Keep bundled field designs faithful to the saved catalogue projects."""

from pathlib import Path

import numpy as np
import pytest

from vector_field_art.collision import validate_artwork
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


def test_crosscurrent_saddle_converges_horizontally_and_opens_vertically():
    from vector_field_art.grid import generate_grid

    project = FIELD_PRESETS["Crosscurrent"].project
    centres = generate_grid(project).centres[:, :2]
    tips = np.asarray(project.tips_mm)

    def nearest(x, y):
        return tips[np.argmin(np.linalg.norm(centres - [x, y], axis=1))]

    # Probe the saddle and its four arms in board coordinates, measured from the bottom left.
    middle = nearest(627, 436)
    left, right = nearest(547, 436), nearest(707, 436)
    below, above = nearest(627, 356), nearest(627, 516)
    assert left[0] > 0 > right[0]
    assert above[1] > 0 > below[1]
    assert min(left[2], right[2]) > middle[2] > max(above[2], below[2])


@pytest.mark.parametrize("name", list(FIELD_PRESETS))
def test_all_presets_build_and_reapply_without_compounding(name):
    preset = FIELD_PRESETS[name]
    project = preset.apply(Project())
    artwork = build_artwork(project)
    assert len(artwork.pyramids) == (702 if project.tips_mm is not None else 697)
    assert preset.apply(project) == project


@pytest.mark.parametrize(
    "name", [name for name, preset in FIELD_PRESETS.items() if preset.project.tips_mm is not None]
)
def test_fixed_design_uses_stored_tips_and_its_own_grid(name):
    current = Project(columns=8, base_shape="square", margin_mm=5, base_gap_mm=3, tip_trim_mm=0.6)
    project = FIELD_PRESETS[name].apply(current)
    assert (project.board_width_mm, project.board_height_mm, project.columns) == (889, 1397, 20)
    assert (project.base_shape, project.margin_mm, project.base_gap_mm) == ("hexagon", 12.7, 1)
    assert project.tip_trim_mm == 0.6
    assert project.tips_mm and len(project.tips_mm) == 702
    saved = Project.model_validate_json(project.model_dump_json())
    artwork = build_artwork(saved)
    np.testing.assert_allclose([p.displacement for p in artwork.pyramids], project.tips_mm)
    edges = ("left", "right", "top", "bottom")
    overhang = [artwork.metrics[f"overhang_{edge}_mm"] for edge in edges]
    preset = FIELD_PRESETS[name]
    if preset.data_note:
        assert preset.source.startswith("https://") and "North is up" in preset.data_note
    if name in {
        "Umbra",
        "High Vault",
        "Selvedge",
        "Rift",
        "Firewheel",
        "October Gale",
        "Twin Systems",
        "Pacific Arc",
        "Gulf Stream",
        "Breach",
        "Folded Earth",
    }:
        assert project.allow_overhang
        assert 0 < max(overhang) < 2 * 25.4  # Two extra inches on each edge of a centred board.
    else:
        assert not project.allow_overhang
        assert max(overhang) == 0
    report = validate_artwork(artwork, project.clearance_mm, max_seconds=60)
    assert report.completed and not report.issues
    with pytest.raises(ValueError, match="grid positions"):
        build_artwork(saved.model_copy(update={"tips_mm": project.tips_mm[:-1]}))
    assert FIELD_PRESETS["Swirl"].apply(saved).tips_mm is None


@pytest.mark.parametrize("name, minimum", [("Diagonal Swell", 33), ("Chevron Cascade", 34)])
def test_relief_presets_keep_their_height_range_and_clear_the_default_board(name, minimum):
    project = FIELD_PRESETS[name].apply(Project())
    artwork = build_artwork(project)
    dx, dy, height = np.array([p.displacement for p in artwork.pyramids]).T
    assert height.min() == pytest.approx(minimum, abs=0.1)
    assert height.max() == pytest.approx(89, abs=0.1)
    assert dx.min() < -25 and dx.max() > 50
    assert np.hypot(dx, dy).max() > 75
    assert artwork.metrics["max_lean_deg"] > 40
    for edge in ("left", "right", "bottom", "top"):
        assert artwork.metrics[f"overhang_{edge}_mm"] == 0
    report = validate_artwork(artwork, project.clearance_mm, max_seconds=60)
    assert report.completed and not report.issues


@pytest.mark.parametrize("width, columns", [(889, 21), (1270, 29)])
def test_diagonal_swell_has_straight_30_degree_ridges_and_one_trough(width, columns):
    project = FIELD_PRESETS["Diagonal Swell"].apply(Project(board_width_mm=width, columns=columns))
    artwork = build_artwork(project)
    # Project each base along a physical 30° line onto the horizontal midline.
    x, y = artwork.grid.centres[:, :2].T
    midline = 2 * (x - (y - project.board_height_mm / 2) / np.sqrt(3)) / width - 1
    expected = evaluate_expression(project.fz, midline, np.zeros_like(y))
    np.testing.assert_allclose([p.raw_vector[2] for p in artwork.pyramids], expected, atol=1e-12)

    samples = np.linspace(-1, 1, 501)
    heights = evaluate_expression(project.fz, samples, np.zeros_like(samples))
    turns = np.diff(np.sign(np.diff(heights)))
    assert list(turns[turns != 0]) == [-2, 2, -2]

    dx, dy, dz = np.array([p.displacement for p in artwork.pyramids]).T
    trough = dz < 49
    assert trough.any() and np.all(dy[trough] < 0)
    assert np.hypot(dx[trough], dy[trough]).max() == pytest.approx(68.8, abs=0.25)
    assert (x + dx).min() > 0
    assert (y + dy).min() > 0
    np.testing.assert_allclose(dx[trough] * np.sqrt(3), dy[trough], atol=1e-10)


def test_cascade_crest_spacing_and_width():
    project = FIELD_PRESETS["Chevron Cascade"].project
    axis = np.linspace(-1, 1, 2001)
    centre = np.zeros_like(axis)
    profile = evaluate_expression(project.fz, centre, axis)
    crests = axis[1:-1][np.diff(np.sign(np.diff(profile))) < 0]
    # Compare the spacing and opening as fractions of the full board dimensions.
    assert len(crests) == 2
    assert (crests[1] - crests[0]) / 2 == pytest.approx(0.546, abs=0.002)
    across = evaluate_expression(project.fz, axis, centre)
    arms = axis[1:-1][np.diff(np.sign(np.diff(across))) < 0]
    assert arms[arms > 0].min() == pytest.approx(0.36, abs=0.005)


def test_cascade_is_symmetric_and_turns_left_in_troughs_and_right_at_crests():
    project = FIELD_PRESETS["Chevron Cascade"].project
    x, y = np.meshgrid(np.linspace(0, 0.95, 31), np.linspace(-1, 1, 101))
    for expr in (project.fx, project.fy, project.fz):
        np.testing.assert_allclose(
            evaluate_expression(expr, x, y), evaluate_expression(expr, -x, y)
        )
    height = evaluate_expression(project.fz, x, y)
    dx = evaluate_expression(project.fx, x, y)
    assert np.all(dx[height < 0.02] < 0)
    assert np.all(dx[height > 0.98] > 0)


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

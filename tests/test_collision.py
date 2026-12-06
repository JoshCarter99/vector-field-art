"""Geometric fixtures and an independent half-space intersection oracle."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog

from vector_field_art.collision import _check_pair, _prepare, validate_artwork
from vector_field_art.models import Pyramid


def pyramid(piece_id="a", centre=(0.0, 0.0, 0.0), radius=1.0, height=2.0, lean=(0.0, 0.0)):
    centre = np.asarray(centre, dtype=float)
    angles = np.pi / 6 + np.arange(6) * np.pi / 3
    base = centre + np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(6)))
    apex = centre + np.array([*lean, height])
    return Pyramid(
        id=piece_id,
        row=0,
        column=0,
        centre=centre,
        vertices=np.vstack((base, apex)),
        raw_vector=apex - centre,
    )


def square_pyramid(piece_id="a", centre=(0.0, 0.0, 0.0), radius=1.0, height=2.0, lean=(0.0, 0.0)):
    """Use radius as the square half-width for easy analytical contact fixtures."""
    centre = np.asarray(centre, dtype=float)
    base = centre + radius * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    apex = centre + np.array([*lean, height])
    return Pyramid(
        id=piece_id,
        row=0,
        column=0,
        centre=centre,
        vertices=np.vstack((base, apex)),
        raw_vector=apex - centre,
    )


def report(*pyramids, clearance=0.5):
    return validate_artwork(SimpleNamespace(pyramids=list(pyramids)), clearance)


def lp_interior_margin(a, b):
    """Largest inscribed-ball radius in the intersection of both half-spaces.

    This formulates intersection without SAT axes or projection intervals.
    Negative optimum means separation; a positive optimum means interior
    overlap. All coordinates and the radius are unrestricted, deliberately
    overriding scipy.linprog's nonnegative default variable bounds.
    """
    coefficients, bounds = [], []
    for shape in (a, b):
        centre = shape.vertices.mean(axis=0)
        for face in shape.faces:
            p, q, r = shape.vertices[list(face[:3])]
            normal = np.cross(q - p, r - p)
            normal /= np.linalg.norm(normal)
            if np.dot(normal, centre - p) > 0:
                normal = -normal
            coefficients.append([*normal, 1.0])
            bounds.append(np.dot(normal, p))
    result = linprog(
        [0, 0, 0, -1],
        A_ub=coefficients,
        b_ub=bounds,
        bounds=[(None, None)] * 4,
        method="highs",
    )
    assert result.success, result.message
    return result.x[3]


def test_empty_and_single_artwork_pass():
    assert report().passed
    assert report(pyramid()).checked_pairs == 0
    assert report(pyramid()).passed


@pytest.mark.parametrize("factory", [pyramid, square_pyramid])
def test_pair_budget_returns_incomplete_without_certifying(factory):
    artwork = SimpleNamespace(pyramids=[factory(str(i)) for i in range(4)])
    result = validate_artwork(artwork, max_candidate_pairs=1)
    assert result.checked_pairs == 1
    assert not result.completed
    assert not result.passed
    assert "1-pair" in result.incomplete_reason


def test_time_budget_cannot_pass_even_with_no_issues(monkeypatch):
    ticks = iter([0.0, 1.0])
    monkeypatch.setattr("vector_field_art.collision.perf_counter", lambda: next(ticks))
    result = validate_artwork(SimpleNamespace(pyramids=[pyramid()]), max_seconds=0.1)
    assert result.issues == ()
    assert not result.completed and not result.passed
    assert "second" in result.incomplete_reason


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_candidate_pairs": 0},
        {"max_candidate_pairs": 1.2},
        {"max_seconds": float("nan")},
        {"max_seconds": 0},
    ],
)
def test_invalid_workload_budgets_fail(kwargs):
    with pytest.raises(ValueError):
        validate_artwork(SimpleNamespace(pyramids=[]), **kwargs)


def test_clear_parallel_pyramids_and_broad_phase_skip():
    result = report(pyramid(), pyramid("b", centre=(10, 0, 0)))
    assert result.passed
    assert result.checked_pairs == 0


def test_actual_overlap_and_containment():
    outer = pyramid(radius=3, height=5)
    contained = pyramid("contained", radius=0.5, height=1)
    crossing = pyramid("crossing", centre=(0.8, 0, 0))
    for other in (contained, crossing):
        result = report(outer, other)
        assert result.overlap_count == 1
        assert not result.passed
        assert lp_interior_margin(outer, other) > 1e-6


def test_shared_base_edge_is_contact_and_not_silently_exempted():
    a = pyramid()
    b = pyramid("b", centre=(np.sqrt(3), 0, 0))
    result = report(a, b, clearance=0)
    assert result.contact_count == 1
    assert result.overlap_count == 0
    assert not result.passed
    assert abs(lp_interior_margin(a, b)) < 1e-7


def test_tip_contact():
    a = pyramid(centre=(-3, 0, 0), lean=(3, 0))
    b = pyramid("b", centre=(3, 0, 0), lean=(-3, 0))
    result = report(a, b)
    assert result.contact_count == 1
    assert result.overlap_count == 0


def test_nonadjacent_base_collision_uses_apex_in_bounds():
    a = pyramid(centre=(-10, 0, 0), lean=(20, 0), height=1)
    b = pyramid("far_cell", centre=(9, 0, 0), height=4)
    result = report(a, b)
    assert result.checked_pairs == 1
    assert result.overlap_count == 1
    assert lp_interior_margin(a, b) > 1e-6


def test_projected_overlap_can_be_separated_in_three_dimensions():
    a = pyramid(lean=(4, 0), height=10)
    b = pyramid("b", centre=(4, 0, 0), height=1)
    result = report(a, b, clearance=0)
    assert result.checked_pairs == 1
    assert result.passed
    assert lp_interior_margin(a, b) < -1e-6


def test_separation_below_requested_clearance_is_not_called_a_collision():
    a = pyramid()
    b = pyramid("b", centre=(np.sqrt(3) + 0.2, 0, 0))
    result = report(a, b, clearance=0.5)
    assert result.clearance_unconfirmed_count == 1
    assert result.overlap_count == result.contact_count == 0
    assert 0 < result.issues[0].separation_lower_bound_mm <= 0.2 + 1e-12
    assert not result.passed
    assert report(a, b, clearance=0.1).passed
    assert lp_interior_margin(a, b) < 0


def test_distance_at_threshold_is_conservatively_unconfirmed():
    a = pyramid()
    b = pyramid("b", centre=(np.sqrt(3) + 0.5, 0, 0))
    result = report(a, b, clearance=0.5)
    assert result.clearance_unconfirmed_count == 1


@pytest.mark.parametrize("gap", [1e-9, -1e-9])
def test_near_contact_within_numerical_tolerance_is_unresolved(gap):
    result = report(pyramid(), pyramid("b", centre=(np.sqrt(3) + gap, 0, 0)))
    assert result.unresolved_count == 1
    assert not result.passed


@pytest.mark.parametrize("clearance", [-1, float("nan"), float("inf")])
def test_invalid_clearance_is_rejected(clearance):
    with pytest.raises(ValueError, match="Clearance"):
        report(pyramid(), clearance=clearance)


def test_invalid_shape_cannot_pass_as_a_lone_piece():
    result = report(pyramid(height=0))
    assert result.unresolved_count == 1
    assert not result.passed
    assert result.issues[0].piece_a_id == result.issues[0].piece_b_id == "a"


def test_nonfinite_vertices_are_unresolved():
    a = pyramid()
    a.vertices[6, 0] = float("nan")
    assert report(a).unresolved_count == 1


def test_square_solids_separate_with_the_requested_clearance():
    result = report(square_pyramid(), square_pyramid("b", centre=(3, 0, 0)))
    assert result.passed and result.completed
    assert result.checked_pairs == 0


@pytest.mark.parametrize("centre", [(2, 0, 0), (2, 2, 0)])
def test_square_base_edge_and_corner_contacts(centre):
    a, b = square_pyramid(), square_pyramid("b", centre=centre)
    result = report(a, b, clearance=0)
    assert result.contact_count == 1
    assert result.overlap_count == 0 and not result.passed
    assert abs(lp_interior_margin(a, b)) < 1e-7


@pytest.mark.parametrize(
    "other",
    [square_pyramid("inside", radius=0.5, height=1), square_pyramid("crossing", centre=(2, 1, 0))],
)
def test_square_overlap_and_containment(other):
    outer = square_pyramid(radius=3, height=5)
    result = report(outer, other)
    assert result.overlap_count == 1 and not result.passed
    assert lp_interior_margin(outer, other) > 1e-6


def test_square_separation_is_not_mislabeled_as_overlap_when_clearance_is_unconfirmed():
    a = square_pyramid()
    b = square_pyramid("b", centre=(2.2, 0, 0))
    result = report(a, b, clearance=0.5)
    assert result.clearance_unconfirmed_count == 1
    assert result.overlap_count == result.contact_count == 0
    assert 0 < result.issues[0].separation_lower_bound_mm <= 0.2 + 1e-12
    assert report(a, b, clearance=0.1).passed


def test_square_long_lean_intersects_a_nonadjacent_base_cell():
    a = square_pyramid(centre=(-10, 0, 0), lean=(20, 0), height=1)
    b = square_pyramid("far_cell", centre=(9, 0, 0), height=4)
    result = report(a, b)
    assert result.checked_pairs == 1
    assert result.overlap_count == 1
    assert lp_interior_margin(a, b) > 1e-6


def test_square_projected_overlap_does_not_imply_a_solid_intersection():
    a = square_pyramid(lean=(4, 0), height=10)
    b = square_pyramid("b", centre=(4, 0, 0), height=1)
    result = report(a, b, clearance=0)
    assert result.checked_pairs == 1 and result.passed
    assert lp_interior_margin(a, b) < -1e-6


@pytest.mark.parametrize("shape", [(4, 3), (6, 3), (8, 3), (5, 2), (15,)])
def test_unsupported_vertex_counts_and_dimensions_are_unresolved(shape):
    invalid = replace(square_pyramid(), vertices=np.zeros(shape))
    result = report(invalid)
    assert result.unresolved_count == 1 and not result.passed
    assert "four or six" in result.issues[0].message


@pytest.mark.parametrize("kind", ["flat", "nonplanar", "duplicate", "concave", "bowtie", "nan"])
def test_invalid_square_geometry_cannot_pass(kind):
    invalid = square_pyramid()
    vertices = invalid.vertices
    if kind == "flat":
        vertices[-1, 2] = 0
    elif kind == "nonplanar":
        vertices[0, 2] = 0.1
    elif kind == "duplicate":
        vertices[1] = vertices[0]
    elif kind == "concave":
        vertices[1] = [0, 0.5, 0]
    elif kind == "bowtie":
        vertices[:4] = vertices[[0, 2, 1, 3]]
    elif kind == "nan":
        vertices[-1, 0] = np.nan
    result = report(invalid)
    assert result.unresolved_count == 1 and not result.passed


@pytest.mark.parametrize("other_factory", [square_pyramid, pyramid])
def test_square_and_mixed_solids_agree_with_independent_lp(other_factory):
    rng = np.random.default_rng(4106)
    for index in range(60):
        a = square_pyramid(
            centre=(*rng.uniform(-4, 4, 2), -2),
            radius=rng.uniform(0.5, 3),
            height=rng.uniform(0.5, 6),
            lean=rng.uniform(-5, 5, 2),
        )
        b = other_factory(
            "b",
            centre=(*rng.uniform(-4, 4, 2), -2),
            radius=rng.uniform(0.5, 3),
            height=rng.uniform(0.5, 6),
            lean=rng.uniform(-5, 5, 2),
        )
        margin = lp_interior_margin(a, b)
        result = report(a, b, clearance=0)
        if abs(margin) > 1e-6:
            assert bool(result.overlap_count) == (margin > 0), (index, margin, result)
            assert result.unresolved_count == 0


def test_sat_agrees_with_independent_lp_for_random_oblique_solids():
    rng = np.random.default_rng(1729)
    for index in range(100):
        a = pyramid(
            centre=(*rng.uniform(-8, 8, 2), -2),
            radius=rng.uniform(0.5, 3),
            height=rng.uniform(0.5, 6),
            lean=rng.uniform(-5, 5, 2),
        )
        b = pyramid(
            "b",
            centre=(*rng.uniform(-8, 8, 2), -2),
            radius=rng.uniform(0.5, 3),
            height=rng.uniform(0.5, 6),
            lean=rng.uniform(-5, 5, 2),
        )
        margin = lp_interior_margin(a, b)
        result = report(a, b, clearance=0)
        if abs(margin) > 1e-6:
            assert bool(result.overlap_count) == (margin > 0), (index, margin, result)
            assert result.unresolved_count == 0


def test_broad_phase_matches_exhaustive_pair_reports():
    rng = np.random.default_rng(42)
    pieces = [
        (square_pyramid if i % 2 else pyramid)(
            str(i),
            centre=(*rng.uniform(-12, 12, 2), 0),
            lean=rng.uniform(-10, 10, 2),
            height=rng.uniform(1, 5),
        )
        for i in range(24)
    ]
    exhaustive = set()
    for i, a in enumerate(pieces):
        for b in pieces[i + 1 :]:
            # Bypass the broad phase in the exhaustive reference, otherwise
            # an omitted pair could disappear from both sides of the check.
            issue = _check_pair(_prepare(a), _prepare(b), 0.5)
            if issue is not None:
                exhaustive.add((frozenset([issue.piece_a_id, issue.piece_b_id]), issue.status))
    indexed = {
        (frozenset([issue.piece_a_id, issue.piece_b_id]), issue.status)
        for issue in report(*pieces).issues
    }
    assert indexed <= exhaustive
    by_id = {piece.id: piece for piece in pieces}
    for pair, status in exhaustive - indexed:
        # The Euclidean distance between AABBs can be a stronger lower bound
        # than the largest individual SAT projection gap. Such a pair may be
        # safely excluded, but an overlap/contact/unresolved pair may not.
        assert status == "clearance_unconfirmed"
        a, b = (by_id[piece_id].vertices for piece_id in pair)
        gaps = np.maximum(
            0, np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0))
        )
        assert np.linalg.norm(gaps) > 0.5


@pytest.mark.parametrize("factory", [pyramid, square_pyramid])
def test_pair_order_and_rigid_transform_preserve_overlap_classification(factory):
    a = factory(lean=(2, 1))
    b = factory("b", centre=(1, 0.5, 0), lean=(-1, -0.5))
    assert report(a, b).overlap_count == report(b, a).overlap_count == 1
    angle = 0.47
    rotation = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    translation = np.array([-1000, 2000, -40])
    transformed = [
        Pyramid(
            id=p.id,
            row=p.row,
            column=p.column,
            centre=p.centre @ rotation.T + translation,
            vertices=p.vertices @ rotation.T + translation,
            raw_vector=p.raw_vector @ rotation.T,
        )
        for p in (a, b)
    ]
    assert report(*transformed).overlap_count == 1

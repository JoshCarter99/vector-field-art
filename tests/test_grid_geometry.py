import json
import math
from collections import Counter

import numpy as np
import pytest

from vector_field_art.geometry import build_artwork, piece_records
from vector_field_art.grid import generate_grid
from vector_field_art.models import Project


def test_default_is_editable_portrait_in_physical_units():
    project = Project()
    assert project.board_width_mm == 35 * 25.4
    assert project.board_height_mm == 50 * 25.4
    assert project.display_units == "inches"
    alternate = Project(board_width_mm=500, board_height_mm=700, display_units="mm")
    assert generate_grid(alternate).radius_mm != generate_grid(project).radius_mm


@pytest.mark.parametrize(
    "width,height,columns,gap",
    [
        (889, 1270, 21, 1),
        (100, 140, 3, 0),
        (300, 200, 10, 2),
        (80, 60, 2, 0.5),
    ],
)
def test_regular_grid_spacing_full_cells_and_row_counts(width, height, columns, gap):
    project = Project(
        board_width_mm=width, board_height_mm=height, columns=columns, margin_mm=3, base_gap_mm=gap
    )
    grid = generate_grid(project)
    r = grid.radius_mm
    angles = np.deg2rad(30 + 60 * np.arange(6))
    offsets = r * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
    vertices = grid.centres[:, None, :] + offsets
    assert vertices[:, :, 0].min() >= project.margin_mm - 1e-8
    assert vertices[:, :, 0].max() <= width - project.margin_mm + 1e-8
    assert vertices[:, :, 1].min() >= project.margin_mm - 1e-8
    assert vertices[:, :, 1].max() <= height - project.margin_mm + 1e-8
    assert grid.row_spacing_mm == pytest.approx(math.sqrt(3) * grid.pitch_mm / 2)
    assert grid.pitch_mm - math.sqrt(3) * r == pytest.approx(gap)
    for row in range(grid.row_count):
        centres = grid.centres[grid.row_indices == row]
        assert len(centres) == columns - row % 2
        np.testing.assert_allclose(np.diff(centres[:, 0]), grid.pitch_mm)
    if grid.row_count > 1:
        second_row_first = grid.centres[np.flatnonzero(grid.row_indices == 1)[0]]
        assert np.linalg.norm(second_row_first - grid.centres[0]) == pytest.approx(grid.pitch_mm)
    assert len(set(grid.ids)) == len(grid.centres)
    assert grid.ids[0] == "R001-C001"
    assert (vertices[:, :, 1].max() + vertices[:, :, 1].min()) / 2 == pytest.approx(height / 2)


@pytest.mark.parametrize("base_shape", ["hexagon", "square"])
def test_rejects_too_short_too_dense_and_numerically_tiny_layouts(base_shape):
    with pytest.raises(ValueError, match="too short"):
        generate_grid(
            Project(
                base_shape=base_shape,
                board_width_mm=500,
                board_height_mm=30,
                margin_mm=0,
                columns=2,
            )
        )
    with pytest.raises(ValueError, match="5,000"):
        generate_grid(
            Project(
                base_shape=base_shape,
                board_width_mm=500,
                board_height_mm=10000,
                margin_mm=0,
                columns=150,
                base_gap_mm=0,
            )
        )
    with pytest.raises(ValueError, match="radius"):
        generate_grid(
            Project(
                base_shape=base_shape,
                board_width_mm=1,
                board_height_mm=1,
                margin_mm=0,
                columns=20,
                base_gap_mm=0,
            )
        )


def test_old_saved_project_defaults_to_hexagon_and_shapes_are_explicitly_limited():
    legacy_values = Project().model_dump()
    legacy_values.pop("base_shape")
    loaded = Project.model_validate_json(json.dumps(legacy_values))
    assert loaded.schema_version == 1
    assert loaded.base_shape == "hexagon"
    assert loaded.base_side_count == 6
    np.testing.assert_array_equal(generate_grid(loaded).centres, generate_grid(Project()).centres)
    assert len(generate_grid(loaded).ids) == 697
    square = Project(base_shape="square")
    assert square.base_side_count == 4
    assert square.geometry_hash() != loaded.geometry_hash()
    assert Project.model_validate_json(square.model_dump_json()).base_shape == "square"
    with pytest.raises(ValueError):
        Project(base_shape="triangle")


@pytest.mark.parametrize("gap", [0, 2])
def test_square_lattice_has_aligned_rows_exact_base_gap_and_complete_bases(gap):
    project = Project(
        base_shape="square",
        board_width_mm=104,
        board_height_mm=146,
        columns=3,
        margin_mm=5,
        base_gap_mm=gap,
    )
    grid = generate_grid(project)
    side = (94 - 2 * gap) / 3
    pitch = side + gap
    assert grid.radius_mm == pytest.approx(side / math.sqrt(2))
    assert grid.pitch_mm == pytest.approx(pitch)
    assert grid.row_spacing_mm == pytest.approx(pitch)
    assert grid.row_count == 4
    assert len(grid.ids) == 12
    first_row = grid.centres[:3]
    for row in range(grid.row_count):
        centres = grid.centres[grid.row_indices == row]
        assert len(centres) == 3
        np.testing.assert_allclose(centres[:, 0], first_row[:, 0])
        np.testing.assert_allclose(centres[:, 1], first_row[:, 1] + row * pitch)
        np.testing.assert_allclose(np.diff(centres[:, 0]) - side, gap, atol=1e-9)
    assert grid.centres[:, 0].min() - side / 2 == pytest.approx(5)
    assert grid.centres[:, 0].max() + side / 2 == pytest.approx(99)
    bottom, top = grid.centres[:, 1].min() - side / 2, grid.centres[:, 1].max() + side / 2
    assert bottom >= 5
    assert top <= 141
    assert (bottom + top) / 2 == pytest.approx(73)
    assert top - bottom + pitch > 136  # An additional complete row cannot fit.
    assert grid.ids[-1] == "R004-C003"


def test_square_grid_allows_exactly_one_complete_row():
    grid = generate_grid(
        Project(
            base_shape="square",
            board_width_mm=64,
            board_height_mm=30,
            columns=2,
            margin_mm=0,
            base_gap_mm=4,
        )
    )
    assert grid.row_count == 1
    np.testing.assert_allclose(grid.centres, [[15, 15, 0], [49, 15, 0]])


@pytest.mark.parametrize("base_shape", ["hexagon", "square"])
def test_pyramid_topology_has_closed_outward_faces_and_no_fake_base_edges(base_shape):
    artwork = build_artwork(
        Project(
            base_shape=base_shape,
            columns=3,
            board_width_mm=104,
            board_height_mm=146,
            margin_mm=5,
            fx="3",
            fy="-2",
        )
    )
    pyramid = artwork.pyramids[0]
    n = artwork.project.base_side_count
    assert pyramid.base_side_count == pyramid.apex_index == n
    assert pyramid.vertices.shape == (n + 1, 3)
    assert pyramid.base_vertices.shape == (n, 3)
    np.testing.assert_array_equal(pyramid.apex, pyramid.vertices[-1])
    np.testing.assert_allclose(pyramid.displacement, pyramid.apex - pyramid.centre)
    assert len(pyramid.faces) == n + 1
    assert len(pyramid.triangles) == 2 * n - 2
    assert len(pyramid.edges) == 2 * n
    face_edges = Counter()
    for face in pyramid.faces:
        face_points = pyramid.vertices[np.asarray(face)]
        normal = np.cross(face_points[1] - face_points[0], face_points[2] - face_points[0])
        assert np.max((pyramid.vertices - face_points[0]) @ normal) < 1e-7
        face_edges.update(
            tuple(sorted((face[i], face[(i + 1) % len(face)]))) for i in range(len(face))
        )
    assert set(face_edges.values()) == {2}
    assert set(face_edges) == {tuple(sorted(edge)) for edge in pyramid.edges}
    triangle_edges = Counter(
        (face[i], face[(i + 1) % 3]) for face in pyramid.triangles for i in range(3)
    )
    assert all(
        count == 1 and triangle_edges[(b, a)] == 1 for (a, b), count in triangle_edges.items()
    )


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (80.0, -100.0)])
def test_square_geometry_matches_analytical_area_and_volume_upright_and_leaning(dx, dy):
    artwork = build_artwork(
        Project(
            base_shape="square",
            board_width_mm=104,
            board_height_mm=146,
            columns=3,
            margin_mm=5,
            base_gap_mm=2,
            fx=str(dx),
            fy=str(dy),
            fz="1",
            horizontal_scale_mm=1,
            height_scale_mm=40,
        )
    )
    side, height = 30, 40
    base_area = side**2
    volume = base_area * height / 3
    surface_area = base_area + side / 2 * sum(
        math.hypot(height, offset + sign * side / 2) for offset in (dx, dy) for sign in (-1, 1)
    )
    assert artwork.metrics["base_shape"] == "square"
    assert artwork.metrics["base_side_count"] == 4
    assert artwork.metrics["base_flat_width_mm"] == pytest.approx(side)
    assert artwork.metrics["base_area_mm2"] == pytest.approx(base_area)
    assert artwork.metrics["volume_mm3"] == pytest.approx(12 * volume)
    assert artwork.metrics["total_surface_area_mm2"] == pytest.approx(12 * surface_area)
    for pyramid in artwork.pyramids:
        assert np.ptp(pyramid.base_vertices[:, 0]) == pytest.approx(side)
        assert np.ptp(pyramid.base_vertices[:, 1]) == pytest.approx(side)
        np.testing.assert_allclose(pyramid.base_vertices[:, 2], 0)
        np.testing.assert_allclose(pyramid.displacement, [dx, dy, height])
        triangles = pyramid.vertices[np.asarray(pyramid.triangles)]
        mesh_volume = (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6
        )
        assert mesh_volume == pytest.approx(volume)
    records = piece_records(artwork)
    for record in records:
        assert record["base_shape"] == "square"
        assert record["base_side_count"] == 4
        assert record["base_area_mm2"] == pytest.approx(base_area)
        assert record["volume_mm3"] == pytest.approx(volume)
        assert record["surface_area_mm2"] == pytest.approx(surface_area)
    json.dumps({"metrics": artwork.metrics, "pieces": records}, allow_nan=False)


def test_analytical_upright_geometry_volume_area_bounds_and_winding():
    project = Project(
        board_width_mm=100,
        board_height_mm=150,
        columns=3,
        margin_mm=5,
        fx="0",
        fy="0",
        fz="1",
        height_scale_mm=30,
    )
    art = build_artwork(project)
    r = art.grid.radius_mm
    base_area = 3 * math.sqrt(3) * r * r / 2
    slant_height = math.sqrt(30**2 + (r * math.sqrt(3) / 2) ** 2)
    surface_area = base_area + 3 * r * slant_height
    assert art.metrics["max_height_mm"] == 30
    assert art.metrics["max_lean_deg"] == 0
    assert art.metrics["volume_mm3"] == pytest.approx(len(art.pyramids) * base_area * 10)
    assert art.metrics["total_surface_area_mm2"] == pytest.approx(len(art.pyramids) * surface_area)
    for pyramid in art.pyramids:
        triangles = pyramid.vertices[np.asarray(pyramid.triangles)]
        signed_volume = (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6
        )
        assert signed_volume == pytest.approx(base_area * 10)
        for face in pyramid.faces:
            face_points = pyramid.vertices[np.asarray(face)]
            normal = np.cross(face_points[1] - face_points[0], face_points[2] - face_points[0])
            assert np.max((pyramid.vertices - face_points[0]) @ normal) < 1e-7


def test_oblique_pyramids_use_fixed_base_and_report_offsets_and_overhang():
    project = Project(
        board_width_mm=100,
        board_height_mm=150,
        columns=3,
        margin_mm=5,
        fx="-2",
        fy="3",
        fz="1",
        horizontal_scale_mm=40,
        height_scale_mm=20,
    )
    art = build_artwork(project)
    for pyramid in art.pyramids:
        np.testing.assert_array_equal(pyramid.vertices[:6, 2], np.zeros(6))
        np.testing.assert_allclose(pyramid.displacement, [-80, 120, 20])
        triangles = pyramid.vertices[np.asarray(pyramid.triangles)]
        signed_volume = (
            np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
            / 6
        )
        base_area = 3 * math.sqrt(3) * art.grid.radius_mm**2 / 2
        assert signed_volume == pytest.approx(base_area * 20 / 3)
    assert art.metrics["min_dx_mm"] == -80
    assert art.metrics["max_dx_mm"] == -80
    assert art.metrics["max_abs_dx_mm"] == 80
    assert art.metrics["max_abs_dy_mm"] == 120
    assert art.metrics["overhang_left_mm"] > 0
    assert art.metrics["overhang_top_mm"] > 0
    assert art.metrics["max_lean_deg"] == pytest.approx(
        math.degrees(math.atan2(math.hypot(80, 120), 20))
    )
    records = piece_records(art)
    assert records[0]["row"] == records[0]["column"] == 1
    assert records[0]["id"] == art.pyramids[0].id
    assert records[0]["height_mm"] == 20
    assert sum(record["volume_mm3"] for record in records) == pytest.approx(
        art.metrics["volume_mm3"]
    )
    json.dumps({"metrics": art.metrics, "pieces": records}, allow_nan=False)


def test_field_coordinates_map_across_entire_board_and_saved_inputs_reproduce():
    project = Project(fx="x", fy="y", fz="1", height_offset_mm=3)
    art = build_artwork(project)
    for pyramid in art.pyramids:
        np.testing.assert_allclose(pyramid.raw_vector[:2], 2 * pyramid.centre[:2] / [889, 1270] - 1)
        assert pyramid.displacement[2] == 103
    repeated = build_artwork(Project.model_validate_json(project.model_dump_json()))
    np.testing.assert_array_equal(repeated.grid.centres, art.grid.centres)
    assert repeated.metrics == art.metrics


def test_invalid_heights_and_field_domains_fail_with_piece_ids():
    for expr in ("0", "-1", "0.01"):
        with pytest.raises(ValueError, match="R001-C001"):
            build_artwork(Project(fz=expr))
    with pytest.raises(ValueError, match="Fx:.*Affected pieces: R001-C001"):
        build_artwork(Project(fx="sqrt(x)"))
    with pytest.raises(ValueError, match="Physical offsets"):
        build_artwork(Project(fx="1000000", horizontal_scale_mm=2000))

"""Rendering must use the same variable-size solids as the geometry pipeline."""

import numpy as np
import pytest

from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.visualization import LIGHTING_PRESETS, artwork_figure


@pytest.mark.parametrize("base_shape,side_count", [("hexagon", 6), ("square", 4)])
@pytest.mark.parametrize("surface", ["Solid colour", "Height", "Lean"])
def test_preview_mesh_indices_and_vectors_match_each_base_shape(base_shape, side_count, surface):
    art = build_artwork(
        Project(
            base_shape=base_shape,
            board_width_mm=152.4,
            board_height_mm=203.2,
            columns=3,
            height_scale_mm=30,
        )
    )
    flagged = {art.pyramids[1].id}
    figure = artwork_figure(
        art,
        mode="Pyramids",
        colour=surface,
        flagged_ids=flagged,
        lighting=LIGHTING_PRESETS["Upper right"],
        solid_colour="#3f6faf",
    )
    traces = {trace.name: trace for trace in figure.data}
    for name, pieces in (
        ("Pyramids", [p for p in art.pyramids if p.id not in flagged]),
        ("Flagged pieces", [p for p in art.pyramids if p.id in flagged]),
    ):
        mesh = traces[name]
        vertices = np.column_stack((mesh.x, mesh.y, mesh.z))
        triangles = np.column_stack((mesh.i, mesh.j, mesh.k))
        np.testing.assert_allclose(vertices, np.concatenate([p.vertices for p in pieces]))
        assert len(vertices) == len(pieces) * (side_count + 1)
        assert len(triangles) == len(pieces) * (2 * side_count - 2)
        assert len(mesh.facecolor) == len(triangles)
        for index, piece in enumerate(pieces):
            start = index * len(piece.triangles)
            expected = np.asarray(piece.triangles) + index * len(piece.vertices)
            np.testing.assert_array_equal(triangles[start : start + len(expected)], expected)
    arrows = next(t for t in artwork_figure(art, mode="Vectors").data if t.name == "Vectors")
    endpoints = np.column_stack((arrows.x, arrows.y, arrows.z))
    for index, piece in enumerate(art.pyramids):
        np.testing.assert_allclose(endpoints[index * 9 + 1].astype(float), piece.apex)
    assert (f"{surface} scale" in traces) == (surface in ("Height", "Lean"))

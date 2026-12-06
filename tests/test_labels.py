"""Pen geometry must remain legible, concealed, and physically registered."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from vector_field_art.geometry import build_artwork
from vector_field_art.labels import LabelSettings, make_net_label, stroke_text
from vector_field_art.models import Project
from vector_field_art.unfolding import unfold_pyramid


@pytest.fixture(params=["square", "hexagon"], scope="module")
def nets(request):
    artwork = build_artwork(Project(base_shape=request.param))
    return tuple(unfold_pyramid(piece) for piece in (artwork.pyramids[0], artwork.pyramids[-1]))


def ink(paths, width):
    return unary_union([LineString(path) for path in paths]).buffer(width / 2)


def check_corner(label, net):
    centre = np.asarray(Polygon(net.faces["base"]).centroid.coords)[0]
    indices = net.metadata["face_vertex_indices"]["base"]
    target = net.faces["base"][indices.index(0)]
    marker = label.orientation_path
    pointing = marker[1] - (marker[0] + marker[2]) / 2
    pointing /= np.linalg.norm(pointing)
    correct = target - centre
    correct /= np.linalg.norm(correct)
    np.testing.assert_allclose(pointing, correct, atol=1e-10)
    assert np.dot(marker[1] - centre, correct) > 0


def test_real_net_labels_have_requested_height_and_safe_ink(nets):
    settings = LabelSettings(height_mm=3.0, clearance_mm=2.5, pen_width_mm=0.5)
    for net in nets:
        label = make_net_label(net, settings)
        assert label.piece_id == net.metadata["piece_id"]
        assert label.text_lines == tuple(label.piece_id.split("-"))
        assert label.height_mm == 3.0 and label.orientation_vertex == 0
        assert all(path.ndim == 2 and path.shape[1] == 2 for path in label.paths)
        assert all(np.isfinite(path).all() for path in label.paths)
        base = Polygon(net.faces["base"])
        assert (
            base.buffer(-settings.clearance_mm)
            .buffer(1e-8)
            .covers(ink(label.paths, settings.pen_width_mm))
        )
        assert (
            ink(label.paths[:-1], settings.pen_width_mm).distance(
                ink((label.orientation_path,), settings.pen_width_mm)
            )
            >= 0.5 - 1e-8
        )
        check_corner(label, net)
        again = make_net_label(net, settings)
        for a, b in zip(label.paths, again.paths, strict=True):
            np.testing.assert_array_equal(a, b)


def test_source_corner_survives_rotated_and_reindexed_base(nets):
    source = nets[0]
    for angle in (0, 35, 90, 180, 275):
        radians = np.deg2rad(angle)
        rotation = np.array(
            [[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]]
        )
        base = source.faces["base"] @ rotation.T + [21, -34]
        indices = source.metadata["face_vertex_indices"]["base"]
        metadata = deepcopy(source.metadata)
        metadata["face_vertex_indices"]["base"] = list(np.roll(indices, 1))
        changed = replace(
            source, faces=source.faces | {"base": np.roll(base, 1, axis=0)}, metadata=metadata
        )
        label = make_net_label(changed, LabelSettings())
        check_corner(label, changed)
        assert Polygon(changed.faces["base"]).buffer(-2).buffer(1e-8).covers(ink(label.paths, 0.4))


def test_no_small_or_invalid_label_is_silently_omitted(nets):
    source = nets[0]
    small = replace(source, faces=source.faces | {"base": source.faces["base"] * 0.1})
    with pytest.raises(ValueError, match=source.metadata["piece_id"]):
        make_net_label(small, LabelSettings())
    assert make_net_label(small, LabelSettings(enabled=False)) is None
    metadata = deepcopy(source.metadata)
    metadata["face_vertex_indices"]["base"] = [1] * len(source.faces["base"])
    with pytest.raises(ValueError, match="source vertex indices"):
        make_net_label(replace(source, metadata=metadata), LabelSettings())
    with pytest.raises(ValueError, match="row-column"):
        make_net_label(
            replace(source, metadata=source.metadata | {"piece_id": "missing"}), LabelSettings()
        )


def test_stroke_alphabet_is_physical_and_does_not_join_letters():
    text = "R0123456789-C"
    paths = stroke_text(text, 3.0)
    assert len(paths) > len(text)
    points = np.vstack(paths)
    assert points[:, 0].min() == pytest.approx(0)
    assert points[:, 1].min() == pytest.approx(0)
    assert points[:, 1].max() == pytest.approx(3)
    assert points[:, 0].max() == pytest.approx(((len(text) - 1) * 0.8 + 0.6) * 3)
    assert stroke_text(" ", 3.0) == ()
    assert stroke_text("", 3.0) == ()
    with pytest.raises(ValueError, match="Unsupported"):
        stroke_text("R001-A", 3)
    for value in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="height"):
            stroke_text("R001", value)


@pytest.mark.parametrize(
    "values",
    [
        {"height_mm": 1.9},
        {"height_mm": 6.1},
        {"clearance_mm": 0.9},
        {"pen_width_mm": 0},
        {"height_mm": float("nan")},
        {"enabled": "false"},
        {"unknown": True},
    ],
)
def test_invalid_label_settings_fail(values):
    with pytest.raises(ValidationError):
        LabelSettings(**values)


def test_label_settings_are_immutable():
    settings = LabelSettings()
    with pytest.raises(ValidationError, match="frozen"):
        settings.height_mm = 4


@pytest.mark.parametrize("height,pen", [(2.5, 0.5), (3.0, 0.6), (2.0, 2.0)])
def test_ink_cannot_join_adjacent_letters(height, pen):
    with pytest.raises(ValidationError, match="finer pen or increase"):
        LabelSettings(height_mm=height, pen_width_mm=pen)
    # Disabling the pen layer must remain a usable escape from a bad fit.
    assert LabelSettings(enabled=False, height_mm=height, pen_width_mm=pen)
    with pytest.raises(ValidationError):
        LabelSettings(enabled=False, height_mm=1.0, pen_width_mm=pen)


def test_narrow_pen_preserves_a_positive_character_gap():
    assert LabelSettings(height_mm=2.5, pen_width_mm=0.499)

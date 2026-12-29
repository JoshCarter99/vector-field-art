"""Regression tests for the folded R008-C004 prototype and panel fit."""

import json
from itertools import combinations
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from vector_field_art.calibration import make_sample
from vector_field_art.fabrication import validate_net_geometry
from vector_field_art.geometry import build_artwork
from vector_field_art.labels import LabelSettings, folded_base_tabs, make_net_label
from vector_field_art.models import Project
from vector_field_art.packing import _net_errors
from vector_field_art.svg_export import export_net_svg
from vector_field_art.unfolding import unfold_pyramid
from vector_field_art.visualization import folded_base_figure


@pytest.mark.parametrize("shape", ["hexagon", "square"])
@pytest.mark.parametrize("inset", [0, 0.15])
def test_mounting_closure(shape, inset):
    settings = dict(tip_trim_mm=0.3, base_style="mounting", base_inset_mm=inset)
    art = build_artwork(Project(base_shape=shape, **settings))
    piece = next(p for p in art.pyramids if p.id == "R008-C004")
    net = unfold_pyramid(piece, **settings)
    assert not _net_errors(net)
    assert not validate_net_geometry(piece, net, art.project)
    data = net.metadata
    n = piece.base_side_count
    hinge = data["base_hinge_side"]
    anchor = (hinge + n // 2) % n
    hosts = data["tab_hosts"]
    assert hosts["support_left"] == hosts["support_right"] == f"side_{anchor}"
    assert hosts["support_near_left"] == f"side_{(hinge - 1) % n}"
    assert hosts["support_near_right"] == f"side_{(hinge + 1) % n}"
    base = net.faces["base"]
    centre = Point(base.mean(axis=0))
    panel = net.material_faces["base"]
    folded = folded_base_tabs(net)
    for i in range(n):
        # At the hinge, the perpendicular foot can lie beyond the original corner.
        a, b = base[i], base[(i + 1) % n]
        ideal_edge = LineString([2 * a - b, 2 * b - a])
        for corner in panel[[i, (i + 1) % n]]:
            assert ideal_edge.distance(Point(corner)) == pytest.approx(0 if i == hinge else inset)
        if i == hinge:
            continue
        for corner in net.faces[f"side_{i}"][1:]:
            assert any(
                Polygon(tab).distance(Point(corner)) < 1e-6
                for key, tab in net.tabs.items()
                if hosts[key] == f"side_{i}" and not key.startswith("apex")
            )
        assert folded[f"base_{i}"].distance(centre) == pytest.approx(1.3)
    for a, b in combinations(folded.values(), 2):
        assert a.intersection(b).area < 1e-6
    assert data["mounting_area_mm2"] > unfold_pyramid(piece).metadata["mounting_area_mm2"]
    label = make_net_label(net, LabelSettings())
    assert label is not None
    assert all(
        LineString(path).distance(wrap) >= 0.7 - 1e-6
        for path in label.paths
        for key, wrap in folded.items()
        if key.startswith("base_")
    )
    assert any(LineString(path).distance(centre) < 1e-6 for path in label.paths)
    assert len(folded_base_figure(net).data) == len(folded) + 3
    target = np.linalg.norm(panel[anchor] - panel[(anchor + 1) % n])
    assert make_sample(art, net).base_edge_mm == pytest.approx(target)
    metadata = json.loads(ET.fromstring(export_net_svg(net)).find("{*}metadata").text)
    assert metadata["base_inset_mm"] == inset
    assert metadata["side_supports"] and metadata["base_style"] == "mounting"


def test_rotated_partial_hinges_stay_off_cut_path():
    art = build_artwork(Project(base_shape="square"))
    piece = next(p for p in art.pyramids if p.id == "R011-C011")
    net = unfold_pyramid(piece, base_style="mounting", tip_trim_mm=0.3, base_inset_mm=0.15)
    # Each fold is shared by two panels. Six tenths of a millimetre slots
    # stay in the outline, while the shared roots must disappear entirely.
    perimeter = sum(Polygon(p).length for p in [*net.material_faces.values(), *net.tabs.values()])
    folds = sum(LineString(s).length for s in net.score_segments) + 4 * (0.75 - 0.3)
    assert Polygon(net.outline).length == pytest.approx(perimeter - 2 * folds, abs=1e-5)

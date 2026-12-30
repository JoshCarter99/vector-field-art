"""Fabrication invariants that must hold before a physical calibration cut."""

import json
import re
from dataclasses import replace
from itertools import combinations
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from vector_field_art.fabrication import validate_net_geometry
from vector_field_art.labels import LabelSettings, make_net_label
from vector_field_art.models import Project, Pyramid
from vector_field_art.svg_export import SheetFitError, export_net_svg
from vector_field_art.unfolding import UnfoldingError, unfold_pyramid


def pyramid(apex=(10.0, -4.0, 40.0), radius=20.0, side_count=6):
    angles = np.radians(180 / side_count + 360 / side_count * np.arange(side_count))
    base = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(side_count)))
    vertices = np.vstack((base, np.array(apex)))
    return Pyramid("R001-C001", 0, 0, np.zeros(3), vertices, np.array(apex))


@pytest.mark.parametrize("apex", [(0, 0, 40), (10, -4, 40), (35, 15, 25)])
@pytest.mark.parametrize("side_count", [4, 6])
def test_faces_preserve_every_source_distance_and_full_base(apex, side_count):
    original = pyramid(apex, side_count=side_count)
    net = unfold_pyramid(original)
    assert set(net.faces) == {"base", *(f"side_{i}" for i in range(side_count))}
    assert len(net.faces["base"]) == side_count
    assert net.metadata["base_side_count"] == side_count
    assert net.metadata["base_shape"] == ("square" if side_count == 4 else "hexagon")
    for name, face in net.faces.items():
        indices = net.metadata["face_vertex_indices"][name]
        for a, b in combinations(range(len(indices)), 2):
            expected = np.linalg.norm(original.vertices[indices[a]] - original.vertices[indices[b]])
            assert np.linalg.norm(face[a] - face[b]) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("side_count", [4, 6])
def test_faces_tabs_and_cut_outline_are_consistent(side_count):
    net = unfold_pyramid(pyramid(side_count=side_count))
    supports = {"support_left", "support_right"} if net.metadata["split_anchor"] else set()
    assert len(net.tabs) == side_count + len(supports)
    assert len(net.score_segments) == 2 * side_count + len(supports)  # face hinges + tab hinges
    expected_seams = {
        f"base_{i}" for i in range(side_count) if i != net.metadata["base_hinge_side"]
    }
    expected_seams.add(f"apex_{net.metadata['apex_seam_vertex']}")
    assert set(net.tabs) == expected_seams | supports
    assert min(net.metadata["tab_widths_mm"].values()) >= 1.5
    pieces = [Polygon(p) for p in [*net.material_faces.values(), *net.tabs.values()]]
    for a, b in combinations(pieces, 2):
        assert a.intersection(b, grid_size=1e-8).area < 1e-7
    combined = unary_union(pieces)
    outline = Polygon(net.outline)
    assert outline.is_valid and not outline.interiors
    assert outline.symmetric_difference(combined, grid_size=1e-8).area < 1e-5
    assert outline.area == pytest.approx(sum(p.area for p in pieces), abs=1e-5)
    assert net.metadata["piece_id"] == "R001-C001"


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("apex", [(35, 15, 25), (120, -40, 100)])
@pytest.mark.parametrize("clearance", [2.0, 3.5])
def test_tabs_fit_their_receiving_faces_after_folding(side_count, apex, clearance):
    original = pyramid(apex, side_count=side_count)
    net = unfold_pyramid(original, tab_edge_clearance_mm=clearance, tip_trim_mm=0.0)
    for seam, points in net.tabs.items():
        host = net.metadata["tab_hosts"][seam]
        receiver = net.metadata["tab_receivers"][seam]
        host_ids = net.metadata["face_vertex_indices"][host]
        receiver_ids = net.metadata["face_vertex_indices"][receiver]
        seam_ids = set(host_ids) & set(receiver_ids)
        assert len(seam_ids) == 2
        # Find this edge in the host face's cyclic ordering. Base has a
        # clockwise developed orientation, while side faces are CCW.
        for i, start_id in enumerate(host_ids):
            end_id = host_ids[(i + 1) % len(host_ids)]
            if {start_id, end_id} == seam_ids:
                break
        start, end = net.faces[host][i], net.faces[host][(i + 1) % len(host_ids)]
        along2 = (end - start) / np.linalg.norm(end - start)
        outward2 = np.array([along2[1], -along2[0]])
        if host == "base":
            outward2 *= -1
        flat_tab = Polygon(
            np.column_stack(((points - start) @ along2, (points - start) @ outward2))
        )
        source_start = original.vertices[start_id]
        along3 = original.vertices[end_id] - source_start
        along3 /= np.linalg.norm(along3)
        third_id = next(index for index in receiver_ids if index not in seam_ids)
        inward3 = original.vertices[third_id] - source_start
        inward3 -= np.dot(inward3, along3) * along3
        inward3 /= np.linalg.norm(inward3)
        relative = original.vertices[receiver_ids] - source_start
        destination_points = np.column_stack((relative @ along3, relative @ inward3))
        destination = Polygon(destination_points)
        assert destination.buffer(1e-6).covers(flat_tab)
        for edge, vertex_id in enumerate(receiver_ids):
            next_edge = (edge + 1) % len(receiver_ids)
            if {vertex_id, receiver_ids[next_edge]} == seam_ids:
                continue
            receiver_edge = LineString([destination_points[edge], destination_points[next_edge]])
            body = flat_tab
            if seam.startswith("apex_") and side_count in {vertex_id, receiver_ids[next_edge]}:
                dist = np.linalg.norm(points, axis=1)
                assert dist.min() == pytest.approx(0.0, abs=1e-7)
                body = Polygon(np.asarray(flat_tab.exterior.coords[:-1])[dist > 1e-6])
            assert body.distance(receiver_edge) >= clearance - 1e-6
    # The inset can shorten the hinge at either end; score only the attached
    # boundary, rather than the original longer tab template's fold line.
    for (seam, tab), (a, b) in zip(net.tabs.items(), net.score_segments[side_count:]):
        score = LineString([a, b])
        host = Polygon(net.faces[net.metadata["tab_hosts"][seam]])
        assert (
            score.length
            >= (2.0 if seam.startswith("support_") else net.metadata["minimum_tab_width_mm"]) - 1e-6
        )
        assert Polygon(tab).boundary.buffer(1e-6).covers(score)
        assert host.boundary.buffer(1e-6).covers(score)
        actual_hinge = Polygon(tab).intersection(host, grid_size=1e-8)
        unscored = 0.75 if seam.startswith("apex_") else 0.0
        assert actual_hinge.length == pytest.approx(score.length + unscored, abs=1e-6)
    assert net.metadata["folded_tab_fit_verified"] is True
    assert net.metadata["tab_edge_clearance_mm"] == clearance
    assert net.metadata["tab_edge_clearance_verified"] is True
    assert net.metadata["folded_tab_interference_verified"] is True
    assert net.metadata["folded_tab_interference_scope"] == "ideal_final_face_placement"
    assert net.metadata["physical_assembly_verified"] is False


def test_unusable_geometry_and_tab_dimensions_fail_explicitly():
    with pytest.raises(UnfoldingError, match="above"):
        unfold_pyramid(pyramid((0, 0, 0)))
    with pytest.raises(UnfoldingError, match="Tab widths"):
        unfold_pyramid(pyramid(), tab_width_mm=1, min_tab_width_mm=1.5)
    tiny = pyramid((0, 0, 0.2), radius=0.1)
    with pytest.raises(UnfoldingError, match="Physical tip trim reaches the base"):
        unfold_pyramid(tiny)
    with pytest.raises(UnfoldingError, match="No nonoverlapping"):
        unfold_pyramid(tiny, tip_trim_mm=0.0)
    with pytest.raises(UnfoldingError, match="four or six"):
        unfold_pyramid(pyramid(side_count=5))


@pytest.mark.parametrize("clearance", [-1, float("nan"), float("inf")])
def test_invalid_tab_clearance_fails(clearance):
    with pytest.raises(UnfoldingError, match="clearance"):
        unfold_pyramid(pyramid(), tab_edge_clearance_mm=clearance)


@pytest.mark.parametrize("side_count", [4, 6])
def test_impossible_tab_clearance_fails_without_relaxing_it(side_count):
    with pytest.raises(UnfoldingError, match="1000 mm receiving-edge clearance"):
        unfold_pyramid(pyramid(side_count=side_count), tab_edge_clearance_mm=1000)


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("trim", [0.0, 0.5])
def test_svg_uses_millimetres_and_separates_closed_cut_from_open_scores(side_count, trim):
    net = unfold_pyramid(pyramid(side_count=side_count), tip_trim_mm=trim)
    root = ET.fromstring(export_net_svg(net))
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert root.attrib["width"] == "292.1mm"
    assert root.attrib["height"] == "596.9mm"
    assert root.attrib["viewBox"] == "0 0 292.1 596.9"
    cut = root.find("s:g[@id='CUT']/s:path", ns)
    score = root.find("s:g[@id='SCORE']/s:path", ns)
    assert cut is not None and score is not None
    assert cut.attrib["d"].endswith(" Z")
    assert "Z" not in score.attrib["d"]
    assert score.attrib["d"].count("M ") == side_count + len(net.tabs)
    assert root.find(".//s:text", ns) is None
    metadata = json.loads(root.find("s:metadata", ns).text)
    assert metadata["tip_trim_mm"] == trim
    assert metadata["tab_start_mm"] == trim
    assert metadata["score_setback_mm"] == 0.75
    assert metadata["scale"] == 1.0
    assert metadata["mirrored"] is False
    assert metadata["purpose"] == "calibration_only"
    assert metadata["physical_assembly_verified"] is False
    assert metadata["base_side_count"] == side_count
    assert metadata["base_shape"] == ("square" if side_count == 4 else "hexagon")
    assert metadata["tab_edge_clearance_mm"] == 2.0
    assert metadata["tab_edge_clearance_verified"] is True
    assert metadata["drawing_width_mm"] == pytest.approx(np.ptp(net.outline[:, 0]))
    points = np.array(
        [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", cut.attrib["d"])]
    ).reshape(-1, 2)
    # Converting screen Y back to mathematical Y preserves preview handedness.
    np.testing.assert_allclose(
        np.diff(points, axis=0) * [1, -1], np.diff(net.outline, axis=0), atol=1.1e-6
    )
    assert Polygon(points * [1, -1]).exterior.is_ccw == Polygon(net.outline).exterior.is_ccw
    score_points = np.array(
        [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", score.attrib["d"])]
    ).reshape(-1, 2)
    # Both operation layers receive the same screen-coordinate conversion.
    np.testing.assert_allclose(
        (score_points - points[0]) * [1, -1],
        np.asarray(net.score_segments).reshape(-1, 2) - net.outline[0],
        atol=1.1e-6,
    )


def test_export_rotates_to_fit_and_never_shrinks():
    net = unfold_pyramid(pyramid())
    width, height = np.ptp(net.outline, axis=0)
    assert abs(width - height) > 1.0
    svg = export_net_svg(
        net, sheet_width_mm=height + 0.2, sheet_height_mm=width + 0.2, margin_mm=0.1
    )
    root = ET.fromstring(svg)
    metadata = json.loads(root.find("{http://www.w3.org/2000/svg}metadata").text)
    assert metadata["rotated_90_degrees"] is True
    assert metadata["scale"] == 1.0
    with pytest.raises(SheetFitError, match="not been scaled"):
        export_net_svg(net, sheet_width_mm=20, sheet_height_mm=20)


@pytest.mark.parametrize("margin", [-1, 200, float("nan")])
def test_export_rejects_invalid_sheet_margins(margin):
    net = unfold_pyramid(pyramid())
    with pytest.raises(SheetFitError):
        export_net_svg(net, margin_mm=margin)


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("setback", [0.0, 0.15, 0.27])
def test_shortest_seam_taper_and_wrapped_closure(side_count, setback):
    original = pyramid(apex=(19, -11, 62), radius=25.0, side_count=side_count)
    project = Project(
        base_shape="hexagon" if side_count == 6 else "square",
        tip_setback_mm=setback,
        tip_trim_mm=0.0,
    )
    net = unfold_pyramid(original, tip_setback_mm=setback, tip_trim_mm=0.0)
    assert validate_net_geometry(original, net, project) == []
    assert validate_net_geometry(original, net, project.model_copy(update={"tip_setback_mm": 0.5}))
    distances = np.linalg.norm(original.base_vertices - original.apex, axis=1)
    shortest = int(np.argmin(distances))
    assert net.metadata["apex_seam_vertex"] == shortest
    assert net.metadata["apex_seam_length_mm"] == pytest.approx(distances.min())
    assert net.metadata["split_anchor"]
    opposite = (net.metadata["base_hinge_side"] + side_count // 2) % side_count
    assert net.metadata["base_anchor_side"] == opposite
    for (name, tab), hinge in zip(net.tabs.items(), net.score_segments[side_count:], strict=True):
        if name == f"apex_{shortest}":
            assert np.linalg.norm(tab, axis=1).min() == pytest.approx(setback, abs=1e-7)
            assert np.linalg.norm(hinge, axis=1).min() == pytest.approx(
                max(0.75, setback), abs=1e-7
            )
        else:
            assert net.metadata["tab_receivers"][name] == "base"
            if name.startswith("support_"):
                assert net.metadata["tab_hosts"][name] == f"side_{opposite}"
                assert Polygon(tab).area >= 4
    assert len(net.score_segments) == 2 * side_count + 2
    assert Polygon(net.outline).is_valid


def test_small_base_keeps_a_single_anchor_and_invalid_setback_fails():
    original = pyramid(apex=(3, -7, 40), radius=17)
    net = unfold_pyramid(original)
    assert not net.metadata["split_anchor"]
    assert validate_net_geometry(original, net, Project()) == []
    for gap in (-0.1, 1.01, np.nan):
        with pytest.raises(UnfoldingError, match="setback"):
            unfold_pyramid(original, tip_setback_mm=gap)


def test_sample_pen_layer_automatically_registered_with_cut_and_score():
    net = unfold_pyramid(pyramid())
    ns = {"s": "http://www.w3.org/2000/svg"}
    root = ET.fromstring(export_net_svg(net))
    plain = ET.fromstring(export_net_svg(net, draw_ids=False))
    assert plain.find("s:g[@id='DRAW']", ns) is None
    for op in ("CUT", "SCORE"):
        query = f"s:g[@id='{op}']/s:path"
        assert root.find(query, ns).attrib == plain.find(query, ns).attrib
    pen = root.find("s:g[@id='DRAW']/s:path", ns)
    assert pen.attrib["data-piece-id"] == "R001-C001"
    assert pen.attrib["stroke"] == "#008000"
    assert json.loads(root.find("s:metadata", ns).text)["operations"]["DRAW"] == "Pen"
    label = make_net_label(net, LabelSettings())
    coords = np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pen.attrib["d"])]).reshape(
        -1, 2
    )
    expected = (np.vstack(label.paths) - [net.outline[:, 0].min(), net.outline[:, 1].max()]) * [
        1,
        -1,
    ] + 3
    np.testing.assert_allclose(coords, expected, atol=1e-6)


@pytest.mark.parametrize("count", [4, 6])
@pytest.mark.parametrize(
    "tab,score,trim", [(0, 0.75, 0), (0.4, 0, 0), (0.9, 0.6, 0.3), (0, 0.75, 0.5), (0.3, 0.6, 2.0)]
)
def test_independent_tip_distances_and_trimmed_outline(count, tab, score, trim):
    original = pyramid(apex=(19, -11, 62), radius=25, side_count=count)
    options = dict(tip_setback_mm=tab, score_setback_mm=score, tip_trim_mm=trim)
    project = Project(base_shape="hexagon" if count == 6 else "square", **options)
    net = unfold_pyramid(original, **options)
    assert validate_net_geometry(original, net, project) == []
    outline = Polygon(net.outline)
    panels = net.material_faces
    combined = unary_union([Polygon(p) for p in [*panels.values(), *net.tabs.values()]])
    assert outline.symmetric_difference(combined, grid_size=1e-8).area < 1e-5
    if trim:
        assert outline.distance(Point(0, 0)) > 0
        for i in range(count):
            rim = panels[f"side_{i}"][[0, -1]]
            np.testing.assert_allclose(np.linalg.norm(rim, axis=1), trim)
            assert outline.boundary.buffer(1e-6).covers(LineString(rim))
        untrimmed = unfold_pyramid(original, tip_trim_mm=0.0)
        assert validate_net_geometry(original, replace(net, outline=untrimmed.outline), project)
    else:
        assert outline.boundary.distance(Point(0, 0)) < 1e-6
    radial = np.asarray(net.score_segments[: count - 1])
    np.testing.assert_allclose(np.linalg.norm(radial[:, 0], axis=1), max(trim, score), atol=1e-7)
    key = f"apex_{net.metadata['apex_seam_vertex']}"
    seam = net.score_segments[count + list(net.tabs).index(key)]
    assert np.linalg.norm(net.tabs[key], axis=1).min() == pytest.approx(max(trim, tab), abs=1e-7)
    assert np.linalg.norm(seam, axis=1).min() == pytest.approx(max(trim, tab, score), abs=1e-7)
    for segment in net.score_segments:
        assert outline.buffer(1e-6).covers(LineString(segment))


def test_default_trim_and_score_gap():
    piece = pyramid()
    net = unfold_pyramid(piece)
    assert net.metadata["tip_trim_mm"] == Project().tip_trim_mm == 0.3
    assert validate_net_geometry(piece, net, Project()) == []
    full = unfold_pyramid(piece, score_setback_mm=0)
    np.testing.assert_array_equal(net.outline, full.outline)
    for key in net.tabs:
        np.testing.assert_array_equal(net.tabs[key], full.tabs[key])
    shortened = [
        LineString(a).length - LineString(b).length
        for a, b in zip(full.score_segments, net.score_segments, strict=True)
    ]
    assert sorted(shortened) == pytest.approx([0] * (len(shortened) - 6) + [0.45] * 6)
    assert validate_net_geometry(piece, replace(net, score_segments=full.score_segments), Project())


@pytest.mark.parametrize("key,limit", [("tip_trim_mm", 2), ("score_setback_mm", 5)])
def test_tip_input_bounds(key, limit):
    for value in (-0.01, limit + 0.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            Project(**{key: value})
        with pytest.raises(UnfoldingError):
            unfold_pyramid(pyramid(), **{key: value})

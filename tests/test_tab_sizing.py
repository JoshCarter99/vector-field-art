"""Independently measure useful glue area and preserved receiving-edge clearance."""

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from vector_field_art.models import Pyramid
from vector_field_art.unfolding import UnfoldingError, unfold_pyramid


def _pyramid(side_count, edge_length, height=None, lean=(0.0, 0.0)):
    radius = edge_length / (2 * math.sin(math.pi / side_count))
    angles = np.deg2rad(180 / side_count + 360 / side_count * np.arange(side_count))
    base = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(side_count)))
    apex = np.array([*lean, height if height is not None else 2 * edge_length], dtype=float)
    return Pyramid("R001-C001", 0, 0, np.zeros(3), np.vstack((base, apex)), apex.copy())


def _assert_measured_tab_quality(net, minimum=3.0):
    """Measure the exported polygons against their actual, possibly trimmed hinges."""
    side_count = net.metadata["base_side_count"]
    assert len(net.tabs) == side_count + 2 * net.metadata["split_anchor"]
    for (seam, points), (a, b) in zip(
        net.tabs.items(), net.score_segments[side_count:], strict=True
    ):
        if seam.startswith("support_"):
            continue
        score_length = float(np.linalg.norm(b - a))
        along = (b - a) / score_length
        outward = np.array([-along[1], along[0]])
        relative = points - a
        if np.mean(relative @ outward) < 0:
            outward *= -1
        local = np.column_stack((relative @ along, relative @ outward))
        polygon = Polygon(local)
        depth = float(local[:, 1].max())
        hinge_length = np.ptp(local[np.abs(local[:, 1]) < 1e-6, 0])
        unscored = 0.45 if seam.startswith("apex_") else 0.0
        assert hinge_length == pytest.approx(score_length + unscored, abs=1e-6)
        average_depth = polygon.area / hinge_length
        extent = max(hinge_length, np.ptp(local[:, 0])) * 3
        # A narrow peak or a broad patch floating away from the hinge is not
        # enough: prove that the polygon contains a full rectangle at its root.
        tolerant_polygon = polygon.buffer(1e-7)
        root_section = tolerant_polygon.intersection(LineString([(-extent, 0), (extent, 0)]))
        end_section = tolerant_polygon.intersection(
            LineString([(-extent, minimum), (extent, minimum)])
        )
        assert not root_section.is_empty and not end_section.is_empty
        left = max(root_section.bounds[0], end_section.bounds[0])
        right = min(root_section.bounds[2], end_section.bounds[2])
        glue_rectangle = Polygon([(left, 0), (right, 0), (right, minimum), (left, minimum)])
        assert polygon.is_valid and polygon.area > 0
        assert depth >= minimum - 1e-6
        assert hinge_length >= 2 * minimum - 1e-6
        assert right - left >= 2 * minimum - 1e-6
        assert polygon.buffer(1e-6).covers(glue_rectangle)
        assert polygon.area >= 2 * minimum**2 - 1e-6
        assert net.metadata["tab_widths_mm"][seam] == pytest.approx(depth, abs=1e-6)
        assert net.metadata["tab_average_depths_mm"][seam] == pytest.approx(average_depth, abs=1e-6)
        assert net.metadata["tab_hinge_lengths_mm"][seam] == pytest.approx(hinge_length, abs=1e-6)
        assert net.metadata["tab_areas_mm2"][seam] == pytest.approx(polygon.area, abs=1e-6)


def _assert_folded_clearance(pyramid, net, clearance=2.0):
    """Map tabs into receiving faces using source edges, without unfolding helpers."""
    for seam, tab in net.tabs.items():
        host = net.metadata["tab_hosts"][seam]
        receiver = net.metadata["tab_receivers"][seam]
        host_ids = net.metadata["face_vertex_indices"][host]
        receiver_ids = net.metadata["face_vertex_indices"][receiver]
        shared = set(host_ids) & set(receiver_ids)
        assert len(shared) == 2
        index = next(
            i
            for i in range(len(host_ids))
            if {host_ids[i], host_ids[(i + 1) % len(host_ids)]} == shared
        )
        first, second = host_ids[index], host_ids[(index + 1) % len(host_ids)]
        start = net.faces[host][index]
        along2 = net.faces[host][(index + 1) % len(host_ids)] - start
        along2 /= np.linalg.norm(along2)
        outside2 = np.array([-along2[1], along2[0]])
        if np.mean((tab - start) @ outside2) < 0:
            outside2 *= -1
        flat_tab = Polygon(np.column_stack(((tab - start) @ along2, (tab - start) @ outside2)))

        origin = pyramid.vertices[first]
        along3 = pyramid.vertices[second] - origin
        along3 /= np.linalg.norm(along3)
        other = next(vertex for vertex in receiver_ids if vertex not in shared)
        inward3 = pyramid.vertices[other] - origin
        inward3 -= np.dot(inward3, along3) * along3
        inward3 /= np.linalg.norm(inward3)
        relative = pyramid.vertices[receiver_ids] - origin
        receiving_points = np.column_stack((relative @ along3, relative @ inward3))
        assert Polygon(receiving_points).buffer(1e-6).covers(flat_tab)
        for i, vertex in enumerate(receiver_ids):
            j = (i + 1) % len(receiver_ids)
            if {vertex, receiver_ids[j]} == shared:
                continue
            edge = LineString([receiving_points[i], receiving_points[j]])
            body = flat_tab
            if seam.startswith("apex_") and pyramid.apex_index in {vertex, receiver_ids[j]}:
                dist = np.linalg.norm(tab, axis=1)
                assert dist.min() == pytest.approx(0.3, abs=1e-7)
                body = Polygon(np.asarray(flat_tab.exterior.coords[:-1])[dist > dist.min() + 1e-6])
            assert body.distance(edge) >= clearance - 1e-6


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("edge_length,target", [(20.0, 6.0), (40.0, 8.0), (80.0, 12.0)])
def test_auto_target_scales_with_true_base_edge_and_has_useful_lower_and_upper_bounds(
    side_count, edge_length, target
):
    pyramid = _pyramid(side_count, edge_length)
    net = unfold_pyramid(pyramid)
    assert net.metadata["tab_sizing"] == "auto"
    assert net.metadata["requested_tab_width_mm"] == pytest.approx(target)
    assert net.metadata["minimum_tab_width_mm"] == 3.0
    assert net.metadata["tab_edge_clearance_mm"] == 2.0
    assert max(net.metadata["tab_widths_mm"].values()) <= target + 1e-6
    _assert_measured_tab_quality(net)
    _assert_folded_clearance(pyramid, net)


@pytest.mark.parametrize("side_count", [4, 6])
def test_roomy_manual_target_is_kept_instead_of_choosing_compact_narrow_tabs(side_count):
    pyramid = _pyramid(side_count, 40.0)
    net = unfold_pyramid(pyramid, tab_width_mm=12.0)
    assert net.metadata["tab_sizing"] == "manual"
    assert net.metadata["requested_tab_width_mm"] == 12.0  # Auto would select 8 mm.
    assert net.metadata["reduced_tab_seams"] == []
    for name, depth in net.metadata["tab_widths_mm"].items():
        if name.startswith("support_"):
            continue
        assert depth == pytest.approx(12.0, abs=1e-6)
    _assert_measured_tab_quality(net)
    _assert_folded_clearance(pyramid, net)


@pytest.mark.parametrize("side_count", [4, 6])
def test_manual_target_equal_to_minimum_allows_tapered_usable_tabs(side_count):
    pyramid = _pyramid(side_count, 40.0)
    net = unfold_pyramid(pyramid, tab_width_mm=3.0)
    assert net.metadata["tab_sizing"] == "manual"
    assert net.metadata["requested_tab_width_mm"] == 3.0
    assert net.metadata["minimum_tab_width_mm"] == 3.0
    assert net.metadata["reduced_tab_seams"] == []
    assert all(
        depth == pytest.approx(3.0, abs=1e-6) for depth in net.metadata["tab_widths_mm"].values()
    )
    # Tapering can lower area / hinge length while preserving a full usable
    # rectangular patch, so this average must not act as an acceptance threshold.
    assert any(depth < 3.0 - 1e-6 for depth in net.metadata["tab_average_depths_mm"].values())
    _assert_measured_tab_quality(net)
    _assert_folded_clearance(pyramid, net)


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("minimum", [12.0, 14.0])
def test_auto_target_can_equal_or_exceed_normal_cap_for_a_larger_minimum(side_count, minimum):
    pyramid = _pyramid(side_count, 80.0, height=160.0)
    net = unfold_pyramid(pyramid, min_tab_width_mm=minimum)
    assert net.metadata["tab_sizing"] == "auto"
    assert net.metadata["requested_tab_width_mm"] == minimum
    assert net.metadata["minimum_tab_width_mm"] == minimum
    assert net.metadata["reduced_tab_seams"] == []
    _assert_measured_tab_quality(net, minimum=minimum)
    _assert_folded_clearance(pyramid, net)


@pytest.mark.parametrize("side_count", [4, 6])
def test_asymmetric_tabs_have_useful_area_and_honest_reduction_metadata(side_count):
    pyramid = _pyramid(side_count, 25.0, height=35.0, lean=(20.0, -8.0))
    net = unfold_pyramid(pyramid, tab_width_mm=10.0)
    _assert_measured_tab_quality(net)
    _assert_folded_clearance(pyramid, net)
    actually_reduced = {
        name
        for name, depth in net.metadata["tab_widths_mm"].items()
        if not name.startswith("support_") and depth < 10.0 - 1e-6
    }
    assert set(net.metadata["reduced_tab_seams"]) == actually_reduced


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("edge_length,height", [(4.0, 20.0), (12.0, 0.2)])
def test_unusable_small_or_flat_pyramids_fail_instead_of_emitting_glue_slivers(
    side_count, edge_length, height
):
    with pytest.raises(UnfoldingError, match="No nonoverlapping"):
        unfold_pyramid(_pyramid(side_count, edge_length, height=height))


@pytest.mark.parametrize("target", [2.5, float("nan"), float("inf")])
def test_manual_target_cannot_bypass_minimum_usable_depth(target):
    with pytest.raises(UnfoldingError):
        unfold_pyramid(_pyramid(6, 40.0), tab_width_mm=target)


def test_requested_minimum_is_not_relaxed_to_make_a_net_fit():
    with pytest.raises(UnfoldingError):
        unfold_pyramid(_pyramid(6, 40.0), tab_width_mm=6.0, min_tab_width_mm=7.0)

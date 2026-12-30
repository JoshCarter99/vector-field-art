"""Reconstruct final tab placement independently of the net-search implementation."""

import math
from collections import defaultdict
from itertools import combinations

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box

from vector_field_art.labels import LabelSettings, make_net_label
from vector_field_art.models import Pyramid
from vector_field_art.unfolding import _choose_tabs, _Tab, _tabs_conflict, unfold_pyramid


def _pyramid(side_count, apex=(0.0, 0.0, 80.0), translation=(0.0, 0.0, 0.0)):
    """Both shape families have 40 mm base edges, rather than equal radii."""
    radius = 40.0 / (2 * math.sin(math.pi / side_count))
    angles = np.deg2rad(180 / side_count + 360 / side_count * np.arange(side_count))
    base = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.zeros(side_count)))
    shift = np.asarray(translation, dtype=float)
    vertices = np.vstack((base, np.asarray(apex, dtype=float))) + shift
    return Pyramid("R001-C001", 0, 0, shift.copy(), vertices, np.asarray(apex, dtype=float))


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _assert_rectangle_at_hinge(tab_points, score, minimum=3.0):
    start, end = score
    along = _unit(end - start)
    normal = np.array([-along[1], along[0]])
    if np.mean((tab_points - start) @ normal) < 0:
        normal *= -1
    polygon = Polygon(
        np.column_stack(((tab_points - start) @ along, (tab_points - start) @ normal))
    )
    reach = max(polygon.bounds[2] - polygon.bounds[0], np.linalg.norm(end - start)) * 3
    tolerant = polygon.buffer(1e-7)
    bottom = tolerant.intersection(LineString([(-reach, 0.0), (reach, 0.0)]))
    top = tolerant.intersection(LineString([(-reach, minimum), (reach, minimum)]))
    assert not bottom.is_empty and not top.is_empty
    left, right = max(bottom.bounds[0], top.bounds[0]), min(bottom.bounds[2], top.bounds[2])
    assert right - left >= 2 * minimum - 1e-6
    rectangle = Polygon([(left, 0), (right, 0), (right, minimum), (left, minimum)])
    assert polygon.buffer(1e-6).covers(rectangle)


def _folded_polygons(pyramid, net):
    """Fold each tab through source 3D, then express it in its receiver's frame.

    Different seam-local frames are deliberately NOT compared directly. The
    final projection uses each receiver's first three source vertices, so two
    tabs arriving along different edges share the same coordinate system.
    """
    grouped = defaultdict(list)
    for seam, tab_points in net.tabs.items():
        host = net.metadata["tab_hosts"][seam]
        receiver = net.metadata["tab_receivers"][seam]
        host_ids = net.metadata["face_vertex_indices"][host]
        receiver_ids = net.metadata["face_vertex_indices"][receiver]
        seam_ids = set(host_ids) & set(receiver_ids)
        assert len(seam_ids) == 2
        i = next(
            i
            for i in range(len(host_ids))
            if {host_ids[i], host_ids[(i + 1) % len(host_ids)]} == seam_ids
        )
        start_id, end_id = host_ids[i], host_ids[(i + 1) % len(host_ids)]
        start2 = net.faces[host][i]
        along2 = _unit(net.faces[host][(i + 1) % len(host_ids)] - start2)
        outward2 = np.array([-along2[1], along2[0]])
        # Pick the side opposite the host face interior, rather than deriving
        # orientation from any production helper or stored folded geometry.
        if np.dot(net.faces[host].mean(axis=0) - start2, outward2) > 0:
            outward2 *= -1
        local = np.column_stack(((tab_points - start2) @ along2, (tab_points - start2) @ outward2))
        assert np.min(local[:, 1]) >= -1e-6
        origin3 = pyramid.vertices[start_id]
        along3 = _unit(pyramid.vertices[end_id] - origin3)
        third_id = next(index for index in receiver_ids if index not in seam_ids)
        inward3 = pyramid.vertices[third_id] - origin3
        inward3 = _unit(inward3 - np.dot(inward3, along3) * along3)
        folded3 = origin3 + np.outer(local[:, 0], along3) + np.outer(local[:, 1], inward3)

        source_face = pyramid.vertices[receiver_ids]
        receiver_origin = source_face[0]
        receiver_x = _unit(source_face[1] - receiver_origin)
        receiver_y = source_face[2] - receiver_origin
        receiver_y = _unit(receiver_y - np.dot(receiver_y, receiver_x) * receiver_x)
        receiver_normal = np.cross(receiver_x, receiver_y)
        np.testing.assert_allclose((folded3 - receiver_origin) @ receiver_normal, 0, atol=1e-6)
        flat = Polygon(
            np.column_stack(
                ((folded3 - receiver_origin) @ receiver_x, (folded3 - receiver_origin) @ receiver_y)
            )
        )
        face_points = np.column_stack(
            (
                (source_face - receiver_origin) @ receiver_x,
                (source_face - receiver_origin) @ receiver_y,
            )
        )
        face_polygon = Polygon(face_points)
        assert flat.is_valid and flat.area > 0
        assert face_polygon.buffer(1e-6).covers(flat)
        for edge, vertex_id in enumerate(receiver_ids):
            following = (edge + 1) % len(receiver_ids)
            if {vertex_id, receiver_ids[following]} == seam_ids:
                continue
            boundary = LineString([face_points[edge], face_points[following]])
            body = flat
            if seam.startswith("apex_") and pyramid.apex_index in {
                vertex_id,
                receiver_ids[following],
            }:
                dist = np.linalg.norm(tab_points, axis=1)
                assert dist.min() == pytest.approx(0.3, abs=1e-7)
                body = Polygon(np.asarray(flat.exterior.coords[:-1])[dist > dist.min() + 1e-6])
            assert body.distance(boundary) >= 2.0 - 1e-6
        grouped[receiver].append((seam, flat))
    return grouped


def _assert_final_placement(pyramid, net):
    count = pyramid.base_side_count
    assert len(net.tabs) == count + 2 * net.metadata["split_anchor"]
    grouped = _folded_polygons(pyramid, net)
    assert sum(len(tabs) for tabs in grouped.values()) == len(net.tabs)
    for receiver, tabs in grouped.items():
        for (name_a, a), (name_b, b) in combinations(tabs, 2):
            message = f"{name_a} and {name_b} interfere on {receiver}"
            assert a.intersection(b).area < 1e-8, message
            assert a.distance(b) > 5e-7, message  # Reject touching as well as interior overlap.
    for (seam, tab_points), score in zip(net.tabs.items(), net.score_segments[count:], strict=True):
        if not seam.startswith("support_"):
            _assert_rectangle_at_hinge(tab_points, score)
    assert net.metadata["tab_edge_clearance_mm"] == 2.0
    assert net.metadata["minimum_tab_width_mm"] == 3.0
    assert net.metadata["folded_tab_interference_verified"] is True
    assert net.metadata["folded_tab_interference_scope"] == "ideal_final_face_placement"
    assert net.metadata["physical_assembly_verified"] is False
    # Independently undo the reflection of the base into the receiver frame.
    base = net.faces["base"]
    x = _unit(base[1] - base[0])
    y = np.array([x[1], -x[0]])
    label = make_net_label(net, LabelSettings())
    for path in label.paths:
        ink = LineString((path - base[0]) @ np.array([x, y]).T).buffer(0.2)
        for name, wrap in grouped["base"]:
            if name.startswith("base_"):
                assert ink.distance(wrap) >= 0.5 - 1e-6


@pytest.mark.parametrize("side_count", [4, 6])
def test_previously_overlapping_upright_tabs_choose_a_noninterfering_net(side_count):
    # Before this fix these exact constructed fixtures selected fan-seam-0-
    # base-hinge-1. Independent reconstruction measured apex/base-tab overlaps:
    # square side_3: 22.8067108873 mm²; hexagon side_5: 21.2626133504 mm².
    # The chosen seam, host, depth or whole net may change to resolve them.
    pyramid = _pyramid(side_count)
    net = unfold_pyramid(pyramid, tab_width_mm=12.0)
    _assert_final_placement(pyramid, net)


@pytest.mark.parametrize("side_count", [4, 6])
@pytest.mark.parametrize("translation", [(0.0, 0.0, 0.0), (1300.0, -920.0, 35.0)])
def test_leaned_and_translated_tabs_remain_separated_in_common_receiver_frames(
    side_count, translation
):
    pyramid = _pyramid(side_count, apex=(18.0, -7.0, 55.0), translation=translation)
    net = unfold_pyramid(pyramid, tab_width_mm=10.0)
    _assert_final_placement(pyramid, net)


def _candidate(x, folded, receiver="base", depth=3.0):
    polygon = box(x, 0, x + 4, depth)
    return _Tab(
        points=np.asarray(polygon.exterior.coords[:-1]),
        polygon=polygon,
        hinge=(np.array([x, 0.0]), np.array([x + 4, 0.0])),
        width=depth,
        host="side_0",
        receiver=receiver,
        folded_polygon=folded,
    )


@pytest.mark.parametrize(
    "second",
    [box(2, 1, 5, 4), box(1, 1, 2, 2), box(4, 0, 8, 3), box(4, 3, 8, 6)],
    ids=["crossing", "contained", "edge-contact", "point-contact"],
)
def test_folded_overlap_and_contact_rejected_even_when_cut_tabs_are_separate(second):
    first = _candidate(0, box(0, 0, 4, 3))
    other = _candidate(10, second)
    assert first.polygon.distance(other.polygon) == 6.0
    assert _tabs_conflict(first, other)


def test_different_receivers_do_not_compare_unrelated_face_coordinates():
    first = _candidate(0, box(0, 0, 4, 3))
    other = _candidate(10, box(0, 0, 4, 3), receiver="side_1")
    assert not _tabs_conflict(first, other)


def test_search_tries_a_smaller_usable_option_and_never_silently_drops_a_seam():
    first = _candidate(0, box(0, 0, 4, 3))
    clashing = _candidate(10, box(2, 0, 6, 3))
    alternative = _candidate(10, box(5, 0, 9, 2), depth=2.0)
    core = [box(-1, -4, 16, 0)]
    chosen = _choose_tabs({"first": [first], "second": [clashing, alternative]}, core)
    assert chosen is not None
    assert set(chosen) == {"first", "second"}
    assert chosen["second"] is alternative
    assert _choose_tabs({"first": [first], "second": [clashing]}, core) is None

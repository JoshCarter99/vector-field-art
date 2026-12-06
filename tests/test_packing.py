"""Independent physical containment, spacing and transform checks for sheets."""

from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import Polygon

from vector_field_art.packing import (
    PackingError,
    SheetSettings,
    layout_fingerprint,
    pack_nets,
    validate_layout,
)
from vector_field_art.unfolding import Net


def rectangle(piece_id, width=20, height=30):
    points = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]])
    return Net(
        {"base": points},
        {},
        ((points[0], points[2]),),
        points,
        {"piece_id": piece_id, "variant": "test-rectangle"},
    )


def test_packing_is_deterministic_complete_and_spaced():
    nets = [rectangle(f"P{i:03}", 20 + i % 4, 30 + i % 3) for i in range(35)]
    settings = SheetSettings(width_mm=100, height_mm=130, spacing_mm=4, margin_mm=5)
    layout = pack_nets(nets, settings)
    assert layout.sheet_count > 1
    assert validate_layout(layout, [n.metadata["piece_id"] for n in nets]) == []
    assert layout_fingerprint(pack_nets(list(reversed(nets)), settings)) == layout_fingerprint(
        layout
    )
    for sheet in range(layout.sheet_count):
        pieces = layout.for_sheet(sheet)
        polygons = [Polygon(p.transform(p.net.outline)) for p in pieces]
        for i, polygon in enumerate(polygons):
            x0, y0, x1, y1 = polygon.bounds
            assert x0 >= 5 and y0 >= 5 and x1 <= 95 and y1 <= 125
            for other in polygons[i + 1 :]:
                assert polygon.distance(other) >= 4 - 1e-8


def test_exact_fit_requires_rotation_without_scaling_or_mirroring():
    net = rectangle("one", 40, 20)
    settings = SheetSettings(width_mm=26, height_mm=46, margin_mm=3)
    layout = pack_nets([net], settings)
    placement = layout.placements[0]
    assert placement.rotation_deg == 90
    source, placed = net.outline, placement.transform(net.outline)
    np.testing.assert_allclose(
        np.linalg.norm(source[:, None] - source[None, :], axis=2),
        np.linalg.norm(placed[:, None] - placed[None, :], axis=2),
    )
    assert Polygon(source).exterior.is_ccw == Polygon(placed).exterior.is_ccw
    with pytest.raises(PackingError, match="rotation is off"):
        pack_nets([net], settings.model_copy(update={"allow_rotate": False}))


def test_oversize_and_duplicates_cannot_drop_or_shrink_pieces():
    with pytest.raises(PackingError, match="too-large.*requires"):
        pack_nets([rectangle("ok"), rectangle("too-large", 500, 600)], SheetSettings())
    with pytest.raises(PackingError, match="Duplicate"):
        pack_nets([rectangle("same"), rectangle("same")], SheetSettings())


@pytest.mark.parametrize(
    "change", ["overlap", "outside", "missing", "duplicate", "rotation", "score"]
)
def test_final_validator_catches_corrupt_layouts(change):
    layout = pack_nets([rectangle("a"), rectangle("b")], SheetSettings(width_mm=100, height_mm=100))
    first, second = layout.placements
    if change == "overlap":
        second = replace(second, x_mm=first.x_mm, y_mm=first.y_mm, rotation_deg=first.rotation_deg)
    elif change == "outside":
        second = replace(second, x_mm=99)
    elif change == "rotation":
        second = replace(second, rotation_deg=180)
    elif change == "score":
        bad = replace(second.net, score_segments=((np.array([0, 0]), np.array([500, 500])),))
        second = replace(second, net=bad)
    placements = (first, second)
    if change == "missing":
        placements = (first,)
    elif change == "duplicate":
        placements = (first, first)
    assert validate_layout(replace(layout, placements=placements), ["a", "b"])


@pytest.mark.parametrize(
    "values",
    [
        {"width_mm": 305},
        {"height_mm": float("nan")},
        {"spacing_mm": 0},
        {"margin_mm": 40, "width_mm": 50},
    ],
)
def test_invalid_sheet_settings(values):
    with pytest.raises(ValueError):
        SheetSettings(**values)

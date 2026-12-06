"""Assembly references and registration paper preserve physical board coordinates."""

import io
import json
import re
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from vector_field_art.assembly import (
    RegistrationTemplateSettings,
    assembly_figure,
    assembly_map_svg,
    assembly_records,
    export_registration_tile_svg,
    orientation_chevron,
    registration_manifest,
    registration_tiles,
)
from vector_field_art.assembly_exports import export_assembly_zip
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.packing import SheetLayout, SheetSettings

NS = {"s": "http://www.w3.org/2000/svg"}


@pytest.fixture(params=["square", "hexagon"])
def artwork(request):
    return build_artwork(
        Project(
            base_shape=request.param,
            board_width_mm=160,
            board_height_mm=180,
            columns=3,
            margin_mm=10,
            base_gap_mm=2,
            fx="0.2",
            fy="-0.1",
            fz="1",
            height_scale_mm=25,
        )
    )


def points(path):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", path)]).reshape(-1, 2)


def test_records_are_front_view_and_keep_stable_ids_and_source_corner(artwork):
    rows = assembly_records(artwork)
    assert [row["id"] for row in rows] == [p.id for p in artwork.pyramids]
    assert rows[0]["row"] == rows[0]["column"] == 1
    assert rows[0]["centre_y_mm"] < rows[-1]["centre_y_mm"]
    for piece, row in zip(artwork.pyramids, rows):
        assert row["sheet_number"] is None
        assert row["dx_mm"] == pytest.approx(piece.displacement[0])
        assert row["dy_mm"] == pytest.approx(piece.displacement[1])
        np.testing.assert_allclose(
            [row["orientation_corner_x_mm"], row["orientation_corner_y_mm"]],
            piece.base_vertices[0, :2],
        )
        mark = orientation_chevron(piece)
        assert Polygon(piece.base_vertices[:, :2]).covers(LineString(mark))
        along = piece.base_vertices[0, :2] - piece.centre[:2]
        assert np.dot(mark[1] - (mark[0] + mark[2]) / 2, along) > 0
    with pytest.raises(ValueError, match="every piece"):
        assembly_records(artwork, SheetLayout(SheetSettings(), (), 0))


def test_overview_and_preview_preserve_board_axes(artwork):
    root = ET.fromstring(assembly_map_svg(artwork))
    assert root.attrib["width"] == "160mm" and root.attrib["height"] == "180mm"
    for path, piece in zip(root.findall("s:path[@data-piece-id]", NS), artwork.pyramids):
        actual = points(path.attrib["d"])
        actual[:, 1] = 180 - actual[:, 1]
        np.testing.assert_allclose(actual, piece.base_vertices[:, :2], atol=1e-6)
    assert len(root.findall("s:path[@data-orientation-piece]", NS)) == len(artwork.pyramids)
    assert "row 1 is at the bottom" in root.find("s:desc", NS).text
    figure = assembly_figure(artwork, selected_id=artwork.pyramids[-1].id)
    assert list(figure.layout.xaxis.range) == [0, 160]
    assert list(figure.layout.yaxis.range) == [0, 180]
    assert figure.layout.yaxis.scaleanchor == "x"
    assert figure.data[-1].name == artwork.pyramids[-1].id
    with pytest.raises(ValueError, match="Unknown"):
        assembly_figure(artwork, selected_id="bad")


def test_tiled_paths_reconstruct_board_and_align_without_svg_clip_paths(artwork):
    settings = RegistrationTemplateSettings(width_mm=100, height_mm=110)
    tiles = registration_tiles(artwork, settings)
    assert len(tiles) > 1
    assert Counter(pid for tile in tiles for pid in tile.piece_ids) == Counter(
        p.id for p in artwork.pyramids
    )
    board = box(0, 0, 160, 180)
    assert unary_union([box(*tile.bounds) for tile in tiles]).covers(board)
    source_lines = defaultdict(list)
    crosses = defaultdict(set)
    label_tiles = defaultdict(set)
    for tile in tiles:
        root = ET.fromstring(export_registration_tile_svg(artwork, settings, tile.index))
        assert root.find(".//s:text", NS) is None
        assert root.find(".//s:clipPath", NS) is None
        assert [group.attrib["id"] for group in root.findall("s:g", NS)] == ["DRAW"]
        metadata = json.loads(root.find("s:metadata", NS).text)
        assert metadata["operations"] == {"DRAW": "Pen"} and not metadata["mirrored"]
        paths = root.findall("s:g/s:path", NS)
        assert metadata["path_count"] == len(paths) <= 5000
        all_points = []
        for path in paths:
            actual = points(path.attrib["d"])
            assert np.min(actual) >= 0.2
            assert np.all(actual <= [settings.width_mm - 0.2, settings.height_mm - 0.2])
            all_points.append(actual)
            actual[:, 1] = settings.height_mm - actual[:, 1]
            global_points = actual + [tile.x_mm, tile.y_mm] - settings.margin_mm
            role = path.attrib["data-role"]
            if role == "base-outline":
                source_lines[path.attrib["data-piece-id"]].append(LineString(global_points))
            elif role == "alignment-cross":
                centre = tuple(np.round(global_points.mean(axis=0), 5))
                crosses[centre].add(tile.index)
            elif role == "piece-id":
                piece_id = path.attrib["data-piece-id"]
                label_tiles[piece_id].add(tile.index)
                assert piece_id in tile.piece_ids
        all_points = np.vstack(all_points)
        assert np.ptp(all_points[:, 0]) == pytest.approx(metadata["drawing_width_mm"])
        assert np.ptp(all_points[:, 1]) == pytest.approx(metadata["drawing_height_mm"])
    assert label_tiles.keys() == {p.id for p in artwork.pyramids}
    assert all(len(indices) == 1 for indices in label_tiles.values())
    for piece in artwork.pyramids:
        outline = Polygon(piece.base_vertices[:, :2]).boundary
        recovered = unary_union(source_lines[piece.id])
        assert recovered.buffer(2e-6).covers(outline)
        assert outline.buffer(2e-6).covers(recovered)
    assert crosses and all(len(indices) >= 2 for indices in crosses.values())


def test_default_portrait_has_complete_unique_template_labels():
    artwork = build_artwork(Project())
    settings = RegistrationTemplateSettings()
    manifest = registration_manifest(artwork, settings)
    assert manifest["tile_count"] == 12
    assert manifest["board_width_mm"] == 889 and manifest["board_height_mm"] == 1270
    assert manifest["drawing_width_mm"] == pytest.approx(284.1)
    assert sum(len(tile["piece_ids"]) for tile in manifest["tiles"]) == 697
    assert manifest["tiles"][0]["id"] == "R001-C001"
    assert manifest["tiles"][-1]["id"] == "R003-C004"


def test_template_rejects_tiny_unreadable_bases_and_excessive_pages():
    tiny = build_artwork(
        Project(
            board_width_mm=100,
            board_height_mm=100,
            columns=25,
            margin_mm=0,
            base_gap_mm=0.5,
            fx="0",
            fy="0",
            fz="1",
        )
    )
    with pytest.raises(ValueError, match="too small"):
        registration_tiles(tiny, RegistrationTemplateSettings())
    huge = build_artwork(
        Project(
            board_width_mm=10000,
            board_height_mm=10000,
            columns=2,
            margin_mm=0,
            fx="0",
            fy="0",
            fz="1",
        )
    )
    with pytest.raises(ValueError, match="limit"):
        registration_tiles(huge, RegistrationTemplateSettings(width_mm=40, height_mm=40))


@pytest.mark.parametrize(
    "values",
    [
        {"margin_mm": 2},
        {"overlap_mm": 11},
        {"width_mm": 40, "overlap_mm": 30},
        {"width_mm": float("nan")},
    ],
)
def test_invalid_template_settings_fail(values):
    with pytest.raises(ValueError):
        RegistrationTemplateSettings(**values)


def test_template_package_has_each_tile_and_unmirrored_usage_guide(artwork):
    settings = RegistrationTemplateSettings(width_mm=100, height_mm=110)
    with ZipFile(io.BytesIO(export_assembly_zip(artwork, settings))) as bundle:
        manifest = json.loads(bundle.read("registration_manifest.json"))
        files = [name for name in bundle.namelist() if name.startswith("registration/")]
        assert set(files) == {tile["file"] for tile in manifest["tiles"]}
        assert manifest["mirrored"] is False
        assert "assembly.csv" in bundle.namelist()
        guide = bundle.read("assembly_guide.html").decode()
        assert "Pen and Attach" in guide and "R001 is the bottom row" in guide
        assert "not pyramid cutting sheets" in guide

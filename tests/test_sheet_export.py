"""Check machine paths, source scale, complete manifests and stale-export gates."""

import csv
import io
import json
import re
from copy import deepcopy
from dataclasses import replace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from vector_field_art import fabrication as module
from vector_field_art.fabrication import FabricationJob
from vector_field_art.geometry import build_artwork
from vector_field_art.labels import LabelSettings, make_net_label
from vector_field_art.models import Project
from vector_field_art.packing import SheetSettings
from vector_field_art.sheet_export import export_cutting_zip, export_sheet_svg, sheet_metadata
from vector_field_art.unfolding import unfold_pyramid

NS = {"s": "http://www.w3.org/2000/svg"}


@pytest.fixture(scope="module")
def batch():
    artwork = build_artwork(
        Project(
            name="<script>unsafe</script>",
            base_shape="square",
            board_width_mm=100,
            board_height_mm=100,
            columns=2,
            margin_mm=5,
            base_gap_mm=2,
            fx="0",
            fy="0",
            fz="1",
            height_scale_mm=25,
        )
    )
    net = unfold_pyramid(artwork.pyramids[0])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            module,
            "unfold_pyramid",
            lambda p, *a, **kw: replace(net, metadata=deepcopy(net.metadata) | {"piece_id": p.id}),
        )
        result = FabricationJob(artwork, SheetSettings(width_mm=160, height_mm=160)).run()
    assert result["status"] == "Ready to export", result
    return artwork, result["layout"], result["validation"]


def coordinates(path):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", path)]).reshape(-1, 2)


def test_cut_score_paths_match_rigid_placements_without_label_or_border_cuts(batch):
    _, layout, _ = batch
    _assert_sheet_paths(layout)


def _assert_sheet_paths(layout):
    seen = []
    for index in range(layout.sheet_count):
        root = ET.fromstring(export_sheet_svg(layout, index))
        assert root.attrib["width"] == "160mm" and root.attrib["viewBox"] == "0 0 160 160"
        assert root.find(".//s:text", NS) is None and root.find(".//s:rect", NS) is None
        for operation in ("CUT", "SCORE"):
            paths = root.findall(f's:g[@id="{operation}"]/s:path', NS)
            assert len(paths) == len(layout.for_sheet(index))
            for path, placement in zip(paths, layout.for_sheet(index)):
                assert path.attrib["data-piece-id"] == placement.piece_id
                actual = coordinates(path.attrib["d"])
                actual[:, 1] = layout.settings.height_mm - actual[:, 1]
                source = (
                    placement.net.outline
                    if operation == "CUT"
                    else np.asarray(placement.net.score_segments).reshape(-1, 2)
                )
                np.testing.assert_allclose(actual, placement.transform(source), atol=0.000001)
                assert ("Z" in path.attrib["d"]) == (operation == "CUT")
                if operation == "CUT":
                    seen.append(placement.piece_id)
        metadata = json.loads(root.find("s:metadata", NS).text)
        bounds = np.vstack([p.transform(p.net.outline) for p in layout.for_sheet(index)])
        assert metadata["drawing_width_mm"] == pytest.approx(np.ptp(bounds[:, 0]))
        assert metadata["drawing_height_mm"] == pytest.approx(np.ptp(bounds[:, 1]))
        assert metadata["production_ready"] is False and metadata["scale"] == 1
    assert len(seen) == len(set(seen)) == len(layout.placements)


def test_zip_has_all_sheets_and_one_manifest_row_per_piece(batch):
    artwork, layout, report = batch
    with ZipFile(io.BytesIO(export_cutting_zip(artwork, layout, report))) as bundle:
        assert {
            "project.json",
            "settings.json",
            "validation.json",
            "pieces.csv",
            "nets.json",
            "assembly_map.svg",
            "fabrication_guide.html",
        } <= set(bundle.namelist())
        assert len([x for x in bundle.namelist() if x.startswith("sheets/")]) == layout.sheet_count
        rows = list(csv.DictReader(io.StringIO(bundle.read("pieces.csv").decode())))
        assert {r["id"] for r in rows} == {p.id for p in artwork.pyramids}
        for row in rows:
            assert row["sheet_file"] in bundle.namelist()
        guide = bundle.read("fabrication_guide.html").decode()
        assert "<script>unsafe</script>" not in guide and "&lt;script&gt;" in guide
        assert "do not use them as cutting files" in guide
        assert "Label each piece" in guide
        validation = json.loads(bundle.read("validation.json"))
        assert validation["production_ready"] is False
        root = ET.fromstring(bundle.read("assembly_map.svg"))
        assert {
            p.attrib["data-piece-id"]
            for p in root.findall("s:path", NS)
            if "data-piece-id" in p.attrib
        } == {p.id for p in artwork.pyramids}


@pytest.mark.parametrize(
    "key", ["completed", "geometric_check_passed", "net_check_passed", "packing_check_passed"]
)
def test_failed_or_incomplete_report_cannot_export(batch, key):
    artwork, layout, report = batch
    with pytest.raises(ValueError, match="requires completed"):
        export_cutting_zip(artwork, layout, report | {key: False})


def test_changed_layout_or_project_cannot_reuse_validation(batch):
    artwork, layout, report = batch
    first = replace(layout.placements[0], x_mm=layout.placements[0].x_mm + 0.1)
    with pytest.raises(ValueError, match="changed after validation"):
        export_cutting_zip(
            artwork, replace(layout, placements=(first, *layout.placements[1:])), report
        )
    with pytest.raises(ValueError, match="changed after validation"):
        export_cutting_zip(artwork, layout, report | {"project_hash": "bad"})
    with pytest.raises(ValueError):
        sheet_metadata(layout, layout.sheet_count)


def test_pen_paths_are_separate_contained_and_preserve_cut_score_geometry(batch):
    _, layout, _ = batch
    from shapely.geometry import LineString, Polygon

    settings = LabelSettings()
    for index in range(layout.sheet_count):
        plain = ET.fromstring(export_sheet_svg(layout, index))
        root = ET.fromstring(export_sheet_svg(layout, index, settings))
        for operation in ("CUT", "SCORE"):
            assert [p.attrib["d"] for p in plain.findall(f's:g[@id="{operation}"]/s:path', NS)] == [
                p.attrib["d"] for p in root.findall(f's:g[@id="{operation}"]/s:path', NS)
            ]
        paths = root.findall('s:g[@id="DRAW"]/s:path', NS)
        assert len(paths) == len(layout.for_sheet(index))
        for path, placement in zip(paths, layout.for_sheet(index)):
            assert path.attrib["data-piece-id"] == placement.piece_id
            assert "Z" not in path.attrib["d"]
            label = make_net_label(placement.net, settings)
            actual = coordinates(path.attrib["d"])
            actual[:, 1] = layout.settings.height_mm - actual[:, 1]
            np.testing.assert_allclose(
                actual, placement.transform(np.vstack(label.paths)), atol=1e-6
            )
            allowed = Polygon(placement.transform(placement.net.faces["base"])).buffer(
                -settings.clearance_mm
            )
            for stroke in label.paths:
                assert allowed.buffer(1e-6).covers(
                    LineString(placement.transform(stroke)).buffer(settings.pen_width_mm / 2)
                )
        assert root.find(".//s:text", NS) is None
        data = json.loads(root.find("s:metadata", NS).text)
        assert data["operations"]["DRAW"] == "Pen"
        assert data["path_count"] == 3 * len(paths)


def test_labeled_bundle_has_matching_label_evidence_and_orientation_manifest(batch):
    artwork, layout, report = batch
    with ZipFile(
        io.BytesIO(export_cutting_zip(artwork, layout, report, label_settings=LabelSettings()))
    ) as bundle:
        evidence = json.loads(bundle.read("labels.json"))
        assert evidence["label_count"] == len(artwork.pyramids)
        assert set(evidence["pieces"]) == {p.id for p in artwork.pyramids}
        rows = list(csv.DictReader(io.StringIO(bundle.read("pieces.csv").decode())))
        for row, piece in zip(rows, artwork.pyramids):
            assert row["orientation_vertex"] == "0"
            assert float(row["orientation_corner_x_mm"]) == piece.base_vertices[0, 0]
        guide = bundle.read("fabrication_guide.html").decode()
        assert "DRAW to Pen" in guide and "R001 is the bottom row" in guide


def test_impossible_labels_fail_without_silently_removing_or_shrinking_them(batch):
    artwork, layout, report = batch
    settings = LabelSettings(height_mm=6, clearance_mm=10)
    with pytest.raises(ValueError, match="R001-C001"):
        export_cutting_zip(artwork, layout, report, label_settings=settings)
    root = ET.fromstring(export_sheet_svg(layout, 0, LabelSettings(enabled=False)))
    assert root.find('s:g[@id="DRAW"]', NS) is None


def test_trimmed_batch_preserves_setbacks_in_packed_paths(batch):
    source, _, _ = batch
    project = source.project.model_copy(
        update={"tip_setback_mm": 0.2, "score_setback_mm": 1.1, "tip_trim_mm": 0.5}
    )
    artwork = build_artwork(project)
    result = FabricationJob(artwork, SheetSettings(width_mm=160, height_mm=160)).run()
    assert result["status"] == "Ready to export", result
    layout = result["layout"]
    for placement in layout.placements:
        net = placement.net
        assert net.metadata["tab_start_mm"] == 0.5
        assert net.metadata["seam_score_start_mm"] == 1.1
        assert np.linalg.norm(net.score_segments[0][0]) == pytest.approx(1.1)
    _assert_sheet_paths(layout)

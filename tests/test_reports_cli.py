import json
from dataclasses import replace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from vector_field_art import cli as cli_module
from vector_field_art.cli import main
from vector_field_art.collision import validate_artwork
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.reports import measurements_csv, validation_payload
from vector_field_art.svg_export import export_net_svg


def test_default_project_roundtrip_and_units():
    project = Project()
    assert project.board_width_mm == 889
    assert project.board_height_mm == 1270
    restored = Project.model_validate_json(project.model_dump_json())
    assert restored == project
    assert restored.geometry_hash() == project.geometry_hash()
    changed = Project(**(project.model_dump() | {"board_width_mm": 900}))
    assert changed.geometry_hash() != project.geometry_hash()


def test_generated_settings_cannot_mutate_without_rebuilding():
    project = Project(columns=3)
    artwork = build_artwork(project)
    original_hash = artwork.project.geometry_hash()
    with pytest.raises(ValidationError, match="frozen"):
        project.height_scale_mm = 200
    assert artwork.project.geometry_hash() == original_hash
    assert artwork.project.height_scale_mm == 100


@pytest.mark.parametrize(
    "values",
    [
        {"board_width_mm": float("nan")},
        {"schema_version": 2},
        {"columns": 2.5},
        {"margin_mm": 800},
        {"unknown": 1},
        {"tab_edge_clearance_mm": 1.0},
        {"tab_edge_clearance_mm": float("nan")},
    ],
)
def test_bad_project_inputs_fail(values):
    with pytest.raises(ValidationError):
        Project(**values)


def test_old_projects_receive_the_two_millimetre_tab_margin():
    values = Project().model_dump()
    values.pop("tab_edge_clearance_mm")
    restored = Project.model_validate(values)
    assert restored.tab_edge_clearance_mm == 2.0


def test_reports_do_not_claim_physical_validation():
    project = Project(columns=3, fx="0", fy="0", fz="1")
    artwork = build_artwork(project)
    report = validate_artwork(artwork, project.clearance_mm)
    payload = validation_payload(project, report)
    assert payload["geometric_check_passed"] is True
    assert payload["physical_material_validated"] is False
    assert payload["production_ready"] is False
    assert payload["project_hash"] == project.geometry_hash()
    rows = measurements_csv(artwork).splitlines()
    assert len(rows) == len(artwork.pyramids) + 1
    assert "apex_x_mm" in rows[0]


@pytest.mark.parametrize("base_shape", ["hexagon", "square"])
def test_cli_new_dimensions_and_inspect(tmp_path, capsys, base_shape):
    output = tmp_path / "project.json"
    assert (
        main(
            [
                "new",
                "--width",
                "20",
                "--height",
                "30",
                "--base-shape",
                base_shape,
                "--output",
                str(output),
            ]
        )
        == 0
    )
    saved = json.loads(output.read_text())
    assert saved["base_shape"] == base_shape
    assert saved["board_width_mm"] == pytest.approx(508)
    assert saved["board_height_mm"] == pytest.approx(762)
    capsys.readouterr()
    assert main(["inspect", str(output)]) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["piece_count"] > 0
    assert metrics["base_shape"] == base_shape


@pytest.mark.parametrize("tab_sizing", ["auto", "manual"])
def test_square_project_can_preview_check_and_export_calibration(tmp_path, monkeypatch, tab_sizing):
    project_path = tmp_path / "square.json"
    project = Project(
        base_shape="square",
        board_width_mm=152.4,
        board_height_mm=203.2,
        columns=3,
        fx="0",
        fy="0",
        fz="1",
        height_scale_mm=30,
        tab_edge_clearance_mm=3.5,
        tab_sizing=tab_sizing,
        tab_width_mm=8.0 if tab_sizing == "manual" else 4.0,
        min_tab_width_mm=3.0,
    )
    project_path.write_text(project.model_dump_json(), encoding="utf-8")
    preview = tmp_path / "square.html"
    assert main(["preview", str(project_path), "--output", str(preview)]) == 0
    assert "Plotly.newPlot" in preview.read_text(encoding="utf-8")
    report = tmp_path / "check.json"
    assert main(["check", str(project_path), "--output", str(report)]) == 0
    assert json.loads(report.read_text())["geometric_check_passed"] is True
    bundle = tmp_path / "sample.zip"
    original = cli_module.unfold_pyramid
    requests = []

    def capture(piece, target, **kwargs):
        result = original(piece, target, **kwargs)
        requests.append((target, kwargs, result))
        return result

    monkeypatch.setattr(cli_module, "unfold_pyramid", capture)
    assert main(["net", str(project_path), "--output", str(bundle)]) == 0
    assert requests[0][0] == (8.0 if tab_sizing == "manual" else None)
    assert requests[0][1]["min_tab_width_mm"] == 3.0
    with ZipFile(bundle) as archive:
        saved = json.loads(archive.read("project.json"))
        assert saved["base_shape"] == "square"
        assert saved["tab_edge_clearance_mm"] == 3.5
        assert saved["tab_sizing"] == tab_sizing
        assert saved["min_tab_width_mm"] == 3.0
        net = json.loads(archive.read("net.json"))
        assert net["tab_edge_clearance_mm"] == 3.5
        assert net["tab_sizing"] == tab_sizing
        assert net["minimum_tab_width_mm"] == 3.0
        assert net["folded_tab_interference_verified"] is True
        assert net["folded_tab_interference_scope"] == "ideal_final_face_placement"
        assert net["physical_assembly_verified"] is False
        if tab_sizing == "manual":
            assert net["requested_tab_width_mm"] == 8.0
        else:
            assert 6.0 <= net["requested_tab_width_mm"] <= 12.0
        guide = archive.read("fabrication_guide.html").decode("utf-8")
        assert "3.5 mm" in guide
        assert "Glue area (mm²)" in guide
        assert f"{net['requested_tab_width_mm']:.2f} mm" in guide
        assert "Folded tabs checked: no overlaps in their final positions." in guide
        assert (
            "Sheet thickness, folding motion and glue access still need a physical test." in guide
        )
        svg_name = next(name for name in archive.namelist() if name.endswith(".svg"))
        svg_root = ET.fromstring(archive.read(svg_name))
        metadata = json.loads(svg_root.find("{http://www.w3.org/2000/svg}metadata").text)
        for key in (
            "tab_sizing",
            "requested_tab_width_mm",
            "minimum_tab_width_mm",
            "tab_widths_mm",
            "tab_average_depths_mm",
            "tab_hinge_lengths_mm",
            "tab_areas_mm2",
            "reduced_tab_seams",
            "folded_tab_interference_verified",
            "folded_tab_interference_scope",
            "physical_assembly_verified",
        ):
            assert metadata[key] == net[key]
    # The exporter reports the supplied evidence rather than substituting a
    # success flag or a fixed scope. Physical verification is never inferred.
    actual_net = requests[0][2]
    unchecked = replace(
        actual_net,
        metadata=actual_net.metadata
        | {
            "folded_tab_interference_verified": False,
            "folded_tab_interference_scope": "not_checked",
        },
    )
    unchecked_svg = ET.fromstring(export_net_svg(unchecked))
    unchecked_metadata = json.loads(unchecked_svg.find("{http://www.w3.org/2000/svg}metadata").text)
    assert unchecked_metadata["folded_tab_interference_verified"] is False
    assert unchecked_metadata["folded_tab_interference_scope"] == "not_checked"
    assert unchecked_metadata["physical_assembly_verified"] is False


def test_cli_bad_equation_returns_error(tmp_path, capsys):
    output = tmp_path / "project.json"
    output.write_text(Project(fz="sqrt(-1)").model_dump_json())
    assert main(["inspect", str(output)]) == 2
    assert "Error:" in capsys.readouterr().err


def test_cli_whole_artwork_kit_and_failed_sheet_fit(tmp_path):
    project_path = tmp_path / "project.json"
    project = Project(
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
    project_path.write_text(project.model_dump_json(), encoding="utf-8")
    output = tmp_path / "kit.zip"
    assert main(["sheets", str(project_path), "--output", str(output), "--no-rotate"]) == 0
    original = output.read_bytes()
    report_path = output.with_suffix(".validation.json")
    report = json.loads(report_path.read_text())
    assert report["net_check_passed"] and report["packing_check_passed"]
    assert report["valid_net_count"] == 4
    with ZipFile(output) as bundle:
        assert "sheets/mat_001.svg" in bundle.namelist()
        assert json.loads(bundle.read("settings.json"))["allow_rotate"] is False
    assert (
        main(
            [
                "sheets",
                str(project_path),
                "--output",
                str(output),
                "--sheet-width",
                "20",
                "--sheet-height",
                "20",
            ]
        )
        == 1
    )
    assert output.read_bytes() == original
    failed = json.loads(report_path.read_text())
    assert failed["net_check_passed"] and not failed["packing_check_passed"]
    assert failed["packing_errors"]

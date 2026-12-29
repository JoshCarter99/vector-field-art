"""Exported physical-trial evidence must stay blank, scoped and reproducible."""

import io
import json
from zipfile import ZipFile

import pytest

from vector_field_art import calibration_reports as reports
from vector_field_art.calibration import (
    CalibrationBook,
    CalibrationRecord,
    MaterialProfile,
    Measurements,
    PhysicalChecks,
    make_sample,
)
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.unfolding import unfold_pyramid


@pytest.fixture(scope="module")
def sample_data():
    artwork = build_artwork(
        Project(
            base_shape="square",
            board_width_mm=152.4,
            board_height_mm=203.2,
            columns=3,
            fx="0.2",
            fy="-0.1",
            fz="1",
            height_scale_mm=30,
        )
    )
    net = unfold_pyramid(artwork.pyramids[0])
    sample = make_sample(artwork, net)
    material = MaterialProfile(
        name="White stock",
        thickness_mm=0.3,
        scoring_tool="Scoring Stylus",
        material_setting="Medium Cardstock / default pressure",
        adhesive="PVA",
        score_side="Front",
        blade="Fine-Point",
        mat="StandardGrip",
        grain_or_finish="Uncoated; grain along sheet length",
    )
    return artwork, net, sample, material


def complete_record(sample, material, **changes):
    values = {
        name: getattr(sample, name)
        for name in ("import_width_mm", "import_height_mm", "base_edge_mm", "height_mm")
    }
    return CalibrationRecord(
        material=material,
        sample=sample,
        measurements=Measurements(**(values | changes)),
        checks=PhysicalChecks(**dict.fromkeys(PhysicalChecks.model_fields, "Pass")),
    )


def test_guided_zip_retains_existing_cut_package_and_adds_blank_reference(sample_data, monkeypatch):
    artwork, net, sample, material = sample_data
    original = reports.calibration_zip
    captured = []

    def capture(*args):
        payload = original(*args)
        captured.append(payload)
        return payload

    monkeypatch.setattr(reports, "calibration_zip", capture)
    payload = reports.guided_calibration_zip(artwork, net, material, sample)
    with ZipFile(io.BytesIO(payload)) as archive, ZipFile(io.BytesIO(captured[0])) as baseline:
        assert set(archive.namelist()) == set(baseline.namelist()) | {
            "calibration_reference.json",
            "physical_calibration_worksheet.html",
        }
        for filename in baseline.namelist():
            assert archive.read(filename) == baseline.read(filename)
        reference = json.loads(archive.read("calibration_reference.json"))
        assert reference["sample"] == sample.model_dump(mode="json")
        assert reference["material"] == material.model_dump(mode="json")
        assert reference["production_ready"] is False
        assert "measurements" not in reference
        assert "checks" not in reference
        worksheet = archive.read("physical_calibration_worksheet.html").decode()
        assert worksheet.count('<td class="blank"></td>') == 6
        assert "no measurements or physical checks have been recorded" in worksheet
        assert f"{sample.import_width_mm:.3f} × {sample.import_height_mm:.3f} mm" in worksheet
        assert "manually in Design Space" in worksheet
        assert "not the SVG page dimensions" in worksheet
        assert "does not approve the whole artwork or production export" in worksheet


def test_guided_zip_rejects_reference_from_another_trial(sample_data):
    artwork, net, sample, material = sample_data
    stale = sample.model_copy(update={"height_mm": sample.height_mm + 1})
    with pytest.raises(ValueError, match="reference changed"):
        reports.guided_calibration_zip(artwork, net, material, stale)


def test_report_derives_status_deviations_and_preserves_unknowns(sample_data):
    _, _, sample, material = sample_data
    passed = complete_record(sample, material)
    failed = complete_record(sample, material, height_mm=sample.height_mm + 2)
    incomplete = CalibrationRecord(material=material, sample=sample)
    book = CalibrationBook(material=material, records=[passed, failed, incomplete])
    report = reports.calibration_report_html(book)
    assert "Sample passed" in report
    assert "Needs attention" in report
    assert "Incomplete" in report
    assert "+2.000" in report
    assert "Not recorded" in report  # optional offsets and incomplete trial
    assert "Not checked" in report
    assert "Historical results retain their own setup" in report
    assert "does not approve the whole artwork or production export" in report
    changed = book.model_copy(update={"material": material.model_copy(update={"adhesive": "New"})})
    assert "differs from the current setup" in reports.calibration_report_html(changed)


def test_report_escapes_user_text_everywhere(sample_data):
    artwork, net, sample, material = sample_data
    injection = '<script>alert("trial")</script> & note'
    changed = material.model_copy(
        update={
            name: injection
            for name in (
                "name",
                "scoring_tool",
                "material_setting",
                "adhesive",
                "notes",
                "blade",
                "mat",
                "grain_or_finish",
            )
        }
    )
    record = CalibrationRecord(
        id=injection,
        material=changed,
        sample=sample.model_copy(update={"piece_id": injection}),
        notes=injection,
    )
    report = reports.calibration_report_html(CalibrationBook(material=changed, records=[record]))
    assert "<script>" not in report
    assert "&lt;script&gt;alert(&quot;trial&quot;)&lt;/script&gt; &amp; note" in report
    worksheet = reports._worksheet(changed, record.sample, net, artwork.project.draw_sample_ids)
    assert "<script>" not in worksheet
    assert "&lt;script&gt;" in worksheet

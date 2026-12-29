"""Physical evidence never carries approval to a different net or setup."""

from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
from pydantic import ValidationError

from vector_field_art import calibration
from vector_field_art.calibration import (
    CalibrationBook,
    CalibrationRecord,
    MaterialProfile,
    Measurements,
    PhysicalChecks,
    SampleSnapshot,
    assess_record,
    make_sample,
    recommend_samples,
    record_matches,
)
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.unfolding import unfold_pyramid


@pytest.fixture(scope="module")
def sample_fixture():
    artwork = build_artwork(
        Project(
            columns=3,
            board_width_mm=150,
            board_height_mm=200,
            fx="0",
            fy="0",
            fz="1",
            height_scale_mm=30,
        )
    )
    net = unfold_pyramid(artwork.pyramids[0])
    return artwork, net, make_sample(artwork, net)


@pytest.fixture
def passing_record(sample_fixture):
    _, _, sample = sample_fixture
    return CalibrationRecord(
        material=MaterialProfile(
            name="White card",
            thickness_mm=0.3,
            scoring_tool="Single scoring wheel",
            material_setting="Medium cardstock; default pressure",
            adhesive="PVA",
            score_side="Front",
        ),
        sample=sample,
        measurements=Measurements(
            **{
                field: getattr(sample, field)
                for field in ("import_width_mm", "import_height_mm", "base_edge_mm", "height_mm")
            }
        ),
        checks=PhysicalChecks(**{name: "Pass" for name in PhysicalChecks.model_fields}),
    )


def test_no_measurements_or_physical_checks_are_inferred(sample_fixture):
    _, _, sample = sample_fixture
    record = CalibrationRecord(material=MaterialProfile(), sample=sample)
    result = assess_record(record)
    assert result.status == "Incomplete"
    assert not result.production_ready
    assert record.measurements.height_mm is None
    assert record.checks.base_flat == "Not checked"
    assert any("thickness" in issue for issue in result.issues)
    assert any("relief height" in issue for issue in result.issues)
    assert any("handedness" in issue for issue in result.issues)


def test_pass_is_limited_to_one_sample_and_requires_direction_check(passing_record):
    result = assess_record(passing_record)
    assert result.status == "Sample passed"
    assert result.issues == ()
    assert result.production_ready is False
    assert passing_record.measurements.dx_mm is None
    checks = passing_record.checks.model_copy(update={"direction_correct": "Not checked"})
    assert (
        assess_record(passing_record.model_copy(update={"checks": checks})).status == "Incomplete"
    )


def test_failure_remains_visible_even_when_other_results_are_missing(passing_record):
    failed = passing_record.model_copy(update={"checks": PhysicalChecks(tabs_accessible="Fail")})
    result = assess_record(failed)
    assert result.status == "Needs attention"
    assert any("glue access: failed" in issue for issue in result.issues)
    assert any("Check clean cuts" in issue for issue in result.issues)


@pytest.mark.parametrize(
    "difference, expected", [(0.5, "Sample passed"), (0.501, "Needs attention")]
)
def test_dimension_tolerance_includes_its_boundary(passing_record, difference, expected):
    measurements = passing_record.measurements.model_copy(
        update={"base_edge_mm": passing_record.sample.base_edge_mm + difference}
    )
    result = assess_record(passing_record.model_copy(update={"measurements": measurements}))
    assert result.status == expected
    if expected == "Needs attention":
        assert "Cut base edge" in result.issues[0]


def test_optional_signed_offsets_are_checked_when_supplied(passing_record):
    measurements = passing_record.measurements.model_copy(update={"dx_mm": -5.0})
    result = assess_record(passing_record.model_copy(update={"measurements": measurements}))
    assert result.status == "Needs attention"
    assert "Tip X offset: -5.000 mm" in result.issues[0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0])
def test_invalid_measurements_and_thickness_are_rejected(bad):
    with pytest.raises(ValidationError):
        Measurements(height_mm=bad)
    with pytest.raises(ValidationError):
        MaterialProfile(thickness_mm=bad)


def test_untrusted_approval_fields_and_naive_timestamp_are_rejected(passing_record):
    payload = passing_record.model_dump()
    payload["status"] = "Sample passed"
    with pytest.raises(ValidationError, match="Extra inputs"):
        CalibrationRecord.model_validate(payload)
    payload.pop("status")
    payload["recorded_at"] = datetime(2026, 12, 3)
    with pytest.raises(ValidationError, match="timezone"):
        CalibrationRecord.model_validate(payload)
    with pytest.raises(ValidationError):
        CalibrationBook.model_validate({"schema_version": 99})
    with pytest.raises(ValidationError):
        PhysicalChecks(cut_clean="Automatically verified")


def test_json_roundtrip_preserves_actual_evidence_and_material(passing_record):
    book = CalibrationBook(material=passing_record.material, records=[passing_record])
    loaded = CalibrationBook.model_validate_json(book.model_dump_json(indent=2))
    assert loaded == book
    assert loaded.records[0].recorded_at.utcoffset() is not None
    assert assess_record(loaded.records[0]).status == "Sample passed"
    assert "production_ready" not in book.model_dump()
    assert "status" not in book.model_dump()["records"][0]
    with pytest.raises(ValidationError, match="unique"):
        CalibrationBook(material=passing_record.material, records=[passing_record, passing_record])


@pytest.mark.parametrize(
    "update",
    [
        {"thickness_mm": 0.4},
        {"scoring_tool": "Stylus"},
        {"mirrored": True},
        {"adhesive": "Different glue"},
        {"mat": "Different grip"},
    ],
)
def test_material_changes_cannot_reuse_a_sample_pass(passing_record, update):
    assert record_matches(passing_record, passing_record.material, passing_record.sample)
    changed = passing_record.material.model_copy(update=update)
    assert not record_matches(passing_record, changed, passing_record.sample)
    # Historical evidence remains valid as a record of the old setup.
    assert assess_record(passing_record).status == "Sample passed"


def test_net_sheet_algorithm_and_project_changes_have_distinct_snapshots(
    sample_fixture, passing_record, monkeypatch
):
    artwork, net, sample = sample_fixture
    assert make_sample(artwork, net) == sample
    variants = [make_sample(artwork, net, margin_mm=4)]
    # An outline change must invalidate the trial even if every metadata value
    # and its axis-aligned dimensions stay unchanged.
    moved = replace(net, outline=net.outline + [0.01, 0])
    variants.append(make_sample(artwork, moved))
    changed_project = artwork.project.model_copy(update={"tab_edge_clearance_mm": 2.5})
    variants.append(make_sample(replace(artwork, project=changed_project), net))
    monkeypatch.setattr(calibration, "NET_ALGORITHM_VERSION", "next-algorithm")
    variants.append(make_sample(artwork, net))
    for variant in variants:
        assert variant.net_fingerprint != sample.net_fingerprint
        assert not record_matches(passing_record, passing_record.material, variant)


def test_export_rotation_is_reflected_in_expected_imported_dimensions(sample_fixture):
    artwork, net, sample = sample_fixture
    width, height = np.ptp(net.outline, axis=0)
    rotated = make_sample(artwork, net, height + 0.2, width + 0.2, 0.1)
    assert rotated.import_width_mm == pytest.approx(height)
    assert rotated.import_height_mm == pytest.approx(width)
    assert rotated.net_fingerprint != sample.net_fingerprint
    invalid = rotated.model_dump()
    invalid["sheet_width_mm"] = 5
    with pytest.raises(ValidationError, match="fit"):
        SampleSnapshot.model_validate(invalid)


def test_recommendations_deduplicate_identical_extremes(sample_fixture):
    artwork, _, _ = sample_fixture
    recommendations = recommend_samples(artwork)
    assert len(recommendations) == 1
    assert recommendations[0].index == 0
    assert recommendations[0].reasons == ("Least lean", "Shortest", "Tallest", "Most leaning")


def test_recommendations_select_real_extremes_without_inventing_upright_samples():
    artwork = build_artwork(Project(columns=4))
    recommendations = recommend_samples(artwork)
    assert len({item.index for item in recommendations}) == len(recommendations)
    displacements = np.array([piece.displacement for piece in artwork.pyramids])
    height = displacements[:, 2]
    lean = np.arctan2(np.linalg.norm(displacements[:, :2], axis=1), height)
    expected = {
        "Least lean": int(np.argmin(lean)),
        "Shortest": int(np.argmin(height)),
        "Tallest": int(np.argmax(height)),
        "Most leaning": int(np.argmax(lean)),
    }
    actual = {reason: item.index for item in recommendations for reason in item.reasons}
    assert actual == expected
    for recommendation in recommendations:
        assert recommendation.piece_id == artwork.pyramids[recommendation.index].id


def test_trimmed_calibration_uses_highest_rim_and_opening_centre():
    artwork = build_artwork(Project(tip_trim_mm=0.5))
    piece = next(p for p in artwork.pyramids if p.id == "R008-C004")
    net = unfold_pyramid(piece, tip_trim_mm=0.5)
    sample = make_sample(artwork, net)
    rim = piece.tip_rim(0.5)
    np.testing.assert_allclose(np.linalg.norm(rim - piece.apex, axis=1), 0.5)
    assert sample.height_mm == pytest.approx(rim[:, 2].max() - piece.centre[2])
    assert sample.height_mm < piece.displacement[2]
    assert (sample.dx_mm, sample.dy_mm) == pytest.approx((rim.mean(axis=0) - piece.centre)[:2])

"""Whole-artwork gates, exact source geometry and resumable work."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import pytest

from vector_field_art import fabrication as module
from vector_field_art.collision import CollisionReport
from vector_field_art.fabrication import FabricationJob, validate_net_geometry
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.packing import SheetSettings
from vector_field_art.unfolding import unfold_pyramid


@pytest.fixture(params=["square", "hexagon"], scope="module")
def example(request):
    artwork = build_artwork(
        Project(
            base_shape=request.param,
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
    source = unfold_pyramid(artwork.pyramids[0], min_tab_width_mm=3)
    return artwork, source


def clone(source, piece):
    return replace(source, metadata=deepcopy(source.metadata) | {"piece_id": piece.id})


@pytest.fixture
def quick_job(example, monkeypatch):
    artwork, source = example
    monkeypatch.setattr(module, "unfold_pyramid", lambda piece, *a, **kw: clone(source, piece))
    return FabricationJob(artwork, SheetSettings())


def test_all_pieces_and_tabs_are_verified_before_packing(quick_job):
    result = quick_job.run()
    assert result["error"] is None
    assert result["status"] == "Ready to export", result
    report = result["validation"]
    assert report["completed"] and report["geometric_check_passed"] and report["net_check_passed"]
    assert report["packing_check_passed"] and report["valid_net_count"] == result["total"]
    assert report["production_ready"] is False
    assert {p.piece_id for p in result["layout"].placements} == {
        p.id for p in quick_job.artwork.pyramids
    }


def test_net_checker_rejects_changed_face_lengths_and_missing_folds(example):
    artwork, net = example
    piece = artwork.pyramids[0]
    assert validate_net_geometry(piece, net, artwork.project) == []
    faces = deepcopy(net.faces)
    faces["side_0"][0] += [1, 0]
    assert any(
        "lengths" in x
        for x in validate_net_geometry(piece, replace(net, faces=faces), artwork.project)
    )
    assert validate_net_geometry(
        piece, replace(net, score_segments=net.score_segments[:-1]), artwork.project
    )
    tabs = {k: v * 0.01 for k, v in net.tabs.items()}
    assert validate_net_geometry(piece, replace(net, tabs=tabs), artwork.project)


def test_net_checker_rejects_shifted_or_duplicate_hinges_even_with_same_count(example):
    artwork, net = example
    piece = artwork.pyramids[0]
    shifted = list(deepcopy(net.score_segments))
    shifted[0] = tuple(point + [0.2, 0.1] for point in shifted[0])
    duplicated = list(deepcopy(net.score_segments))
    duplicated[0] = deepcopy(duplicated[1])
    for segments in (shifted, duplicated):
        errors = validate_net_geometry(
            piece, replace(net, score_segments=tuple(segments)), artwork.project
        )
        assert any("hinge exactly once" in error for error in errors)


def test_one_failed_net_blocks_all_sheets_but_other_pieces_are_checked(
    quick_job, monkeypatch, example
):
    source = example[1]
    failed = quick_job.artwork.pyramids[1].id

    def unfold(piece, *args, **kwargs):
        if piece.id == failed:
            raise ValueError("Unusable glue tab")
        return clone(source, piece)

    monkeypatch.setattr(module, "unfold_pyramid", unfold)
    result = quick_job.run()
    assert result["checked_nets"] == result["total"]
    assert result["validation"]["net_failures"] == {failed: "Unusable glue tab"}
    assert result["layout"] is None


def test_incomplete_geometry_blocks_unfolding(quick_job, monkeypatch):
    monkeypatch.setattr(
        module, "validate_artwork", lambda *a, **kw: CollisionReport(0, (), False, "budget")
    )
    monkeypatch.setattr(
        module, "unfold_pyramid", lambda *a, **kw: pytest.fail("No unchecked geometry export")
    )
    result = quick_job.run()
    assert not result["validation"]["completed"]
    assert result["checked_nets"] == 0 and result["layout"] is None


def test_real_overlap_blocks_layout():
    artwork = build_artwork(
        Project(
            base_shape="square",
            board_width_mm=100,
            board_height_mm=100,
            columns=2,
            margin_mm=5,
            base_gap_mm=2,
            fx="-10*x",
            fy="0",
            fz="1",
            height_scale_mm=25,
        )
    )
    result = FabricationJob(artwork, SheetSettings()).run()
    assert not result["validation"]["geometric_check_passed"]
    assert result["layout"] is None


def test_cancel_resume_keeps_checked_nets_and_thread_start_is_exclusive(
    quick_job, monkeypatch, example
):
    calls = []
    entered, release = Event(), Event()
    source = example[1]

    def unfold(piece, *args, **kwargs):
        calls.append(piece.id)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return clone(source, piece)

    monkeypatch.setattr(module, "unfold_pyramid", unfold)
    quick_job.start()
    assert entered.wait(5)
    with pytest.raises(ValueError, match="already"):
        quick_job.start()
    quick_job.cancel()
    release.set()
    quick_job._thread.join(10)
    assert quick_job.snapshot()["status"] == "Cancelled"
    assert quick_job.snapshot()["valid_nets"] == 1
    result = quick_job.run()
    assert result["status"] == "Ready to export"
    assert len(calls) == len(set(calls)) == result["total"]


def test_repack_reuses_nets_but_changed_design_does_not(quick_job, monkeypatch):
    assert quick_job.run()["status"] == "Ready to export"
    new = FabricationJob(quick_job.artwork, SheetSettings(width_mm=200))
    new.reuse_checked_nets(quick_job)
    monkeypatch.setattr(
        module, "unfold_pyramid", lambda *a, **kw: pytest.fail("Should reuse valid net")
    )
    assert new.run()["status"] == "Ready to export"
    project = Project(**(quick_job.artwork.project.model_dump() | {"height_scale_mm": 30}))
    different = FabricationJob(build_artwork(project), SheetSettings())
    different.reuse_checked_nets(quick_job)
    assert different.snapshot()["valid_nets"] == 0


def test_oversized_sheet_failure_identifies_piece_without_scaling(quick_job):
    quick_job.settings = SheetSettings(width_mm=20, height_mm=20)
    result = quick_job.run()
    assert result["validation"]["net_check_passed"]
    assert "requires" in result["validation"]["packing_errors"][0]
    assert result["layout"] is None

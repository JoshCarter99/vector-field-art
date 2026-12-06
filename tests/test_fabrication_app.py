"""App controls cannot expose stale or partially checked cutting plans."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from vector_field_art import fabrication as module
from vector_field_art.fabrication import FabricationJob
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.packing import SheetSettings
from vector_field_art.unfolding import unfold_pyramid

APP = Path(__file__).parents[1] / "src/vector_field_art/ui/app.py"


def widget(app, kind, label):
    return next(w for w in getattr(app, kind) if w.label == label)


def downloads(app):
    return {w.proto.label for w in app.get("download_button")}


@pytest.fixture
def app(monkeypatch):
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
    artwork = build_artwork(project)
    net = unfold_pyramid(artwork.pyramids[0])
    monkeypatch.setattr(
        module,
        "unfold_pyramid",
        lambda p, *a, **kw: replace(net, metadata=deepcopy(net.metadata) | {"piece_id": p.id}),
    )
    # Deterministic UI test; real threaded cancellation is tested in test_fabrication.
    monkeypatch.setattr(FabricationJob, "start", lambda self: self.run())
    instance = AppTest.from_file(str(APP), default_timeout=45)
    instance.session_state["project_json"] = project.model_dump_json()
    instance.session_state["editor_version"] = 1
    instance.run()
    assert not instance.exception
    return instance


def test_complete_job_previews_and_packages_but_changed_settings_hide_downloads(app):
    assert "Cutting sheets" in {t.label for t in app.tabs}
    assert "Download this cutting sheet" not in downloads(app)
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    assert not app.exception
    assert widget(app, "metric", "Verified pieces").value == "4"
    assert "Download this cutting sheet" in downloads(app)
    assert "Download whole-artwork cutting kit" not in downloads(app)
    widget(app, "button", "Build whole-artwork download").click().run()
    assert not app.exception
    assert "Download whole-artwork cutting kit" in downloads(app)
    widget(app, "number_input", "Space between cut pieces (mm)").set_value(4.0).run()
    assert not app.exception
    assert "Download this cutting sheet" not in downloads(app)
    assert "Download whole-artwork cutting kit" not in downloads(app)
    assert any("settings changed" in w.value for w in app.info)
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    assert not app.exception
    assert "Download this cutting sheet" in downloads(app)
    assert (
        app.session_state["fabrication_job"].snapshot()["validation"]["settings"]["spacing_mm"] == 4
    )


def test_changed_design_and_failed_sheet_fit_cannot_expose_old_exports(app):
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    widget(app, "number_input", "Height scale (mm)").set_value(30.0)
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert "Download this cutting sheet" not in downloads(app)
    widget(app, "number_input", "Cutting sheet width (mm)").set_value(20.0)
    widget(app, "number_input", "Cutting sheet height (mm)").set_value(20.0).run()
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    assert not app.exception
    assert "Download whole-artwork check report" in downloads(app)
    assert "Download this cutting sheet" not in downloads(app)


def test_cancelled_job_offers_resume_not_export(app):
    project = Project.model_validate_json(app.session_state["project_json"])
    job = FabricationJob(build_artwork(project), SheetSettings())
    job._status = "Cancelled"
    app.session_state["fabrication_job"] = job
    app.run()
    assert not app.exception
    assert widget(app, "button", "Resume preparation")
    assert "Download this cutting sheet" not in downloads(app)
    widget(app, "button", "Resume preparation").click().run()
    assert not app.exception
    assert "Download this cutting sheet" in downloads(app)


def test_label_settings_hide_stale_kit_and_reuse_verified_nets(app):
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    job = app.session_state["fabrication_job"]
    widget(app, "button", "Build whole-artwork download").click().run()
    assert "Download whole-artwork cutting kit" in downloads(app)
    widget(app, "number_input", "Pen line width (mm)").set_value(1.0).run()
    assert not app.exception
    assert any("too broad" in value.value for value in app.error)
    assert "Download whole-artwork cutting kit" not in downloads(app)
    assert "Download this cutting sheet" not in downloads(app)
    widget(app, "checkbox", "Draw IDs and orientation marks on bases").uncheck().run()
    assert not app.exception
    assert "Download this cutting sheet" in downloads(app)
    assert "Download whole-artwork cutting kit" not in downloads(app)
    assert app.session_state["fabrication_job"] is job
    widget(app, "button", "Build whole-artwork download").click().run()
    assert "Download whole-artwork cutting kit" in downloads(app)


def test_assembly_lookup_and_template_settings_cannot_show_stale_files(app):
    assert "Assembly map" in {tab.label for tab in app.tabs}
    assert widget(app, "metric", "Cutting sheet").value == "Not prepared"
    widget(app, "button", "Validate artwork and prepare sheets").click().run()
    assert not app.exception
    assert widget(app, "metric", "Cutting sheet").value == "001"
    widget(app, "selectbox", "Find piece by ID").select("R002-C002").run()
    assert float(widget(app, "metric", "Board centre X").value.split()[0]) > 50
    assert float(widget(app, "metric", "Board centre Y").value.split()[0]) > 50
    widget(app, "checkbox", "Preview a registration tile").check().run()
    assert not app.exception
    widget(app, "button", "Build assembly template download").click().run()
    assert not app.exception
    assert "Download assembly template kit" in downloads(app)
    widget(app, "number_input", "Template overlap (mm)").set_value(20.0).run()
    assert "Download assembly template kit" not in downloads(app)
    widget(app, "number_input", "Space between cut pieces (mm)").set_value(4.0).run()
    assert widget(app, "metric", "Cutting sheet").value == "Not prepared"
    widget(app, "button", "Build assembly template download").click().run()
    assert "Download assembly template kit" in downloads(app)
    widget(app, "number_input", "Height scale (mm)").set_value(30.0)
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert "Download assembly template kit" not in downloads(app)

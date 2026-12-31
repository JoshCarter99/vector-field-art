"""Exercise the actual Streamlit app through its public testing interface."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from vector_field_art.models import Project
from vector_field_art.ui import app as ui_module

APP_PATH = Path(__file__).parents[1] / "src" / "vector_field_art" / "ui" / "app.py"


def widget(app, kind, label):
    return next(element for element in getattr(app, kind) if element.label == label)


def download_labels(app):
    return {element.proto.label for element in app.get("download_button")}


def artwork_chart(app):
    return app.get("bidi_component")[0].proto


def artwork_spec(app):
    chart = artwork_chart(app)
    return json.loads(chart.json or chart.mixed.json)["figure"]


@pytest.fixture
def app():
    instance = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not instance.exception
    return instance


def test_starts_with_editable_portrait_dimensions_and_correct_metrics(app):
    assert widget(app, "number_input", "Artwork width (inches)").value == 35
    assert widget(app, "number_input", "Artwork height (inches)").value == 50
    assert widget(app, "radio", "Input units").value == "inches"
    assert widget(app, "number_input", "Tab edge clearance (mm)").value == 2.0
    assert widget(app, "selectbox", "Tab sizing").value == "Automatic"
    assert widget(app, "number_input", "Manual target tab depth (mm)").value == 4.0
    assert widget(app, "number_input", "Minimum usable tab depth (mm)").value == 3.0
    assert widget(app, "metric", "Pyramids").value == "697"
    assert widget(app, "metric", "Maximum relief").value == "99.9 mm"
    assert {"Save current project", "Download piece measurements"} <= download_labels(app)
    assert any("not been checked" in message.value for message in app.info)
    assert not app.error


def test_field_menu_applies_saved_designs_and_refreshes_the_editor(app):
    expected = [
        "Swirl",
        "Orbit",
        "Eddy Garden",
        "Woven Currents",
        "Warped Eddies",
        "Confluence",
        "Scattered Vortices",
        "Estuary",
        "Interference",
        "Braided Eddies",
        "Double Slit",
        "Duck Wake",
        "Electric Dipole",
        "Twin Currents",
        "Quantum Probability",
        "Resonant Membrane",
        "Crossing Seas",
        "Interference - Metamorphosis",
        "Eddy Garden - Unravelling",
        "Migration",
        "Fault Lines",
        "Tidal Mosaic",
        "Double Slit - Wavefronts",
        "Crossing Seas - Shoals",
        "Resonant Membrane - Trio",
        "Diagonal Swell",
        "Chevron Cascade",
        "Diagonal Swell - Riptide",
        "Chevron Cascade - Plume",
        "Silk Ribbon",
        "Iris",
        "Royal Fern",
        "Pas de Deux",
        "Breakers",
        "Slipstream",
        "Crosscurrent",
        "Umbra",
        "High Vault",
        "Selvedge",
        "Rift",
        "Firewheel",
        "October Gale",
        "Twin Systems",
        "Pacific Arc",
        "Gulf Stream",
        "Breach",
        "Folded Earth",
        "Katrina",
    ]
    assert widget(app, "selectbox", "Field preset").options == expected
    original = app.session_state["project_json"]
    widget(app, "selectbox", "Field preset").select("Warped Eddies").run()
    assert app.session_state["project_json"] == original  # Browse before applying.
    app.session_state["collision_result"] = ("old-project", None, 0)
    app.session_state["sample_key"] = ("old-project", 0)
    widget(app, "button", "Use field preset").click().run()
    assert not app.exception
    assert not app.error
    assert "collision_result" not in app.session_state
    assert "sample_key" not in app.session_state
    assert widget(app, "selectbox", "Field preset").value == "Warped Eddies"
    assert widget(app, "selectbox", "Base shape").value == "Hexagon"
    assert widget(app, "text_input", "Project name").value == "Warped Eddies"
    assert widget(app, "metric", "Pyramids").value == "697"
    assert (
        widget(app, "number_input", "Horizontal scale (mm)").value
        == ui_module.FIELD_PRESETS["Warped Eddies"].project.horizontal_scale_mm
    )
    assert widget(app, "number_input", "Height scale (mm)").value == 60
    assert widget(app, "number_input", "Height offset (mm)").value == 40

    widget(app, "selectbox", "Field preset").select("Orbit").run()
    widget(app, "button", "Use field preset").click().run()
    assert not app.exception
    assert not app.error
    assert widget(app, "selectbox", "Base shape").value == "Hexagon"
    assert widget(app, "text_input", "Project name").value == "Orbit"
    assert widget(app, "metric", "Pyramids").value == "697"
    assert widget(app, "number_input", "Artwork width (inches)").value == 35
    assert widget(app, "number_input", "Artwork height (inches)").value == 50


def test_preset_link_initialises_once():
    app = AppTest.from_file(str(APP_PATH), default_timeout=45)
    app.query_params["preset"] = "Slipstream"
    app.run()
    assert widget(app, "selectbox", "Field preset").value == "Slipstream"
    assert widget(app, "metric", "Pyramids").value == "702"
    assert widget(app, "text_input", "Project name").value == "Slipstream"
    widget(app, "text_input", "Project name").set_value("My version")
    widget(app, "button", "Generate artwork").click().run()
    assert widget(app, "text_input", "Project name").value == "My version"


def test_fixed_presets_lock_the_grid_and_leave_fabrication_editable(app):
    for name, preset in ui_module.FIELD_PRESETS.items():
        if preset.project.tips_mm is None:
            continue
        widget(app, "selectbox", "Field preset").select(name).run()
        widget(app, "button", "Use field preset").click().run()
        assert not app.exception and not app.error
        assert widget(app, "text_input", "Project name").value == name
        if preset.project.allow_overhang:
            assert widget(app, "checkbox", "Allow tips beyond the board").value
        if preset.data_note:
            assert any(preset.source in item.value for item in app.markdown)
        assert widget(app, "metric", "Pyramids").value == "702"
        for label, value in (
            ("Artwork width (inches)", 35),
            ("Artwork height (inches)", 55),
            ("Pyramids across a full row", 20),
        ):
            control = widget(app, "number_input", label)
            assert control.disabled and control.value == value
        assert not any(item.label.startswith("Fx") for item in app.text_input)
    widget(app, "number_input", "Physical tip trim (mm)").set_value(0.45)
    widget(app, "button", "Generate artwork").click().run()
    saved = Project.model_validate_json(app.session_state["project_json"])
    assert saved.tips_mm and saved.tip_trim_mm == 0.45
    widget(app, "selectbox", "Field preset").select("Diagonal Swell").run()
    widget(app, "button", "Use field preset").click().run()
    assert not widget(app, "number_input", "Artwork height (inches)").disabled
    assert any(item.label.startswith("Fx") for item in app.text_input)
    assert not app.exception and not app.error


def test_unit_change_converts_existing_dimensions_and_saves_submitted_mm(app):
    widget(app, "radio", "Input units").set_value("mm").run()
    assert not app.exception
    assert widget(app, "number_input", "Artwork width (mm)").value == 889
    assert widget(app, "number_input", "Artwork height (mm)").value == 1270
    widget(app, "number_input", "Artwork width (mm)").set_value(610.0)
    widget(app, "number_input", "Artwork height (mm)").set_value(914.0)
    widget(app, "number_input", "Pyramids across a full row").set_value(7)
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    saved = json.loads(app.session_state["project_json"])
    assert saved["board_width_mm"] == 610
    assert saved["board_height_mm"] == 914
    assert saved["columns"] == 7
    assert saved["display_units"] == "mm"
    assert widget(app, "metric", "Pyramids").value != "697"
    widget(app, "radio", "Input units").set_value("inches").run()
    assert not app.exception
    assert widget(app, "number_input", "Artwork width (inches)").value == pytest.approx(
        610 / 25.4, abs=1e-5
    )
    assert widget(app, "number_input", "Artwork height (inches)").value == pytest.approx(
        914 / 25.4, abs=1e-5
    )
    # Switching display controls does not mutate the committed physical design.
    assert json.loads(app.session_state["project_json"])["board_width_mm"] == 610


def test_invalid_equation_surfaces_piece_ids_and_preserves_last_saved_design(app):
    saved_before = app.session_state["project_json"]
    widget(app, "text_input", "Fx — horizontal direction").set_value("sqrt(-1)")
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert any("Fx:" in message.value and "R001-C001" in message.value for message in app.error)
    assert app.session_state["project_json"] == saved_before
    assert not app.metric  # Failed input is not presented as freshly generated geometry.
    widget(app, "text_input", "Fx — horizontal direction").set_value("0")
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert not app.error
    assert json.loads(app.session_state["project_json"])["fx"] == "0"
    assert widget(app, "metric", "Maximum X offset").value == "0.0 mm"


def test_default_lighting_and_single_ivory_colour_picker(app):
    assert ui_module.STUDIO_LIGHTING == ui_module.Lighting(90, 78, 0.25, 1)
    assert not any(w.label == "Artwork colour" for w in app.selectbox)
    assert widget(app, "selectbox", "Lighting preset").value == "Studio default"
    assert widget(app, "slider", "Light direction (°)").value == 90
    assert widget(app, "slider", "Angle above the board (°)").value == 78
    assert widget(app, "slider", "Fill light").value == 0.25
    assert not any(w.label == "Main light strength" for w in app.slider)
    assert widget(app, "selectbox", "Display").options == ["Pyramids", "Vectors"]
    assert widget(app, "color_picker", "Artwork colour").value == "#d7d2c5"
    app.session_state["collision_result"] = ("existing-check", None, 0)
    original = artwork_spec(app)
    chart_id = artwork_chart(app).id
    saved = app.session_state["project_json"]
    widget(app, "color_picker", "Artwork colour").set_value("#936a45").run()
    assert not app.exception
    changed = artwork_spec(app)
    assert changed["data"][0]["facecolor"] != original["data"][0]["facecolor"]
    assert changed["layout"] == original["layout"]
    assert artwork_chart(app).id == chart_id
    assert app.session_state["project_json"] == saved
    assert app.session_state["collision_result"][0] == "existing-check"
    for before, after in zip(original["data"], changed["data"]):
        for axis in ("x", "y", "z"):
            assert before[axis] == after[axis]
    widget(app, "selectbox", "Surface").select("Height").run()
    assert artwork_spec(app)["data"] != changed["data"]
    widget(app, "selectbox", "Surface").select("Solid colour").run()
    assert artwork_spec(app) == changed
    widget(app, "slider", "Light direction (°)").set_value(20.0).run()
    assert artwork_spec(app)["data"] != changed["data"]
    assert artwork_spec(app)["layout"] == changed["layout"]
    widget(app, "selectbox", "Lighting preset").select("Upper left").run()
    assert widget(app, "slider", "Light direction (°)").value == 135
    widget(app, "selectbox", "Lighting preset").select("Studio default").run()
    assert artwork_spec(app) == changed


def test_only_explicit_camera_choice_changes_view_revision(app):
    original = artwork_spec(app)
    chart_id = artwork_chart(app).id
    widget(app, "selectbox", "Camera").select("Top").run()
    top = artwork_spec(app)
    assert top["layout"]["uirevision"] != original["layout"]["uirevision"]
    widget(app, "selectbox", "Camera").select("Perspective").run()
    widget(app, "number_input", "Pyramids across a full row").set_value(10)
    widget(app, "button", "Generate artwork").click().run()
    assert artwork_spec(app)["layout"]["uirevision"] == original["layout"]["uirevision"]
    widget(app, "selectbox", "Field preset").select("Eddy Garden").run()
    widget(app, "button", "Use field preset").click().run()
    widget(app, "selectbox", "Display").select("Vectors").run()
    assert not app.exception
    assert artwork_spec(app)["layout"]["uirevision"] == original["layout"]["uirevision"]
    assert artwork_chart(app).id == chart_id


@pytest.mark.parametrize("base_shape", ["Hexagon", "Square"])
def test_checks_sample_exports_and_shape_invalidation(app, base_shape):
    widget(app, "selectbox", "Base tabs").select("mounting")
    widget(app, "selectbox", "Base shape").select(base_shape)
    widget(app, "number_input", "Artwork width (inches)").set_value(6.0)
    widget(app, "number_input", "Artwork height (inches)").set_value(8.0)
    widget(app, "number_input", "Pyramids across a full row").set_value(3)
    widget(app, "number_input", "Height scale (mm)").set_value(30.0)
    widget(app, "number_input", "Tab edge clearance (mm)").set_value(3.5)
    assert widget(app, "checkbox", "Draw IDs on sample bases").value
    assert widget(app, "number_input", "Tip tab setback (mm)").value == 0.0
    assert widget(app, "number_input", "Score setback (mm)").value == 0.75
    assert widget(app, "number_input", "Physical tip trim (mm)").value == 0.3
    widget(app, "number_input", "Tip tab setback (mm)").set_value(0.2)
    widget(app, "number_input", "Score setback (mm)").set_value(0.8)
    widget(app, "number_input", "Physical tip trim (mm)").set_value(0.4)
    widget(app, "number_input", "Base panel inset (mm)").set_value(0.15)
    widget(app, "selectbox", "Tab sizing").select("Manual")
    widget(app, "number_input", "Manual target tab depth (mm)").set_value(8.0)
    widget(app, "number_input", "Minimum usable tab depth (mm)").set_value(3.0)
    widget(app, "text_input", "Fx — horizontal direction").set_value("0")
    widget(app, "text_input", "Fy — vertical direction on board").set_value("0")
    widget(app, "text_input", "Fz — relief from board").set_value("1")
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert widget(app, "metric", "Maximum relief").value == "30.0 mm"
    assert json.loads(app.session_state["project_json"])["base_shape"] == base_shape.lower()
    assert widget(app, "selectbox", "Base shape").value == base_shape
    assert json.loads(app.session_state["project_json"])["tab_edge_clearance_mm"] == 3.5
    saved = json.loads(app.session_state["project_json"])
    assert saved["tip_setback_mm"] == 0.2
    assert saved["score_setback_mm"] == 0.8
    assert saved["tip_trim_mm"] == 0.4
    assert saved["base_style"] == "mounting"
    assert saved["base_inset_mm"] == 0.15
    assert (saved["tab_sizing"], saved["tab_width_mm"], saved["min_tab_width_mm"]) == (
        "manual",
        8,
        3,
    )
    if base_shape == "Square":
        assert widget(app, "metric", "Pyramids").value == "12"
        assert any("Square bases" in element.value for element in app.markdown)

    widget(app, "button", "Check overlaps and clearance").click().run()
    assert not app.exception
    report_hash, report, elapsed = app.session_state["collision_result"]
    assert report.passed
    assert elapsed >= 0
    assert any("ideal clearance" in message.value for message in app.success)
    assert "Download check report" in download_labels(app)

    widget(app, "button", "Generate fold sample").click().run()
    assert not app.exception
    assert not app.error
    assert {"Download calibration SVG", "Download sample with instructions"} <= download_labels(app)
    assert any("physical assembly" in message.value for message in app.warning)
    assert app.session_state["sample_key"][0] == report_hash
    widget(app, "toggle", "Zoom in on tip").set_value(True).run()
    assert not app.exception and not app.error
    assert any(
        "Glue tab 0.40 mm" in c.value and "Face scores 0.80 mm" in c.value for c in app.caption
    )
    assert any("at least 3.5 mm" in message.value for message in app.caption)
    assert any(
        "Folded tabs checked: no overlaps in their final positions." in message.value
        for message in app.caption
    )
    assert any("folding motion and glue access" in message.value for message in app.warning)
    assert widget(app, "metric", "Target tab depth").value == "8.00 mm"
    assert widget(app, "metric", "Minimum usable depth").value == "3.00 mm"
    sample_tab = next(tab for tab in app.tabs if tab.label == "Cut & fold sample")
    assert "Glue area (mm²)" in sample_tab.dataframe[0].value.columns

    new_shape = "Square" if base_shape == "Hexagon" else "Hexagon"
    widget(app, "selectbox", "Base shape").select(new_shape)
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert json.loads(app.session_state["project_json"])["base_shape"] == new_shape.lower()
    assert "collision_result" not in app.session_state
    assert "sample_key" not in app.session_state
    assert "Download check report" not in download_labels(app)
    assert "Download calibration SVG" not in download_labels(app)
    assert any("not been checked" in message.value for message in app.info)


def test_ui_automatic_net_ignores_saved_legacy_manual_target(monkeypatch):
    project = Project(
        base_shape="square",
        board_width_mm=152.4,
        board_height_mm=203.2,
        columns=3,
        fx="0",
        fy="0",
        fz="1",
        height_scale_mm=30,
        tab_sizing="auto",
        tab_width_mm=4.0,
        min_tab_width_mm=3.0,
    )
    original = ui_module.unfold_pyramid
    requests = []

    def capture(piece, target, **kwargs):
        requests.append((target, kwargs))
        return original(piece, target, **kwargs)

    monkeypatch.setattr(ui_module, "unfold_pyramid", capture)
    ui_module._net.clear()
    net = ui_module._net(project.model_dump_json(), 0)
    assert requests[0][0] is None
    assert requests[0][1]["min_tab_width_mm"] == 3.0
    assert net.metadata["tab_sizing"] == "auto"
    assert 6 <= net.metadata["requested_tab_width_mm"] <= 12
    assert net.metadata["requested_tab_width_mm"] != 4.0
    ui_module._net.clear()


def test_net_cache_recomputes_after_algorithm_upgrade(monkeypatch):
    serialized = Project(columns=3).model_dump_json()
    current_version = ui_module.NET_ALGORITHM_VERSION
    calls = []

    def generated(*args, **kwargs):
        calls.append(ui_module.NET_ALGORITHM_VERSION)
        return {"algorithm": ui_module.NET_ALGORITHM_VERSION}

    monkeypatch.setattr(ui_module, "unfold_pyramid", generated)
    ui_module._net.clear()
    try:
        monkeypatch.setattr(ui_module, "NET_ALGORITHM_VERSION", "previous")
        old = ui_module._net(serialized, 0, "previous")
        monkeypatch.setattr(ui_module, "NET_ALGORITHM_VERSION", current_version)
        new = ui_module._net(serialized, 0, current_version)
        assert old != new
        assert new == {"algorithm": current_version}
        assert ui_module._net(serialized, 0, current_version) == new
        assert calls == ["previous", current_version]
    finally:
        ui_module._net.clear()

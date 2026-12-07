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


def test_lighting_changes_preview_without_changing_design_or_validation(app):
    saved = app.session_state["project_json"]
    widget(app, "button", "Check overlaps and clearance").click().run()
    report_hash, report, _ = app.session_state["collision_result"]
    original = artwork_spec(app)
    chart_id = artwork_chart(app).id
    widget(app, "selectbox", "Lighting preset").select("Low side light").run()
    assert not app.exception
    assert widget(app, "slider", "Light direction (°)").value == 180
    assert widget(app, "slider", "Angle above the board (°)").value == 12
    assert widget(app, "slider", "Fill light").value == 0.1
    changed = artwork_spec(app)
    assert artwork_chart(app).id == chart_id
    assert changed["data"] != original["data"]
    assert changed["layout"]["uirevision"] == original["layout"]["uirevision"]
    widget(app, "slider", "Light direction (°)").set_value(-45.0).run()
    assert not app.exception
    assert app.session_state["project_json"] == saved
    assert app.session_state["collision_result"][0] == report_hash
    assert app.session_state["collision_result"][1] == report
    widget(app, "selectbox", "Lighting preset").select("Diffuse room").run()
    assert not app.exception
    assert widget(app, "slider", "Light direction (°)").value == 135
    assert widget(app, "slider", "Fill light").value == 0.85


def test_artwork_colours_preserve_geometry_checks_and_lighting_across_surface_modes(app):
    assert widget(app, "selectbox", "Surface").value == "Solid colour"
    assert widget(app, "selectbox", "Artwork colour").value == "Ivory"
    assert widget(app, "color_picker", "Custom colour").disabled
    assert widget(app, "color_picker", "Custom colour").value == "#3f6faf"
    widget(app, "button", "Check overlaps and clearance").click().run()
    widget(app, "selectbox", "Lighting preset").select("Upper right").run()
    saved_project = app.session_state["project_json"]
    saved_report = app.session_state["collision_result"]
    saved_lighting = {element.label: element.value for element in app.slider}

    def figure():
        assert not app.exception
        assert artwork_chart(app).id == chart_id
        return artwork_spec(app)

    def mesh_geometry(spec):
        return {
            trace["name"]: {axis: trace[axis] for axis in ("x", "y", "z", "i", "j", "k")}
            for trace in spec["data"]
            if trace["type"] == "mesh3d"
        }

    def face_colours(spec):
        return {
            trace["name"]: trace["facecolor"] for trace in spec["data"] if trace["type"] == "mesh3d"
        }

    chart_id = artwork_chart(app).id
    original = figure()
    widget(app, "selectbox", "Artwork colour").select("Blue").run()
    blue = figure()
    for name in ("Board", "Pyramids"):
        assert face_colours(blue)[name] != face_colours(original)[name]
    assert widget(app, "color_picker", "Custom colour").disabled

    widget(app, "selectbox", "Artwork colour").select("Custom").run()
    assert not widget(app, "color_picker", "Custom colour").disabled
    widget(app, "color_picker", "Custom colour").set_value("#936a45").run()
    custom = figure()
    for name in ("Board", "Pyramids"):
        assert face_colours(custom)[name] != face_colours(blue)[name]

    widget(app, "selectbox", "Surface").select("Height").run()
    height = figure()
    assert face_colours(height)["Board"] == face_colours(custom)["Board"]
    assert face_colours(height)["Pyramids"] != face_colours(custom)["Pyramids"]
    assert widget(app, "color_picker", "Custom colour").value == "#936a45"

    widget(app, "selectbox", "Surface").select("Solid colour").run()
    restored = figure()
    assert face_colours(restored) == face_colours(custom)
    for spec in (blue, custom, height, restored):
        assert mesh_geometry(spec) == mesh_geometry(original)
        assert spec["layout"]["uirevision"] == original["layout"]["uirevision"]
    assert app.session_state["project_json"] == saved_project
    assert app.session_state["collision_result"] == saved_report
    assert {element.label: element.value for element in app.slider} == saved_lighting
    assert widget(app, "selectbox", "Lighting preset").value == "Upper right"


def test_camera_presets_and_new_geometry_deliberately_reset_the_view(app):
    original = artwork_spec(app)
    chart_id = artwork_chart(app).id
    widget(app, "selectbox", "Camera").select("Top").run()
    top = artwork_spec(app)
    assert top["layout"]["uirevision"] != original["layout"]["uirevision"]
    assert top["layout"]["scene"]["camera"]["eye"] == {"x": 0, "y": 0, "z": 2.2}
    widget(app, "selectbox", "Camera").select("Perspective").run()
    perspective = artwork_spec(app)
    assert perspective["layout"]["scene"]["camera"] == original["layout"]["scene"]["camera"]
    widget(app, "number_input", "Pyramids across a full row").set_value(10)
    widget(app, "button", "Generate artwork").click().run()
    assert not app.exception
    assert artwork_spec(app)["layout"]["uirevision"] != perspective["layout"]["uirevision"]
    assert artwork_chart(app).id == chart_id


@pytest.mark.parametrize("base_shape", ["Hexagon", "Square"])
def test_checks_sample_exports_and_shape_invalidation(app, base_shape):
    widget(app, "selectbox", "Base shape").select(base_shape)
    widget(app, "number_input", "Artwork width (inches)").set_value(6.0)
    widget(app, "number_input", "Artwork height (inches)").set_value(8.0)
    widget(app, "number_input", "Pyramids across a full row").set_value(3)
    widget(app, "number_input", "Height scale (mm)").set_value(30.0)
    widget(app, "number_input", "Tab edge clearance (mm)").set_value(3.5)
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

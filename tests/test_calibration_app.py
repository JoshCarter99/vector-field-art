"""Exercise the guided physical-trial UI with explicitly simulated observations."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from vector_field_art.calibration import CalibrationBook, SampleSnapshot, assess_record
from vector_field_art.models import Project
from vector_field_art.ui.calibration import CHECK_LABELS, DIMENSION_LABELS, STEPS

APP_PATH = Path(__file__).parents[1] / "src" / "vector_field_art" / "ui" / "app.py"


def widget(app, kind, label):
    return next(element for element in getattr(app, kind) if element.label == label)


def click(app, label):
    widget(app, "button", label).click().run()
    assert not app.exception


def step(app, number):
    widget(app, "radio", "Calibration step").set_value(STEPS[number]).run()
    assert not app.exception


def book(app):
    return CalibrationBook.model_validate_json(app.session_state["calibration_book_json"])


def make_app(base_shape="hexagon"):
    project = Project(
        base_shape=base_shape,
        board_width_mm=152.4,
        board_height_mm=203.2,
        columns=3,
        fx="0",
        fy="0",
        fz="1",
        height_scale_mm=30,
    )
    app = AppTest.from_file(str(APP_PATH), default_timeout=45)
    app.session_state["project_json"] = project.model_dump_json()
    app.session_state["editor_version"] = 1
    app.run()
    assert not app.exception
    return app


def save_material(app):
    widget(app, "text_input", "Material / stock name").set_value("Test white cardstock")
    widget(app, "number_input", "Measured stock thickness (mm)").set_value(0.3)
    widget(app, "text_input", "Scoring tool used").set_value("Single scoring wheel")
    widget(app, "text_input", "Design Space material setting / cut pressure / passes").set_value(
        "Medium cardstock; default pressure; one pass"
    )
    widget(app, "text_input", "Adhesive used").set_value("PVA")
    widget(app, "selectbox", "Face to score").select("Front")
    click(app, "Save material setup")
    assert widget(app, "radio", "Calibration step").value == STEPS[1]


def prepare(app):
    click(app, "Prepare calibration sample")
    sample = SampleSnapshot.model_validate(app.session_state["calibration_sample"])
    assert {
        "Download guided sample SVG",
        "Download guided calibration kit",
    } <= {element.proto.label for element in app.get("download_button")}
    click(app, "Continue to record trial")
    return sample


def enter_passing_observations(app, sample):
    for field, label in DIMENSION_LABELS.items():
        widget(app, "number_input", label).set_value(getattr(sample, field))
    for label in CHECK_LABELS.values():
        widget(app, "selectbox", label).select("Pass")


@pytest.mark.parametrize("base_shape", ["hexagon", "square"])
def test_complete_guided_trial_requires_entered_measurements_and_preserves_design(base_shape):
    app = make_app(base_shape)
    saved_project = app.session_state["project_json"]
    assert "Physical calibration" in {tab.label for tab in app.tabs}
    assert widget(app, "number_input", "Measured stock thickness (mm)").value is None
    save_material(app)
    sample = prepare(app)
    assert sample.base_shape == base_shape
    assert all(
        widget(app, "number_input", label).value is None for label in DIMENSION_LABELS.values()
    )
    assert all(
        widget(app, "selectbox", label).value == "Not checked" for label in CHECK_LABELS.values()
    )
    enter_passing_observations(app, sample)
    widget(app, "text_area", "Trial notes / changes to try").set_value("Simulated test observation")
    click(app, "Save trial results")
    assert widget(app, "radio", "Calibration step").value == STEPS[3]
    saved = book(app)
    assert len(saved.records) == 1
    record = saved.records[0]
    assert assess_record(record).status == "Sample passed"
    assert assess_record(record).production_ready is False
    assert record.notes == "Simulated test observation"
    assert record.material == saved.material
    assert record.sample == sample
    assert app.session_state["project_json"] == saved_project
    assert any("Sample passed" in message.value for message in app.success)
    assert any("Matches prepared sample" in message.value for message in app.caption)
    assert "Download physical calibration report" in {
        element.proto.label for element in app.get("download_button")
    }


def test_blank_trial_can_be_finished_without_creating_a_duplicate_and_new_trial_starts_blank():
    app = make_app()
    save_material(app)
    sample = prepare(app)
    click(app, "Save trial results")
    initial = book(app).records[0]
    assert assess_record(initial).status == "Incomplete"
    assert initial.measurements.height_mm is None
    assert not app.success
    click(app, "Continue this saved trial")
    enter_passing_observations(app, sample)
    click(app, "Save trial results")
    revised = book(app)
    assert len(revised.records) == 1
    assert revised.records[0].id == initial.id
    assert assess_record(revised.records[0]).status == "Sample passed"
    click(app, "Continue this saved trial")
    assert widget(app, "number_input", DIMENSION_LABELS["height_mm"]).value == sample.height_mm
    widget(app, "selectbox", CHECK_LABELS["tabs_accessible"]).select("Fail")
    click(app, "Save trial results")
    assert len(book(app).records) == 1
    assert assess_record(book(app).records[0]).status == "Needs attention"
    click(app, "Start another trial")
    assert all(
        widget(app, "number_input", label).value is None for label in DIMENSION_LABELS.values()
    )
    assert all(
        widget(app, "selectbox", label).value == "Not checked" for label in CHECK_LABELS.values()
    )
    click(app, "Save trial results")
    assert len(book(app).records) == 2
    assert len({record.id for record in book(app).records}) == 2


def test_changed_material_retains_history_but_requires_a_new_sample():
    app = make_app()
    save_material(app)
    sample = prepare(app)
    enter_passing_observations(app, sample)
    click(app, "Save trial results")
    original = book(app).records[0]
    step(app, 0)
    widget(app, "number_input", "Measured stock thickness (mm)").set_value(0.4)
    click(app, "Save material setup")
    assert "calibration_sample" not in app.session_state
    assert book(app).records == [original]
    step(app, 2)
    assert any("Prepare a sample for the current design" in message.value for message in app.info)
    assert "Save trial results" not in {button.label for button in app.button}
    step(app, 3)
    assert any("Different material / setup" in message.value for message in app.caption)
    assert widget(app, "button", "Continue this saved trial").disabled
    assert widget(app, "button", "Start another trial").disabled


def test_changed_design_cannot_record_against_an_old_prepared_sample():
    app = make_app()
    save_material(app)
    sample = prepare(app)
    enter_passing_observations(app, sample)
    click(app, "Save trial results")
    original = book(app).records[0]
    widget(app, "number_input", "Height scale (mm)").set_value(35.0)
    click(app, "Generate artwork")
    assert book(app).records == [original]
    assert any("Different design" in message.value for message in app.caption)
    assert widget(app, "button", "Continue this saved trial").disabled
    step(app, 2)
    assert any("Prepare a sample for the current design" in message.value for message in app.info)
    assert "Save trial results" not in {button.label for button in app.button}
    step(app, 1)
    new_sample = prepare(app)
    assert new_sample.project_hash != sample.project_hash
    # For an upright regular hexagon the base radius equals the edge length.
    edge_length = (35.0**2 + new_sample.base_edge_mm**2) ** 0.5
    assert new_sample.height_mm == pytest.approx(35.0 * (1 - 0.3 / edge_length))
    assert all(
        widget(app, "number_input", label).value is None for label in DIMENSION_LABELS.values()
    )


def test_changed_sheet_selection_discards_prepared_sample():
    app = make_app()
    save_material(app)
    prepare(app)
    step(app, 1)
    widget(app, "number_input", "Calibration sheet margin (mm)").set_value(4.0).run()
    assert not app.exception
    assert "calibration_sample" not in app.session_state
    assert "Continue to record trial" not in {button.label for button in app.button}
    step(app, 2)
    assert "Save trial results" not in {button.label for button in app.button}

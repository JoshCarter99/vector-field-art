"""Piece identity must stay consistent across geometry, controls and exports."""

import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from vector_field_art.assembly import assembly_figure
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.ui.selection import ensure_selection, select_from_plot, select_from_widget
from vector_field_art.visualization import artwork_figure, piece_figure


def project(shape="square"):
    return Project(
        base_shape=shape,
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


@pytest.mark.parametrize("shape", ["square", "hexagon"])
def test_pick_ids_match_faces_even_when_flagged_mesh_is_split(shape):
    art = build_artwork(project(shape))
    target = art.pyramids[-1]
    fig = artwork_figure(art, mode="Pyramids", flagged_ids={target.id}, selected_id=target.id)
    for trace in fig.data:
        if trace.type == "mesh3d" and trace.name != "Board":
            for index, (a, b, c) in enumerate(zip(trace.i, trace.j, trace.k)):
                owner = next(p for p in art.pyramids if p.id == trace.customdata[index])
                triangle = np.array([[trace.x[v], trace.y[v], trace.z[v]] for v in (a, b, c)])
                assert all(
                    any(np.allclose(point, vertex) for vertex in owner.vertices)
                    for point in triangle
                )
    assert fig.layout.uirevision == artwork_figure(art).layout.uirevision
    edges = next(t for t in fig.data if t.name == "Selected piece")
    assert set(edges.customdata) == {target.id, None}
    assert len(edges.x) == len(target.edges) * 3
    vector = next(t for t in artwork_figure(art, mode="Vectors").data if t.name == "Vectors")
    for i, piece in enumerate(art.pyramids):
        assert list(vector.customdata[i * 9 : (i + 1) * 9]) == [piece.id, piece.id, None] * 3
    map_trace = next(t for t in assembly_figure(art).data if t.meta)
    assert list(map_trace.customdata) == [p.id for p in art.pyramids]
    isolated = piece_figure(target)
    mesh = isolated.data[0]
    np.testing.assert_allclose(np.column_stack((mesh.x, mesh.y, mesh.z)), target.vertices)


def test_selection_rejects_old_plot_events_and_reconciles_geometry():
    art = build_artwork(project())
    state = {"project_json": art.project.model_dump_json()}
    ensure_selection(state, art)
    state["sample_key"] = (art.project.geometry_hash(), 0)
    state["fabrication_job"] = sentinel = object()
    target = art.pyramids[-1].id
    event = {"piece_id": target, "project_hash": art.project.geometry_hash()}
    assert select_from_plot(state, event)
    assert state["artwork_piece_id"] == state["assembly_piece_id"] == target
    assert state["net_piece_index"] == len(art.pyramids) - 1
    assert "sample_key" not in state
    assert state["fabrication_job"] is sentinel
    for bad in [None, {}, {**event, "piece_id": "missing"}, {**event, "project_hash": "old"}]:
        assert not select_from_plot(state, bad)
        assert state["selected_piece_id"] == target
    state["net_piece_index"] = 0
    select_from_widget(state, "net_piece_index")
    assert state["assembly_piece_id"] == art.pyramids[0].id
    # Same ID is not permission to accept an event from a previous geometry.
    changed = project().model_copy(update={"height_scale_mm": 30})
    state["project_json"] = changed.model_dump_json()
    assert not select_from_plot(state, event)
    state["selected_piece_id"] = "R999-C999"
    ensure_selection(state, build_artwork(changed))
    assert state["selected_piece_id"] == art.pyramids[0].id


def widget(app, kind, label):
    return next(w for w in getattr(app, kind) if w.label == label)


def test_selectors_link_inspector_and_hide_previous_piece_download(monkeypatch):
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "src/vector_field_art/ui/app.py"), default_timeout=60
    )
    app.session_state["project_json"] = project().model_dump_json()
    app.session_state["editor_version"] = 0
    app.run()
    assert not app.exception
    chart = app.get("bidi_component")[0].proto
    chart_id = chart.id
    revision = json.loads(chart.json or chart.mixed.json)["figure"]["layout"]["uirevision"]
    # Neither map nor 3D mesh should be reconstructed during selection changes.
    from vector_field_art.ui import app as app_ui
    from vector_field_art.ui import assembly as assembly_ui

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("Selection rebuilt unchanged geometry")

    monkeypatch.setattr(app_ui, "artwork_figure", unexpected_rebuild)
    monkeypatch.setattr(assembly_ui, "assembly_figure", unexpected_rebuild)
    widget(app, "selectbox", "Selected piece").select("R002-C002").run()
    assert not app.exception
    assert widget(app, "selectbox", "Find piece by ID").value == "R002-C002"
    assert widget(app, "selectbox", "Piece to unfold").value == 3
    widget(app, "button", "Inspect selected net").click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state["sample_key"] == (project().geometry_hash(), 3)
    assert any("Folded pyramid · R002-C002" in w.value for w in app.markdown)
    assert any(w.proto.label == "Download calibration SVG" for w in app.get("download_button"))
    widget(app, "selectbox", "Find piece by ID").select("R001-C002").run()
    assert not app.exception
    assert widget(app, "selectbox", "Selected piece").value == "R001-C002"
    assert widget(app, "selectbox", "Piece to unfold").value == 1
    assert "sample_key" not in app.session_state
    assert not any(w.proto.label == "Download calibration SVG" for w in app.get("download_button"))
    widget(app, "selectbox", "Piece to unfold").set_value(2).run()
    assert not app.exception
    assert widget(app, "selectbox", "Selected piece").value == "R002-C001"
    assert widget(app, "selectbox", "Find piece by ID").value == "R002-C001"
    chart = app.get("bidi_component")[0].proto
    assert chart.id == chart_id
    assert json.loads(chart.json or chart.mixed.json)["figure"]["layout"]["uirevision"] == revision

    # The cached map and freshly added outline must stay JSON objects, not
    # fall back to a string when a trace contains NumPy data.
    assembly = app.get("bidi_component")[-1].proto
    figure = json.loads(assembly.json or assembly.mixed.json)["figure"]
    assert figure["data"][-1]["name"] == "R002-C001"
    expected = build_artwork(project()).pyramids[2].base_vertices[:, :2]
    np.testing.assert_allclose(figure["data"][-1]["x"], [*expected[:, 0], expected[0, 0]])

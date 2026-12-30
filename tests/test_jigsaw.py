"""Regressions for the full-face, standard-height R008-C004 trial."""

import json
from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from vector_field_art.fabrication import validate_net_geometry
from vector_field_art.geometry import build_artwork
from vector_field_art.labels import LabelSettings, folded_label_paths, make_net_label
from vector_field_art.models import Project
from vector_field_art.packing import _net_errors
from vector_field_art.reports import folding_steps
from vector_field_art.svg_export import export_net_svg
from vector_field_art.unfolding import unfold_pyramid


def test_reference_jigsaw():
    project = Project(base_style="jigsaw", base_inset_mm=1)
    piece = next(p for p in build_artwork(project).pyramids if p.id == "R008-C004")
    net = unfold_pyramid(piece, base_style="jigsaw", base_inset_mm=1)
    assert not _net_errors(net)
    assert not validate_net_geometry(piece, net, project)
    assert len(net.score_segments) == 18
    assert len([k for k in net.tabs if k.startswith("support_")]) == 4
    assert np.ptp(net.outline, axis=0) == pytest.approx([114.13745348, 176.70538133], abs=2e-6)
    # Standard partition begins 47% down both rays. The repeated face still reaches the trim.
    assert np.linalg.norm(net.tabs["apex_5"][0]) == pytest.approx(0.3)
    np.testing.assert_allclose(
        net.tabs["partition"][[0, 3, 4, -1]],
        [
            [33.121457, -10.614917],
            [68.114082, -29.500186],
            [59.27768, -59.26861],
            [26.98976, -31.271624],
        ],
        atol=0.0001,
    )
    assert "wide tab last" in folding_steps(net)
    label = make_net_label(net, LabelSettings())
    assert label is not None
    assert all(Polygon(net.tabs["base_4"]).covers(LineString(path)) for path in label.paths)
    folded = folded_label_paths(net, label)
    centre = net.faces["base"].mean(axis=0)
    np.testing.assert_allclose(folded[-2].mean(axis=0), centre, atol=1e-6)
    assert (
        np.dot(folded[-1][1] - folded[-1][[0, 2]].mean(axis=0), net.faces["base"][0] - centre) > 0
    )
    meta = ET.fromstring(export_net_svg(net, 292.1, 292.1, 3, draw_ids=True)).find("{*}metadata")
    assert meta is not None and meta.text
    data = json.loads(meta.text)
    assert data["brace_extension_mm"] == 0 and data["full_repeated_face"]
    assert data["partition_start_fraction"] == 0.47 and data["pen_host"] == "base_4"
    broken = replace(net, tabs={**net.tabs, "partition": net.tabs["partition"] + [0.5, 0]})
    assert validate_net_geometry(piece, broken, project)


def test_studio_starts_with_jigsaw():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=45).run()
    project = Project.model_validate_json(app.session_state["project_json"])
    assert project.base_style == "jigsaw" and project.base_inset_mm == 1
    next(b for b in app.button if b.label == "Generate fold sample").click().run()
    assert not app.error and not app.exception
    assert any("wide tab last" in m.value for m in app.markdown)

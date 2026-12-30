"""Physically scaled SVG for a single calibration net, imported via Design Space."""

from __future__ import annotations

import json
from xml.etree import ElementTree as ET

import numpy as np

from .labels import LabelSettings, make_net_label
from .unfolding import Net

_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)


class SheetFitError(ValueError):
    """The net does not fit the usable sheet without changing physical scale."""


def _number(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def export_net_svg(
    net: Net,
    sheet_width_mm: float = 292.1,
    sheet_height_mm: float = 596.9,
    margin_mm: float = 3.0,
    *,
    draw_ids: bool = True,
) -> str:
    """Export one CUT outline and open SCORE paths at 1:1 millimetre scale.

    Sheet dimensions describe *usable* area, not the nominal mat. The default
    is Maker 4's 11.5 x 23.5 inch cut area. A quarter turn is allowed to fit;
    shrinking and automatic mirroring are not. Assign Score to the SCORE
    layer, Pen to DRAW if present and Attach all layers after import. Layer names
    alone cannot instruct the machine to score.
    """
    values = [sheet_width_mm, sheet_height_mm, margin_mm]
    if (
        not np.isfinite(values).all()
        or sheet_width_mm <= 0
        or sheet_height_mm <= 0
        or margin_mm < 0
        or 2 * margin_mm >= min(sheet_width_mm, sheet_height_mm)
    ):
        raise SheetFitError("Use positive sheet dimensions and a margin leaving usable space.")
    outline = np.asarray(net.outline, dtype=float)
    if (
        outline.ndim != 2
        or outline.shape[1] != 2
        or len(outline) < 3
        or not np.isfinite(outline).all()
    ):
        raise SheetFitError("The cut outline must contain finite 2D coordinates.")
    span = np.ptp(outline, axis=0)
    usable = np.array([sheet_width_mm, sheet_height_mm]) - 2 * margin_mm
    rotated = False
    rotation = np.eye(2)
    if np.any(span > usable + 1e-6):
        if np.any(span[::-1] > usable + 1e-6):
            raise SheetFitError(
                f"Net is {span[0]:.2f} x {span[1]:.2f} mm; available area is "
                f"{usable[0]:.2f} x {usable[1]:.2f} mm. It cannot fit, even rotated. "
                "The export has not been scaled down."
            )
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
        rotated = True
    turned = outline @ rotation.T
    shift = np.array([margin_mm, margin_mm]) - np.min(turned, axis=0)

    def transform(points: np.ndarray) -> np.ndarray:
        placed = np.asarray(points) @ rotation.T + shift
        # Preserve the viewed net when changing from mathematical Y-up to SVG
        # Y-down coordinates. This is a coordinate convention, not backside mirroring.
        result = placed.copy()
        result[..., 1] = 2 * margin_mm + np.ptp(turned[:, 1]) - placed[..., 1]
        return result

    def point(value: np.ndarray) -> str:
        return f"{_number(float(value[0]))} {_number(float(value[1]))}"

    def q(name: str) -> str:
        return f"{{{_SVG_NS}}}{name}"

    settings = LabelSettings(enabled=draw_ids)
    label = make_net_label(net, settings)
    root = ET.Element(
        q("svg"),
        {
            "version": "1.1",
            "width": f"{_number(sheet_width_mm)}mm",
            "height": f"{_number(sheet_height_mm)}mm",
            "viewBox": f"0 0 {_number(sheet_width_mm)} {_number(sheet_height_mm)}",
        },
    )
    ET.SubElement(root, q("title")).text = f"Calibration pyramid {net.metadata['piece_id']}"
    ET.SubElement(root, q("desc")).text = (
        "Single-pyramid calibration net, 1:1 millimetres. CUT: Basic Cut. "
        "Assign SCORE to Score and any green DRAW paths to Pen. Attach all layers in Design Space. "
        "Verify imported cut bounding dimensions from metadata; Design Space may ignore "
        "empty page margins. No mirroring has been applied. Physical assembly must be tested."
    )
    drawing_bounds = np.ptp(turned, axis=0)
    ET.SubElement(root, q("metadata")).text = json.dumps(
        {
            "piece_id": net.metadata["piece_id"],
            "base_shape": net.metadata["base_shape"],
            "base_side_count": net.metadata["base_side_count"],
            **{
                k: net.metadata[k]
                for k in (
                    "brace_extension_mm",
                    "partition_start_fraction",
                    "wide_tab_clearance_mm",
                    "full_repeated_face",
                    "pen_host",
                )
                if k in net.metadata
            },
            **{
                key: net.metadata[key]
                for key in (
                    "apex_seam_vertex",
                    "apex_seam_length_mm",
                    "tip_setback_mm",
                    "score_setback_mm",
                    "tip_trim_mm",
                    "tab_start_mm",
                    "fan_score_start_mm",
                    "seam_score_start_mm",
                    "tab_edge_clearance_scope",
                    "base_closure",
                    "base_anchor_side",
                    "split_anchor",
                    "side_supports",
                    "base_style",
                    "base_inset_mm",
                    "mounting_area_mm2",
                    "tab_sizing",
                    "requested_tab_width_mm",
                    "minimum_tab_width_mm",
                    "tab_widths_mm",
                    "tab_average_depths_mm",
                    "tab_hinge_lengths_mm",
                    "tab_areas_mm2",
                    "reduced_tab_seams",
                )
            },
            "purpose": "calibration_only",
            "physical_assembly_verified": False,
            "folded_tab_fit_verified": net.metadata["folded_tab_fit_verified"],
            "tab_edge_clearance_mm": net.metadata["tab_edge_clearance_mm"],
            "tab_edge_clearance_verified": net.metadata["tab_edge_clearance_verified"],
            "folded_tab_interference_verified": net.metadata["folded_tab_interference_verified"],
            "folded_tab_interference_scope": net.metadata["folded_tab_interference_scope"],
            "units": "mm",
            "sheet_width_mm": sheet_width_mm,
            "sheet_height_mm": sheet_height_mm,
            "margin_mm": margin_mm,
            "drawing_width_mm": float(drawing_bounds[0]),
            "drawing_height_mm": float(drawing_bounds[1]),
            "rotated_90_degrees": rotated,
            "mirrored": False,
            "svg_coordinates": "y_down; converted from the y_up preview to preserve its viewed shape",
            "scale": 1.0,
            "variant": net.metadata["variant"],
            "operations": {"CUT": "Basic Cut", "SCORE": "Score"}
            | ({"DRAW": "Pen"} if label else {}),
            "label_settings": settings.model_dump(),
            "orientation_corner": 0 if label else None,
        },
        sort_keys=True,
    )
    cut_layer = ET.SubElement(root, q("g"), {"id": "CUT"})
    cut_points = transform(outline)
    cut_path = "M " + point(cut_points[0])
    cut_path += "".join(" L " + point(p) for p in cut_points[1:]) + " Z"
    ET.SubElement(
        cut_layer,
        q("path"),
        {
            "id": "cut-outline",
            "d": cut_path,
            "fill": "none",
            "stroke": "#000000",
            "stroke-width": "0.15",
        },
    )
    score_layer = ET.SubElement(root, q("g"), {"id": "SCORE"})
    score_path = " ".join(
        "M " + point(transform(a)) + " L " + point(transform(b)) for a, b in net.score_segments
    )
    ET.SubElement(
        score_layer,
        q("path"),
        {
            "id": "score-hinges",
            "d": score_path,
            "fill": "none",
            "stroke": "#0000ff",
            "stroke-width": "0.15",
        },
    )
    if label is not None:
        draw = ET.SubElement(root, q("g"), {"id": "DRAW"})
        ET.SubElement(
            draw,
            q("path"),
            {
                "id": "piece-label",
                "data-piece-id": label.piece_id,
                "data-orientation-vertex": "0",
                "d": " ".join(
                    "M " + " L ".join(point(p) for p in transform(path)) for path in label.paths
                ),
                "fill": "none",
                "stroke": "#008000",
                "stroke-width": _number(settings.pen_width_mm),
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            },
        )
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")

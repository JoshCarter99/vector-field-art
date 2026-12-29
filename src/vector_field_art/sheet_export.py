"""Physical cutting-sheet files and clearly separate reference assembly guides."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import plotly.graph_objects as go
from shapely.geometry import Polygon

from .assembly import assembly_map_svg, assembly_records
from .calibration import CalibrationBook
from .calibration_reports import calibration_report_html
from .geometry import piece_records
from .labels import LABEL_ALGORITHM_VERSION, LabelSettings, NetLabel, make_net_label
from .models import Artwork
from .packing import SheetLayout, SheetPlacement, layout_fingerprint, validate_layout

_NS = "http://www.w3.org/2000/svg"
ASSEMBLY_EXPORT_VERSION = "1-piece-labels"
ET.register_namespace("", _NS)


def _q(name: str) -> str:
    return f"{{{_NS}}}{name}"


def _number(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _point(point: np.ndarray) -> str:
    return f"{_number(float(point[0]))} {_number(float(point[1]))}"


def _svg_root(width: float, height: float, title: str) -> ET.Element:
    root = ET.Element(
        _q("svg"),
        {
            "version": "1.1",
            "width": f"{_number(width)}mm",
            "height": f"{_number(height)}mm",
            "viewBox": f"0 0 {_number(width)} {_number(height)}",
        },
    )
    ET.SubElement(root, _q("title")).text = title
    return root


def _xml(root: ET.Element) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def _screen(points: np.ndarray, height: float) -> np.ndarray:
    result = np.asarray(points, dtype=float).copy()
    result[..., 1] = height - result[..., 1]
    return result


def _outline_path(points: np.ndarray) -> str:
    return "M " + _point(points[0]) + "".join(" L " + _point(p) for p in points[1:]) + " Z"


def _scores_path(placement: SheetPlacement, height: float) -> str:
    scores = _screen(placement.transform(np.asarray(placement.net.score_segments)), height)
    return " ".join("M " + _point(a) + " L " + _point(b) for a, b in scores)


def _sheet(layout: SheetLayout, index: int) -> tuple[SheetPlacement, ...]:
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < layout.sheet_count:
        raise ValueError("Choose an existing cutting sheet.")
    pieces = tuple(p for p in layout.placements if p.sheet_index == index)
    if not pieces:
        raise ValueError("An empty cutting sheet cannot be exported.")
    return pieces


def sheet_metadata(
    layout: SheetLayout, sheet_index: int, label_settings: LabelSettings | None = None
) -> dict:
    pieces = _sheet(layout, sheet_index)
    points = np.vstack([p.transform(p.net.outline) for p in pieces])
    lower, upper = points.min(axis=0), points.max(axis=0)
    return {
        "purpose": "whole_artwork_cutting_plan",
        "units": "mm",
        "scale": 1.0,
        "sheet_number": sheet_index + 1,
        "sheet_count": layout.sheet_count,
        "sheet_width_mm": layout.settings.width_mm,
        "sheet_height_mm": layout.settings.height_mm,
        "drawing_width_mm": float(upper[0] - lower[0]),
        "drawing_height_mm": float(upper[1] - lower[1]),
        "drawing_lower_left_mm": lower.tolist(),
        "drawing_upper_right_mm": upper.tolist(),
        "piece_ids": [p.piece_id for p in pieces],
        "piece_count": len(pieces),
        "tip_setback_mm": pieces[0].net.metadata["tip_setback_mm"],
        "score_setback_mm": pieces[0].net.metadata["score_setback_mm"],
        "tip_trim_mm": pieces[0].net.metadata["tip_trim_mm"],
        "base_style": pieces[0].net.metadata["base_style"],
        "base_inset_mm": pieces[0].net.metadata["base_inset_mm"],
        "mirrored": False,
        "operations": {"CUT": "Basic Cut", "SCORE": "Score"}
        | ({"DRAW": "Pen"} if label_settings and label_settings.enabled else {}),
        "physical_material_validated": False,
        "production_ready": False,
        "path_count": (3 if label_settings and label_settings.enabled else 2) * len(pieces),
        "label_settings": label_settings.model_dump() if label_settings else None,
        "orientation_corner": 0 if label_settings and label_settings.enabled else None,
        "coordinate_convention": "Physical sheet Y-up converted to SVG Y-down, no reflection of the viewed net",
    }


def export_sheet_svg(
    layout: SheetLayout, sheet_index: int, label_settings: LabelSettings | None = None
) -> str:
    """Export CUT/SCORE and optional verified single-stroke DRAW labels."""
    errors = validate_layout(layout, [p.piece_id for p in layout.placements])
    if errors:
        raise ValueError("Cannot export invalid sheet layout: " + "; ".join(errors[:10]))
    return _export_validated_sheet_svg(layout, sheet_index, label_settings)


def _label_paths_path(placement: SheetPlacement, label: NetLabel, height: float) -> str:
    paths = [_screen(placement.transform(path), height) for path in label.paths]
    return " ".join(
        "M " + _point(path[0]) + "".join(" L " + _point(point) for point in path[1:])
        for path in paths
    )


def prepare_labels(layout: SheetLayout, settings: LabelSettings) -> dict[str, NetLabel]:
    """Check every label; never omit a piece that failed to fit."""
    labels, errors = {}, []
    for placement in layout.placements:
        try:
            label = make_net_label(placement.net, settings)
            if label is not None:
                labels[placement.piece_id] = label
        except ValueError as error:
            errors.append(str(error))
    if errors:
        raise ValueError("Pen labels need attention: " + "; ".join(errors))
    return labels


def _export_validated_sheet_svg(
    layout: SheetLayout,
    sheet_index: int,
    label_settings: LabelSettings | None = None,
    labels: dict[str, NetLabel] | None = None,
) -> str:
    pieces = _sheet(layout, sheet_index)
    metadata = sheet_metadata(layout, sheet_index, label_settings)
    if label_settings and label_settings.enabled and labels is None:
        labels = {}
        for p in pieces:
            label = make_net_label(p.net, label_settings)
            if label is not None:
                labels[p.piece_id] = label
    if metadata["path_count"] > 5000:
        raise ValueError("This sheet exceeds the 5,000-path SVG upload budget.")
    settings = layout.settings
    root = _svg_root(settings.width_mm, settings.height_mm, f"Cutting sheet {sheet_index + 1:03d}")
    ET.SubElement(root, _q("desc")).text = (
        "Physical cutting plan at 1:1 millimetre scale. Assign CUT to Basic Cut and SCORE "
        "to Score and optional DRAW to Pen, then Attach all layers for this sheet. "
        "Check imported drawing dimensions. No mirroring or scaling applied. "
        "Pen labels belong on the concealed base; chevrons identify corner 0, the upper-right "
        "corner on the front assembly map. Physical calibration remains sample-specific."
    )
    ET.SubElement(root, _q("metadata")).text = json.dumps(metadata, sort_keys=True)
    cut = ET.SubElement(root, _q("g"), {"id": "CUT"})
    score = ET.SubElement(root, _q("g"), {"id": "SCORE"})
    draw = ET.SubElement(root, _q("g"), {"id": "DRAW"}) if labels else None
    for order, placement in enumerate(pieces, 1):
        ET.SubElement(
            cut,
            _q("path"),
            {
                "id": f"cut-{order:04d}",
                "data-piece-id": placement.piece_id,
                "d": _outline_path(
                    _screen(placement.transform(placement.net.outline), settings.height_mm)
                ),
                "fill": "none",
                "stroke": "#000000",
                "stroke-width": "0.15",
            },
        )
        ET.SubElement(
            score,
            _q("path"),
            {
                "id": f"score-{order:04d}",
                "data-piece-id": placement.piece_id,
                "d": _scores_path(placement, settings.height_mm),
                "fill": "none",
                "stroke": "#0000ff",
                "stroke-width": "0.15",
            },
        )
        if draw is not None and labels is not None and label_settings is not None:
            label = labels[placement.piece_id]
            ET.SubElement(
                draw,
                _q("path"),
                {
                    "id": f"label-{order:04d}",
                    "data-piece-id": placement.piece_id,
                    "data-orientation-vertex": "0",
                    "d": _label_paths_path(placement, label, settings.height_mm),
                    "fill": "none",
                    "stroke": "#008000",
                    "stroke-width": _number(label_settings.pen_width_mm),
                    "stroke-linecap": "round",
                    "stroke-linejoin": "round",
                },
            )
    return _xml(root)


def sheet_guide_svg(
    layout: SheetLayout,
    sheet_index: int,
    label_settings: LabelSettings | None = None,
    labels: dict[str, NetLabel] | None = None,
) -> str:
    """A labeled reference map, deliberately separate from machine SVGs."""
    pieces = _sheet(layout, sheet_index)
    s = layout.settings
    root = _svg_root(s.width_mm, s.height_mm, f"REFERENCE ONLY · sheet {sheet_index + 1:03d}")
    ET.SubElement(
        root, _q("desc")
    ).text = "Reference map only. Do not import this labeled drawing as a cutting file."
    ET.SubElement(
        root,
        _q("rect"),
        {
            "x": _number(s.margin_mm),
            "y": _number(s.margin_mm),
            "width": _number(s.width_mm - 2 * s.margin_mm),
            "height": _number(s.height_mm - 2 * s.margin_mm),
            "fill": "none",
            "stroke": "#a0a8a2",
            "stroke-dasharray": "2 2",
            "stroke-width": "0.2",
        },
    )
    for p in pieces:
        ET.SubElement(
            root,
            _q("path"),
            {
                "d": _outline_path(_screen(p.transform(p.net.outline), s.height_mm)),
                "fill": "#edf0e9",
                "stroke": "#26362f",
                "stroke-width": "0.25",
            },
        )
        ET.SubElement(
            root,
            _q("path"),
            {
                "d": _scores_path(p, s.height_mm),
                "fill": "none",
                "stroke": "#547c9c",
                "stroke-dasharray": "1.5 1",
                "stroke-width": "0.2",
            },
        )
        if label_settings and label_settings.enabled:
            label = (
                labels[p.piece_id] if labels is not None else make_net_label(p.net, label_settings)
            )
            if label is None:
                raise ValueError(f"{p.piece_id}: enabled pen label is missing.")
            ET.SubElement(
                root,
                _q("path"),
                {
                    "d": _label_paths_path(p, label, s.height_mm),
                    "fill": "none",
                    "stroke": "#008000",
                    "stroke-width": _number(label_settings.pen_width_mm),
                    "data-piece-id": p.piece_id,
                },
            )
            continue
        base = p.transform(p.net.faces["base"])
        centre = _screen(np.asarray(Polygon(base).representative_point().coords)[0], s.height_mm)
        text_label = ET.SubElement(
            root,
            _q("text"),
            {
                "x": _number(centre[0]),
                "y": _number(centre[1]),
                "text-anchor": "middle",
                "dominant-baseline": "middle",
                "font-family": "sans-serif",
                "font-size": "3",
                "fill": "#26362f",
                "data-piece-id": p.piece_id,
            },
        )
        text_label.text = p.piece_id
    return _xml(root)


def sheet_figure(
    layout: SheetLayout,
    sheet_index: int,
    labels: dict[str, NetLabel] | None = None,
) -> go.Figure:
    pieces = _sheet(layout, sheet_index)
    figure = go.Figure()
    for p in pieces:
        outline = p.transform(p.net.outline)
        outline = np.vstack((outline, outline[0]))
        figure.add_trace(
            go.Scatter(
                x=outline[:, 0],
                y=outline[:, 1],
                mode="lines",
                fill="toself",
                fillcolor="rgba(141,163,143,0.15)",
                line={"color": "#26362f", "width": 1},
                name=p.piece_id,
                hovertemplate=p.piece_id + "<extra></extra>",
                showlegend=False,
            )
        )
        scores = p.transform(np.asarray(p.net.score_segments))
        xs, ys = [], []
        for a, b in scores:
            xs.extend([a[0], b[0], None])
            ys.extend([a[1], b[1], None])
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "#547c9c", "width": 1, "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        if labels and p.piece_id in labels:
            xs, ys = [], []
            for path in labels[p.piece_id].paths:
                placed = p.transform(path)
                xs.extend([*placed[:, 0], None])
                ys.extend([*placed[:, 1], None])
            figure.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={"color": "#008000", "width": 1.5},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        else:
            base = p.transform(p.net.faces["base"])
            centre = Polygon(base).representative_point()
            figure.add_annotation(
                x=centre.x, y=centre.y, text=p.piece_id, showarrow=False, font={"size": 10}
            )
    s = layout.settings
    figure.add_shape(
        type="rect",
        x0=s.margin_mm,
        y0=s.margin_mm,
        x1=s.width_mm - s.margin_mm,
        y1=s.height_mm - s.margin_mm,
        line={"color": "#b4bcb6", "width": 1, "dash": "dot"},
    )
    figure.update_layout(
        height=650,
        margin={"l": 25, "r": 15, "t": 15, "b": 25},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"title": "Sheet width · mm", "range": [0, s.width_mm], "constrain": "domain"},
        yaxis={
            "title": "Sheet height · mm",
            "range": [0, s.height_mm],
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        uirevision=f"sheet-{sheet_index}-{layout_fingerprint(layout)}",
    )
    return figure


def _manifest(artwork: Artwork, layout: SheetLayout) -> str:
    placements = {p.piece_id: p for p in layout.placements}
    records = piece_records(artwork)
    assembly = {r["id"]: r for r in assembly_records(artwork, layout)}
    for record in records:
        p = placements[record["id"]]
        record.update(
            {
                "sheet_number": p.sheet_index + 1,
                "sheet_file": f"sheets/mat_{p.sheet_index + 1:03d}.svg",
                "sheet_x_mm": p.x_mm,
                "sheet_y_mm": p.y_mm,
                "rotation_deg": p.rotation_deg,
                "net_width_mm": p.width_mm,
                "net_height_mm": p.height_mm,
                "net_variant": p.net.metadata["variant"],
                "orientation_vertex": 0,
                "orientation_corner_x_mm": assembly[record["id"]]["orientation_corner_x_mm"],
                "orientation_corner_y_mm": assembly[record["id"]]["orientation_corner_y_mm"],
            }
        )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def _guide(
    artwork: Artwork, layout: SheetLayout, label_settings: LabelSettings | None = None
) -> str:
    sections = []
    for index in range(layout.sheet_count):
        data = sheet_metadata(layout, index, label_settings)
        sections.append(
            f"<section><h2>Sheet {index + 1:03d} · {data['piece_count']} pieces</h2>"
            f"<p>Import <code>sheets/mat_{index + 1:03d}.svg</code>. Expected drawing size: "
            f"<strong>{data['drawing_width_mm']:.3f} × {data['drawing_height_mm']:.3f} mm</strong>.</p>"
            f"<p>Pieces: {html.escape(', '.join(data['piece_ids']))}</p>"
            f'<img src="reference/sheet_{index + 1:03d}.svg" alt="Labeled reference map for sheet {index + 1}"></section>'
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cutting plan · {html.escape(artwork.project.name)}</title><style>
body{{font:16px system-ui;line-height:1.6;color:#26362f;max-width:950px;margin:40px auto;padding:0 24px}}
h1{{line-height:1.2}}code{{background:#eee;padding:2px 5px}}.note{{background:#f5eedb;padding:16px}}
img{{display:block;max-width:100%;max-height:800px;border:1px solid #ddd;background:white}}
section{{margin-top:40px;border-top:1px solid #aaa}}p{{overflow-wrap:anywhere}}
@media print{{section{{break-before:page}}img{{max-height:220mm}}}}</style></head><body>
<h1>Whole-artwork cutting plan</h1><p>{html.escape(artwork.project.name)} · {len(layout.placements)} pieces · {layout.sheet_count} sheets.</p>
<p class="note">All pieces and sheet placements passed the recorded software checks. Physical calibration remains sample-specific; this package does not certify material behaviour, folding motion or whole-artwork production readiness.</p>
<ol><li>Extract the ZIP before opening this guide so its reference images are available.</li>
<li>Only files in <code>sheets/</code> are machine cutting files. <code>reference/</code> and <code>assembly_map.svg</code> contain labels and guide lines: do not use them as cutting files.</li>
<li>Import one sheet into desktop Design Space. Assign black CUT to Basic Cut, blue SCORE to Score and optional green DRAW to Pen. Select all operations for that sheet and Attach them to preserve relative positions. Do not Flatten. Group names and colours do not assign operations automatically.</li>
<li>Check the imported drawing bounds listed below; empty page margins may be discarded. Keep width and height proportional. Files use physical millimetres and have not been shrunk or mirrored.</li>
<li>For the front-scored trial, load the finished side up, use the single scoring wheel (01) and leave Mirror off. Fold with the scored side outside.</li>
<li>Check your actual cardstock covers every contour within the selected mat. Make the physical trial before committing a batch.</li>
<li>Keep the sheet reference beside the mat. Label each piece on its concealed base before lifting it off the mat if pen labels are disabled. {"Read the pen ID and corner mark on the underside of each base." if label_settings and label_settings.enabled else "These sheets do not plot IDs; transfer the IDs from the reference guide by hand."}</li>
<li>Glue the tapered tab inside the shortest seam, starting at the {"cut rim" if artwork.project.tip_trim_mm else "tip"}. Fold all small support ears inward without glue, including any beside the hinge. Lower the panel and glue the wrap opposite the hinge first. Alternate sides as you glue the remaining wraps over the underside. Aim any pointed ends towards the centre without overlapping. Press flat while the glue sets.</li>
<li>The chevron identifies a physical base corner, not the tip lean or the text's up direction. Transfer that corner mark to the concealed underside if necessary before closing the base. Match it to the upper-right marked corner on the front assembly map. The unfolded base and underside are viewed from different sides.</li>
<li>Dry-fit and glue each pyramid. Use <code>pieces.csv</code> and <code>assembly_map.svg</code> to locate its row, column, board centre and tip direction. R001 is the bottom row; columns increase left to right. X/Y are measured from the board's bottom-left, viewed from the front. Assemble a small varied patch before the full board. Download full-size tiled registration templates from the app's Assembly map tab; those front-view templates must not be mirrored with the cutting sheets.</li></ol>
<p>Usable sheet: {layout.settings.width_mm:g} × {layout.settings.height_mm:g} mm; extra margin {layout.settings.margin_mm:g} mm; spacing {layout.settings.spacing_mm:g} mm. Packing uses tab-inclusive bounding rectangles and may leave unused material.</p>
<p>Project reference: <code>{artwork.project.geometry_hash()}</code>. See <code>validation.json</code> for check scope and <code>settings.json</code> for sheet settings.</p>
<p><a href="assembly_map.svg">Open board assembly overview</a></p>{"".join(sections)}</body></html>"""


def export_cutting_zip(
    artwork: Artwork,
    layout: SheetLayout,
    validation: dict,
    calibration_book: CalibrationBook | None = None,
    label_settings: LabelSettings | None = None,
) -> bytes:
    """Export only a complete layout bound to successful current software checks."""
    required = ("completed", "geometric_check_passed", "net_check_passed", "packing_check_passed")
    if any(validation.get(key) is not True for key in required):
        raise ValueError(
            "Whole-artwork export requires completed geometry, net and packing checks."
        )
    settings_hash = hashlib.sha256(layout.settings.model_dump_json().encode()).hexdigest()[:16]
    if (
        validation.get("project_hash") != artwork.project.geometry_hash()
        or validation.get("settings_hash") != settings_hash
        or validation.get("settings") != layout.settings.model_dump()
        or validation.get("layout_fingerprint") != layout_fingerprint(layout)
    ):
        raise ValueError(
            "The design, nets or sheet settings changed after validation. Run the checks again."
        )
    errors = validate_layout(layout, [p.id for p in artwork.pyramids])
    if errors:
        raise ValueError("Cannot export invalid sheet layout: " + "; ".join(errors[:10]))
    labels = prepare_labels(layout, label_settings) if label_settings is not None else {}
    payload = dict(validation, production_ready=False, physical_material_validated=False)
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("project.json", artwork.project.model_dump_json(indent=2))
        bundle.writestr("settings.json", layout.settings.model_dump_json(indent=2))
        bundle.writestr("validation.json", json.dumps(payload, indent=2, allow_nan=False))
        bundle.writestr("pieces.csv", _manifest(artwork, layout))
        bundle.writestr(
            "labels.json",
            json.dumps(
                {
                    "export_version": ASSEMBLY_EXPORT_VERSION,
                    "label_algorithm_version": LABEL_ALGORITHM_VERSION,
                    "settings": label_settings.model_dump() if label_settings else None,
                    "label_count": len(labels),
                    "orientation_vertex": 0,
                    "scope": "Pen stroke envelope inside concealed base with configured edge clearance; physical pen trial required.",
                    "pieces": {
                        key: {
                            "text_lines": label.text_lines,
                            "height_mm": label.height_mm,
                            "paths_net_mm": [path.tolist() for path in label.paths],
                        }
                        for key, label in labels.items()
                    },
                },
                indent=2,
                allow_nan=False,
            ),
        )
        bundle.writestr(
            "nets.json",
            json.dumps(
                {p.piece_id: p.net.metadata for p in layout.placements}, indent=2, allow_nan=False
            ),
        )
        bundle.writestr("assembly_map.svg", assembly_map_svg(artwork, layout))
        bundle.writestr("fabrication_guide.html", _guide(artwork, layout, label_settings))
        for index in range(layout.sheet_count):
            bundle.writestr(
                f"sheets/mat_{index + 1:03d}.svg",
                _export_validated_sheet_svg(layout, index, label_settings, labels),
            )
            bundle.writestr(
                f"reference/sheet_{index + 1:03d}.svg",
                sheet_guide_svg(layout, index, label_settings, labels),
            )
        if calibration_book is not None:
            bundle.writestr("calibration_log.json", calibration_book.model_dump_json(indent=2))
            bundle.writestr("calibration_report.html", calibration_report_html(calibration_book))
    return output.getvalue()

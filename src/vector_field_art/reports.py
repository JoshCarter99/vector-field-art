"""Portable project records and a self-contained calibration package."""

from __future__ import annotations

import csv
import html
import io
import json
from dataclasses import asdict
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from .collision import CollisionReport
from .geometry import piece_records
from .models import Artwork, Project
from .svg_export import export_net_svg
from .unfolding import Net, glue_depths


def measurements_csv(artwork: Artwork) -> str:
    records = piece_records(artwork)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def validation_payload(project: Project, report: CollisionReport) -> dict:
    return {
        "project_hash": project.geometry_hash(),
        "requested_clearance_mm": project.clearance_mm,
        "method": "3D convex SAT; conservative projection lower bound for clearance",
        "geometric_check_passed": report.passed,
        "physical_material_validated": False,
        "production_ready": False,
        **asdict(report),
    }


def cricut_steps(draw_ids: bool) -> str:
    pen = (
        " Assign the green ID and chevron (DRAW) to Pen."
        if draw_ids
        else " Write the ID on the base by hand."
    )
    return (
        "In Design Space assign the black outline to Basic Cut and blue folds to Score."
        + pen
        + " Attach all layers and check the drawing size. Use the single scoring wheel (01) "
        "with the finished side facing up and Mirror off."
    )


def tip_summary(net: Net) -> str:
    data = net.metadata
    trim = data["tip_trim_mm"]
    cut = f"Tip trimmed by {trim:.2f} mm, leaving an opening." if trim else "Point intact."
    return (
        f"{cut} Distances from the original point along the edges · "
        f"Glue tab {data['tab_start_mm']:.2f} mm · "
        f"Face scores {data['fan_score_start_mm']:.2f} mm · "
        f"Seam score {data['seam_score_start_mm']:.2f} mm."
    )


def base_summary(net: Net) -> str:
    data = net.metadata
    count = sum(name.startswith("support_") for name in net.tabs)
    clearance = data["tab_edge_clearance_mm"]
    if data["base_style"] == "jigsaw":
        detail = "Jigsaw base · full repeated face · standard-height diagonal brace (+0 mm) · wide final tab."
    elif data["base_style"] == "mounting":
        detail = (
            f"Pointed mounting tabs · {data['mounting_area_mm2']:.0f} mm² of wrap area. "
            f"The seam body leaves at least {clearance:g} mm of clearance. "
            "The tapers reach the base corners."
        )
    else:
        detail = f"Classic tabs leave at least {clearance:g} mm from other receiving edges except at the tapered tip."
    return (
        f"{detail} {count} dry supports · {data['base_inset_mm']:.2f} mm inset on free panel edges."
    )


def folding_steps(net: Net) -> str:
    if net.metadata["base_style"] == "jigsaw":
        return (
            "Dry-fit first. Glue the repeated face inside the matching side at the shortest seam. "
            "Swing the diagonal brace across the inside. Reverse-fold its narrow foot and glue it "
            "to the inside of the side carrying the hexagonal panel. Leave the support edge dry. "
            "Fold the four little ears in without glue. Lower the inner hexagon onto the ears and brace. "
            "Glue the four side tabs onto the panel, then fit the wide tab last between them. "
            "Press gently against a flat surface while the glue sets."
        )
    alignment = "aligning the cut rim" if net.metadata["tip_trim_mm"] else "aligning the tip"
    anchor = (
        "On the split tab opposite the base hinge, fold only the two small ears inward. "
        "Leave them dry. Lower the base onto them and glue the centre tab over the underside. "
        if net.metadata["split_anchor"]
        else "This edge is too short for support ears. Lower the base and glue the opposite tab over its underside first. "
    )
    if net.metadata["side_supports"]:
        anchor = (
            "Fold all four small ears inward without glue, two opposite the hinge and one on each neighbouring side of the hinge. "
            "Lower the panel onto them. Glue the middle wrap opposite the hinge first. "
        )
    if net.metadata["base_style"] == "mounting":
        anchor += "Aim the points towards the centre and keep them in one layer. Alternate sides as you glue. "
    return (
        f"Pre-crease and dry-fit. Glue the tapered tab inside the shortest seam, {alignment} first. "
        + anchor
        + "Wrap the remaining side tabs onto the exposed underside of the base. "
        "Press the base against a flat surface while the glue sets."
    )


def calibration_zip(
    artwork: Artwork, net: Net, sheet_width_mm: float, sheet_height_mm: float, margin_mm: float
) -> bytes:
    svg = export_net_svg(
        net, sheet_width_mm, sheet_height_mm, margin_mm, draw_ids=artwork.project.draw_sample_ids
    )
    root = ET.fromstring(svg)
    metadata_element = root.find("{http://www.w3.org/2000/svg}metadata")
    if metadata_element is None or metadata_element.text is None:
        raise ValueError("Calibration SVG is missing its physical dimensions.")
    metadata = json.loads(metadata_element.text)
    piece_id = net.metadata["piece_id"]
    safe_id = html.escape(piece_id)
    side_count = net.metadata["base_side_count"]
    shape_label = "square" if side_count == 4 else "hexagonal"
    interference_status = (
        "Folded tabs checked: no overlaps in their final positions. "
        "The check excludes overlap and contact between tabs on the same receiving face, "
        "assuming zero sheet thickness."
        if net.metadata["folded_tab_interference_verified"]
        and net.metadata["folded_tab_interference_scope"] == "ideal_final_face_placement"
        else "Folded-tab interference has not been verified for this net."
    )
    sizing_label = "Automatic" if net.metadata["tab_sizing"] == "auto" else "Manual"
    depths = glue_depths(net)
    tab_rows = "".join(
        f"<tr><td>{html.escape(seam)}</td><td>{depth:.2f}</td>"
        f"<td>{net.metadata['tab_average_depths_mm'][seam]:.2f}</td>"
        f"<td>{net.metadata['tab_hinge_lengths_mm'][seam]:.2f}</td>"
        f"<td>{net.metadata['tab_areas_mm2'][seam]:.2f}</td></tr>"
        for seam, depth in depths.items()
    )
    reduced_notice = (
        '<p class="note">Tabs reduced to fit the available space: '
        + ", ".join(html.escape(seam) for seam in net.metadata["reduced_tab_seams"])
        + ". Review their depths and glue areas before cutting.</p>"
        if net.metadata["reduced_tab_seams"]
        else ""
    )
    guide = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Fold sample {safe_id}</title>
<style>body{{font:16px system-ui;max-width:850px;margin:50px auto;line-height:1.6;padding:0 24px}}h1{{line-height:1.2}}code{{background:#eee;padding:2px 5px}}.note{{background:#f4e8c9;padding:16px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:6px;text-align:left}}</style>
<h1>Cut and fold sample · {safe_id}</h1><p class="note">Calibration sample only. Physical fit, stock thickness, glue access and assembly have not yet been verified. This package is not a production release of the whole artwork.</p>
<p>Artwork: {artwork.project.board_width_mm:g} × {artwork.project.board_height_mm:g} mm.
Input reference: <code>{artwork.project.geometry_hash()}</code>.</p>
<p>{base_summary(net)} The shortest seam is {net.metadata["apex_seam_length_mm"]:.2f} mm. {tip_summary(net)}</p>
<p>{interference_status} Sheet thickness, folding motion and glue access still need a physical test.</p>
<p>{sizing_label} tab sizing: target depth <strong>{net.metadata["requested_tab_width_mm"]:.2f} mm</strong>; minimum usable depth <strong>{net.metadata["minimum_tab_width_mm"]:.2f} mm</strong>. Actual peak depths: {min(depths.values()):.2f}–{max(depths.values()):.2f} mm.</p>
<p>Each glue tab contains a rectangular glue area against its fold at least {net.metadata["minimum_tab_width_mm"]:g} mm deep and {2 * net.metadata["minimum_tab_width_mm"]:g} mm long.</p>
<p>Automatic sizing starts at 20% of the median base edge, bounded to 6–12 mm or a higher requested minimum. This is a practical starting point for calibration, not a glue-strength certification. Depth is measured out from the fold edge; average depth is glue area divided by hinge length.</p>
{reduced_notice}<table><thead><tr><th>Seam</th><th>Depth (mm)</th><th>Average depth (mm)</th><th>Hinge length (mm)</th><th>Glue area (mm²)</th></tr></thead><tbody>{tab_rows}</tbody></table>
<p>Expected imported drawing bounds: <strong>{metadata["drawing_width_mm"]:.3f} × {metadata["drawing_height_mm"]:.3f} mm</strong>.
The SVG page is {sheet_width_mm:g} × {sheet_height_mm:g} mm; Design Space may discard empty margins.</p>
<ol><li>Import <code>{safe_id}.svg</code> into desktop Cricut Design Space. Verify the drawing bounds above without stretching it.</li>
<li>{cricut_steps(artwork.project.draw_sample_ids)} Do not Flatten.</li>
<li>Check the Make preview on your 12 × 24 inch mat. Check that the material covers the drawing, and that score paths align with the cut outline.</li>
<li>Cut one sample. Keep the scored side outside the {shape_label} pyramid. {folding_steps(net)}</li>
<li>Check base flatness, apex direction, seams, tab coverage and tip quality. Record the stock thickness, scoring tool, glue, settings and measured dimensions before repeating.</li></ol>
<p>Green regions in <code>net_preview.html</code> are glue tabs. Gold ears, if present, are dry supports. Blue dashed lines show folds. The machine SVG uses solid open score paths, not perforation cuts.</p>
<p>The file <code>net.json</code> identifies tab hosts and seams. The corner mark, when enabled, points to the upper-right corner on the front assembly map. Use the app’s Cutting sheets tab for a whole-artwork cutting plan.</p></html>"""
    from .visualization import net_figure

    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr(f"{piece_id}.svg", svg)
        bundle.writestr("project.json", artwork.project.model_dump_json(indent=2))
        bundle.writestr("net.json", json.dumps(net.metadata, indent=2))
        bundle.writestr("pieces.csv", measurements_csv(artwork))
        bundle.writestr("fabrication_guide.html", guide)
        bundle.writestr(
            "net_preview.html",
            net_figure(net, draw_ids=artwork.project.draw_sample_ids).to_html(
                include_plotlyjs=True
            ),
        )
    return output.getvalue()

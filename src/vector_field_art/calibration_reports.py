"""Portable worksheets and history for user-performed physical trials."""

from __future__ import annotations

import html
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from .calibration import (
    CalibrationBook,
    MaterialProfile,
    SampleSnapshot,
    assess_record,
    make_sample,
)
from .models import Artwork
from .reports import calibration_zip
from .unfolding import Net

_DIMENSIONS = {
    "import_width_mm": "Imported drawing width",
    "import_height_mm": "Imported drawing height",
    "base_edge_mm": "Cut base edge",
    "height_mm": "Folded relief height",
    "dx_mm": "Tip X offset (optional)",
    "dy_mm": "Tip Y offset (optional)",
}
_CHECKS = {
    "cut_clean": "Cuts are clean and complete",
    "scores_fold_clean": "Folds follow scores without cracking",
    "tabs_accessible": "Tabs fit, can be pressed and glue securely",
    "base_flat": "Base sits flat after glue has cured",
    "tip_and_seams": "Tip and seams close cleanly",
    "direction_correct": "Tip direction and handedness match the artwork",
}
_SCOPE = (
    "A result applies only to the recorded sample and material setup. "
    "It does not approve the whole artwork or production export. "
    "Repeat with short, tall and strongly leaning pieces, then a small assembled patch."
)
_CSS = """
body {font:15px system-ui,sans-serif;line-height:1.5;color:#233431;
      max-width:900px;margin:36px auto;padding:0 24px}
h1 {font-size:27px;line-height:1.2} h2 {font-size:21px;margin-top:28px}
h3 {font-size:17px} table {border-collapse:collapse;width:100%;margin:12px 0}
th,td {border:1px solid #b6bfba;padding:8px;text-align:left;vertical-align:top}
th {background:#eef1ed} .note {background:#f3eddb;padding:12px;border-left:3px solid #a18d50}
.notes {white-space:pre-wrap;overflow-wrap:anywhere} code {overflow-wrap:anywhere;font-size:12px}
.blank {height:25px;min-width:90px} .meta {color:#53635c;font-size:13px}
.record {border-top:2px solid #7c8c83;margin-top:32px;padding-top:12px}
a {color:#275c55} @media print {body {margin:0;padding:0;font-size:11pt;max-width:none}
thead {display:table-header-group} tr {break-inside:avoid} h2,h3 {break-after:avoid}
.record {break-before:page} .record:first-of-type {break-before:auto}}
"""


def _escape(value: object) -> str:
    return html.escape(str(value))


def _number(value: float | None) -> str:
    return "Not recorded" if value is None else f"{value:.3f}"


def _document(title: str, content: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_escape(title)}</title><style>{_CSS}</style></head>"
        f"<body>{content}</body></html>"
    )


def _material_table(material: MaterialProfile) -> str:
    rows = [
        ("Stock / profile", material.name),
        ("Measured thickness (mm)", _number(material.thickness_mm)),
        ("Blade", material.blade or "Not recorded"),
        ("Mat", material.mat or "Not recorded"),
        ("Grain / finish", material.grain_or_finish or "Not recorded"),
        ("Scoring tool", material.scoring_tool or "Not recorded"),
        ("Design Space material / cutting setting", material.material_setting or "Not recorded"),
        ("Adhesive", material.adhesive or "Not recorded"),
        ("Scored face", material.score_side),
        ("Mirror manually in Design Space", "Yes" if material.mirrored else "No"),
    ]
    return (
        "<table><tbody>"
        + "".join(f"<tr><th>{_escape(k)}</th><td>{_escape(v)}</td></tr>" for k, v in rows)
        + f'</tbody></table><p class="notes">{_escape(material.notes)}</p>'
    )


def _worksheet(material: MaterialProfile, sample: SampleSnapshot) -> str:
    dimensions = "".join(
        f'<tr><th>{label}</th><td>{getattr(sample, name):.3f}</td><td class="blank"></td></tr>'
        for name, label in _DIMENSIONS.items()
    )
    checks = "".join(
        f"<tr><th>{label}</th><td>Not checked / Pass / Fail</td></tr>" for label in _CHECKS.values()
    )
    content = f"""
<h1>Physical calibration worksheet · {_escape(sample.piece_id)}</h1>
<p class="note">Blank worksheet: no measurements or physical checks have been recorded.
{_SCOPE}</p>
<p class="meta">Project <code>{_escape(sample.project_hash)}</code><br>
Exact net <code>{_escape(sample.net_fingerprint)}</code></p>
<h2>1. Record the stock and tools</h2>
{_material_table(material)}
<p>Use the same stock, grain orientation, tools and adhesive for this trial. Record any
changes in the app before saving the result. The SVG is unmirrored; the mirror setting
above records an action to perform manually in Design Space, not a change to the file.</p>
<h2>2. Verify the import before cutting</h2>
<p>Import the supplied SVG. Select the complete drawing and compare its size with
<strong>{sample.import_width_mm:.3f} × {sample.import_height_mm:.3f} mm</strong>.
These are the exported cut-outline bounds, including any quarter-turn needed to fit.
They are not the SVG page dimensions. Design Space may discard empty margins.</p>
<p>Recorded usable sheet: {sample.sheet_width_mm:g} × {sample.sheet_height_mm:g} mm;
extra margin: {sample.margin_mm:g} mm. Check that your actual cardstock covers the drawing.</p>
<ol><li>Assign black CUT to Basic Cut and blue SCORE to Score. Attach both layers
and inspect their alignment in the Make preview. Do not Flatten.</li>
<li>If imported dimensions differ, resolve units or scaling before cutting. Do not
stretch width and height independently to make the readings pass.</li>
<li>Establish the scored face on scrap. For Double Scoring Wheel, fold into the score;
when the finished side faces down, mirror an asymmetric design exactly once in Design
Space, including both attached layers. Check the assembled piece against the artwork.</li></ol>
<h2>3. Cut, dry-fit and glue one sample</h2>
<p>Choose the actual material and available scoring tool in Design Space and make a test
cut. If necessary, adjust cutting pressure; the More/Less setting does not change scoring
wheel pressure. Peel the mat away from the cardstock to reduce curling.</p>
<p>Pre-crease the folds, bring the side triangles into a shell and dry-fit the base.
Check that every tab can be glued and pressed, especially the final seam, before applying
adhesive. Close the side seam, then the base where access allows. Let the adhesive cure
before checking base flatness, seam closure and tip quality.</p>
<p>Expected tab depths: {sample.tab_min_depth_mm:.3f}–{sample.tab_max_depth_mm:.3f} mm.
Ideal folded lean: {sample.lean_deg:.2f}° from the board normal. Sheet thickness and
folding behaviour may cause differences from these ideal dimensions.</p>
<h2>4. Measure and record what happened</h2>
<p>All readings below are in millimetres. Measure the base polygon edge between its
corners, excluding tabs. Relief height is the perpendicular distance from the base plane
to the tip, not a sloping side edge. Optional tip offsets require the intended board
orientation: from base centre, positive X is right and positive Y is up on the board.</p>
<table><thead><tr><th>Measurement</th><th>Expected (mm)</th><th>Actual (mm)</th></tr></thead>
<tbody>{dimensions}</tbody></table>
<p>Chosen measurement tolerance: ±________ mm. Choose a tolerance appropriate to the
stock and measuring tools; this worksheet does not supply observed results.</p>
<table><thead><tr><th>Physical observation</th><th>Circle one</th></tr></thead>
<tbody>{checks}</tbody></table>
<p>Date / operator: __________________________________________</p>
<p>Notes, failed seams and changes for the next trial:</p><div class="blank"></div>
<div class="blank"></div>
<p>Return to Guided physical calibration in the app, enter these readings and observations,
save the trial, then download the calibration log. A failed or incomplete trial remains
useful evidence; do not replace missing readings with the expected values.</p>
<p class="meta">Official guidance:
<a href="https://help.cricut.com/hc/en-us/articles/360009380514-How-to-use-Attach-in-Design-Space">Attach</a> ·
<a href="https://help.cricut.com/hc/en-us/articles/360009518113-Cricut-Scoring-Wheel-Tools">Scoring tools</a> ·
<a href="https://help.cricut.com/hc/en-us/articles/20870548437527-Cricut-Cardstock-Instructions">Cardstock</a>.</p>
"""
    return _document(f"Physical calibration · {sample.piece_id}", content)


def guided_calibration_zip(
    artwork: Artwork, net: Net, material: MaterialProfile, sample: SampleSnapshot
) -> bytes:
    """Add a blank worksheet and exact reference to the existing sample package."""
    current = make_sample(
        artwork, net, sample.sheet_width_mm, sample.sheet_height_mm, sample.margin_mm
    )
    if sample != current:
        raise ValueError("The calibration reference changed. Regenerate this sample package.")
    original = calibration_zip(
        artwork, net, sample.sheet_width_mm, sample.sheet_height_mm, sample.margin_mm
    )
    output = io.BytesIO()
    with ZipFile(io.BytesIO(original)) as source, ZipFile(output, "w", ZIP_DEFLATED) as destination:
        for entry in source.infolist():
            destination.writestr(entry, source.read(entry.filename))
        destination.writestr(
            "calibration_reference.json",
            json.dumps(
                {
                    "schema_version": 1,
                    "purpose": "physical_calibration_reference",
                    "material": material.model_dump(mode="json"),
                    "sample": sample.model_dump(mode="json"),
                    "production_ready": False,
                },
                indent=2,
                allow_nan=False,
            ),
        )
        destination.writestr("physical_calibration_worksheet.html", _worksheet(material, sample))
    return output.getvalue()


def calibration_report_html(book: CalibrationBook) -> str:
    """Render historical observations, deriving every status from its evidence."""
    sections = [
        f'<h1>Physical calibration log</h1><p class="note">{_SCOPE}</p>',
        "<h2>Current material setup</h2>" + _material_table(book.material),
        f"<p>{len(book.records)} recorded trial(s). Historical results retain their own setup "
        "and exact net reference. They are not automatically applied to a current design.</p>",
    ]
    for record in book.records:
        assessment = assess_record(record)
        sample = record.sample
        dimensions = []
        for name, label in _DIMENSIONS.items():
            expected = getattr(sample, name)
            measured = getattr(record.measurements, name)
            deviation = "—" if measured is None else f"{measured - expected:+.3f}"
            dimensions.append(
                f"<tr><th>{label}</th><td>{expected:.3f}</td>"
                f"<td>{_number(measured)}</td><td>{deviation}</td></tr>"
            )
        checks = "".join(
            f"<tr><th>{label}</th><td>{_escape(getattr(record.checks, name))}</td></tr>"
            for name, label in _CHECKS.items()
        )
        issues = (
            "<ul>" + "".join(f"<li>{_escape(issue)}</li>" for issue in assessment.issues) + "</ul>"
            if assessment.issues
            else "<p>All required recorded measurements and observations passed for this sample.</p>"
        )
        setup = (
            "Matches the current material setup."
            if record.material == book.material
            else "Historical material setup differs from the current setup."
        )
        sections.append(f"""
<section class="record"><h2>{_escape(sample.piece_id)} · {_escape(assessment.status)}</h2>
<p>{_escape(record.recorded_at.isoformat())} · {_escape(setup)}</p>
<p class="meta">Trial <code>{_escape(record.id)}</code><br>
Project <code>{_escape(sample.project_hash)}</code><br>
Exact net <code>{_escape(sample.net_fingerprint)}</code></p>
{_material_table(record.material)}
<p>Chosen tolerance: ±{record.tolerance_mm:g} mm.
Expected tab depths: {sample.tab_min_depth_mm:.3f}–{sample.tab_max_depth_mm:.3f} mm;
lean: {sample.lean_deg:.2f}°.</p>
<table><thead><tr><th>Measurement</th><th>Expected (mm)</th><th>Actual (mm)</th>
<th>Difference (mm)</th></tr></thead><tbody>{"".join(dimensions)}</tbody></table>
<table><thead><tr><th>Observation</th><th>Result</th></tr></thead><tbody>{checks}</tbody></table>
{issues}<h3>Trial notes</h3><p class="notes">{_escape(record.notes) or "No notes recorded."}</p>
</section>""")
    return _document("Physical calibration log", "".join(sections))

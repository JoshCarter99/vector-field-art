"""Portable registration package for plotting paper placement templates."""

from __future__ import annotations

import csv
import html
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

from .assembly import (
    RegistrationTemplateSettings,
    assembly_map_svg,
    assembly_records,
    registration_files,
    registration_manifest,
)
from .models import Artwork
from .packing import SheetLayout


def assembly_csv(artwork: Artwork, layout: SheetLayout | None = None) -> str:
    records = assembly_records(artwork, layout)
    result = io.StringIO(newline="")
    writer = csv.DictWriter(result, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return result.getvalue()


def export_assembly_zip(
    artwork: Artwork, settings: RegistrationTemplateSettings, layout: SheetLayout | None = None
) -> bytes:
    manifest = registration_manifest(artwork, settings)
    files = registration_files(artwork, settings)
    instructions = "".join(f"<li>{html.escape(item)}</li>" for item in manifest["instructions"])
    rows = "".join(
        f'<tr><td><a href="{tile["file"]}">{tile["id"]}</a></td>'
        f"<td>{tile['x_mm']:.2f}, {tile['y_mm']:.2f}</td><td>{len(tile['piece_ids'])}</td></tr>"
        for tile in manifest["tiles"]
    )
    guide = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Assembly templates</title>
<style>body{{font:16px system-ui;line-height:1.6;max-width:900px;margin:40px auto;padding:0 20px;color:#26362f}}
table{{border-collapse:collapse}}td,th{{padding:8px 16px;border-bottom:1px solid #ddd;text-align:left}}
img{{max-width:100%;max-height:900px}}.note{{background:#f5eedb;padding:16px}}</style></head><body>
<h1>Assembly map and paper templates</h1><p>{html.escape(artwork.project.name)} ·
{artwork.project.board_width_mm:g} × {artwork.project.board_height_mm:g} mm · {manifest["tile_count"]} tiles.</p>
<p class="note">These are placement guides, not pyramid cutting sheets or approval of the design.
Run whole-artwork checks separately. Plot onto removable template paper; transfer the layout to the board.
The overview below is scaled to fit this guide. Use the registration SVGs at their specified physical size.</p>
<p><strong>Front view. R001 is the bottom row. X increases right; Y increases up.</strong>
The chevron points to the physical upper-right base corner, not the tip lean. Match the marked corner on the
piece to this corner. The lettering's up direction is unrelated to board orientation.</p>
<ol>{instructions}</ol>
<p>Every tile's imported drawing must measure <strong>{manifest["drawing_width_mm"]:.3f} ×
{manifest["drawing_height_mm"]:.3f} mm</strong>. The small scale bar is labelled in millimetres.
Use actual size; do not fit to page. In Design Space assign every template path to Pen and Attach.
Cutting-sheet mirroring settings do not apply to these front-facing templates.</p>
<p>Tile IDs identify paper tiles. Piece IDs identify pyramids. They use the same row/column notation;
use their position in the page header versus inside a base outline to distinguish them.
Coordinates below locate the content's bottom-left on the board. The drawn page frame is not the board edge.</p>
<table><thead><tr><th>Template tile</th><th>Board origin X, Y (mm)</th><th>Complete piece labels</th></tr></thead>
<tbody>{rows}</tbody></table>
<p><a href="assembly.csv">Piece coordinates and cutting-sheet assignments</a> ·
<a href="assembly_map.svg">Full-size reference overview</a></p>
<img src="assembly_map.svg" alt="Front-view assembly overview">
<p>Project reference: {artwork.project.geometry_hash()}. Keep this package with its project and matching cutting kit.</p>
</body></html>"""
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        bundle.writestr("project.json", artwork.project.model_dump_json(indent=2))
        bundle.writestr(
            "registration_manifest.json", json.dumps(manifest, indent=2, allow_nan=False)
        )
        bundle.writestr("assembly_map.svg", assembly_map_svg(artwork, layout))
        bundle.writestr("assembly.csv", assembly_csv(artwork, layout))
        bundle.writestr("assembly_guide.html", guide)
        for path, content in files.items():
            bundle.writestr(path, content)
    return output.getvalue()

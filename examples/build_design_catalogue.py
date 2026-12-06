"""Build original, editable compositions inspired by the supplied reference set.

Run with the project's Python environment. This writes a review catalogue,
loadable projects for the original archive; it does not change the curated app presets.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from vector_field_art.collision import validate_artwork
from vector_field_art.fields import MAX_AST_NODES, evaluate_expression
from vector_field_art.geometry import build_artwork
from vector_field_art.models import Project
from vector_field_art.visualization import COLOUR_PRESETS

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "exports" / "design_catalogue"
PROJECTS = ROOT / "examples" / "design_library"


def orbit(u="x", v="y", radius2="0.4", attraction="1.5"):
    r2 = f"({u})**2+({v})**2"
    return (
        f"(({v})+{attraction}*({u})*({radius2}-({r2})))/(1+{r2})",
        f"(-({u})+{attraction}*({v})*({radius2}-({r2})))/(1+{r2})",
    )


def definitions():
    orbit_x, orbit_y = orbit()
    halo_x, halo_y = orbit("x+0.22", "1.15*(y-0.22)", "0.5", "1.2")
    return [
        dict(
            slug="01-orbit",
            name="Orbit",
            references=[1, 4, 5],
            shape="hexagon",
            colour="White",
            description="Clockwise circulation gathers around a raised oval ring, with a quieter centre and inward flow outside it.",
            controls="Ring radius, attraction toward the ring, circulation direction and ridge height.",
            fx=orbit_x,
            fy=orbit_y,
            fz="exp(-14*(sqrt(x*x+y*y+0.001)-0.63)**2)",
            relief=(22, 55),
            reach=30,
        ),
        dict(
            slug="02-eccentric-halo",
            name="Eccentric Halo",
            references=[4],
            shape="hexagon",
            colour="Grey",
            description="An oval orbit shifted toward the upper left, leaving unequal space around a sweeping raised rim.",
            controls="Focal position, oval proportions, rim width and lean strength.",
            fx=halo_x,
            fy=f"({halo_y})/1.15",
            fz="exp(-10*(sqrt((x+0.22)**2+(1.15*(y-0.22))**2+0.001)-0.71)**2)",
            relief=(22, 60),
            reach=30,
        ),
        dict(
            slug="03-spiral-bloom",
            name="Spiral Bloom",
            references=[2],
            shape="hexagon",
            colour="White",
            description="An outward, counterclockwise spiral with a low centre and gentle ripples through the flow.",
            controls="Outward drift, spiral direction, ripple strength and the centre-to-edge height rise.",
            fx="(-y+0.38*x+0.14*sin(2*pi*y))/sqrt(0.12+x*x+y*y)",
            fy="(x+0.38*y+0.14*sin(2*pi*x))/sqrt(0.12+x*x+y*y)",
            fz="minimum(1,sqrt(x*x+y*y)/1.1)",
            relief=(18, 55),
            reach=32,
        ),
        dict(
            slug="04-ribbon-cycle",
            name="Ribbon Cycle",
            references=[5, 4],
            shape="hexagon",
            colour="Blue",
            description="A closed circulating flow with compressed sides and broad turns, like a ribbon bending around an oval.",
            controls="Cycle width, nonlinear damping, height-band phase and lean strength.",
            fx="y/(1+x*x+y*y)",
            fy="(0.65*(1-5*x*x)*y-x)/(1+x*x+y*y)",
            fz="0.5+0.25*sin(pi*x)+0.25*cos(pi*y)",
            relief=(22, 55),
            reach=30,
        ),
        dict(
            slug="05-eddy-garden",
            name="Eddy Garden",
            references=[3, 2],
            shape="hexagon",
            colour="Grey",
            description="A regular field of alternating eddies, with calm points and saddles separating the small rotating regions.",
            controls="Eddy count, spacing, phase and the broad relief envelope.",
            fx="sin(2*pi*y)*cos(2*pi*x)",
            fy="-sin(2*pi*x)*cos(2*pi*y)",
            fz="0.5+0.5*cos(pi*x)*cos(pi*y)",
            relief=(20, 45),
            reach=28,
        ),
        dict(
            slug="06-tidal-eye",
            name="Tidal Eye",
            references=[6],
            shape="hexagon",
            colour="Blue",
            description="A rotating raised centre between broad currents, with saddle-like transitions on either side.",
            controls="Separation of the saddles, damping, central height and flow strength.",
            fx="y",
            fy="-0.65*sin(1.5*pi*x)-0.15*y",
            fz="exp(-2.5*x*x-1.5*y*y)",
            relief=(25, 55),
            reach=32,
        ),
        dict(
            slug="07-corner-bloom",
            name="Corner Bloom",
            references=[8],
            shape="hexagon",
            colour="White",
            description="Short, quiet pyramids near an upper-left focus open into an increasingly tall, sweeping fan.",
            controls="Focal position, fan-versus-swirl balance, outer height and lean strength.",
            fx="(0.65*(x+0.6)-(y-0.6))/sqrt(0.18+(x+0.6)**2+(y-0.6)**2)",
            fy="((x+0.6)+0.65*(y-0.6))/sqrt(0.18+(x+0.6)**2+(y-0.6)**2)",
            fz="1-exp(-0.9*((x+0.6)**2+(y-0.6)**2))",
            relief=(18, 60),
            reach=34,
        ),
        dict(
            slug="08-woven-currents",
            name="Woven Currents",
            references=[9],
            shape="hexagon",
            colour="Blue",
            description="Crossing diagonal sweeps and alternating height bands give the surface a woven rhythm.",
            controls="Band spacing, crossing angle, phase and ridge height.",
            fx="sin(1.5*pi*y+0.55*sin(pi*x))",
            fy="0.8*sin(1.5*pi*x-0.55*sin(pi*y))",
            fz="0.5+0.5*sin(pi*(x+y))*cos(pi*(x-y))",
            relief=(20, 55),
            reach=30,
        ),
        dict(
            slug="09-night-fold",
            name="Night Fold",
            references=[10, 9],
            shape="hexagon",
            colour="Charcoal",
            description="Large curved ridges join several turning pockets, with a dark surface emphasising the changing facets.",
            controls="Number of folds, wave phase, ridge contrast and lean strength.",
            fx="sin(pi*y+0.8*sin(pi*x))+0.3*cos(2*pi*x)",
            fy="sin(pi*x-0.7*sin(pi*y))-0.3*cos(2*pi*y)",
            fz="0.5+0.3*cos(pi*x)*cos(pi*y)+0.2*sin(2*pi*y)",
            relief=(20, 60),
            reach=32,
        ),
        dict(
            slug="10-square-drift",
            name="Square Drift",
            references=[7],
            shape="square",
            colour="White",
            description="Broad serpentine direction and height waves across an aligned square grid suggest draped fabric.",
            controls="Wave spacing, cross-flow, relief depth and lean strength.",
            fx="sin(pi*y+0.7*sin(pi*x))",
            fy="0.5*sin(pi*x)-0.4*y",
            fz="0.5+0.3*cos(pi*x)+0.2*sin(pi*y)",
            relief=(20, 50),
            reach=30,
        ),
    ]


def build_projects():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PROJECTS.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "projects").mkdir(exist_ok=True)
    records, artworks = [], []
    gx, gy = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 65))
    for design in definitions():
        for key in ("fx", "fy", "fz"):
            assert sum(1 for _ in ast.walk(ast.parse(design[key], mode="eval"))) <= MAX_AST_NODES
            evaluate_expression(design[key], gx, gy)
        start, end = design["relief"]
        project = Project(
            name=design["name"],
            board_width_mm=889,
            board_height_mm=1270,
            display_units="inches",
            columns=21,
            margin_mm=12.7,
            clearance_mm=0.5,
            base_shape=design["shape"],
            base_gap_mm=2,
            fx=design["fx"],
            fy=design["fy"],
            fz=design["fz"],
            height_offset_mm=start,
            height_scale_mm=end - start,
        )
        artwork = build_artwork(project)
        longest = max(float(np.linalg.norm(p.raw_vector[:2])) for p in artwork.pyramids)
        scale = design["reach"] / longest
        # Tune only the horizontal scale. No pieces, margins or checks are removed.
        for attempt in range(12):
            project = Project(**(project.model_dump() | {"horizontal_scale_mm": round(scale, 4)}))
            artwork = build_artwork(project)
            report = validate_artwork(artwork, project.clearance_mm)
            overhang = max(v for k, v in artwork.metrics.items() if k.startswith("overhang_"))
            if report.passed and overhang <= 1e-6:
                break
            scale *= 0.85
        else:
            raise ValueError(f"Could not establish a valid starting geometry: {design['name']}")
        contents = project.model_dump_json(indent=2)
        filename = f"{design['slug']}.json"
        (PROJECTS / filename).write_text(contents, encoding="utf-8")
        (OUTPUT / "projects" / filename).write_text(contents, encoding="utf-8")
        record = design | {
            "project_file": f"projects/{filename}",
            "project_hash": project.geometry_hash(),
            "horizontal_scale_mm": project.horizontal_scale_mm,
            "piece_count": len(artwork.pyramids),
            "actual_min_height_mm": min(float(p.displacement[2]) for p in artwork.pyramids),
            "actual_max_height_mm": artwork.metrics["max_height_mm"],
            "max_abs_dx_mm": artwork.metrics["max_abs_dx_mm"],
            "max_abs_dy_mm": artwork.metrics["max_abs_dy_mm"],
            "geometry_check": asdict(report)
            | {
                "passed": report.passed,
                "clearance_mm": project.clearance_mm,
                "overhang_mm": overhang,
            },
            "nets_checked": False,
            "physical_trial_completed": False,
            "suggested_lighting": "Upper left",
        }
        records.append(record)
        artworks.append(artwork)
        print(
            f"{design['name']}: {len(artwork.pyramids)} pieces, {record['actual_min_height_mm']:.1f}–{record['actual_max_height_mm']:.1f} mm high, scale {scale:.2f}, geometry passed",
            flush=True,
        )
    manifest = {
        "catalogue_version": 1,
        "created": "2026-12-05",
        "board_inches": [35, 50],
        "columns": 21,
        "status": "Original composed starting designs; geometry checked, nets and physical fabrication not yet checked.",
        "coordinate_note": "x and y independently span -1 to 1. Rings are portrait ovals. Resizing changes their physical proportions.",
        "presentation_note": "Colour and lighting are catalogue suggestions, not fields in the current Project JSON schema.",
        "designs": records,
    }
    (OUTPUT / "catalogue.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return records, artworks


def render_catalogue(records, artworks):
    from render_design_catalogue import artwork_thumbnail, field_thumbnail

    (OUTPUT / "previews").mkdir(exist_ok=True)
    cards = []
    for record, artwork in zip(records, artworks):
        slug = record["slug"]
        for suffix, svg in [
            ("artwork", artwork_thumbnail(artwork, COLOUR_PRESETS[record["colour"]])),
            ("field", field_thumbnail(artwork, COLOUR_PRESETS[record["colour"]])),
        ]:
            (OUTPUT / "previews" / f"{slug}-{suffix}.svg").write_text(svg, encoding="utf-8")
        expressions = "".join(
            f"<div><b>{key.upper()}</b><code>{html.escape(record[key])}</code></div>"
            for key in ("fx", "fy", "fz")
        )
        cards.append(f'''<article id="{slug}"><header><span class="tag">{slug[:2]} / {record["shape"]}</span><h2>{record["name"]}</h2><p>{record["description"]}</p></header>
          <div class="views"><figure><img src="previews/{slug}-artwork.svg" alt="{record["name"]} pyramid composition"><figcaption>Folded artwork · suggested {record["colour"].lower()}</figcaption></figure><figure><img src="previews/{slug}-field.svg" alt="{record["name"]} plan-view vector field"><figcaption>Plan view · direction and relative lean</figcaption></figure></div>
          <div class="facts"><span>{record["piece_count"]} pieces</span><span>{record["actual_min_height_mm"]:.1f}–{record["actual_max_height_mm"]:.1f} mm relief</span><span>Max |X| {record["max_abs_dx_mm"]:.1f} mm · |Y| {record["max_abs_dy_mm"]:.1f} mm</span></div>
          <p class="small">Reference photos {", ".join(map(str, record["references"]))}. Try adjusting: {record["controls"]}</p>
          <a class="download" href="{record["project_file"]}" download>Download editable project JSON</a>
          <details><summary>Equations and starting settings</summary>{expressions}<p>Horizontal scale: {record["horizontal_scale_mm"]:g} mm. Height = {record["relief"][0]:g} + {record["relief"][1] - record["relief"][0]:g} × Fz mm. Suggested light: Upper left.</p><p>Geometry check passed for project {record["project_hash"]}: no overlap/contact, requested 0.5 mm ideal clearance certified, no board overhang. Nets, material thickness and folding have not been checked.</p></details></article>''')
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vector / Form · Design collection</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f5f3ee;color:#243831;font:16px/1.6 system-ui,sans-serif}.wrap{max-width:1440px;margin:auto;padding:48px 28px}h1{font-size:clamp(32px,5vw,64px);line-height:1.1;letter-spacing:-2px;margin:16px 0}h2{font-size:28px;line-height:1.2;margin:8px 0}.eyebrow,.tag{font-size:12px;text-transform:uppercase;letter-spacing:2px;color:#64766d}.intro{max-width:950px}.intro p{font-size:18px}.notice{background:#e5ebe4;padding:20px 24px;border-radius:12px;margin:24px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:28px}article{background:white;border:1px solid #dce2da;border-radius:18px;overflow:hidden;padding:26px}header p{min-height:78px}.views{display:grid;grid-template-columns:1.25fr 1fr;gap:8px}figure{margin:0;min-width:0}img{width:100%;height:auto;display:block}figcaption,.small{font-size:13px;color:#596960}.facts{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}.facts span{background:#f0f3ee;padding:5px 9px;border-radius:6px;font-size:12px}.download{display:inline-block;background:#254c41;color:white;padding:10px 16px;border-radius:8px;text-decoration:none}details{font-size:13px;margin-top:20px}summary{cursor:pointer}code{display:block;background:#f5f5f1;padding:10px;overflow-wrap:anywhere;margin:6px 0 12px}nav{display:flex;flex-wrap:wrap;gap:9px;margin:28px 0}nav a{color:#254c41;text-decoration:none;border:1px solid #b9c8bc;padding:5px 11px;border-radius:20px;font-size:13px}footer{margin-top:32px;color:#596960;font-size:14px}@media(max-width:850px){.grid{grid-template-columns:1fr}.wrap{padding:28px 16px}article{padding:18px}header p{min-height:0}}@media print{.grid{display:block}article{break-inside:avoid;margin:20px 0}.download{color:#243831;background:none}.views img{max-height:330px}}
    </style></head><body><main class="wrap"><div class="intro"><span class="eyebrow">Vector / Form · collection 01 · 5 December 2026</span><h1>Ten fields.<br>Ten folded compositions.</h1><p>Original starting designs inspired by your reference photos. Each uses a 35 × 50-inch portrait board, 21 pyramids across, a 12.7 mm board margin and a 2 mm gap between bases. The equations, heights and lean remain editable.</p></div>
    <div class="notice"><b>How to use:</b> download a project below, then in the app choose <b>Open or save a project → Project JSON → Load project</b>. Set the suggested colour and Upper left lighting separately in Artwork. Save your current project before replacing it.<br><b>Check status:</b> each exact starting geometry passed overlap, contact, ideal 0.5 mm clearance and overhang checks. These are finished visual compositions, not ready-to-cut kits: use Cutting sheets for complete net/tab/packing validation and Physical calibration for a material trial.</div>"""
    page += (
        "<nav>"
        + "".join(f'<a href="#{r["slug"]}">{r["name"]}</a>' for r in records)
        + '</nav><section class="grid">'
        + "".join(cards)
        + "</section>"
    )
    page += """<footer><p>The arrows and annotations in photos 1–6 were treated as references for planar direction. Their height profiles are original additions. Photos 1, 4 and 5 belong to the same orbit family; the three orbit-related designs deliberately vary centre, dynamics and relief. Photo 7 appears to use open/truncated modules and a curved surface: Square Drift interprets its rhythm using closed pyramids on the flat board supported by this app.</p><p>These are interpretations, not recovered source equations or exact reproductions. Fields use independent normalized x/y coordinates, so radial motifs become portrait ovals. All 3D thumbnails use the same perspective comparison view and facet lighting; cast shadows are not simulated. Colour and lighting are suggestions and are not stored in project JSON. Full measurements and exact check records are in catalogue.json. Any geometry edit requires new checks.</p></footer></main></body></html>"""
    (OUTPUT / "catalogue.html").write_text(page, encoding="utf-8")
    with ZipFile(OUTPUT.parent / "design_catalogue.zip", "w", ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-only", action="store_true")
    args = parser.parse_args()
    records, artworks = build_projects()
    if not args.projects_only:
        render_catalogue(records, artworks)

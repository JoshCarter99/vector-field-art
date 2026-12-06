"""Build the curated eddy collection. Values are doubled by the app loader."""

import json
from pathlib import Path

import numpy as np
from build_design_catalogue import definitions

from vector_field_art.fields import evaluate_expression
from vector_field_art.models import Project

ROOT = Path(__file__).resolve().parents[1]

DESIGNS = [
    (
        "Warped Eddies",
        "Eddy Garden loosened into uneven, bending cells, with quiet pockets between busy turns.",
        "sin(2*pi*y+0.9*sin(pi*x))*cos(2*pi*x+0.65*sin(pi*y))",
        "-sin(2*pi*x+0.65*sin(pi*y))*cos(2*pi*y+0.9*sin(pi*x))",
        "0.5+0.3*cos(pi*x+0.7*sin(pi*y))*cos(pi*y)+0.2*sin(2*pi*y)",
    ),
    (
        "Confluence",
        "Several scales of rotating flow meet, forming large turning regions threaded with smaller eddies.",
        "sin(pi*y)*cos(pi*x)+0.45*sin(3*pi*y+0.6)*cos(2*pi*x)",
        "-sin(pi*x)*cos(pi*y)-0.3*sin(2*pi*x)*cos(3*pi*y+0.6)",
        "0.5+0.3*cos(pi*x)*cos(pi*y)+0.2*cos(2*pi*x+3*pi*y)",
    ),
    (
        "Scattered Vortices",
        "Three unequal, offset whirlpools pull against one another, with open stretches between them.",
        "-(y-0.4)*exp(-4*((x+0.45)**2+(y-0.4)**2))+1.2*(y+0.15)*exp(-6*((x-0.4)**2+(y+0.15)**2))-(y+0.65)*exp(-7*(x*x+(y+0.65)**2))",
        "(x+0.45)*exp(-4*((x+0.45)**2+(y-0.4)**2))-1.2*(x-0.4)*exp(-6*((x-0.4)**2+(y+0.15)**2))+x*exp(-7*(x*x+(y+0.65)**2))",
        "0.3+0.35*exp(-3*((x+0.45)**2+(y-0.4)**2))+0.35*exp(-5*((x-0.4)**2+(y+0.15)**2))",
    ),
    (
        "Estuary",
        "A winding through-current catches in eddies along its banks; flowing and less evenly patterned.",
        "0.25+0.65*sin(2*pi*y+0.9*sin(pi*x))*cos(pi*x)+0.2*cos(3*pi*y+x)",
        "-0.55*sin(pi*x)*cos(2*pi*y+0.9*sin(pi*x))+0.2*sin(3*pi*x-y)",
        "0.5+0.3*sin(pi*y+0.8*sin(pi*x))+0.2*cos(2*pi*x-y)",
    ),
    (
        "Interference",
        "Oblique waves create irregular clusters of turns and saddles, with no simple repeating square grid.",
        "0.6*sin(2*pi*y+0.7*x)*cos(1.4*pi*x)+0.4*sin(2.7*pi*y-1.1*pi*x+0.8)",
        "-0.6*sin(1.4*pi*x)*cos(2*pi*y+0.7*x)+0.4*cos(2.2*pi*x+1.3*pi*y)",
        "0.5+0.25*cos(1.7*pi*x+0.9*pi*y)+0.25*sin(2.3*pi*y-0.8*pi*x)",
    ),
    (
        "Braided Eddies",
        "Small alternating curls follow bending bands, combining the detail of Eddy Garden with woven movement.",
        "sin(3*pi*y+sin(pi*x))*cos(1.5*pi*x+0.4*sin(pi*y))",
        "-0.75*sin(1.5*pi*x+0.4*sin(pi*y))*cos(3*pi*y+sin(pi*x))+0.2*sin(pi*y)",
        "0.5+0.3*cos(pi*x)*sin(2*pi*y+0.7*sin(pi*x))+0.2*cos(3*pi*y)",
    ),
]


def build():
    catalogue = {"designs": definitions()}
    records = []
    for name in ("Orbit", "Eddy Garden", "Woven Currents"):
        original = next(d for d in catalogue["designs"] if d["name"] == name)
        project = json.loads(
            (ROOT / "examples/design_library" / f"{original['slug']}.json").read_text()
        )
        records.append({"description": original["description"], "project": project})
    x, y = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 65))
    for name, description, fx, fy, fz in DESIGNS:
        vx, vy, vz = [evaluate_expression(expr, x, y) for expr in (fx, fy, fz)]
        assert np.min(vz) >= 0 and np.max(vz) <= 1
        scale = round(28 / float(np.max(np.hypot(vx, vy))), 4)
        project = Project(
            name=name,
            fx=fx,
            fy=fy,
            fz=fz,
            base_gap_mm=2,
            horizontal_scale_mm=scale,
            height_scale_mm=30,
            height_offset_mm=20,
        )
        records.append({"description": description, "project": project.model_dump()})
    target = ROOT / "src/vector_field_art/design_presets.json"
    target.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} designs plus the built-in Swirl")


if __name__ == "__main__":
    build()

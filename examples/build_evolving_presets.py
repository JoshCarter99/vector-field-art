"""Compose evolving patterns and richer variants without replacing originals."""

import json
from pathlib import Path

import numpy as np

from vector_field_art.fields import evaluate_expression
from vector_field_art.models import Project

ROOT = Path(__file__).resolve().parents[1]


def definitions():
    # Smooth spatial phase changes let motifs evolve rather than merely repeat.
    a = "(pi*(2*x+0.7*y*y)+0.8*sin(pi*y))"
    b = "(pi*(2*y-0.55*x*x)+0.6*sin(pi*x))"
    r1 = "sqrt((x+0.42)**2+y**2+0.025)"
    r2 = "sqrt((x-0.42)**2+y**2+0.025)"
    p, q = f"(15.707963267948966*{r1})", f"(15.707963267948966*{r2}+0.7)"
    return [
        dict(
            name="Interference - Metamorphosis",
            description="Familiar interference cells gradually bend, lengthen and exchange neighbours across two opposing diagonal sweeps.",
            fx=f"sin{b}*cos{a}+0.28*sin(pi*(x-y))",
            fy=f"-sin{a}*cos{b}+0.22*cos(pi*(x+y))",
            fz=f"0.5+0.32*cos{a}*cos{b}+0.18*sin(pi*(x-y))",
        ),
        dict(
            name="Eddy Garden - Unravelling",
            description="A disciplined garden at the bottom opens into larger, freer turns toward the top, keeping a few small eddies caught in the transition.",
            fx="0.5*(1-y)*sin(2*pi*y)*cos(2*pi*x)+0.5*(1+y)*(0.65*sin(pi*y+0.7*x)-0.35*y)",
            fy="-0.5*(1-y)*sin(2*pi*x)*cos(2*pi*y)+0.5*(1+y)*(0.7*sin(pi*x-0.6*y)+0.3*x)",
            fz="0.5+0.25*(1-y)*cos(pi*x)*cos(pi*y)+0.25*(1+y)*sin(pi*x+0.6*sin(pi*y))",
        ),
        dict(
            name="Migration",
            description="Tight diagonal ranks loosen into a broad turning flight, with a quiet off-centre pocket anchoring the composition.",
            fx="0.5*(1-x)*sin(pi*(2*y+x))+0.5*(1+x)*(-y+0.25*sin(2*pi*x))",
            fy="0.5*(1-x)*cos(pi*(2*y+x))+0.5*(1+x)*(x-0.3+0.25*cos(pi*y))",
            fz="0.25+0.35*(1-exp(-3*((x-0.3)**2+(y+0.2)**2)))+0.2*(1+sin(pi*(x-y)))",
        ),
        dict(
            name="Fault Lines",
            description="Offset bands meet along a soft diagonal fault: ordered rows kink, split and reconnect without a hard seam.",
            fx="sin(2*pi*y+1.3*(x+0.35*y)/sqrt(0.08+(x+0.35*y)**2))*cos(1.3*pi*x)",
            fy="-sin(1.3*pi*x+0.5*sin(pi*y))*cos(2*pi*y+0.8*x)+0.2*sin(pi*(x-y))",
            fz="0.5+0.3*cos(2*pi*y+1.3*(x+0.35*y)/sqrt(0.08+(x+0.35*y)**2))+0.2*sin(pi*x)",
        ),
        dict(
            name="Tidal Mosaic",
            description="Unequal islands of rotation nest inside larger meanders; curved seams keep the busy areas connected to quieter stretches.",
            fx="sin(pi*(2.2*y+0.65*x*y)+0.9*sin(pi*x))*cos(pi*(1.4*x+0.3*y*y))",
            fy="-sin(pi*(1.4*x+0.3*y*y))*cos(pi*(2.2*y+0.65*x*y)+0.9*sin(pi*x))+0.25*sin(pi*(x+y))",
            fz="0.5+0.3*cos(pi*(x-y)+0.8*sin(pi*y))+0.2*sin(pi*(2.2*y+0.65*x*y))",
        ),
        dict(
            name="Double Slit - Wavefronts",
            description="Two overlapping ripple systems create a woven field of peaks and cancellations. Tips lean with the combined wave slopes, reversing across crests.",
            fx=f"-sin{p}*(x+0.42)/{r1}-sin{q}*(x-0.42)/{r2}",
            fy=f"-sin{p}*y/{r1}-sin{q}*y/{r2}",
            fz=f"(cos{p}+cos{q})**2/4",
            physics="Two coherent source waves at a frozen instant, with a 0.7-radian relative phase. Height is squared instantaneous summed amplitude, including the interference cross term; unlike the original Double Slit it is not time-averaged intensity. Lean is the gradient of the summed amplitude divided by 5*pi, so both waves drive X and Y tilt. Sources are placed within the board and distance is softened by 0.025. Constant amplitudes omit spreading loss and finite slit diffraction. This is a sculptural two-source wave snapshot, not particle motion.",
            source="https://openstax.org/books/university-physics-volume-3/pages/3-2-mathematics-of-interference",
        ),
        dict(
            name="Crossing Seas - Shoals",
            description="Wave bands bend around an implied shallow patch, breaking the regular diamond pattern into tapering ridges and crossing fans.",
            fx="-sin(pi*(2*x+y+0.55*sin(pi*y)))*(2+0.4*cos(pi*y))+0.7*sin(pi*(-x+2*y+0.6*x*x))",
            fy="-sin(pi*(2*x+y+0.55*sin(pi*y)))*(1+0.55*pi*cos(pi*y))-1.4*sin(pi*(-x+2*y+0.6*x*x))",
            fz="0.5+0.3*cos(pi*(2*x+y+0.55*sin(pi*y)))+0.2*cos(pi*(-x+2*y+0.6*x*x))",
            physics="Artistic extension of Crossing Seas: two spatially warped wave phases suggest refraction over shoals. Height adds their displacement; lean is a composed combination of their slopes. No depth field or dispersion equation is solved, so this is not a quantitative shallow-water refraction model.",
            source="https://openstax.org/books/university-physics-volume-1/pages/16-6-standing-waves-and-resonance",
        ),
        dict(
            name="Resonant Membrane - Trio",
            description="Three unequal vibration modes interrupt one another: small lobes merge into broad ridges and curved low seams.",
            fx="2*cos(pi*(x+1))*sin(1.5*pi*(y+1))+2.1*cos(1.5*pi*(x+1))*sin(pi*(y+1))+0.45*cos(0.5*pi*(x+1))*sin(2*pi*(y+1))",
            fy="3*sin(pi*(x+1))*cos(1.5*pi*(y+1))+1.4*sin(1.5*pi*(x+1))*cos(pi*(y+1))+1.8*sin(0.5*pi*(x+1))*cos(2*pi*(y+1))",
            fz="0.5+(sin(pi*(x+1))*sin(1.5*pi*(y+1))+0.7*sin(1.5*pi*(x+1))*sin(pi*(y+1))+0.45*sin(0.5*pi*(x+1))*sin(2*pi*(y+1)))/4.3",
            physics="A fixed-instant superposition of rectangular membrane modes (2,3), (3,2) and (1,4), with amplitudes 1, 0.7 and 0.45. Height is shifted signed displacement. Lean follows its gradient, scaled by a common constant. The unequal modes break the earlier symmetry while preserving zero displacement at the boundary. It is a snapshot, not a time-averaged vibration envelope.",
            source="https://users.hep.manchester.ac.uk/u/rjones/rect_modes/modes.html",
        ),
    ]


def build():
    x, y = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 65))
    records = []
    for design in definitions():
        vx, vy, vz = [evaluate_expression(design[k], x, y) for k in ("fx", "fy", "fz")]
        if vz.min() < -1e-9 or vz.max() > 1 + 1e-9:
            raise ValueError(f"Height range for {design['name']}: {vz.min()}, {vz.max()}")
        project = Project(
            name=design["name"],
            fx=design["fx"],
            fy=design["fy"],
            fz=design["fz"],
            horizontal_scale_mm=round(28 / float(np.max(np.hypot(vx, vy))), 4),
            height_scale_mm=30,
            height_offset_mm=20,
            base_gap_mm=2,
        )
        records.append(
            {k: v for k, v in design.items() if k in {"description", "physics", "source"}}
            | {"project": project.model_dump()}
        )
    (ROOT / "src/vector_field_art/evolving_presets.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built {len(records)} evolving designs")


if __name__ == "__main__":
    build()

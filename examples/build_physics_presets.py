"""Build editable physics-inspired fields; the app doubles the stored scales."""

import json
from pathlib import Path

import numpy as np

from vector_field_art.fields import evaluate_expression
from vector_field_art.models import Project

ROOT = Path(__file__).resolve().parents[1]


def definitions():
    r1 = "sqrt((x+0.32)**2+(y+1.25)**2)"
    r2 = "sqrt((x-0.32)**2+(y+1.25)**2)"
    a, b = "(7*pi*(0.75-y)+4*pi*x)", "(7*pi*(0.75-y)-4*pi*x)"
    envelope = "(maximum(0,minimum(1,3*(0.75-y)))*exp(-6*x*x/(0.08+(0.75-y)**2)))"
    d1, d2 = "((x+0.4)**2+y*y+0.06)", "((x-0.4)**2+y*y+0.06)"
    u, v = "(1.5*pi*(x+1))", "(2*pi*(y+1))"
    m = "sin(pi*(x+1))*sin(1.5*pi*(y+1))"
    n = "sin(1.5*pi*(x+1))*sin(pi*(y+1))"
    return [
        dict(
            name="Double Slit",
            description="Bright interference ridges fan out from two coherent sources, separated by quiet dark fringes.",
            fx=f"0.5*((x+0.32)/{r1}+(x-0.32)/{r2})",
            fy=f"0.5*((y+1.25)/{r1}+(y+1.25)/{r2})",
            fz=f"0.5+0.5*cos(7*pi*({r1}-{r2}))",
            physics="Equal-amplitude coherent point-source model: height maps the time-averaged intensity (1+cos(k(r1-r2)))/2. Lean follows the mean outward wave direction. Sources sit below the board. Omits finite slit width and amplitude decay; also illustrates the interference term in quantum detection probability, not particle trajectories.",
            source="https://openstax.org/books/university-physics-volume-3/pages/3-2-mathematics-of-interference",
        ),
        dict(
            name="Duck Wake",
            description="A widening trail of crossing crests behind a moving duck, fading into calm water ahead.",
            fx=f"(sin{b}-sin{a})*{envelope}",
            fy=f"1.75*(sin{a}+sin{b})*{envelope}",
            fz=f"0.5+0.25*(cos{a}+cos{b})*{envelope}",
            physics="Artistic Kelvin-wake approximation: two oblique wave trains inside a widening, downstream envelope. Height is a shifted surface-displacement snapshot; lean uses wave slopes with the envelope held fixed. This is not a full dispersive deep-water solution and does not reproduce the exact Kelvin angle or duck speed.",
            source="https://www.itp.uni-hannover.de/fileadmin/itp/emeritus/zawischa/static_html/KWake.html",
        ),
        dict(
            name="Electric Dipole",
            description="A positive and negative charge create opposing fans joined by sweeping field lines.",
            fx=f"(x+0.4)/{d1}**1.5-(x-0.4)/{d2}**1.5",
            fy=f"y/{d1}**1.5-y/{d2}**1.5",
            fz=f"0.5+0.12*(1/sqrt{d1}-1/sqrt{d2})",
            physics="Superposition of equal opposite softened Coulomb fields. Lean is E=-grad(V); height is shifted, scaled electric potential rather than field strength. The 0.06 core term removes point-charge singularities so the sculpture stays finite.",
            source="https://openstax.org/books/university-physics-volume-2/pages/5-3-coulombs-law",
        ),
        dict(
            name="Twin Currents",
            description="Magnetic circulation around two parallel currents produces paired swirls and a central saddle.",
            fx=f"-y/{d1}-y/{d2}",
            fy=f"(x+0.4)/{d1}+(x-0.4)/{d2}",
            fz=f"0.06*(1/{d1}+1/{d2})/1.1",
            physics="Cross-section of two long parallel wires carrying currents in the same direction. Lean adds their circular magnetic fields, softened by finite cores. Height uses an artistic proximity envelope around the wires, not magnetic energy or a third magnetic-field component.",
            source="https://openstax.org/books/university-physics-volume-2/pages/12-5-amperes-law",
        ),
        dict(
            name="Quantum Probability",
            description="A particle-in-a-box standing state forms islands of probability separated by nodal channels.",
            fx=f"3*pi*sin{u}*cos{u}*sin{v}**2",
            fy=f"4*pi*sin{v}*cos{v}*sin{u}**2",
            fz=f"sin{u}**2*sin{v}**2",
            physics="Separable 2D infinite-well state with quantum numbers (3,4): height is proportional to |psi|^2. Lean is the gradient of this probability density, an artistic direction choice. It is not probability current: the real stationary eigenstate has zero current. Density is scaled for display, not normalised as a probability per square millimetre.",
            source="https://openstax.org/books/university-physics-volume-3/pages/7-4-the-quantum-particle-in-a-box",
        ),
        dict(
            name="Resonant Membrane",
            description="Two standing vibration modes intersect, creating curved nodal seams and alternating lobes.",
            fx="pi*cos(pi*(x+1))*sin(1.5*pi*(y+1))+1.5*pi*cos(1.5*pi*(x+1))*sin(pi*(y+1))",
            fy="1.5*pi*sin(pi*(x+1))*cos(1.5*pi*(y+1))+pi*sin(1.5*pi*(x+1))*cos(pi*(y+1))",
            fz=f"0.5+0.25*({m}+{n})",
            physics="Equal-amplitude (2,3) and (3,2) fixed-edge membrane modes at a chosen instant. Height maps shifted signed displacement; lean follows its gradient. Modes remain a valid snapshot on a rectangle but have different frequencies unless the membrane is square. This is a vibrating membrane, not a model of sand migration on a Chladni plate.",
            source="https://users.hep.manchester.ac.uk/u/rjones/rect_modes/modes.html",
        ),
        dict(
            name="Crossing Seas",
            description="Two wave trains of different wavelengths cross diagonally, making a shifting-looking diamond sea.",
            fx="-3*pi*sin(pi*(3*x+y))+2*pi*sin(pi*(-2*x+3*y))",
            fy="-pi*sin(pi*(3*x+y))-3*pi*sin(pi*(-2*x+3*y))",
            fz="0.5+0.25*(cos(pi*(3*x+y))+cos(pi*(-2*x+3*y)))",
            physics="Linear superposition of two oblique sinusoidal surface waves at t=0. Height is shifted surface displacement; lean is the gradient of the summed displacement. This is a small-amplitude wave snapshot, not a simulation of breaking waves or fluid-particle velocities.",
            source="https://openstax.org/books/university-physics-volume-1/pages/16-6-standing-waves-and-resonance",
        ),
    ]


def build():
    x, y = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 65))
    records = []
    for design in definitions():
        vx, vy, vz = [evaluate_expression(design[key], x, y) for key in ("fx", "fy", "fz")]
        if np.min(vz) < -1e-10 or np.max(vz) > 1 + 1e-10:
            raise ValueError(f"Height range for {design['name']}: {vz.min()}, {vz.max()}")
        project = Project(
            name=design["name"],
            fx=design["fx"],
            fy=design["fy"],
            fz=design["fz"],
            base_gap_mm=2,
            horizontal_scale_mm=round(28 / float(np.max(np.hypot(vx, vy))), 4),
            height_scale_mm=30,
            height_offset_mm=20,
        )
        records.append(
            dict(
                description=design["description"],
                physics=design["physics"],
                source=design["source"],
                project=project.model_dump(),
            )
        )
    (ROOT / "src/vector_field_art/physics_presets.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built {len(records)} physics presets")


if __name__ == "__main__":
    build()

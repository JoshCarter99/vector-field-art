"""Offline SVG previews of catalogue projects, using their actual geometry.

The sculpture view uses a fixed camera and board-relative framing across the
catalogue. Opaque triangle facets are painter sorted and lit in board space;
this is a lightweight illustration, not a cast-shadow or fabrication renderer.
The field view shows the actual horizontal centre-to-apex displacement without
normalising arrow lengths. No additional packages are required.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from vector_field_art.models import Artwork
from vector_field_art.visualization import LIGHTING_PRESETS, _rgb, _shade_faces

_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _NS)
_WIDTH, _HEIGHT, _MARGIN = 500, 600, 28
_BACKGROUND = "#f6f4ef"
_LIGHTING = LIGHTING_PRESETS["Upper left"]


def _node(parent: ET.Element, tag: str, **attrs: object) -> ET.Element:
    return ET.SubElement(parent, f"{{{_NS}}}{tag}", {k: str(v) for k, v in attrs.items()})


def _root(artwork: Artwork, description: str) -> ET.Element:
    root = ET.Element(
        f"{{{_NS}}}svg",
        {
            "viewBox": f"0 0 {_WIDTH} {_HEIGHT}",
            "width": str(_WIDTH),
            "height": str(_HEIGHT),
            "role": "img",
            "aria-label": f"{artwork.project.name}: {description}",
            "data-piece-count": str(len(artwork.pyramids)),
            "data-project-hash": artwork.project.geometry_hash(),
        },
    )
    _node(root, "title").text = artwork.project.name
    _node(root, "desc").text = description
    _node(root, "rect", x=0, y=0, width=_WIDTH, height=_HEIGHT, fill=_BACKGROUND)
    return root


def _points(points: np.ndarray) -> str:
    return " ".join(f"{x:.3f},{y:.3f}" for x, y in points)


def _fit(projected: np.ndarray):
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    span = np.maximum(upper - lower, 1e-9)
    scale = min((_WIDTH - 2 * _MARGIN) / span[0], (_HEIGHT - 2 * _MARGIN) / span[1])
    centre = (lower + upper) / 2

    def transform(points: np.ndarray) -> np.ndarray:
        return (points - centre) * scale + [_WIDTH / 2, _HEIGHT / 2]

    return transform


def _board(artwork: Artwork) -> np.ndarray:
    width, height = artwork.project.board_width_mm, artwork.project.board_height_mm
    return np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]], dtype=float)


def artwork_thumbnail(artwork: Artwork, colour: str) -> str:
    """Return a 500 × 600 SVG of opaque, depth-sorted true pyramid facets.

    Camera position, focal distance and lighting depend only on board size, not
    on the field. Framing reserves a shared relief envelope of 12% of the larger
    board dimension. More extreme designs expand the frame rather than clipping.
    """
    rgb = _rgb(colour)
    board = _board(artwork)
    vertices = np.concatenate([p.vertices for p in artwork.pyramids])
    max_dimension = max(artwork.project.board_width_mm, artwork.project.board_height_mm)
    target = np.array([artwork.project.board_width_mm / 2, artwork.project.board_height_mm / 2, 0])
    toward_camera = np.array([0.25, -0.65, 1.7])
    toward_camera /= np.linalg.norm(toward_camera)
    right = np.cross([0.0, 0.0, 1.0], toward_camera)
    right /= np.linalg.norm(right)
    up = np.cross(toward_camera, right)
    distance = 2.6 * max_dimension
    camera = target + toward_camera * distance

    def project(points: np.ndarray) -> np.ndarray:
        relative = points - camera
        depth = -(relative @ toward_camera)
        if np.any(depth <= 1e-6):
            raise ValueError("The design reaches beyond the fixed catalogue camera.")
        return np.column_stack((relative @ right, -(relative @ up))) * (distance / depth[:, None])

    # Ordinary catalogue designs share exactly the same frame and camera.
    envelope = np.vstack((board, board + [0, 0, 0.12 * max_dimension]))
    transform = _fit(project(np.vstack((envelope, vertices))))
    root = _root(
        artwork,
        "Fixed perspective view of source geometry with board-space facet lighting. "
        "No cast shadows are simulated. Triangle depth sorting is an illustration, not validation.",
    )
    board_fill = _shade_faces(rgb[None, :], np.array([[0.0, 0.0, 1.0]]), _LIGHTING)[0]
    _node(root, "polygon", points=_points(transform(project(board))), fill=board_fill)

    triangles = np.concatenate([p.vertices[np.asarray(p.triangles)] for p in artwork.pyramids])
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    colours = _shade_faces(np.tile(rgb, (len(triangles), 1)), normals, _LIGHTING)
    # Farther triangles are painted first. Only actual source triangles enter
    # the preview; no normalisation or cosmetic changes to apex heights/lean.
    depths = (camera - triangles.mean(axis=1)) @ toward_camera
    facets = _node(root, "g", **{"stroke-width": "0.14", "stroke-linejoin": "round"})
    for index in np.argsort(-depths, kind="stable"):
        fill = colours[index]
        _node(
            facets,
            "polygon",
            points=_points(transform(project(triangles[index]))),
            fill=fill,
            stroke=fill,
        )
    return ET.tostring(root, encoding="unicode")


def field_thumbnail(artwork: Artwork, colour: str) -> str:
    """Return plan-view arrows whose shafts are the actual XY displacement.

    All lengths share the board's physical scale. Arrowheads are capped relative
    to grid pitch; displacements shorter than 0.25 mm are shown as small dots.
    """
    rgb = _rgb(colour)
    # Keep white/ivory artwork's field readable against the common background.
    ink = rgb * (0.40 if float(np.mean(rgb)) > 0.65 else 0.85)
    channels = np.rint(np.clip(ink, 0, 1) * 255).astype(int)
    ink_colour = f"rgb({channels[0]},{channels[1]},{channels[2]})"
    board = _board(artwork)[:, :2]
    centres = np.array([p.centre[:2] for p in artwork.pyramids])
    tips = np.array([p.apex[:2] for p in artwork.pyramids])
    flip = np.array([1.0, -1.0])
    transform = _fit(np.vstack((board, centres, tips)) * flip)
    root = _root(
        artwork,
        "Front plan view. Arrows run from each base centre to its actual apex XY position. "
        "Lengths use the same millimetre scale as the board; near-zero displacement is a dot.",
    )
    _node(
        root,
        "polygon",
        points=_points(transform(board * flip)),
        fill="#ffffff",
        stroke="#d5d4cd",
        **{"stroke-width": "1"},
    )
    paths = []
    dots = []
    for start, tip in zip(centres, tips):
        vector = tip - start
        length = float(np.linalg.norm(vector))
        if length < 0.25:
            dots.append(transform(start * flip))
            continue
        direction = vector / length
        normal = np.array([-direction[1], direction[0]])
        head = min(length * 0.30, artwork.grid.pitch_mm * 0.16)
        wing_a = tip - head * direction + head * 0.45 * normal
        wing_b = tip - head * direction - head * 0.45 * normal
        a, b, c, d = transform(np.array([start, tip, wing_a, wing_b]) * flip)
        paths.append(
            f"M{a[0]:.3f},{a[1]:.3f} L{b[0]:.3f},{b[1]:.3f} "
            f"M{c[0]:.3f},{c[1]:.3f} L{b[0]:.3f},{b[1]:.3f} L{d[0]:.3f},{d[1]:.3f}"
        )
    _node(
        root,
        "path",
        d=" ".join(paths),
        fill="none",
        stroke=ink_colour,
        **{"stroke-width": "0.85", "stroke-linecap": "round", "stroke-linejoin": "round"},
    )
    for x, y in dots:
        _node(root, "circle", cx=f"{x:.3f}", cy=f"{y:.3f}", r="0.65", fill=ink_colour)
    return ET.tostring(root, encoding="unicode")

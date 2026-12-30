"""Single-stroke pen labels kept inside each net's concealed base.

Coordinates stay in the developed net frame. Exporters apply the same rigid
placement used for CUT and SCORE. The chevron identifies source base vertex 0;
it is a registration mark, not the direction of the pyramid's leaning tip.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from .unfolding import Net

LABEL_ALGORITHM_VERSION = "4-wide-tab"


class LabelSettings(BaseModel):
    """Physical letter height and clearance of the ink, in millimetres."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    enabled: bool = Field(default=True, strict=True)
    height_mm: float = Field(default=2.5, ge=2, le=6)
    clearance_mm: float = Field(default=2.0, ge=1, le=10)
    pen_width_mm: float = Field(default=0.4, ge=0.1, le=2)

    @model_validator(mode="after")
    def readable_strokes(self) -> LabelSettings:
        # Glyph width is 0.6h with 0.8h advance. Keep a positive ink gap
        # between adjacent letters rather than accepting merged strokes.
        if self.enabled and self.pen_width_mm >= 0.2 * self.height_mm - 1e-9:
            raise ValueError(
                "The pen is too broad for this label height. Use a finer pen or increase "
                "the label height so pen width is less than 20% of letter height."
            )
        return self


@dataclass(frozen=True)
class NetLabel:
    piece_id: str
    paths: tuple[np.ndarray, ...]
    text_lines: tuple[str, ...]
    height_mm: float
    orientation_vertex: int = 0

    @property
    def orientation_path(self) -> np.ndarray:
        """The final pen polyline points toward source base vertex zero."""
        return self.paths[-1]


# A deliberately small stroke alphabet, authored here rather than converted
# from font outlines. Each glyph is 0.6 units wide and 1 unit high; separate
# polylines require pen lifts and are never joined across letters.
_GLYPHS = {
    "0": (
        (
            (0, 0.15),
            (0, 0.85),
            (0.15, 1),
            (0.45, 1),
            (0.6, 0.85),
            (0.6, 0.15),
            (0.45, 0),
            (0.15, 0),
            (0, 0.15),
        ),
    ),
    "1": (((0.1, 0.75), (0.3, 1), (0.3, 0)), ((0.1, 0), (0.5, 0))),
    "2": (((0, 0.8), (0.15, 1), (0.45, 1), (0.6, 0.8), (0.6, 0.65), (0, 0), (0.6, 0)),),
    "3": (((0, 1), (0.6, 1), (0.3, 0.55), (0.6, 0.4), (0.6, 0.15), (0.45, 0), (0, 0)),),
    "4": (((0.5, 0), (0.5, 1), (0, 0.35), (0.6, 0.35)),),
    "5": (((0.6, 1), (0, 1), (0, 0.55), (0.45, 0.55), (0.6, 0.4), (0.6, 0.15), (0.45, 0), (0, 0)),),
    "6": (
        (
            (0.6, 1),
            (0.2, 1),
            (0, 0.75),
            (0, 0.15),
            (0.15, 0),
            (0.45, 0),
            (0.6, 0.15),
            (0.6, 0.4),
            (0.45, 0.55),
            (0, 0.55),
        ),
    ),
    "7": (((0, 1), (0.6, 1), (0.1, 0)),),
    "8": (
        (
            (0.15, 0.5),
            (0, 0.65),
            (0, 0.85),
            (0.15, 1),
            (0.45, 1),
            (0.6, 0.85),
            (0.6, 0.65),
            (0.45, 0.5),
            (0.15, 0.5),
            (0, 0.35),
            (0, 0.15),
            (0.15, 0),
            (0.45, 0),
            (0.6, 0.15),
            (0.6, 0.35),
            (0.45, 0.5),
        ),
    ),
    "9": (
        (
            (0.6, 0.45),
            (0.15, 0.45),
            (0, 0.6),
            (0, 0.85),
            (0.15, 1),
            (0.45, 1),
            (0.6, 0.85),
            (0.6, 0.2),
            (0.4, 0),
            (0, 0),
        ),
    ),
    "R": (
        ((0, 0), (0, 1), (0.45, 1), (0.6, 0.85), (0.6, 0.65), (0.45, 0.5), (0, 0.5)),
        ((0.3, 0.5), (0.6, 0)),
    ),
    "C": (
        (
            (0.6, 0.85),
            (0.45, 1),
            (0.15, 1),
            (0, 0.85),
            (0, 0.15),
            (0.15, 0),
            (0.45, 0),
            (0.6, 0.15),
        ),
    ),
    "-": (((0, 0.5), (0.6, 0.5)),),
    " ": (),
}


def stroke_text(text: str, height_mm: float) -> tuple[np.ndarray, ...]:
    """Render supported characters as pen polylines from a lower-left origin.

    Character advance is 0.8 times the requested physical height. Empty text
    and spaces produce no strokes; unsupported characters fail explicitly.
    """
    if not math.isfinite(height_mm) or height_mm <= 0:
        raise ValueError("Stroke letter height must be finite and positive.")
    paths = []
    for index, character in enumerate(text):
        if character not in _GLYPHS:
            raise ValueError(f"Unsupported stroke character: {character!r}")
        for stroke in _GLYPHS[character]:
            paths.append((np.asarray(stroke, dtype=float) + [index * 0.8, 0]) * height_mm)
    return tuple(paths)


def folded_base_tabs(net: Net) -> dict[str, Polygon]:
    """Project wraps and dry supports onto the panel in its unfolded orientation."""
    base = net.faces["base"]
    indices = list(net.metadata["face_vertex_indices"]["base"])
    wraps = {}
    for seam, points in net.tabs.items():
        if not seam.startswith(("base_", "support_")):
            continue
        side = int(net.metadata["tab_hosts"][seam][5:])
        host = net.faces[f"side_{side}"]
        start, end = host[1:]
        target = base[indices.index(side)]
        other = base[indices.index((side + 1) % len(base))]
        direction = (end - start) / np.linalg.norm(end - start)
        along = (other - target) / np.linalg.norm(other - target)
        normal = np.array([along[1], -along[0]])
        if np.dot(base.mean(axis=0) - target, normal) < 0:
            normal *= -1
        local = (points - start) @ np.array([direction, [direction[1], -direction[0]]]).T
        wraps[seam] = Polygon(target + local @ np.array([along, normal]))
    return wraps


def _anchor_frame(net: Net, folded: bool) -> tuple[np.ndarray, np.ndarray]:
    side = net.metadata["base_anchor_side"]
    if folded:
        a, b = net.faces["base"][[side, (side + 1) % 6]]
    else:
        a, b = net.faces[f"side_{side}"][1:]
    x = (b - a) / np.linalg.norm(b - a)
    return (a + b) / 2, np.array([x, [-x[1], x[0]]])


def folded_label_paths(net: Net, label: NetLabel) -> tuple[np.ndarray, ...]:
    if net.metadata["base_style"] != "jigsaw":
        return label.paths
    a, flat = _anchor_frame(net, False)
    b, folded = _anchor_frame(net, True)
    return tuple((path - a) @ flat.T @ folded + b for path in label.paths)


def make_net_label(net: Net, settings: LabelSettings) -> NetLabel | None:
    """Fit two ID lines and a corner chevron at the requested size.

    Neither letters nor the net are scaled down to obtain a fit. A failed
    label prevents a labeled export, while an explicitly disabled label
    returns ``None``. The ink footprint respects the base-edge clearance.
    """
    if not settings.enabled:
        return None
    piece_id = str(net.metadata.get("piece_id", "unknown piece"))
    match = re.fullmatch(r"(R\d{3,})-(C\d{3,})", piece_id)
    if match is None:
        raise ValueError(f"{piece_id}: expected a row-column piece ID such as R001-C001.")
    try:
        base = np.asarray(net.faces["base"], dtype=float)
        indices = list(net.metadata["face_vertex_indices"]["base"])
        if (
            base.shape not in ((4, 2), (6, 2))
            or not np.isfinite(base).all()
            or len(indices) != len(base)
            or set(indices) != set(range(len(base)))
        ):
            raise ValueError("invalid base or source vertex indices")
        polygon = Polygon(base)
        if not polygon.is_valid or polygon.area <= 0 or not polygon.equals(polygon.convex_hull):
            raise ValueError("base must be a valid convex polygon")
        centre = np.asarray(polygon.centroid.coords)[0]
        vertex = base[indices.index(0)]
    except (KeyError, TypeError, IndexError, ValueError) as error:
        raise ValueError(f"{piece_id}: cannot place a label: {error}.") from error
    panel = Polygon(net.material_faces["base"])
    safe = panel.buffer(-(settings.clearance_mm + settings.pen_width_mm / 2))
    if safe.is_empty or not safe.covers(polygon.centroid):
        raise ValueError(f"{piece_id}: base is too small for a label at the requested clearance.")

    # The underside is also the glue surface. Keep ink off the footprints
    # of the external wraps, including a little space for glue squeeze-out.
    wraps = unary_union(
        [p for name, p in folded_base_tabs(net).items() if name.startswith("base_")]
    )
    if not wraps.is_empty:
        safe = safe.difference(wraps.buffer(0.5 + settings.pen_width_mm / 2))
    height = settings.height_mm
    lines = (match[1], match[2])
    text_paths = tuple(
        path + [0, (1 - row) * 1.5 * height]
        for row, line in enumerate(lines)
        for path in stroke_text(line, height)
    )
    all_text = np.vstack(text_paths)
    lower, upper = all_text.min(axis=0), all_text.max(axis=0)
    text_midpoint = (lower + upper) / 2
    direction = vertex - centre
    radius = float(np.linalg.norm(direction))
    direction /= radius
    tangent = np.array([-direction[1], direction[0]])
    if net.metadata["base_style"] == "jigsaw":
        # Put the ink on the outermost tab. Rotate the corner mark into its
        # flat frame so it points at vertex zero after closing the base.
        origin, flat = _anchor_frame(net, False)
        mid, folded = _anchor_frame(net, True)
        depth = np.linalg.norm(centre - mid)
        centre = origin - depth * flat[1]
        direction = direction @ folded.T @ flat
        tangent = np.array([-direction[1], direction[0]])
        host = Polygon(net.tabs[net.metadata["pen_host"]])
        safe = host.buffer(-settings.clearance_mm - settings.pen_width_mm / 2)
        cross = tuple(centre + np.array([-0.4, 0.4])[:, None] * axis for axis in flat)
        for shift in (0.53, 0.46, 0.39, -0.48, -0.39):
            pos = centre - shift * depth * flat[1]
            paths = tuple((path - text_midpoint) @ flat + pos for path in text_paths)
            ink = unary_union([LineString(path) for path in paths + cross])
            if not safe.covers(ink):
                continue
            for fraction in (0.22, -0.22, 0.3, -0.3):
                mark = centre - fraction * depth * flat[1]
                tip = mark + 0.5 * height * direction
                back = mark - 0.5 * height * direction
                arrow = np.array(
                    [back + 0.45 * height * tangent, tip, back - 0.45 * height * tangent]
                )
                if (
                    safe.covers(LineString(arrow))
                    and LineString(arrow).distance(ink) >= settings.pen_width_mm + 0.5
                ):
                    return NetLabel(piece_id, paths + cross + (arrow,), lines, height)
        raise ValueError(
            f"{piece_id}: pen marks do not fit the wide tab. Reduce the lettering or turn off labels."
        )
    if net.metadata.get("base_style") == "mounting":
        # Keep the ID in the exposed sector along the hinge. Orient the type
        # to its edge without reflecting the lettering on the scored side.
        hinge = net.metadata["base_hinge_side"]
        a, b = base[hinge], base[(hinge + 1) % len(base)]
        mid = (a + b) / 2
        inward = (centre - mid) / np.linalg.norm(centre - mid)
        rotation = np.array([[inward[1], -inward[0]], inward])
        text_origin = mid + (settings.clearance_mm + settings.pen_width_mm / 2 + 0.05) * inward
        paths = tuple(
            (path - [text_midpoint[0], lower[1]]) @ rotation + text_origin for path in text_paths
        )
        # The centre cross is a pen mark, never a perforation.
        cross = tuple(centre + np.array([-0.4, 0.4])[:, None] * axis for axis in rotation)
        ink_lines = unary_union([LineString(path) for path in paths + cross])
        if safe.buffer(1e-8).covers(ink_lines):
            for fraction in (0.35, 0.25, 0.45, 0.20, 0.15):
                origin = centre - fraction * (centre - mid)
                tip = origin + 0.5 * height * direction
                shoulder = origin - 0.5 * height * direction
                chevron = np.array(
                    [shoulder + 0.45 * height * tangent, tip, shoulder - 0.45 * height * tangent]
                )
                marker = LineString(chevron)
                if (
                    safe.covers(marker)
                    and marker.distance(ink_lines) >= settings.pen_width_mm + 0.5
                ):
                    return NetLabel(piece_id, paths + cross + (chevron,), lines, height)
        raise ValueError(
            f"{piece_id}: pen marks do not fit in the space beside the base hinge. Choose smaller lettering, larger bases or classic short tabs, or turn off pen labels."
        )
    ray = safe.intersection(LineString([centre, vertex]))
    if ray.geom_type == "MultiLineString":
        ray = next(
            (line for line in ray.geoms if line.distance(polygon.centroid) < 1e-7), LineString()
        )
    if ray.is_empty or ray.geom_type != "LineString":
        raise ValueError(f"{piece_id}: orientation corner could not be located safely.")
    reach = max(float(np.dot(point - centre, direction)) for point in np.asarray(ray.coords))

    # Try a central label first, then move it away from the corner marker.
    # These bounded candidate positions leave an explicit failure for tiny
    # bases rather than introducing unreadably small lettering.
    for shift in (0.0, 0.1, 0.2, 0.3, 0.4):
        for sideways in (0.0, -0.1, 0.1, -0.2, 0.2):
            text_centre = centre - shift * radius * direction + sideways * radius * tangent
            translation = text_centre - text_midpoint
            text_box = box(*(np.concatenate((lower + translation, upper + translation))))
            if not safe.buffer(1e-8).covers(text_box):
                continue
            for fraction in (0.96, 0.86, 0.76, 0.66, 0.56):
                tip = centre + fraction * reach * direction
                shoulder = tip - height * direction
                chevron = np.array(
                    [shoulder + 0.45 * height * tangent, tip, shoulder - 0.45 * height * tangent]
                )
                marker = LineString(chevron)
                if not safe.buffer(1e-8).covers(marker):
                    continue
                if marker.distance(text_box) < settings.pen_width_mm + 0.5:
                    continue
                paths = tuple(path + translation for path in text_paths) + (chevron,)
                # Recheck the actual ink footprint as the final invariant.
                ink = unary_union([LineString(path) for path in paths]).buffer(
                    settings.pen_width_mm / 2
                )
                if not panel.buffer(-settings.clearance_mm).buffer(1e-8).covers(ink):
                    continue
                return NetLabel(piece_id, paths, lines, height)
    raise ValueError(
        f"{piece_id}: a {height:g} mm label and orientation mark do not fit clear of the folded wraps inside the base "
        f"with {settings.clearance_mm:g} mm ink clearance. Choose a smaller permitted label "
        "height, enlarge the bases or disable pen labels. For a sample, turn off Draw IDs on sample bases in Validation and tabs."
    )

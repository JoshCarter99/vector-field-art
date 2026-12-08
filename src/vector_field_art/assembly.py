"""Front-view assembly references and overlapping, full-size pen templates.

Board coordinates always increase right/up; row 1 is the bottom row. Template
files are unmirrored DRAW-only paper guides, independently of any manual mirror
operation used when scoring the pyramid nets.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from xml.etree import ElementTree as ET

import numpy as np
import plotly.graph_objects as go
from pydantic import BaseModel, ConfigDict, Field, model_validator
from shapely.geometry import LineString, Polygon, box

from .models import Artwork, Pyramid
from .packing import SheetLayout

_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _NS)
_LABEL_HEIGHT_MM = 2.5
_MAX_TILES = 1000
ASSEMBLY_VERSION = "1-corner-labels-and-templates"


def _q(tag: str) -> str:
    return f"{{{_NS}}}{tag}"


def _number(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _screen(points: np.ndarray, height: float) -> np.ndarray:
    output = np.asarray(points, dtype=float).copy()
    output[..., 1] = height - output[..., 1]
    return output


def _path(points: np.ndarray, *, closed: bool = False) -> str:
    return (
        "M "
        + " L ".join(f"{_number(x)} {_number(y)}" for x, y in points)
        + (" Z" if closed else "")
    )


def _root(width: float, height: float, title: str, description: str) -> ET.Element:
    element = ET.Element(
        _q("svg"),
        {
            "version": "1.1",
            "width": f"{_number(width)}mm",
            "height": f"{_number(height)}mm",
            "viewBox": f"0 0 {_number(width)} {_number(height)}",
        },
    )
    ET.SubElement(element, _q("title")).text = title
    ET.SubElement(element, _q("desc")).text = description
    return element


def _xml(element: ET.Element) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(element, encoding="unicode")


def orientation_chevron(piece: Pyramid) -> np.ndarray:
    """An interior chevron identifying physical source base corner zero."""
    centre = piece.centre[:2]
    direction = piece.base_vertices[0, :2] - centre
    radius = float(np.linalg.norm(direction))
    along = direction / radius
    across = np.array([-along[1], along[0]])
    tip = centre + direction * 0.72
    length = min(3.0, radius * 0.18)
    return np.array(
        [
            tip - along * length + across * length / 2,
            tip,
            tip - along * length - across * length / 2,
        ]
    )


def assembly_records(artwork: Artwork, layout: SheetLayout | None = None) -> list[dict]:
    """One record per piece; sheet assignments are optional until preparation."""
    sheet_by_id = _sheet_numbers(artwork, layout)
    return [
        {
            "id": p.id,
            "row": p.row + 1,
            "column": p.column + 1,
            "centre_x_mm": float(p.centre[0]),
            "centre_y_mm": float(p.centre[1]),
            "dx_mm": float(p.displacement[0]),
            "dy_mm": float(p.displacement[1]),
            "height_mm": float(p.displacement[2]),
            "sheet_number": sheet_by_id.get(p.id),
            "orientation_vertex": 0,
            "orientation_corner_x_mm": float(p.base_vertices[0, 0]),
            "orientation_corner_y_mm": float(p.base_vertices[0, 1]),
        }
        for p in artwork.pyramids
    ]


def _sheet_numbers(artwork: Artwork, layout: SheetLayout | None) -> dict[str, int]:
    if layout is None:
        return {}
    expected = {p.id for p in artwork.pyramids}
    actual = [p.piece_id for p in layout.placements]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Assembly sheet assignments must contain every piece exactly once.")
    return {p.piece_id: p.sheet_index + 1 for p in layout.placements}


def assembly_selection_trace(piece: Pyramid) -> go.Scatter:
    """The only geometry that changes when selecting an assembly piece."""
    polygon = np.vstack((piece.base_vertices[:, :2], piece.base_vertices[0, :2]))
    return go.Scatter(
        x=polygon[:, 0].tolist(),
        y=polygon[:, 1].tolist(),
        mode="lines",
        fill="toself",
        fillcolor="rgba(221,148,28,0.18)",
        line={"color": "#dd941c", "width": 3},
        name=piece.id,
        hoverinfo="skip",
        showlegend=False,
    )


def assembly_figure(
    artwork: Artwork,
    layout: SheetLayout | None = None,
    selected_id: str | None = None,
    *,
    show_ids: bool = True,
) -> go.Figure:
    records = {record["id"]: record for record in assembly_records(artwork, layout)}
    if selected_id is not None and selected_id not in records:
        raise ValueError(f"Unknown assembly piece: {selected_id}")
    figure = go.Figure()
    outlines_x, outlines_y, corners_x, corners_y, tips_x, tips_y = [], [], [], [], [], []
    for piece in artwork.pyramids:
        polygon = piece.base_vertices[:, :2]
        outlines_x.extend([*polygon[:, 0], polygon[0, 0], None])
        outlines_y.extend([*polygon[:, 1], polygon[0, 1], None])
        corner = orientation_chevron(piece)
        corners_x.extend([*corner[:, 0], None])
        corners_y.extend([*corner[:, 1], None])
        tips_x.extend([piece.centre[0], piece.apex[0], None])
        tips_y.extend([piece.centre[1], piece.apex[1], None])
    for xs, ys, name, colour, width in (
        (outlines_x, outlines_y, "Base outline", "#a7b2a9", 1),
        (corners_x, corners_y, "Marked corner", "#b06a20", 1.5),
        (tips_x, tips_y, "Tip direction", "#538496", 1),
    ):
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name=name,
                line={"color": colour, "width": width},
                hoverinfo="skip",
            )
        )
    centres = np.array([p.centre[:2] for p in artwork.pyramids])
    texts = []
    for piece in artwork.pyramids:
        record = records[piece.id]
        sheet = record["sheet_number"]
        texts.append(
            f"{piece.id}<br>Row {piece.row + 1}, column {piece.column + 1}"
            f"<br>Centre {piece.centre[0]:.2f}, {piece.centre[1]:.2f} mm"
            f"<br>Relief {piece.displacement[2]:.2f} mm"
            + (f"<br>Cutting sheet {sheet:03d}" if sheet is not None else "")
        )
    figure.add_trace(
        go.Scatter(
            x=centres[:, 0],
            y=centres[:, 1],
            mode="markers+text",
            marker={"size": 5, "color": "#365e57"},
            text=[p.id if show_ids or p.id == selected_id else "" for p in artwork.pyramids],
            textposition="bottom center",
            textfont={"size": 9},
            hovertext=texts,
            hoverinfo="text",
            showlegend=False,
            customdata=[p.id for p in artwork.pyramids],
            meta={"vfa_selectable": True},
        )
    )
    if selected_id is not None:
        piece = next(p for p in artwork.pyramids if p.id == selected_id)
        figure.add_trace(assembly_selection_trace(piece))
    width, height = artwork.project.board_width_mm, artwork.project.board_height_mm
    figure.add_shape(
        type="rect", x0=0, y0=0, x1=width, y1=height, line={"color": "#26362f", "width": 1}
    )
    figure.update_layout(
        height=760,
        margin={"l": 35, "r": 15, "t": 35, "b": 35},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"title": "Board X · mm from left", "range": [0, width], "constrain": "domain"},
        yaxis={
            "title": "Board Y · mm from bottom",
            "range": [0, height],
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        legend={"orientation": "h", "y": 1.06},
        uirevision=f"assembly-{artwork.project.geometry_hash()}",
    )
    return figure


def assembly_map_svg(artwork: Artwork, layout: SheetLayout | None = None) -> str:
    """A full-size reference overview; source coordinates have no page inset."""
    sheets = _sheet_numbers(artwork, layout)
    width, height = artwork.project.board_width_mm, artwork.project.board_height_mm
    root = _root(
        width,
        height,
        "REFERENCE ONLY · front-view assembly map",
        "Front view, unmirrored. X increases right, Y increases upward; row 1 is at the bottom. "
        "Orange chevrons identify source base corner 0, matching the marked corner on the net. "
        "Blue centre-to-dot lines show tip direction, not assembly rotation. IDs match pieces.csv. "
        "Use separate DRAW registration tiles for paper templates; this overview is not a cut file.",
    )
    ET.SubElement(root, _q("metadata")).text = json.dumps(
        {
            "purpose": "assembly_reference",
            "project_hash": artwork.project.geometry_hash(),
            "scale": 1,
            "units": "mm",
            "mirrored": False,
            "row_order": "bottom_to_top",
            "orientation_vertex": 0,
        },
        sort_keys=True,
    )
    for piece in artwork.pyramids:
        centre = _screen(piece.centre[:2], height)
        ET.SubElement(
            root,
            _q("path"),
            {
                "d": _path(_screen(piece.base_vertices[:, :2], height), closed=True),
                "data-piece-id": piece.id,
                "fill": "#f0f2ec",
                "stroke": "#84928a",
                "stroke-width": "0.25",
            },
        )
        ET.SubElement(
            root,
            _q("path"),
            {
                "d": _path(_screen(np.array([piece.centre[:2], piece.apex[:2]]), height)),
                "fill": "none",
                "stroke": "#538496",
                "stroke-width": "0.35",
            },
        )
        apex = _screen(piece.apex[:2], height)
        ET.SubElement(
            root,
            _q("circle"),
            {
                "cx": _number(apex[0]),
                "cy": _number(apex[1]),
                "r": "0.6",
                "fill": "#538496",
            },
        )
        ET.SubElement(
            root,
            _q("path"),
            {
                "d": _path(_screen(orientation_chevron(piece), height)),
                "data-orientation-piece": piece.id,
                "fill": "none",
                "stroke": "#b06a20",
                "stroke-width": "0.5",
            },
        )
        size = min(3.5, float(np.ptp(piece.base_vertices[:, 0])) / 9)
        for offset, label, font_size in (
            (0.0, piece.id, size),
            (size * 1.2, f"Sheet {sheets[piece.id]:03d}" if piece.id in sheets else "", size * 0.8),
        ):
            if label:
                ET.SubElement(
                    root,
                    _q("text"),
                    {
                        "x": _number(centre[0]),
                        "y": _number(centre[1] + offset),
                        "text-anchor": "middle",
                        "font-family": "sans-serif",
                        "font-size": _number(font_size),
                        "fill": "#20342b",
                    },
                ).text = label
    return _xml(root)


class RegistrationTemplateSettings(BaseModel):
    """Paper usable within a 12×24 mat; border strips hold scale and tile IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    width_mm: float = Field(default=292.1, ge=40, le=292.1)
    height_mm: float = Field(default=596.9, ge=40, le=596.9)
    margin_mm: float = Field(default=8.0, ge=8, le=40)
    overlap_mm: float = Field(default=15.0, ge=12, le=100)

    @model_validator(mode="after")
    def usable_region(self) -> RegistrationTemplateSettings:
        usable = min(self.width_mm, self.height_mm) - 2 * self.margin_mm
        if usable < 24 or self.overlap_mm >= usable - 2:
            raise ValueError("Template margins and overlap leave too little usable paper.")
        return self


@dataclass(frozen=True)
class RegistrationTile:
    index: int
    row: int
    column: int
    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float
    piece_ids: tuple[str, ...]

    @property
    def id(self) -> str:
        return f"R{self.row:03d}-C{self.column:03d}"

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.x_mm, self.y_mm, self.x_mm + self.width_mm, self.y_mm + self.height_mm

    def to_sheet(self, points: np.ndarray, settings: RegistrationTemplateSettings) -> np.ndarray:
        """Rigid board→paper transform in physical Y-up millimetres."""
        return np.asarray(points, dtype=float) - [self.x_mm, self.y_mm] + settings.margin_mm


def _piece_label(piece: Pyramid) -> tuple[np.ndarray, ...]:
    from .labels import stroke_text

    paths: list[np.ndarray] = []
    lines = piece.id.split("-")
    if len(lines) != 2:
        raise ValueError(f"{piece.id}: unsupported assembly ID.")
    for row, text in enumerate(lines):
        strokes = stroke_text(text, _LABEL_HEIGHT_MM)
        points = np.vstack(strokes)
        width = float(np.ptp(points[:, 0]))
        offset = piece.centre[:2] + [-width / 2, (0.4 if row == 0 else -1.0) * _LABEL_HEIGHT_MM]
        paths.extend(stroke + offset for stroke in strokes)
    safe = Polygon(piece.base_vertices[:, :2]).buffer(-0.6)
    if not all(safe.covers(LineString(stroke)) for stroke in paths):
        raise ValueError(f"{piece.id}: base is too small for a legible 2.5 mm template label.")
    return tuple(paths)


def registration_tiles(
    artwork: Artwork, settings: RegistrationTemplateSettings
) -> tuple[RegistrationTile, ...]:
    """Cover the whole board with positive overlap and exactly one complete ID per piece."""
    width = settings.width_mm - 2 * settings.margin_mm
    height = settings.height_mm - 2 * settings.margin_mm
    step_x, step_y = width - settings.overlap_mm, height - settings.overlap_mm
    columns = math.ceil(max(0.0, artwork.project.board_width_mm - width) / step_x) + 1
    rows = math.ceil(max(0.0, artwork.project.board_height_mm - height) / step_y) + 1
    if columns * rows > _MAX_TILES:
        raise ValueError(
            f"This template would require {columns * rows:,} pages; limit is {_MAX_TILES:,}."
        )
    positions = [(c * step_x, r * step_y) for r in range(rows) for c in range(columns)]
    assigned: list[list[str]] = [[] for _ in positions]
    for piece in artwork.pyramids:
        paths = _piece_label(piece)
        points = np.vstack(paths)
        label = box(*points.min(axis=0), *points.max(axis=0))
        possible = [
            i
            for i, (x, y) in enumerate(positions)
            if box(x + 0.5, y + 0.5, x + width - 0.5, y + height - 0.5).covers(label)
        ]
        if not possible:
            raise ValueError(
                f"{piece.id}: no tile contains its complete label. Increase template overlap."
            )
        owner = min(
            possible,
            key=lambda i: (
                np.linalg.norm(
                    piece.centre[:2] - (np.array(positions[i]) + [width / 2, height / 2])
                ),
                i,
            ),
        )
        assigned[owner].append(piece.id)
    return tuple(
        RegistrationTile(
            i, i // columns + 1, i % columns + 1, x, y, width, height, tuple(assigned[i])
        )
        for i, (x, y) in enumerate(positions)
    )


def _alignment_marks(tiles: tuple[RegistrationTile, ...]) -> tuple[np.ndarray, ...]:
    """Shared global crosses appear in both neighboring overlap regions."""
    by_position = {(tile.row, tile.column): tile for tile in tiles}
    centres = set()
    for tile in tiles:
        right = by_position.get((tile.row, tile.column + 1))
        above = by_position.get((tile.row + 1, tile.column))
        if right is not None:
            x = (tile.x_mm + tile.width_mm + right.x_mm) / 2
            for fraction in (0.25, 0.75):
                centres.add((x, tile.y_mm + tile.height_mm * fraction))
        if above is not None:
            y = (tile.y_mm + tile.height_mm + above.y_mm) / 2
            for fraction in (0.25, 0.75):
                centres.add((tile.x_mm + tile.width_mm * fraction, y))
    return tuple(np.array([x, y]) for x, y in sorted(centres))


def registration_manifest(artwork: Artwork, settings: RegistrationTemplateSettings) -> dict:
    tiles = registration_tiles(artwork, settings)
    return {
        "purpose": "paper_board_registration_templates",
        "project_hash": artwork.project.geometry_hash(),
        "assembly_version": ASSEMBLY_VERSION,
        "units": "mm",
        "scale": 1,
        "mirrored": False,
        "operation": "DRAW / Pen",
        "settings": settings.model_dump(),
        "tile_count": len(tiles),
        "board_width_mm": artwork.project.board_width_mm,
        "board_height_mm": artwork.project.board_height_mm,
        "drawing_width_mm": settings.width_mm - settings.margin_mm,
        "drawing_height_mm": settings.height_mm - settings.margin_mm,
        "coordinate_convention": "Front view, X right, Y up; row 1 is bottom. Sheet XY = board XY − tile origin + margin.",
        "orientation_vertex": 0,
        "alignment_crosses_board_mm": [p.tolist() for p in _alignment_marks(tiles)],
        "instructions": [
            "Plot each registration SVG on template paper using a pen no wider than 0.4 mm for every path. There are no cutting paths.",
            "Keep registration templates unmirrored, even if you mirrored pyramid sheets for scoring.",
            "Attach the whole tile. Check its listed imported drawing dimensions and the scale bar before plotting.",
            "Tile IDs are R###-C###, increasing from bottom-left. The border is a paper reference, not a board edge.",
            "Trim paper overlap as needed; align matching pairs of crosses and overlapping base outlines, then tape.",
            "The board perimeter has two lines 1 mm apart; the outer line is the exact board edge. Align its lower-left corner with the board origin. Transfer base outlines to the board as needed.",
            "Each piece ID is printed once. Partial base outlines repeat across tile edges. Match the marked physical corner to the chevron; the mark does not indicate tip direction.",
        ],
        "tiles": [
            asdict(tile) | {"id": tile.id, "file": f"registration/tile_{tile.id}.svg"}
            for tile in tiles
        ],
    }


def _line_parts(geometry) -> list[np.ndarray]:
    if geometry.is_empty:
        return []
    if geometry.geom_type in ("LineString", "LinearRing"):
        return [np.asarray(geometry.coords)]
    if hasattr(geometry, "geoms"):
        return [points for item in geometry.geoms for points in _line_parts(item)]
    return []


def export_registration_tile_svg(
    artwork: Artwork, settings: RegistrationTemplateSettings, index: int
) -> str:
    """A plain-path DRAW SVG with baked clipping and a fixed imported extent."""
    tiles = registration_tiles(artwork, settings)
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(tiles):
        raise ValueError("Choose an existing registration tile.")
    return _registration_svg(artwork, settings, tiles, index)


def registration_files(artwork: Artwork, settings: RegistrationTemplateSettings) -> dict[str, str]:
    """Prepare tile ownership once for a complete set of paper templates."""
    tiles = registration_tiles(artwork, settings)
    return {
        f"registration/tile_{tile.id}.svg": _registration_svg(artwork, settings, tiles, tile.index)
        for tile in tiles
    }


def _registration_svg(
    artwork: Artwork,
    settings: RegistrationTemplateSettings,
    tiles: tuple[RegistrationTile, ...],
    index: int,
) -> str:
    from .labels import stroke_text

    tile = tiles[index]
    root = _root(
        settings.width_mm,
        settings.height_mm,
        f"DRAW paper registration tile {tile.id}",
        "Paper template only. Assign every path to Pen and Attach. Do not cut or mirror. "
        "Align shared overlap crosses; row 1 is bottom. Match chevron to physical marked corner. "
        "The page frame is not a board edge. See registration_manifest.json for board origin and scale.",
    )
    metadata = {
        "purpose": "paper_board_registration_template",
        "project_hash": artwork.project.geometry_hash(),
        "assembly_version": ASSEMBLY_VERSION,
        "tile": asdict(tile) | {"id": tile.id},
        "units": "mm",
        "scale": 1,
        "mirrored": False,
        "operations": {"DRAW": "Pen"},
        "drawing_width_mm": settings.width_mm - settings.margin_mm,
        "drawing_height_mm": settings.height_mm - settings.margin_mm,
        "board_to_sheet_offset_mm": [
            settings.margin_mm - tile.x_mm,
            settings.margin_mm - tile.y_mm,
        ],
        "orientation_vertex": 0,
    }
    metadata_node = ET.SubElement(root, _q("metadata"))
    group = ET.SubElement(root, _q("g"), {"id": "DRAW"})
    path_count = 0

    def add(points, role, *, piece_id=None, board_coordinates=True, stroke_width="0.2"):
        nonlocal path_count
        points = np.asarray(points, dtype=float)
        if board_coordinates:
            points = tile.to_sheet(points, settings)
        if (
            not np.isfinite(points).all()
            or (points < 0.2 - 1e-6).any()
            or (points > [settings.width_mm - 0.2 + 1e-6, settings.height_mm - 0.2 + 1e-6]).any()
        ):
            raise ValueError("Registration path extends outside its paper.")
        attributes = {
            "d": _path(_screen(points, settings.height_mm)),
            "fill": "none",
            "stroke": "#008000",
            "stroke-width": stroke_width,
            "data-role": role,
        }
        if piece_id is not None:
            attributes["data-piece-id"] = piece_id
        ET.SubElement(group, _q("path"), attributes)
        path_count += 1

    # A fixed outer frame prevents Design Space's removal of empty margins from
    # changing the drawing size. Board content is inset by the full margin.
    m = settings.margin_mm / 2
    w, h = settings.width_mm, settings.height_mm
    add(
        [[m, m], [w - m, m], [w - m, h - m], [m, h - m], [m, m]],
        "paper-frame",
        board_coordinates=False,
    )
    for stroke in stroke_text(tile.id, 2.5):
        add(
            stroke + [settings.margin_mm, h - settings.margin_mm + 0.5],
            "tile-id",
            board_coordinates=False,
        )
    scale = 50.0 if tile.width_mm >= 60 else 20.0
    baseline = m + 1.0
    add(
        [[settings.margin_mm, baseline], [settings.margin_mm + scale, baseline]],
        "scale-bar",
        board_coordinates=False,
    )
    for x in (settings.margin_mm, settings.margin_mm + scale):
        add([[x, baseline - 0.5], [x, baseline + 0.5]], "scale-tick", board_coordinates=False)
    for stroke in stroke_text(str(int(scale)), 2.0):
        add(
            stroke + [settings.margin_mm + scale + 2, m + 0.5],
            "scale-value",
            board_coordinates=False,
        )
    # Up arrow in the right margin provides a visible page orientation cue.
    arrow_x, arrow_y = w - settings.margin_mm * 0.75, h / 2
    add([[arrow_x, arrow_y - 4], [arrow_x, arrow_y + 4]], "up-arrow", board_coordinates=False)
    add(
        [[arrow_x - 1, arrow_y + 2], [arrow_x, arrow_y + 4], [arrow_x + 1, arrow_y + 2]],
        "up-arrow",
        board_coordinates=False,
    )
    viewport = box(*tile.bounds)
    board = box(0, 0, artwork.project.board_width_mm, artwork.project.board_height_mm)
    content_region = viewport.intersection(board)
    for points in _line_parts(board.boundary.intersection(viewport)):
        add(points, "board-edge", stroke_width="0.5")
    for points in _line_parts(board.buffer(-1).boundary.intersection(viewport)):
        add(points, "board-edge-inset")
    for piece in artwork.pyramids:
        polygon = Polygon(piece.base_vertices[:, :2])
        if not polygon.intersects(content_region):
            continue
        for points in _line_parts(polygon.boundary.intersection(content_region)):
            add(points, "base-outline", piece_id=piece.id)
        for points in _line_parts(
            LineString(orientation_chevron(piece)).intersection(content_region)
        ):
            add(points, "orientation", piece_id=piece.id, stroke_width="0.35")
        if piece.id in tile.piece_ids:
            for points in _piece_label(piece):
                add(points, "piece-id", piece_id=piece.id)
    for centre in _alignment_marks(tiles):
        if not viewport.buffer(-2.1).covers(
            Polygon(box(centre[0] - 2, centre[1] - 2, centre[0] + 2, centre[1] + 2))
        ):
            continue
        add([centre + [-2, 0], centre + [2, 0]], "alignment-cross", stroke_width="0.35")
        add([centre + [0, -2], centre + [0, 2]], "alignment-cross", stroke_width="0.35")
    if path_count > 5000:
        raise ValueError(
            "This registration tile exceeds the 5,000-path SVG budget; use smaller paper."
        )
    metadata["path_count"] = path_count
    metadata_node.text = json.dumps(metadata, sort_keys=True)
    return _xml(root)

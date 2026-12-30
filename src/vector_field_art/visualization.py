"""Plotly views of the same physical geometry used for measurements and export."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go

from .labels import LabelSettings, folded_base_tabs, folded_label_paths, make_net_label
from .models import Artwork, Pyramid
from .unfolding import Net


@dataclass(frozen=True)
class Lighting:
    """Board-fixed light direction and matte-paper shading, not a physical lamp."""

    azimuth_deg: float = 135.0
    elevation_deg: float = 55.0
    ambient: float = 0.48
    diffuse: float = 0.85

    def position(self) -> dict[str, float]:
        """Return the board-space unit direction toward the light."""
        azimuth, elevation = np.deg2rad([self.azimuth_deg, self.elevation_deg])
        return {
            "x": float(np.cos(elevation) * np.cos(azimuth)),
            "y": float(np.cos(elevation) * np.sin(azimuth)),
            "z": float(np.sin(elevation)),
        }

    def shading(self) -> dict[str, float]:
        """Disable camera-dependent GPU lighting after shading each face in Python."""
        return {
            "ambient": 1.0,
            "diffuse": 0.0,
            "specular": 0.0,
            "roughness": 1.0,
            "fresnel": 0.0,
        }


LIGHTING_PRESETS = {
    "Soft studio": Lighting(),
    "Upper left": Lighting(135.0, 35.0, 0.18, 1.0),
    "Upper right": Lighting(45.0, 35.0, 0.18, 1.0),
    "Low side light": Lighting(180.0, 12.0, 0.10, 1.0),
    "Straight on": Lighting(90.0, 90.0, 0.25, 0.9),
    "Diffuse room": Lighting(135.0, 55.0, 0.85, 0.25),
}

COLOUR_PRESETS = {
    "Ivory": "#d7d2c5",
    "White": "#ffffff",
    "Grey": "#929292",
    "Charcoal": "#353535",
    "Blue": "#3f6faf",
}


_COLOUR_SCALE = [[0, "#ede3c9"], [0.5, "#7eaaa3"], [1, "#244e4a"]]


def _rgb(hex_colour: str) -> np.ndarray:
    if re.fullmatch(r"#[0-9a-fA-F]{6}", hex_colour) is None:
        raise ValueError("Artwork colour must be a six-digit hex colour, such as #3f6faf.")
    return np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0


def _shade_faces(base_colours: np.ndarray, normals: np.ndarray, lighting: Lighting) -> list[str]:
    """Lambert shading in original board coordinates, computed in linear RGB.

    No camera or scene aspect transform enters this calculation. The result is
    surface illumination only: it does not include occlusion or cast shadows.
    """
    direction = np.array(list(lighting.position().values()))
    if not np.isfinite([*direction, lighting.ambient, lighting.diffuse]).all():
        raise ValueError("Lighting parameters must be finite.")
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    unit_normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    brightness = np.clip(
        lighting.ambient + lighting.diffuse * np.maximum(unit_normals @ direction, 0), 0, 1
    )
    linear = np.where(
        base_colours <= 0.04045,
        base_colours / 12.92,
        ((base_colours + 0.055) / 1.055) ** 2.4,
    )
    linear = linear * brightness[:, None]
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    channels = np.rint(np.clip(srgb, 0, 1) * 255).astype(int)
    return [f"rgb({r},{g},{b})" for r, g, b in channels]


def _piece_values(pyramids: list[Pyramid], colour: str) -> np.ndarray:
    displacement = np.array([p.displacement for p in pyramids])
    if colour == "Height":
        return displacement[:, 2]
    return np.degrees(np.arctan2(np.linalg.norm(displacement[:, :2], axis=1), displacement[:, 2]))


def _colour_bounds(pyramids: list[Pyramid], colour: str) -> tuple[float, float]:
    values = _piece_values(pyramids, colour)
    lower, upper = float(values.min()), float(values.max())
    if lower == upper:
        padding = max(0.5, abs(lower) * 0.01)
        lower, upper = max(0.0, lower - padding), upper + padding
    return lower, upper


def _colourbar(artwork: Artwork, colour: str, bounds: tuple[float, float]) -> go.Scatter3d:
    """Invisible points retain an unshaded measurement colourbar."""
    return go.Scatter3d(
        x=[artwork.project.board_width_mm / 2] * 2,
        y=[artwork.project.board_height_mm / 2] * 2,
        z=[0, 0],
        mode="markers",
        marker={
            "size": 0,
            "opacity": 0,
            "color": list(bounds),
            "cmin": bounds[0],
            "cmax": bounds[1],
            "colorscale": _COLOUR_SCALE,
            "showscale": True,
            "colorbar": {"title": "mm" if colour == "Height" else "degrees", "thickness": 12},
        },
        hoverinfo="skip",
        showlegend=False,
        name=f"{colour} scale",
    )


def _mesh(
    pyramids: list[Pyramid],
    colour: str,
    lighting: Lighting,
    highlighted: bool = False,
    colour_bounds: tuple[float, float] | None = None,
    solid_colour: str = COLOUR_PRESETS["Ivory"],
) -> go.Mesh3d:
    vertices = np.concatenate([p.vertices for p in pyramids])
    offsets = np.cumsum([0, *(len(p.vertices) for p in pyramids[:-1])])
    triangles = np.concatenate(
        [np.asarray(p.triangles) + offset for p, offset in zip(pyramids, offsets)]
    )
    labels = []
    for p in pyramids:
        dx, dy, height = p.displacement
        # With explicit face colours, Plotly's mesh picker returns face indices.
        labels.extend(
            [f"{p.id}<br>Height {height:.2f} mm<br>Offset {dx:.2f}, {dy:.2f} mm"] * len(p.triangles)
        )
    if highlighted or colour in ("Solid colour", "Ivory"):
        base_colours = np.tile(
            _rgb("#bd503c" if highlighted else solid_colour), (len(triangles), 1)
        )
    else:
        if colour_bounds is None:
            raise ValueError("Measurement colouring requires artwork-wide colour bounds.")
        lower, upper = colour_bounds
        values = np.repeat(_piece_values(pyramids, colour), [len(p.triangles) for p in pyramids])
        fractions = np.clip((values - lower) / (upper - lower), 0, 1)
        stops = np.array([_rgb(str(stop[1])) for stop in _COLOUR_SCALE])
        base_colours = np.column_stack(
            [np.interp(fractions, [0, 0.5, 1], stops[:, channel]) for channel in range(3)]
        )
    face_vertices = vertices[triangles]
    normals = np.cross(
        face_vertices[:, 1] - face_vertices[:, 0], face_vertices[:, 2] - face_vertices[:, 0]
    )
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=triangles[:, 0],
        j=triangles[:, 1],
        k=triangles[:, 2],
        flatshading=True,
        text=labels,
        customdata=[p.id for p in pyramids for _ in p.triangles],
        meta={"vfa_selectable": True},
        hovertemplate="%{text}<extra></extra>",
        lighting=lighting.shading(),
        facecolor=_shade_faces(base_colours, normals, lighting),
        name="Flagged pieces" if highlighted else "Pyramids",
    )


def _arrows(pyramids: list[Pyramid]) -> go.Scatter3d:
    coords: list[list[float | None]] = [[], [], []]
    ids: list[str | None] = []
    for pyramid in pyramids:
        start, tip = pyramid.centre, pyramid.apex
        vector = tip - start
        length = np.linalg.norm(vector)
        direction = vector / length
        reference = np.array([0.0, 0.0, 1.0])
        if abs(direction[2]) > 0.9:
            reference = np.array([1.0, 0.0, 0.0])
        side = np.cross(direction, reference)
        side /= np.linalg.norm(side)
        head = min(length * 0.22, 10.0)
        base = tip - head * direction
        for a, b in [
            (start, tip),
            (tip, base + head * 0.4 * side),
            (tip, base - head * 0.4 * side),
        ]:
            ids.extend([pyramid.id, pyramid.id, None])
            for axis in range(3):
                coords[axis].extend([float(a[axis]), float(b[axis]), None])
    return go.Scatter3d(
        x=coords[0],
        y=coords[1],
        z=coords[2],
        mode="lines",
        line={"color": "#bc6940", "width": 3},
        customdata=ids,
        meta={"vfa_selectable": True},
        hovertemplate="%{customdata}<extra></extra>",
        name="Vectors",
    )


def _piece_edges(piece: Pyramid) -> go.Scatter3d:
    coords: list[list[float | None]] = [[], [], []]
    for a, b in piece.edges:
        for axis in range(3):
            coords[axis].extend(
                [float(piece.vertices[a, axis]), float(piece.vertices[b, axis]), None]
            )
    return go.Scatter3d(
        x=coords[0],
        y=coords[1],
        z=coords[2],
        mode="lines",
        line={"color": "#dd941c", "width": 6},
        customdata=[piece.id if x is not None else None for x in coords[0]],
        meta={"vfa_selectable": True, "vfa_selection": True},
        hovertemplate="%{customdata}<extra>Selected piece</extra>",
        name="Selected piece",
        showlegend=False,
    )


def piece_figure(
    piece: Pyramid,
    *,
    lighting: Lighting | None = None,
    solid_colour: str = COLOUR_PRESETS["Ivory"],
) -> go.Figure:
    """Inspect the selected source solid at its true physical proportions."""
    lighting = lighting or LIGHTING_PRESETS["Soft studio"]
    figure = go.Figure(
        [_mesh([piece], "Solid colour", lighting, solid_colour=solid_colour), _piece_edges(piece)]
    )
    lower, upper = piece.vertices.min(axis=0), piece.vertices.max(axis=0)
    padding = np.maximum((upper - lower) * 0.08, 1.0)
    lower, upper = lower - padding, upper + padding
    spans = upper - lower
    figure.update_layout(
        height=480,
        showlegend=False,
        paper_bgcolor="#f6f4ef",
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        scene={
            "aspectmode": "manual",
            "aspectratio": dict(zip("xyz", 1.5 * spans / spans.max())),
            "camera": {"eye": {"x": 1.4, "y": -1.7, "z": 1.6}, "up": {"x": 0, "y": 0, "z": 1}},
            **{
                f"{axis}axis": {
                    "title": f"{axis.upper()} · mm",
                    "range": [lower[i], upper[i]],
                    "showbackground": False,
                }
                for i, axis in enumerate("xyz")
            },
        },
        uirevision=f"piece-{piece.id}-{piece.vertices.tolist()}",
    )
    return figure


def artwork_figure(
    artwork: Artwork,
    mode: str = "Pyramids",
    view: str = "Perspective",
    colour: str = "Solid colour",
    flagged_ids: set[str] | None = None,
    lighting: Lighting | None = None,
    *,
    solid_colour: str = COLOUR_PRESETS["Ivory"],
    selected_id: str | None = None,
) -> go.Figure:
    """Render paper colour under the selected light; measurements override side faces.

    The backing board shares the selected paper colour. ``Ivory`` remains an
    alias for solid colouring for callers of the original preview API.
    """
    project = artwork.project
    lighting = lighting or LIGHTING_PRESETS["Soft studio"]
    paper_rgb = _rgb(solid_colour)
    figure = go.Figure()
    figure.add_trace(
        go.Mesh3d(
            x=[0, project.board_width_mm, project.board_width_mm, 0],
            y=[0, 0, project.board_height_mm, project.board_height_mm],
            z=[-0.2] * 4,
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            facecolor=_shade_faces(
                np.tile(paper_rgb, (2, 1)),
                np.array([[0.0, 0.0, 1.0]] * 2),
                lighting,
            ),
            hoverinfo="skip",
            lighting=lighting.shading(),
            name="Board",
        )
    )
    if mode == "Pyramids":
        bad = flagged_ids or set()
        normal = [p for p in artwork.pyramids if p.id not in bad]
        flagged = [p for p in artwork.pyramids if p.id in bad]
        bounds = _colour_bounds(artwork.pyramids, colour) if colour in ("Height", "Lean") else None
        if normal:
            figure.add_trace(
                _mesh(normal, colour, lighting, colour_bounds=bounds, solid_colour=solid_colour)
            )
        if flagged:
            figure.add_trace(
                _mesh(
                    flagged,
                    colour,
                    lighting,
                    highlighted=True,
                    colour_bounds=bounds,
                    solid_colour=solid_colour,
                )
            )
        if bounds is not None:
            figure.add_trace(_colourbar(artwork, colour, bounds))
    if mode == "Vectors":
        figure.add_trace(_arrows(artwork.pyramids))
    if selected_id is not None:
        selected = next((p for p in artwork.pyramids if p.id == selected_id), None)
        if selected is not None:
            figure.add_trace(_piece_edges(selected))
    cameras = {
        "Perspective": {"eye": {"x": 1.4, "y": -1.7, "z": 1.6}, "up": {"x": 0, "y": 0, "z": 1}},
        "Top": {"eye": {"x": 0, "y": 0, "z": 2.2}, "up": {"x": 0, "y": 1, "z": 0}},
        "Front": {"eye": {"x": 0, "y": -2.2, "z": 0.03}, "up": {"x": 0, "y": 0, "z": 1}},
        "Side": {"eye": {"x": 2.2, "y": 0, "z": 0.03}, "up": {"x": 0, "y": 0, "z": 1}},
    }
    camera = cameras[view] | {
        "projection": {"type": "perspective" if view == "Perspective" else "orthographic"}
    }
    lower = np.minimum(artwork.metrics["bounds_min_mm"], [0, 0, -0.2])
    upper = np.maximum(
        artwork.metrics["bounds_max_mm"], [project.board_width_mm, project.board_height_mm, 0]
    )
    padding = (upper - lower) * 0.04
    lower, upper = lower - padding, upper + padding
    spans = upper - lower
    # Plotly's data mode normalises by geometric mean; a shallow sculpture can
    # become huge in XY. Max-span normalisation keeps true physical proportions
    # while fitting the entire board into a predictable camera frame.
    aspect = 1.5 * spans / spans.max()
    figure.update_layout(
        height=660,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        showlegend=False,
        paper_bgcolor="#f6f4ef",
        scene={
            "bgcolor": "#f6f4ef",
            "aspectmode": "manual",
            "aspectratio": dict(zip(("x", "y", "z"), aspect)),
            "camera": camera,
            "xaxis": {
                "title": "Width · mm",
                "range": [lower[0], upper[0]],
                "showbackground": False,
                "gridcolor": "#e3e0d8",
                "zeroline": False,
            },
            "yaxis": {
                "title": "Board height · mm",
                "range": [lower[1], upper[1]],
                "showbackground": False,
                "gridcolor": "#e3e0d8",
                "zeroline": False,
            },
            "zaxis": {
                "title": "Relief · mm",
                "range": [lower[2], upper[2]],
                "showbackground": False,
                "gridcolor": "#e3e0d8",
                "zeroline": False,
            },
        },
        uirevision=f"artwork-{view}",
    )
    return figure


def folded_base_figure(net: Net, *, draw_ids: bool = True) -> go.Figure:
    """Scored side of the assembled base with internal stops shown through the panel."""
    figure = go.Figure()
    panel = net.material_faces["base"]

    def trace(
        points: np.ndarray, name: str, color: str, fill: str | None = None, dashed: bool = False
    ) -> None:
        figure.add_trace(
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="lines",
                name=name,
                hoverinfo="name",
                line=dict(color=color, width=2, dash="dash" if dashed else "solid"),
                fill="toself" if fill else "none",
                fillcolor=fill,
                showlegend=False,
            )
        )

    trace(np.vstack([panel, panel[0]]), "Base panel", "#aaa99d", "#ecebe3")
    for key, polygon in folded_base_tabs(net).items():
        points = np.asarray(polygon.exterior.coords)
        if key.startswith("support_"):
            trace(points, "Dry support inside", "#b47702", dashed=True)
        else:
            trace(points, f"Mounting wrap · {polygon.area:.0f} mm²", "#39775a", "#afcfbb")
    hinge = net.metadata["base_hinge_side"]
    trace(panel[[hinge, (hinge + 1) % len(panel)]], "Base hinge", "#296aba")
    label = make_net_label(net, LabelSettings(enabled=draw_ids))
    if label:
        trace(
            np.vstack(
                [np.vstack((path, [np.nan, np.nan])) for path in folded_label_paths(net, label)]
            ),
            label.piece_id,
            "#172f38",
        )
    figure.update_layout(
        height=420,
        margin=dict(t=8, b=8, l=8, r=8),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    return figure


def net_figure(net: Net, *, draw_ids: bool = True, tip_detail: bool = False) -> go.Figure:
    figure = go.Figure()
    for kind, polygons, fill in [
        ("Face", net.material_faces, "#e3e2d8"),
        ("Glue tab", net.tabs, "#afc4b4"),
    ]:
        for name, polygon in polygons.items():
            closed = np.vstack((polygon, polygon[0]))
            figure.add_trace(
                go.Scatter(
                    x=closed[:, 0],
                    y=closed[:, 1],
                    fill="toself",
                    fillcolor="#ffdb91"
                    if name == "partition"
                    else "#e8b857"
                    if name.startswith("support_")
                    else fill,
                    line={"color": "#aaa99d", "width": 0 if tip_detail else 0.6},
                    mode="lines",
                    name="Diagonal brace · keep dry"
                    if name == "partition"
                    else "Dry support · fold inside"
                    if name.startswith("support_")
                    else f"{kind} · {name}",
                    hoverinfo="name",
                    showlegend=False,
                )
            )
    label = make_net_label(net, LabelSettings(enabled=draw_ids))
    if label and not tip_detail:
        strokes = np.vstack([np.vstack((path, [np.nan, np.nan])) for path in label.paths])
        figure.add_trace(
            go.Scatter(
                x=strokes[:, 0],
                y=strokes[:, 1],
                name=f"Pen · {label.piece_id}",
                mode="lines",
                line={"color": "#006b40", "width": 1.5},
                hoverinfo="name",
            )
        )
    outline = np.vstack((net.outline, net.outline[0]))
    figure.add_trace(
        go.Scatter(
            x=outline[:, 0],
            y=outline[:, 1],
            mode="lines",
            line={"color": "#303b38", "width": 2},
            name="Cut",
        )
    )
    x, y = [], []
    for a, b in net.score_segments:
        x.extend([a[0], b[0], None])
        y.extend([a[1], b[1], None])
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line={"color": "#386eab", "width": 1.5, "dash": "dash"},
            name="Score",
        )
    )
    if tip_detail:
        extent = 1.6 * max(0.6, net.metadata["seam_score_start_mm"])
        figure.update_xaxes(range=[-extent, extent], constrain="domain")
        figure.update_yaxes(range=[-extent, extent], constrain="domain")
        figure.add_trace(
            go.Scatter(
                x=[0],
                y=[0],
                mode="markers",
                name="Original point",
                marker={
                    "symbol": "cross-thin",
                    "size": 10,
                    "line": {"color": "#794621", "width": 1.5},
                },
                hoverinfo="name",
            )
        )
    figure.update_layout(
        height=550,
        paper_bgcolor="#f6f4ef",
        plot_bgcolor="#f6f4ef",
        xaxis={"title": "mm", "showgrid": False, "zeroline": False},
        yaxis={
            "title": "mm",
            "scaleanchor": "x",
            "scaleratio": 1,
            "showgrid": False,
            "zeroline": False,
        },
        margin={"t": 20, "b": 30, "l": 30, "r": 20},
        legend={"orientation": "h"},
    )
    return figure

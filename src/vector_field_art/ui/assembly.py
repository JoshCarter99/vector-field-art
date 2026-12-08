"""Piece lookup, front-view board map and full-size paper plotting templates."""

from __future__ import annotations

import json

import streamlit as st

from vector_field_art.assembly import (
    ASSEMBLY_VERSION,
    RegistrationTemplateSettings,
    assembly_figure,
    assembly_map_svg,
    assembly_records,
    assembly_selection_trace,
    export_registration_tile_svg,
    registration_tiles,
)
from vector_field_art.assembly_exports import assembly_csv, export_assembly_zip
from vector_field_art.fabrication import input_key
from vector_field_art.labels import LABEL_ALGORITHM_VERSION
from vector_field_art.models import Artwork
from vector_field_art.packing import SheetSettings, layout_fingerprint
from vector_field_art.ui.artwork_preview import artwork_preview
from vector_field_art.ui.selection import select_from_plot, select_from_widget


@st.cache_data(max_entries=8, show_spinner=False)
def _map_assets(_artwork, project_hash: str, _layout, fingerprint: str | None, show_ids: bool):
    """Selection cannot change the map, piece list or placement downloads."""
    return (
        assembly_records(_artwork, _layout),
        json.loads(assembly_figure(_artwork, _layout, show_ids=show_ids).to_json()),
        assembly_map_svg(_artwork, _layout),
        assembly_csv(_artwork, _layout),
    )


@st.cache_data(max_entries=8, show_spinner=False)
def _tiles(_artwork, project_hash: str, settings_json: str, version: tuple):
    return registration_tiles(
        _artwork, RegistrationTemplateSettings.model_validate_json(settings_json)
    )


@st.cache_data(max_entries=8, show_spinner=False)
def _tile_svg(_artwork, project_hash: str, settings_json: str, index: int, version: tuple):
    return export_registration_tile_svg(
        _artwork, RegistrationTemplateSettings.model_validate_json(settings_json), index
    )


def _current_layout(artwork: Artwork):
    job = st.session_state.get("fabrication_job")
    if job is None:
        return None
    try:
        settings = SheetSettings(
            width_mm=st.session_state.get("batch_sheet_width", 292.1),
            height_mm=st.session_state.get("batch_sheet_height", 596.9),
            margin_mm=st.session_state.get("batch_sheet_margin", 3.0),
            spacing_mm=st.session_state.get("batch_sheet_spacing", 3.0),
            allow_rotate=st.session_state.get("batch_rotate", True),
        )
    except ValueError:
        return None
    if job.key != input_key(artwork, settings):
        return None
    state = job.snapshot()
    if (
        state["running"]
        or not state["validation"]
        or not state["validation"]["packing_check_passed"]
    ):
        return None
    return state["layout"]


def assembly_panel(artwork: Artwork) -> None:
    st.markdown("### Assembly map and piece labels")
    st.write(
        "Find each pyramid on the board and match its marked base corner. "
        "This is the front view: row 1 is at the bottom, columns increase left to right."
    )
    layout = _current_layout(artwork)
    show_ids = st.checkbox("Show every piece ID on map", value=len(artwork.pyramids) <= 150)
    records, figure, map_svg, piece_csv = _map_assets(
        artwork,
        artwork.project.geometry_hash(),
        layout,
        layout_fingerprint(layout) if layout else None,
        show_ids,
    )
    by_id = {row["id"]: row for row in records}
    if layout is None:
        st.info(
            "Prepare the current design in Cutting sheets to add cutting-sheet numbers. This map is a placement reference; it does not validate the design."
        )
    selected_id = st.selectbox(
        "Find piece by ID",
        list(by_id),
        key="assembly_piece_id",
        on_change=select_from_widget,
        args=(st.session_state, "assembly_piece_id"),
    )
    selected = by_id[selected_id]
    stats = st.columns(3)
    stats[0].metric("Board centre X", f"{selected['centre_x_mm']:.2f} mm")
    stats[1].metric("Board centre Y", f"{selected['centre_y_mm']:.2f} mm")
    stats[2].metric(
        "Cutting sheet",
        f"{selected['sheet_number']:03d}" if selected["sheet_number"] else "Not prepared",
    )
    st.caption(
        f"{selected_id} · Row {selected['row']}, column {selected['column']} · "
        f"Relief {selected['height_mm']:.2f} mm · Tip offset X {selected['dx_mm']:+.2f}, Y {selected['dy_mm']:+.2f} mm. "
        "Centre coordinates are measured from the board's bottom-left."
    )
    piece = next(p for p in artwork.pyramids if p.id == selected_id)
    figure["data"].append(assembly_selection_trace(piece).to_plotly_json())
    if not show_ids:
        centres = next(t for t in figure["data"] if t.get("meta", {}).get("vfa_selectable"))
        centres["text"] = [p.id if p.id == selected_id else "" for p in artwork.pyramids]
    artwork_preview(
        figure,
        key="linked_assembly_preview",
        project_hash=artwork.project.geometry_hash(),
        on_pick=lambda payload: select_from_plot(st.session_state, payload),
    )
    st.caption(
        "Click a centre to select the same piece in Artwork and Cut & fold sample; hover to read its ID. "
        "Amber outlines mark the selection. Orange chevrons mark the physical "
        "upper-right corner of each base. Blue lines show the tip direction. The letters on an unfolded "
        "net may face a different direction: use the chevron to orient the piece."
    )
    columns = st.columns(2)
    columns[0].download_button(
        "Download assembly map SVG",
        map_svg,
        "assembly_map.svg",
        "image/svg+xml",
    )
    columns[1].download_button(
        "Download assembly piece list", piece_csv, "assembly.csv", "text/csv"
    )
    with st.expander("Piece coordinates and cutting sheets"):
        st.dataframe(records, hide_index=True, width="stretch")
    st.markdown("#### Full-size board templates")
    st.write(
        "Plot overlapping paper templates with your Cricut, align their shared crosses and tape them together. "
        "Transfer the base outlines onto the board. These files use Pen only and stay unmirrored."
    )
    columns = st.columns(2)
    width = columns[0].number_input(
        "Template paper width (mm)",
        min_value=40.0,
        max_value=292.1,
        value=292.1,
        key="assembly_paper_width",
    )
    height = columns[1].number_input(
        "Template paper height (mm)",
        min_value=40.0,
        max_value=596.9,
        value=596.9,
        key="assembly_paper_height",
    )
    columns = st.columns(2)
    margin = columns[0].number_input(
        "Template border space (mm)",
        min_value=8.0,
        max_value=40.0,
        value=8.0,
        key="assembly_paper_margin",
    )
    overlap = columns[1].number_input(
        "Template overlap (mm)",
        min_value=12.0,
        max_value=100.0,
        value=15.0,
        key="assembly_paper_overlap",
    )
    try:
        settings = RegistrationTemplateSettings(
            width_mm=width, height_mm=height, margin_mm=margin, overlap_mm=overlap
        )
        tiles = _tiles(
            artwork,
            artwork.project.geometry_hash(),
            settings.model_dump_json(),
            (ASSEMBLY_VERSION, LABEL_ALGORITHM_VERSION),
        )
    except ValueError as error:
        st.error(str(error))
        return
    st.caption(
        f"{len(tiles):,} paper tiles · {max(t.column for t in tiles)} across × {max(t.row for t in tiles)} high. "
        f"Each imported drawing must be {width - margin:.3f} × {height - margin:.3f} mm. "
        "Use a pen no wider than 0.4 mm. The page frame is a plotting guide, not a cutting path."
    )
    if st.checkbox("Preview a registration tile", value=False):
        tile_index = st.selectbox(
            "Registration tile to preview",
            range(len(tiles)),
            format_func=lambda i: f"Tile {tiles[i].id}",
        )
        tile = tiles[tile_index]
        st.caption(
            f"Content origin on board: X {tile.x_mm:.2f}, Y {tile.y_mm:.2f} mm. Tile rows start at the bottom."
        )
        svg = _tile_svg(
            artwork,
            artwork.project.geometry_hash(),
            settings.model_dump_json(),
            tile_index,
            (ASSEMBLY_VERSION, LABEL_ALGORITHM_VERSION),
        )
        st.image(svg, width=450)
    package_key = (
        artwork.project.geometry_hash(),
        settings.model_dump_json(),
        layout_fingerprint(layout) if layout else None,
        ASSEMBLY_VERSION,
        LABEL_ALGORITHM_VERSION,
    )
    if st.button("Build assembly template download"):
        try:
            with st.spinner("Building full-size templates and assembly guide…"):
                data = export_assembly_zip(artwork, settings, layout)
            st.session_state["assembly_package"] = (package_key, data)
        except ValueError as error:
            st.error(str(error))
    package = st.session_state.get("assembly_package")
    if package is not None and package[0] == package_key:
        st.download_button(
            "Download assembly template kit",
            package[1],
            "assembly_templates.zip",
            "application/zip",
            type="primary",
        )
    st.caption(
        "Extract the ZIP and open assembly_guide.html. Template SVGs go to Pen and Attach; check the scale bar and a small patch before transferring the complete layout."
    )

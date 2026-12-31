"""Interactive design, measurements and single-piece calibration exports."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.resources import files
from time import perf_counter

import streamlit as st
from pydantic import ValidationError

from vector_field_art.collision import validate_artwork
from vector_field_art.geometry import build_artwork, piece_records
from vector_field_art.models import DEFAULT_TIP_TRIM_MM, MM_PER_INCH, Project
from vector_field_art.presets import FIELD_PRESETS
from vector_field_art.reports import (
    base_summary,
    calibration_zip,
    cricut_steps,
    folding_steps,
    measurements_csv,
    tip_summary,
    validation_payload,
)
from vector_field_art.svg_export import export_net_svg
from vector_field_art.ui.artwork_preview import artwork_preview
from vector_field_art.ui.assembly import assembly_panel
from vector_field_art.ui.calibration import calibration_panel
from vector_field_art.ui.fabrication import fabrication_panel
from vector_field_art.ui.selection import ensure_selection, select_from_plot, select_from_widget
from vector_field_art.unfolding import NET_ALGORITHM_VERSION, glue_depths, unfold_pyramid
from vector_field_art.visualization import (
    COLOUR_PRESETS,
    LIGHTING_PRESETS,
    Lighting,
    _piece_edges,
    artwork_figure,
    folded_base_figure,
    net_figure,
    piece_figure,
)


@st.cache_data(max_entries=6, show_spinner=False)
def _build(serialized: str):
    return build_artwork(Project.model_validate_json(serialized))


@st.cache_data(max_entries=12, show_spinner=False)
def _net(serialized: str, index: int, algorithm_version: str = NET_ALGORITHM_VERSION):
    """Include the algorithm revision in the cache key, separate from project inputs."""
    if algorithm_version != NET_ALGORITHM_VERSION:
        raise ValueError("The net algorithm changed. Regenerate the fold sample.")
    artwork = _build(serialized)
    return unfold_pyramid(
        artwork.pyramids[index],
        None if artwork.project.tab_sizing == "auto" else artwork.project.tab_width_mm,
        min_tab_width_mm=artwork.project.min_tab_width_mm,
        tab_edge_clearance_mm=artwork.project.tab_edge_clearance_mm,
        tip_setback_mm=artwork.project.tip_setback_mm,
        score_setback_mm=artwork.project.score_setback_mm,
        tip_trim_mm=artwork.project.tip_trim_mm,
        base_style=artwork.project.base_style,
        base_inset_mm=artwork.project.base_inset_mm,
    )


def _use_project(project: Project) -> None:
    st.session_state["project_json"] = project.model_dump_json()
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.session_state.pop("collision_result", None)
    st.session_state.pop("sample_key", None)


def _prepare_selected_net() -> None:
    st.session_state["sample_key"] = (
        st.session_state["selection_project_hash"],
        st.session_state["net_piece_index"],
    )


STUDIO_LIGHTING = Lighting(90.0, 78.0, 0.25, 1.0)


LIGHTING_CHOICES = {"Studio default": STUDIO_LIGHTING, **LIGHTING_PRESETS}


def _apply_lighting_preset() -> None:
    light = LIGHTING_CHOICES[st.session_state["studio_light_preset"]]
    for field in ("azimuth_deg", "elevation_deg", "ambient"):
        st.session_state[f"studio_light_{field}"] = getattr(light, field)


def _lighting_controls() -> Lighting:
    if "studio_light_preset" not in st.session_state:
        st.session_state["studio_light_preset"] = "Studio default"
        _apply_lighting_preset()
    st.selectbox(
        "Lighting preset",
        list(LIGHTING_CHOICES),
        key="studio_light_preset",
        on_change=_apply_lighting_preset,
    )
    with st.expander("Adjust light angle and contrast"):
        azimuth = st.slider(
            "Light direction (°)", -180.0, 180.0, step=1.0, key="studio_light_azimuth_deg"
        )
        elevation = st.slider(
            "Angle above the board (°)", 0.0, 90.0, step=1.0, key="studio_light_elevation_deg"
        )
        ambient = st.slider("Fill light", 0.0, 1.0, step=0.01, key="studio_light_ambient")
        st.caption(
            "Main light strength is fixed at 1.0. Lighting stays fixed to the board as you orbit."
        )
    return Lighting(azimuth, elevation, ambient, 1.0)


def _colour_controls() -> str:
    return st.color_picker(
        "Artwork colour",
        value=COLOUR_PRESETS["Ivory"],
        key="studio_paper_colour",
        help="Paper colour for the pyramids and backing board.",
    )


@st.cache_data(max_entries=8, show_spinner=False)
def _preview_base(
    serialized: str,
    mode: str,
    view: str,
    colour: str,
    flagged: tuple[str, ...],
    solid_colour: str,
    lighting: Lighting = STUDIO_LIGHTING,
) -> dict:
    figure = artwork_figure(
        _build(serialized),
        mode,
        view,
        colour,
        set(flagged),
        lighting,
        solid_colour=solid_colour,
    )
    return json.loads(figure.to_json())


def _editor() -> Project | None:
    if "project_json" not in st.session_state:
        initial = Project(base_style="jigsaw", base_inset_mm=1.0)
        # A preview link only sets the starting design. Later edits stay in this session.
        requested = st.query_params.get("preset", "")
        if requested in FIELD_PRESETS:
            initial = FIELD_PRESETS[requested].apply(initial)
            st.session_state["field_preset"] = requested
        _use_project(initial)
    project = Project.model_validate_json(st.session_state["project_json"])
    fixed = project.tips_mm is not None
    version = st.session_state["editor_version"]
    with st.sidebar:
        st.markdown("### VECTOR / FORM")
        st.caption("From a field to a folded sculpture")
        with st.expander("Open or save a project"):
            uploaded = st.file_uploader("Project JSON", type=["json"])
            if st.button("Load project", disabled=uploaded is None) and uploaded is not None:
                try:
                    _use_project(Project.model_validate_json(uploaded.getvalue()))
                    st.rerun()
                except (ValueError, ValidationError) as error:
                    st.error(f"Could not load project: {error}")
            st.download_button(
                "Save current project",
                project.model_dump_json(indent=2),
                "artwork.json",
                "application/json",
            )
        st.markdown("**Artwork dimensions**")
        units = st.radio(
            "Input units",
            ["inches", "mm"],
            horizontal=True,
            index=0 if project.display_units == "inches" else 1,
            key=f"units_{version}",
        )
        factor = MM_PER_INCH if units == "inches" else 1.0
        if not fixed:
            st.caption("Portrait default: 35 × 50 in. The board can be larger than a cutting mat.")
        preset_name = st.selectbox("Field preset", list(FIELD_PRESETS), key="field_preset")
        preset = FIELD_PRESETS[preset_name]
        st.caption(preset.description)
        if preset.data_note:
            with st.expander("Data behind this design"):
                st.write(preset.data_note)
                if preset_name == "Gulf Stream":
                    st.image(
                        files("vector_field_art").joinpath("gulf_stream_map.png").read_bytes(),
                        caption="The 35 × 55 inch layout covers about 400 × 630 km. "
                        "One inch represents roughly 11.4 km at the centre.",
                        width="stretch",
                    )
                st.markdown(f"[View the source dataset]({preset.source})")
        if preset.physics:
            with st.expander("Physics behind this design"):
                st.write(preset.physics)
                st.caption(
                    "Equations use dimensionless x/y coordinates. The square model is stretched "
                    "to your board proportions; lean and height are scaled for sculpture, not SI "
                    "measurements. These are static snapshots."
                )
                st.markdown(f"[Read about the physics]({preset.source})")
        if preset.project.tips_mm is not None:
            st.caption(
                "Fixed artwork · 35 × 55 in · 20 across. Loads its own hexagonal grid "
                "and spacing. Keeps your colours and tab settings."
            )
            if preset.project.allow_overhang:
                st.caption(
                    "This preset enables tips beyond the board. Centre the 35 × 55 in layout "
                    "on a 39 × 59 in backing to keep all tips within its edges."
                )
        elif not preset.keep_name_and_shape:
            st.caption(
                "Loads the design name, equations, base shape, lean and height. "
                "Keeps your board size, columns, spacing, colours and tab settings."
            )
        if st.button("Use field preset", width="stretch"):
            try:
                candidate = preset.apply(project)
                _build(candidate.model_dump_json())
                _use_project(candidate)
                st.rerun()
            except (ValueError, ValidationError) as error:
                st.error(f"Could not apply preset: {error}")
        with st.form(f"design_{version}_{units}"):
            name = st.text_input("Project name", project.name)
            base_shape = st.selectbox(
                "Base shape",
                ["Hexagon", "Square"],
                index=0 if project.base_shape == "hexagon" else 1,
                help="Hexagons use staggered rows; squares use an aligned grid. The base size and number of rows are derived from the artwork dimensions and columns.",
                disabled=fixed,
            )
            width = st.number_input(
                f"Artwork width ({units})",
                min_value=0.1,
                value=round(project.board_width_mm / factor, 5),
                step=1.0,
                disabled=fixed,
            )
            height = st.number_input(
                f"Artwork height ({units})",
                min_value=0.1,
                value=round(project.board_height_mm / factor, 5),
                step=1.0,
                disabled=fixed,
            )
            columns = st.number_input(
                "Pyramids across a full row",
                min_value=2,
                max_value=150,
                value=project.columns,
                step=1,
                disabled=fixed,
            )
            margin = st.number_input(
                "Board edge margin (mm)",
                min_value=0.0,
                value=project.margin_mm,
                step=1.0,
                disabled=fixed,
            )
            gap = st.number_input(
                "Gap between bases (mm)",
                min_value=0.0,
                max_value=100.0,
                value=project.base_gap_mm,
                step=0.25,
                disabled=fixed,
            )
            field_values = {}
            if fixed:
                st.markdown("**Fixed artwork**")
                st.caption(
                    "Each tip has its own stored direction, lean and height. "
                    "Apply an editable preset to change the grid or equations."
                )
            else:
                st.markdown("**Vector field**")
                st.caption(
                    "x and y span −1 to +1. aspect is board width ÷ height. Use ** for powers."
                )
                fx = st.text_input("Fx — horizontal direction", project.fx)
                fy = st.text_input("Fy — vertical direction on board", project.fy)
                fz = st.text_input("Fz — relief from board", project.fz)
                horizontal = st.number_input(
                    "Horizontal scale (mm)",
                    min_value=0.0,
                    max_value=2000.0,
                    value=project.horizontal_scale_mm,
                    step=5.0,
                )
                vertical = st.number_input(
                    "Height scale (mm)",
                    min_value=0.0,
                    max_value=2000.0,
                    value=project.height_scale_mm,
                    step=5.0,
                )
                offset = st.number_input(
                    "Height offset (mm)",
                    min_value=-2000.0,
                    max_value=2000.0,
                    value=project.height_offset_mm,
                    step=5.0,
                )
                field_values = {
                    "fx": fx,
                    "fy": fy,
                    "fz": fz,
                    "horizontal_scale_mm": horizontal,
                    "height_scale_mm": vertical,
                    "height_offset_mm": offset,
                }
            with st.expander("Validation and tabs"):
                minimum = st.number_input(
                    "Minimum pyramid height (mm)",
                    min_value=0.01,
                    max_value=500.0,
                    value=project.min_height_mm,
                    step=0.5,
                )
                clearance = st.number_input(
                    "Requested ideal clearance (mm)",
                    min_value=0.0,
                    max_value=50.0,
                    value=project.clearance_mm,
                    step=0.25,
                )
                tab_sizing = st.selectbox(
                    "Tab sizing",
                    ["Automatic", "Manual"],
                    index=0 if project.tab_sizing == "auto" else 1,
                    help="Automatic targets 5 mm for the jigsaw brace foot or 20% of the median base edge within 6–12 mm for other styles, subject to the minimum depth. These are starting values for a physical test, not a glue-strength guarantee.",
                )
                tab_width = st.number_input(
                    "Manual target tab depth (mm)",
                    min_value=1.5,
                    max_value=20.0,
                    value=project.tab_width_mm,
                    step=0.5,
                    help="Used only with Manual tab sizing. Depth is measured out from the tab's fold edge; available space may reduce it.",
                )
                minimum_tab_depth = st.number_input(
                    "Minimum usable tab depth (mm)",
                    min_value=1.5,
                    max_value=20.0,
                    value=project.min_tab_width_mm,
                    step=0.5,
                    help="Every tab must contain a rectangular glue area this deep and twice as long against its fold: 3 mm means a 3 × 6 mm patch. Net generation fails if usable tabs cannot fit.",
                )
                st.caption(
                    "Automatic depth: 20% of a base edge, bounded to 6–12 mm or a higher minimum. Apply tab changes with Generate artwork."
                )
                tab_edge_clearance = st.number_input(
                    "Tab edge clearance (mm)",
                    min_value=2.0,
                    max_value=20.0,
                    value=project.tab_edge_clearance_mm,
                    step=0.5,
                    help="Clearance around the main seam glue patch and classic wraps. Pointed wraps and seam tapers can reach the corners.",
                )
                st.markdown("**Base closure**")
                styles = {
                    "jigsaw": "Jigsaw · diagonal brace + wide final tab",
                    "mounting": "Pointed mounting tabs",
                    "classic": "Classic short tabs",
                }
                base_style = st.selectbox(
                    "Base tabs",
                    list(styles),
                    index=list(styles).index(project.base_style),
                    format_func=styles.__getitem__,
                    help="Jigsaw uses four dry supports, a repeated face and an internal brace. Tab depth controls the brace foot. Squares use pointed or classic tabs.",
                )
                st.caption(
                    "Jigsaw hexagons use the standard-height brace with 0 mm extra. Start with a 1 mm panel inset. Fit the wide tab last."
                )
                inset = st.number_input(
                    "Base panel inset (mm)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    value=project.base_inset_mm,
                    format="%.2f",
                    help="Move each free edge of the base panel inward. Keep the hinge line and the outer pyramid dimensions fixed. Try 0.15 mm if the panel bows during a dry fit.",
                )
                st.markdown("**Pyramid tip**")
                st.caption(
                    "New projects start with 0 mm tab setback, 0.75 mm score setback "
                    f"and {DEFAULT_TIP_TRIM_MM:.2f} mm trim. "
                    "Measure along the sloping edges from the original point."
                )
                tip_setback = st.number_input(
                    "Tip tab setback (mm)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    value=project.tip_setback_mm,
                    format="%.2f",
                    help="Where the tapered glue tab begins on the shortest seam. Zero extends it to the tip.",
                )
                score_setback = st.number_input(
                    "Score setback (mm)",
                    min_value=0.0,
                    max_value=5.0,
                    step=0.05,
                    value=project.score_setback_mm,
                    format="%.2f",
                    help="How far the radial score lines stop short of the point. The seam score stays on the tab. Base folds are unchanged.",
                )
                tip_trim = st.number_input(
                    "Physical tip trim (mm)",
                    min_value=0.0,
                    max_value=2.0,
                    step=0.05,
                    value=project.tip_trim_mm,
                    format="%.2f",
                    help="Zero keeps the point. A positive value cuts across each face, leaving a small opening. Tabs and scores stop at the cut if needed.",
                )
                draw_ids = st.checkbox(
                    "Draw IDs on sample bases",
                    value=project.draw_sample_ids,
                    help="Includes the piece ID and corner mark in single and guided sample SVGs. Cutting sheets has its own label controls.",
                )
                overhang = st.checkbox("Allow tips beyond the board", project.allow_overhang)
            submitted = st.form_submit_button("Generate artwork", type="primary", width="stretch")
        st.caption(
            "Edits take effect when you select Generate artwork. All calculations use millimetres."
        )
        if submitted:
            try:
                if base_shape == "Square" and base_style == "jigsaw":
                    base_style = "mounting"
                    if inset == 1.0:
                        inset = 0.0
                values = project.model_dump() | {
                    "name": name,
                    "base_shape": base_shape.lower(),
                    "display_units": units,
                    "board_width_mm": width * factor,
                    "board_height_mm": height * factor,
                    "columns": int(columns),
                    "margin_mm": margin,
                    "base_gap_mm": gap,
                    **field_values,
                    "min_height_mm": minimum,
                    "clearance_mm": clearance,
                    "tab_width_mm": tab_width,
                    "tab_sizing": "auto" if tab_sizing == "Automatic" else "manual",
                    "min_tab_width_mm": minimum_tab_depth,
                    "tab_edge_clearance_mm": tab_edge_clearance,
                    "tip_setback_mm": tip_setback,
                    "score_setback_mm": score_setback,
                    "tip_trim_mm": tip_trim,
                    "base_style": base_style,
                    "base_inset_mm": inset,
                    "draw_sample_ids": draw_ids,
                    "allow_overhang": overhang,
                }
                candidate = Project(**values)
                _build(candidate.model_dump_json())
                _use_project(candidate)
                st.rerun()
            except (ValueError, ValidationError) as error:
                st.error(str(error))
                return None
    return project


def main() -> None:
    st.set_page_config(page_title="Vector / Form · Art Studio", page_icon="◈", layout="wide")
    project = _editor()
    if project is None:
        st.info("Adjust the highlighted design inputs, then generate again.")
        st.stop()
    serialized = project.model_dump_json()
    try:
        artwork = _build(serialized)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    metrics = artwork.metrics
    selected_id = ensure_selection(st.session_state, artwork)
    selected_index = st.session_state["net_piece_index"]
    selected_piece = artwork.pyramids[selected_index]
    shape_label = "Hexagonal" if project.base_shape == "hexagon" else "Square"
    row_layout = "staggered" if project.base_shape == "hexagon" else "aligned"
    st.caption("VECTOR FIELD ART · DESIGN STUDIO")
    st.title(project.name)
    st.markdown(
        f"**{project.board_width_mm / MM_PER_INCH:g} × {project.board_height_mm / MM_PER_INCH:g} inches**"
        f" · {project.board_width_mm:g} × {project.board_height_mm:g} mm"
        f" · {shape_label} bases with independently leaning tips"
    )
    stats = st.columns(4)
    stats[0].metric(
        "Pyramids",
        f"{metrics['piece_count']:,}",
        f"{metrics['row_count']} {row_layout} rows",
        delta_color="off",
    )
    stats[1].metric("Maximum relief", f"{metrics['max_height_mm']:.1f} mm")
    stats[2].metric("Maximum X offset", f"{metrics['max_abs_dx_mm']:.1f} mm")
    stats[3].metric("Maximum Y offset", f"{metrics['max_abs_dy_mm']:.1f} mm")
    design_tab, measurements_tab, net_tab, calibration_tab, sheets_tab, assembly_tab = st.tabs(
        [
            "Artwork",
            "Measurements & checks",
            "Cut & fold sample",
            "Physical calibration",
            "Cutting sheets",
            "Assembly map",
        ]
    )
    stored = st.session_state.get("collision_result")
    report = stored[1] if stored and stored[0] == project.geometry_hash() else None
    with design_tab:
        controls = st.columns([1, 1, 1])
        mode = controls[0].selectbox("Display", ["Pyramids", "Vectors"])
        view = controls[1].selectbox("Camera", ["Perspective", "Top", "Front", "Side"])
        colour = controls[2].selectbox("Surface", ["Solid colour", "Height", "Lean"])
        solid_colour = _colour_controls()
        lighting = _lighting_controls()
        st.selectbox(
            "Selected piece",
            st.session_state["selection_piece_ids"],
            key="artwork_piece_id",
            on_change=select_from_widget,
            args=(st.session_state, "artwork_piece_id"),
            help="Shared with Cut & fold sample and Assembly map. You can also click a pyramid in the preview.",
        )
        flagged = (
            {piece for issue in report.issues for piece in (issue.piece_a_id, issue.piece_b_id)}
            if report
            else set()
        )
        preview_figure = _preview_base(
            serialized, mode, view, colour, tuple(sorted(flagged)), solid_colour, lighting
        )
        preview_figure["data"].append(_piece_edges(selected_piece).to_plotly_json())
        artwork_preview(
            preview_figure,
            key="linked_artwork_preview",
            project_hash=project.geometry_hash(),
            on_pick=lambda payload: select_from_plot(st.session_state, payload),
        )
        st.caption(
            "Click a pyramid to select it · amber edges mark the selected piece · drag to orbit · scroll to zoom. Red pieces are flagged by the most recent geometry check."
        )
        if project.tip_trim_mm:
            st.caption(
                "Artwork dimensions and collision checks use the original point. The cutting net and calibration measurements include the physical trim."
            )
        st.markdown(f"#### Selected piece · {selected_id}")
        st.caption(
            f"Row {selected_piece.row + 1}, column {selected_piece.column + 1} · "
            f"Height {selected_piece.displacement[2]:.2f} mm · "
            f"X offset {selected_piece.displacement[0]:+.2f} mm · "
            f"Y offset {selected_piece.displacement[1]:+.2f} mm. "
            "The same piece is selected in Cut & fold sample and Assembly map."
        )
        st.button("Inspect selected net", on_click=_prepare_selected_net)
        if st.session_state.get("sample_key") == (project.geometry_hash(), selected_index):
            try:
                with st.spinner("Unfolding selected pyramid…"):
                    selected_net = _net(serialized, selected_index, NET_ALGORITHM_VERSION)
                solid_panel, net_panel = st.columns(2)
                with solid_panel:
                    st.markdown(f"**Folded pyramid · {selected_id}**")
                    artwork_preview(
                        piece_figure(selected_piece, lighting=lighting, solid_colour=solid_colour),
                        key="selected_piece_preview",
                    )
                with net_panel:
                    st.markdown(f"**Cutting net · {selected_id}**")
                    figure = net_figure(selected_net, draw_ids=project.draw_sample_ids)
                    figure.update_layout(height=480)
                    st.plotly_chart(figure, width="stretch", key="selected_net_preview")
                st.caption(
                    "Green = glue tabs · gold = inner supports · blue = score lines. Both views use millimetres; "
                    "each is fitted independently to its panel. Open Cut & fold sample for tab measurements and downloads."
                )
            except ValueError as error:
                st.error(f"{selected_id}: {error}")
    with measurements_tab:
        st.markdown("#### Geometry checks")
        st.write(
            "Check whole 3D pyramids, including tips reaching beyond their immediate neighbours."
        )
        if st.button("Check overlaps and clearance", type="primary"):
            with st.spinner("Checking convex solids…"):
                started = perf_counter()
                report = validate_artwork(artwork, project.clearance_mm)
                st.session_state["collision_result"] = (
                    project.geometry_hash(),
                    report,
                    perf_counter() - started,
                )
            st.rerun()
        if report is None:
            st.info("The current artwork has not been checked for collisions yet.")
        else:
            if not report.completed:
                st.error(
                    f"Check incomplete: {report.incomplete_reason} Reduce the piece count or extreme lean and check again."
                )
            if report.passed:
                st.success(
                    "No overlap or contact found. Requested ideal clearance is conservatively certified."
                )
            else:
                st.warning(
                    f"{report.overlap_count} overlapping pairs · {report.contact_count} contacts · "
                    f"{report.clearance_unconfirmed_count} clearances unconfirmed · {report.unresolved_count} unresolved cases"
                )
                st.dataframe([asdict(issue) for issue in report.issues[:500]], width="stretch")
                if len(report.issues) > 500:
                    st.caption("Showing the first 500 issues. Download the complete report below.")
            st.caption(
                f"{report.checked_pairs:,} candidate pairs checked. Clearance uses a conservative lower bound; unconfirmed clearance does not necessarily mean overlap. Material thickness and glue are not yet calibrated."
            )
            st.download_button(
                "Download check report",
                json.dumps(validation_payload(project, report), indent=2),
                "validation.json",
                "application/json",
            )
        overhang = {
            key: metrics[key]
            for key in metrics
            if key.startswith("overhang_") and metrics[key] > 1e-6
        }
        if overhang:
            message = "Tips extend beyond the board: " + ", ".join(
                f"{key.removeprefix('overhang_').removesuffix('_mm')} {value:.2f} mm"
                for key, value in overhang.items()
            )
            if project.allow_overhang:
                st.info(message + ". Overhang is enabled for this project.")
            else:
                st.warning(message + ". Resolve this before full-artwork fabrication.")
        st.markdown("#### Artwork measurements")
        st.json(metrics, expanded=False)
        records = piece_records(artwork)
        st.dataframe(records, width="stretch", height=360)
        st.download_button(
            "Download piece measurements", measurements_csv(artwork), "pieces.csv", "text/csv"
        )
    with net_tab:
        st.markdown("#### Make one pyramid first")
        if project.base_style == "jigsaw":
            st.write(
                "Jigsaw hexagon with four dry supports, a full repeated face, a standard-height brace (+0 mm) and a wide final tab."
            )
        else:
            st.write(
                f"A full {shape_label.lower()} base, {project.base_side_count} true-length side faces "
                f"and {project.base_side_count} glue tabs. This sample establishes stock, scoring and fold behaviour before batch production."
            )
        index = st.selectbox(
            "Piece to unfold",
            range(len(artwork.pyramids)),
            format_func=lambda i: artwork.pyramids[i].id,
            key="net_piece_index",
            on_change=select_from_widget,
            args=(st.session_state, "net_piece_index"),
        )
        selected = artwork.pyramids[index]
        st.caption(
            f"Height {selected.displacement[2]:.2f} mm · X offset {selected.displacement[0]:.2f} mm · Y offset {selected.displacement[1]:.2f} mm"
        )
        sample_key = (project.geometry_hash(), index)
        st.button("Generate fold sample", type="primary", on_click=_prepare_selected_net)
        if st.session_state.get("sample_key") == sample_key:
            try:
                with st.spinner("Unfolding faces and fitting glue tabs…"):
                    net = _net(serialized, index, NET_ALGORITHM_VERSION)
                tip_detail = st.toggle("Zoom in on tip", key="sample_tip_zoom")
                st.plotly_chart(
                    net_figure(net, draw_ids=project.draw_sample_ids, tip_detail=tip_detail),
                    width="stretch",
                )
                st.caption(tip_summary(net))
                st.caption(
                    f"Net bounds {net.metadata['width_mm']:.2f} × {net.metadata['height_mm']:.2f} mm · Green = glue tabs · Gold = dry supports · Blue = score lines"
                )
                st.caption(
                    f"{base_summary(net)} "
                    f"Shortest seam {net.metadata['apex_seam_length_mm']:.2f} mm."
                )
                with st.expander("Folded underside"):
                    st.plotly_chart(
                        folded_base_figure(net, draw_ids=project.draw_sample_ids), width="stretch"
                    )
                    st.caption(
                        "Green wraps form the mounting surface. Dashed gold outlines show the dry supports hidden behind the panel. The blue line is the hinge."
                    )
                st.markdown("**Fold with the scored side facing out**")
                st.write(folding_steps(net))
                if (
                    net.metadata["folded_tab_interference_verified"]
                    and net.metadata["folded_tab_interference_scope"]
                    == "ideal_final_face_placement"
                ):
                    st.caption("Folded tabs checked: no overlaps in their final positions.")
                    st.caption(
                        "Checked between tabs on the same receiving face, assuming zero sheet thickness. Sheet thickness, folding motion and glue access still need a physical test."
                    )
                else:
                    st.info("Folded-tab interference has not been verified for this net.")
                depths = glue_depths(net)
                tab_stats = st.columns(3)
                tab_stats[0].metric(
                    "Target tab depth", f"{net.metadata['requested_tab_width_mm']:.2f} mm"
                )
                tab_stats[1].metric(
                    "Actual tab depths", f"{min(depths.values()):.2f}–{max(depths.values()):.2f} mm"
                )
                tab_stats[2].metric(
                    "Minimum usable depth", f"{net.metadata['minimum_tab_width_mm']:.2f} mm"
                )
                st.dataframe(
                    [
                        {
                            "Seam": seam,
                            "Depth (mm)": round(depth, 2),
                            "Average depth (mm)": round(
                                net.metadata["tab_average_depths_mm"][seam], 2
                            ),
                            "Hinge length (mm)": round(
                                net.metadata["tab_hinge_lengths_mm"][seam], 2
                            ),
                            "Glue area (mm²)": round(net.metadata["tab_areas_mm2"][seam], 2),
                        }
                        for seam, depth in depths.items()
                    ],
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Depth is the greatest distance from the fold edge. Average depth is glue area divided by hinge length. These dimensions do not certify glue strength."
                )
                if net.metadata["reduced_tab_seams"]:
                    st.warning(
                        "Some tabs were reduced to fit the available space: "
                        + ", ".join(net.metadata["reduced_tab_seams"])
                        + ". Review their depths and glue areas before cutting."
                    )
                st.warning(
                    "Calibration sample: physical assembly is not yet verified. Sheet thickness, folding motion and glue access still need a physical test. Use Cutting sheets to validate and arrange the complete artwork."
                )
                st.markdown("**Cutting sheet**")
                st.caption(
                    "12 × 24 inch mat: maximum usable area 292.1 × 596.9 mm. Set a smaller area if your cardstock is smaller."
                )
                columns = st.columns(3)
                sw = columns[0].number_input(
                    "Usable sheet width (mm)", min_value=10.0, max_value=292.1, value=292.1
                )
                sh = columns[1].number_input(
                    "Usable sheet height (mm)", min_value=10.0, max_value=596.9, value=596.9
                )
                sm = columns[2].number_input(
                    "Extra sheet margin (mm)", min_value=0.0, max_value=50.0, value=3.0
                )
                svg = export_net_svg(net, sw, sh, sm, draw_ids=project.draw_sample_ids)
                st.download_button(
                    "Download calibration SVG",
                    svg,
                    f"{selected.id}.svg",
                    "image/svg+xml",
                    type="primary",
                )
                st.download_button(
                    "Download sample with instructions",
                    calibration_zip(artwork, net, sw, sh, sm),
                    f"{selected.id}_sample.zip",
                    "application/zip",
                )
                st.info(cricut_steps(project.draw_sample_ids))
            except ValueError as error:
                st.error(str(error))
    with calibration_tab:
        calibration_panel(artwork, _net)
    with sheets_tab:
        fabrication_panel(artwork)
    with assembly_tab:
        assembly_panel(artwork)
    st.divider()
    st.caption(
        f"Vector / Form 0.1 · Project {project.geometry_hash()} · Physical calibration pending"
    )


if __name__ == "__main__":
    main()

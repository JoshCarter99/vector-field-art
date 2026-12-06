"""Whole-artwork checking with a background worker and previewable sheets."""

from __future__ import annotations

import json

import streamlit as st
from shapely.geometry import Polygon

from vector_field_art.calibration import CalibrationBook
from vector_field_art.fabrication import FabricationJob, input_key
from vector_field_art.labels import LABEL_ALGORITHM_VERSION, LabelSettings
from vector_field_art.models import Artwork
from vector_field_art.packing import SheetSettings
from vector_field_art.sheet_export import (
    ASSEMBLY_EXPORT_VERSION,
    assembly_map_svg,
    export_cutting_zip,
    export_sheet_svg,
    prepare_labels,
    sheet_figure,
    sheet_metadata,
)


def fabrication_panel(artwork: Artwork) -> None:
    st.markdown("### Whole-artwork validation and cutting sheets")
    st.write(
        "Check the complete design, prepare every net and arrange the pieces on your cardstock. "
        "The full download is available only after all geometry, net and sheet checks pass."
    )
    columns = st.columns(2)
    width = columns[0].number_input(
        "Cutting sheet width (mm)",
        min_value=10.0,
        max_value=292.1,
        value=292.1,
        key="batch_sheet_width",
    )
    height = columns[1].number_input(
        "Cutting sheet height (mm)",
        min_value=10.0,
        max_value=596.9,
        value=596.9,
        key="batch_sheet_height",
    )
    columns = st.columns(2)
    margin = columns[0].number_input(
        "Cutting sheet edge margin (mm)",
        min_value=0.0,
        max_value=50.0,
        value=3.0,
        key="batch_sheet_margin",
    )
    spacing = columns[1].number_input(
        "Space between cut pieces (mm)",
        min_value=0.5,
        max_value=50.0,
        value=3.0,
        key="batch_sheet_spacing",
    )
    rotate = st.checkbox(
        "Allow quarter-turns to fit more pieces",
        value=True,
        key="batch_rotate",
        help="Turn off if your stock requires a fixed grain direction. Nets are never reflected or shrunk.",
    )
    st.caption(
        "Use the actual cardstock area, within the Maker 4 12 × 24 inch mat's 292.1 × 596.9 mm "
        "cut area. The extra margin and piece spacing are deducted when packing."
    )
    try:
        settings = SheetSettings(
            width_mm=width,
            height_mm=height,
            margin_mm=margin,
            spacing_mm=spacing,
            allow_rotate=rotate,
        )
    except ValueError as error:
        old = st.session_state.get("fabrication_job")
        if old is not None:
            old.cancel()
        st.error(str(error))
        return
    job = st.session_state.get("fabrication_job")
    polling = job is not None and job.snapshot()["running"]

    @st.fragment(run_every=1.0 if polling else None)
    def progress_and_results() -> None:
        _job_panel(artwork, settings, polling)

    progress_and_results()


def _job_panel(artwork: Artwork, settings: SheetSettings, polling: bool) -> None:
    job = st.session_state.get("fabrication_job")
    state = job.snapshot() if job is not None else None
    matches = job is not None and job.key == input_key(artwork, settings)
    if job is not None and not matches:
        job.cancel()
        st.info(
            "The design or sheet settings changed. Prepare a new cutting plan; old downloads are hidden."
        )
    running = state is not None and state["running"]
    if st.button("Validate artwork and prepare sheets", type="primary", disabled=bool(running)):
        new_job = FabricationJob(artwork, settings)
        if job is not None:
            new_job.reuse_checked_nets(job)
        st.session_state["fabrication_job"] = new_job
        st.session_state.pop("fabrication_package", None)
        new_job.start()
        st.rerun()
    st.caption(
        "This can take several minutes for a large artwork. Completed nets stay in this session "
        "if you cancel and resume. Keep the app open; work is not saved across a server restart."
    )
    if state is None or job is None:
        return
    if running:
        st.progress(
            state["checked_nets"] / max(1, state["total"]),
            text=f"{state['status']} · {state['checked_nets']:,}/{state['total']:,} nets · {state['current']}",
        )
        st.caption(f"Elapsed: {state['elapsed_seconds'] / 60:.1f} minutes.")
        if st.button("Cancel preparation"):
            job.cancel()
            st.info("Stopping after the current geometric operation. Completed nets are retained.")
        return
    if polling:
        st.rerun()  # Stop automatic polling once the worker has finished.
    if not matches:
        return
    if state["can_resume"] and st.button("Resume preparation"):
        job.start()
        st.rerun()
    if state["status"] == "Cancelled":
        st.info(f"Cancelled after checking {state['checked_nets']:,} nets. Resume to continue.")
    if state["error"]:
        st.error(f"Preparation stopped: {state['error']}")
    report = state["validation"]
    if report is None:
        return
    st.download_button(
        "Download whole-artwork check report",
        json.dumps(report, indent=2, allow_nan=False),
        "whole_artwork_validation.json",
        "application/json",
    )
    if not report["geometric_check_passed"]:
        st.error("The 3D design needs attention. Cutting sheets have not been released.")
        geometry = report["geometry"]
        if geometry and not geometry["completed"]:
            st.warning(geometry["incomplete_reason"])
        if geometry and geometry["issues"]:
            st.dataframe(geometry["issues"][:500], hide_index=True, width="stretch")
            st.caption(
                "The downloadable report includes all issues. Adjust the design and generate again."
            )
        if report["board_overhang_mm"] and not report["board_overhang_allowed"]:
            st.write({"Disallowed board overhang (mm)": report["board_overhang_mm"]})
        return
    if report["net_failures"]:
        st.error(
            f"{len(report['net_failures'])} pieces could not produce a verified net. No pieces were omitted."
        )
        st.dataframe(
            [{"Piece": key, "Issue": value} for key, value in report["net_failures"].items()],
            hide_index=True,
            width="stretch",
        )
        return
    if report["packing_errors"]:
        st.error("The cutting sheets could not be validated. No pieces were scaled down.")
        for error in report["packing_errors"]:
            st.text(error)
        return
    layout = state["layout"]
    if layout is None or not report["packing_check_passed"]:
        return
    area = sum(Polygon(p.net.outline).area for p in layout.placements)
    utilisation = 100 * area / (layout.sheet_count * settings.width_mm * settings.height_mm)
    stats = st.columns(3)
    stats[0].metric("Verified pieces", len(layout.placements))
    stats[1].metric("Cutting sheets", layout.sheet_count)
    stats[2].metric("Stock area used", f"{utilisation:.1f}%")
    st.success(
        "Every piece appears once. Geometry, nets and sheet spacing passed the software checks."
    )
    st.caption(
        "Stock use is net area divided by the selected cardstock area across all sheets, including margins."
    )
    st.info(
        "Physical calibration remains sample-specific. Test your stock and a small assembled patch "
        "before cutting a full batch. This plan does not certify material behaviour or assembly."
    )
    st.markdown("#### Piece labels")
    enabled = st.checkbox("Draw IDs and orientation marks on bases", value=True, key="batch_labels")
    label_columns = st.columns(2)
    label_height = label_columns[0].number_input(
        "Pen label height (mm)",
        min_value=2.0,
        max_value=6.0,
        value=2.5,
        step=0.5,
        disabled=not enabled,
        key="batch_label_height",
    )
    pen_width = label_columns[1].number_input(
        "Pen line width (mm)",
        min_value=0.1,
        max_value=2.0,
        value=0.4,
        step=0.1,
        disabled=not enabled,
        key="batch_pen_width",
    )
    try:
        label_settings = LabelSettings(
            enabled=enabled, height_mm=label_height, pen_width_mm=pen_width
        )
    except ValueError as error:
        st.error(str(error))
        return
    st.caption(
        "Two-line IDs and a corner chevron are drawn on the concealed base, with 2 mm edge clearance "
        "including the pen width. The chevron matches the marked corner on the Assembly map; it does "
        "not show the pyramid's lean. Labels are not automatically shrunk to fit."
    )
    label_key = (
        report["layout_fingerprint"],
        label_settings.model_dump_json(),
        LABEL_ALGORITHM_VERSION,
    )
    checked = st.session_state.get("fabrication_labels")
    if checked is None or checked[0] != label_key:
        try:
            checked = (label_key, prepare_labels(layout, label_settings), None)
        except ValueError as error:
            checked = (label_key, {}, str(error))
        st.session_state["fabrication_labels"] = checked
    if checked[2]:
        st.error(checked[2])
        st.info(
            "Choose a smaller readable label size or switch off pen labels and label by hand. Your verified nets are retained."
        )
        return
    labels = checked[1]
    if enabled:
        st.caption(
            f"{len(labels):,} base labels passed the pen-clearance check. Green lines in the preview are DRAW paths."
        )
    sheet = st.selectbox(
        "Cutting sheet to preview",
        range(layout.sheet_count),
        format_func=lambda i: f"Sheet {i + 1:03d} · {len(layout.for_sheet(i))} pieces",
    )
    st.plotly_chart(sheet_figure(layout, sheet, labels), width="stretch", key="batch_sheet_preview")
    metadata = sheet_metadata(layout, sheet, label_settings)
    st.caption(
        f"Expected imported drawing: {metadata['drawing_width_mm']:.3f} × "
        f"{metadata['drawing_height_mm']:.3f} mm. The sheet boundary is a guide. "
        + (
            "Green labels are pen paths included in the SVG."
            if enabled
            else "Text labels are reference-only; this SVG contains CUT and SCORE paths."
        )
    )
    st.download_button(
        "Download this cutting sheet",
        export_sheet_svg(layout, sheet, label_settings),
        f"mat_{sheet + 1:03d}.svg",
        "image/svg+xml",
    )
    st.download_button(
        "Download assembly overview",
        assembly_map_svg(artwork, layout),
        "assembly_map.svg",
        "image/svg+xml",
    )
    st.caption(
        "Open Assembly map to find a piece, view its board position or prepare full-size registration templates."
    )
    book_json = st.session_state.get("calibration_book_json")
    package_key = (
        job.key,
        report["layout_fingerprint"],
        book_json,
        label_key,
        ASSEMBLY_EXPORT_VERSION,
    )
    if st.button("Build whole-artwork download"):
        try:
            with st.spinner("Building sheets, guides and the assembly manifest…"):
                book = CalibrationBook.model_validate_json(book_json) if book_json else None
                data = export_cutting_zip(artwork, layout, report, book, label_settings)
            st.session_state["fabrication_package"] = (package_key, data)
        except ValueError as error:
            st.error(str(error))
    package = st.session_state.get("fabrication_package")
    if package is not None and package[0] == package_key:
        st.download_button(
            "Download whole-artwork cutting kit",
            package[1],
            "whole_artwork_cutting_kit.zip",
            "application/zip",
            type="primary",
        )
    st.write(
        "Import one **sheets/mat_…svg** at a time. Assign CUT to **Basic Cut**, SCORE to "
        "**Score**, and green DRAW to **Pen** when enabled, then **Attach** all operations. "
        "Check the listed dimensions. Establish the writing/scoring side on a trial; mirroring "
        "a complete cutting sheet also mirrors its text. Transfer the ID and corner mark to the "
        "concealed underside before closing the base if needed. Board templates stay front-facing and unmirrored."
    )

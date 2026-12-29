"""A guided, user-measured physical trial with portable evidence records."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from vector_field_art.calibration import (
    CalibrationBook,
    CalibrationRecord,
    CheckResult,
    MaterialProfile,
    Measurements,
    PhysicalChecks,
    SampleSnapshot,
    assess_record,
    make_sample,
    recommend_samples,
    record_matches,
)
from vector_field_art.calibration_reports import (
    calibration_report_html,
    guided_calibration_zip,
)
from vector_field_art.models import Artwork
from vector_field_art.reports import base_summary, cricut_steps, folding_steps, tip_summary
from vector_field_art.svg_export import export_net_svg
from vector_field_art.unfolding import NET_ALGORITHM_VERSION, Net
from vector_field_art.visualization import net_figure

STEPS = ("1 · Material", "2 · Cut sample", "3 · Record trial", "4 · Results")
CHECK_LABELS = {
    "cut_clean": "Cuts release cleanly without tearing",
    "scores_fold_clean": "Scores align and fold without cracking",
    "tabs_accessible": "Tabs fit, can be pressed and hold after glue cures",
    "base_flat": "Closed base rests flat after glue cures",
    "tip_and_seams": "Tip and seams fit without unintended gaps or forced distortion",
    "direction_correct": "Apex direction matches the design (including handedness)",
}
DIMENSION_LABELS = {
    "import_width_mm": "Imported drawing width (mm)",
    "import_height_mm": "Imported drawing height (mm)",
    "base_edge_mm": "Measured cut base edge (mm)",
    "height_mm": "Measured folded relief height (mm)",
    "dx_mm": "Measured tip X offset (mm, optional)",
    "dy_mm": "Measured tip Y offset (mm, optional)",
}
NetBuilder = Callable[[str, int, str], Net]


def _book() -> CalibrationBook:
    return CalibrationBook.model_validate_json(
        st.session_state.get(
            "calibration_book_json",
            CalibrationBook(
                material=MaterialProfile(
                    scoring_tool="Single scoring wheel (01)", score_side="Front"
                )
            ).model_dump_json(),
        )
    )


def _save_book(book: CalibrationBook) -> None:
    st.session_state["calibration_book_json"] = book.model_dump_json()


def _step(number: int) -> None:
    st.session_state["cal_step"] = STEPS[number]


def _saved_sample(artwork: Artwork) -> SampleSnapshot | None:
    value = st.session_state.get("calibration_sample")
    if value is None:
        return None
    sample = SampleSnapshot.model_validate(value)
    if (
        sample.project_hash != artwork.project.geometry_hash()
        or sample.net_algorithm_version != NET_ALGORITHM_VERSION
    ):
        return None
    return sample


def _storage(book: CalibrationBook) -> None:
    with st.expander("Save or load calibration log"):
        st.caption(
            "Save your measurements before closing the app. This log is separate from the "
            "artwork project; the sample kit also includes the matching project JSON."
        )
        st.download_button(
            "Download calibration log",
            book.model_dump_json(indent=2),
            "physical_calibration.json",
            "application/json",
            key="cal_save_log",
        )
        upload = st.file_uploader("Calibration log JSON", type=["json"], key="cal_upload")
        if st.button("Load calibration log", disabled=upload is None):
            if upload is not None:
                try:
                    if upload.size > 5_000_000:
                        raise ValueError("Calibration logs must be smaller than 5 MB.")
                    restored = CalibrationBook.model_validate_json(upload.getvalue())
                    _save_book(restored)
                    st.session_state.pop("calibration_sample", None)
                    st.session_state.pop("cal_edit_record_id", None)
                    st.session_state["cal_setup_version"] = (
                        st.session_state.get("cal_setup_version", 0) + 1
                    )
                    st.session_state["cal_trial_version"] = (
                        st.session_state.get("cal_trial_version", 0) + 1
                    )
                    st.rerun()
                except ValueError as error:
                    st.error(f"Could not load calibration log: {error}")


def _material(book: CalibrationBook) -> None:
    st.markdown("#### Record the material and machine setup")
    st.write(
        "Use the same stock, scoring tool and adhesive for the trial and the eventual artwork. "
        "Measure thickness with calipers; leave it blank until measured."
    )
    material = book.material
    version = st.session_state.get("cal_setup_version", 0)
    with st.form(f"cal_material_{version}"):
        name = st.text_input("Material / stock name", material.name, max_chars=100)
        thickness = st.number_input(
            "Measured stock thickness (mm)",
            min_value=0.001,
            max_value=20.0,
            value=material.thickness_mm,
            step=0.01,
            format="%.3f",
        )
        finish = st.text_input("Grain direction / coating / finish", material.grain_or_finish)
        tool = st.text_input("Scoring tool used", material.scoring_tool)
        blade = st.text_input("Blade used", material.blade)
        mat = st.text_input("Mat type / condition", material.mat)
        setting = st.text_input(
            "Design Space material setting / cut pressure / passes", material.material_setting
        )
        adhesive = st.text_input("Adhesive used", material.adhesive)
        side_options: list[Literal["Not set", "Front", "Back"]] = ["Not set", "Front", "Back"]
        side = st.selectbox(
            "Face to score",
            side_options,
            index=side_options.index(material.score_side),
            help="Front is the finished/visible face; Back is the concealed face.",
        )
        mirrored = st.checkbox(
            "I will mirror the whole design once in Design Space", material.mirrored
        )
        st.caption(
            "Exported SVGs are unmirrored. This records your manual setup; it does not mirror "
            "the file. Establish the scored side and fold direction on scrap first."
        )
        notes = st.text_area("Material and setup notes", material.notes, max_chars=4000)
        saved = st.form_submit_button("Save material setup", type="primary")
    if saved:
        try:
            updated = MaterialProfile(
                name=name,
                thickness_mm=thickness,
                grain_or_finish=finish,
                scoring_tool=tool,
                blade=blade,
                mat=mat,
                material_setting=setting,
                adhesive=adhesive,
                score_side=side,
                mirrored=mirrored,
                notes=notes,
            )
            _save_book(CalibrationBook(material=updated, records=book.records))
            if updated != material:
                st.session_state.pop("calibration_sample", None)
                st.session_state.pop("cal_edit_record_id", None)
            st.session_state["cal_requested_step"] = STEPS[1]
            st.rerun()
        except ValueError as error:
            st.error(str(error))
    st.button("Continue to cut sample", on_click=_step, args=(1,))


def _prepare(artwork: Artwork, book: CalibrationBook, build_net: NetBuilder) -> None:
    st.markdown("#### Choose a representative piece")
    st.write(
        "Start with the least leaning piece, then test the shortest, tallest and most leaning. "
        "One piece can cover several of these suggestions. A least-leaning piece may still lean."
    )
    recommendations = recommend_samples(artwork)
    reasons = {item.index: ", ".join(item.reasons) for item in recommendations}
    indices = list(reasons) + [i for i in range(len(artwork.pyramids)) if i not in reasons]
    previous = _saved_sample(artwork)
    default = next(
        (i for i in indices if previous and artwork.pyramids[i].id == previous.piece_id), indices[0]
    )
    index = st.selectbox(
        "Calibration piece",
        indices,
        index=indices.index(default),
        key="cal_piece",
        format_func=lambda i: artwork.pyramids[i].id + (f" · {reasons[i]}" if i in reasons else ""),
    )
    columns = st.columns(3)
    sw = columns[0].number_input(
        "Calibration sheet width (mm)",
        min_value=10.0,
        max_value=292.1,
        value=previous.sheet_width_mm if previous else 292.1,
        key="cal_sheet_w",
    )
    sh = columns[1].number_input(
        "Calibration sheet height (mm)",
        min_value=10.0,
        max_value=596.9,
        value=previous.sheet_height_mm if previous else 596.9,
        key="cal_sheet_h",
    )
    margin = columns[2].number_input(
        "Calibration sheet margin (mm)",
        min_value=0.0,
        max_value=50.0,
        value=previous.margin_mm if previous else 3.0,
        key="cal_sheet_margin",
    )
    st.caption(
        "Use the actual cardstock area within the 12 × 24 inch mat's 292.1 × 596.9 mm cut area. "
        "Nets may rotate to fit; they are never shrunk."
    )
    selected = artwork.pyramids[index]
    matches_selection = previous is not None and (
        previous.piece_id,
        previous.sheet_width_mm,
        previous.sheet_height_mm,
        previous.margin_mm,
    ) == (selected.id, sw, sh, margin)
    if not matches_selection:
        st.session_state.pop("calibration_sample", None)
    prepare = st.button("Prepare calibration sample", type="primary")
    if not prepare and not matches_selection:
        return
    try:
        with st.spinner("Preparing the exact net and measurement targets…"):
            net = build_net(artwork.project.model_dump_json(), index, NET_ALGORITHM_VERSION)
            sample = make_sample(artwork, net, sw, sh, margin)
        if previous != sample:
            st.session_state.pop("cal_edit_record_id", None)
            st.session_state["cal_trial_version"] = st.session_state.get("cal_trial_version", 0) + 1
        st.session_state["calibration_sample"] = sample.model_dump()
        st.plotly_chart(
            net_figure(net, draw_ids=artwork.project.draw_sample_ids),
            width="stretch",
            key="cal_net_preview",
        )
        st.info(
            f"Expected imported drawing: {sample.import_width_mm:.3f} × "
            f"{sample.import_height_mm:.3f} mm. Check these bounds in Design Space, "
            "not the SVG page size."
        )
        st.write(cricut_steps(artwork.project.draw_sample_ids))
        st.write(
            "Before folding, measure the base edge opposite the hinge between its corners. Keep the scored side outside."
        )
        st.caption(tip_summary(net))
        st.caption(base_summary(net))
        st.write(folding_steps(net))
        if book.material.mirrored or book.material.score_side == "Back":
            st.warning(
                "Your saved setup differs from the front-scored trial. Mirroring also reverses pen lettering. Check the tip direction and ID before repeating."
            )
        st.caption(
            f"Saved setup: {book.material.name} · scored face: {book.material.score_side} · "
            f"manual mirroring: {'Yes' if book.material.mirrored else 'No'}. "
            "SVG export remains unmirrored."
        )
        st.download_button(
            "Download guided sample SVG",
            export_net_svg(net, sw, sh, margin, draw_ids=artwork.project.draw_sample_ids),
            f"{selected.id}_calibration.svg",
            "image/svg+xml",
        )
        st.download_button(
            "Download guided calibration kit",
            guided_calibration_zip(artwork, net, book.material, sample),
            f"{selected.id}_guided_calibration.zip",
            "application/zip",
        )
        st.caption(
            "The kit includes the matching project, net, import guide and a printable measurement worksheet."
        )
        st.button("Continue to record trial", on_click=_step, args=(2,))
    except ValueError as error:
        st.session_state.pop("calibration_sample", None)
        st.error(str(error))


def _shape_preview(artwork: Artwork, sample: SampleSnapshot) -> None:
    piece = next(piece for piece in artwork.pyramids if piece.id == sample.piece_id)
    vertices = piece.vertices - piece.centre
    triangles = np.asarray(piece.triangles)
    trim = artwork.project.tip_trim_mm
    if trim:
        n = piece.base_side_count
        vertices = np.vstack((piece.base_vertices, piece.tip_rim(trim))) - piece.centre
        sides = []
        for i in range(n):
            j = (i + 1) % n
            sides.extend([(i, j, j + n), (i, j + n, i + n)])
        triangles = np.vstack((sides, triangles[n:]))
    figure = go.Figure(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color="#a6b6af",
            flatshading=True,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[0, sample.dx_mm],
            y=[0, sample.dy_mm],
            z=[0, sample.height_mm],
            mode="lines+markers",
            line={"color": "#365e57", "width": 5},
            text=["Base centre", "Rim measurement" if trim else "Apex"],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    figure.update_layout(
        height=380,
        showlegend=False,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        scene={
            "aspectmode": "data",
            "xaxis_title": "X · mm",
            "yaxis_title": "Y · mm",
            "zaxis_title": "Relief · mm",
        },
        uirevision=sample.net_fingerprint,
    )
    st.plotly_chart(figure, width="stretch", key="cal_folded_shape")
    st.caption(
        "Base centre is (0, 0). X runs right across the board, Y up the board, and relief "
        "out from it. Reorient the finished piece to the board before checking handedness. "
        "Optional signed offsets use these axes, not the rotated cutting-sheet axes."
    )


def _record(artwork: Artwork, book: CalibrationBook) -> None:
    sample = _saved_sample(artwork)
    if sample is None:
        st.info("Prepare a sample for the current design in step 2 before recording measurements.")
        st.button("Go to cut sample", on_click=_step, args=(1,))
        return
    editing = next(
        (r for r in book.records if r.id == st.session_state.get("cal_edit_record_id")), None
    )
    if editing is not None and not record_matches(editing, book.material, sample):
        st.info(
            "This trial belongs to a different setup or net. Prepare its original sample to revise it."
        )
        return
    st.markdown(f"#### Fold and measure {sample.piece_id}")
    st.write(
        "Dry-fit first: pre-crease the scored folds, bring the side triangles into a shell, "
        "and check every tab and access to the final seam before gluing. Close the side seam, "
        "then the base where access allows. Let the adhesive cure before checking flatness."
    )
    with st.expander("Expected folded shape and measurement directions"):
        _shape_preview(artwork, sample)
    st.caption(
        "Measure perpendicular to the base up to the highest point on the cut rim. "
        "Use the centre of the opening for X and Y offsets."
        if artwork.project.tip_trim_mm
        else "Measure relief height perpendicular to the base up to the apex. Leave anything unmeasured blank."
    )
    if editing:
        st.info("Revising a saved trial: its previous observations are loaded below.")
    material_key = hashlib.sha256(book.material.model_dump_json().encode()).hexdigest()[:12]
    suffix = editing.id if editing else str(st.session_state.get("cal_trial_version", 0))
    form_key = f"cal_trial_{sample.net_fingerprint}_{material_key}_{suffix}"
    measurements = editing.measurements if editing else Measurements()
    checks = editing.checks if editing else PhysicalChecks()
    with st.form(form_key):
        tolerance = st.number_input(
            "Measurement tolerance (± mm)",
            min_value=0.01,
            max_value=10.0,
            value=editing.tolerance_mm if editing else 0.5,
            step=0.1,
            help="Your acceptance threshold for this trial; the starting value is not a machine accuracy guarantee.",
        )
        values = {}
        for name, label in DIMENSION_LABELS.items():
            st.caption(f"Target: {getattr(sample, name):.3f} mm")
            values[name] = st.number_input(
                label,
                min_value=-10000.0 if name in ("dx_mm", "dy_mm") else 0.001,
                max_value=10000.0,
                value=getattr(measurements, name),
                step=0.1,
                format="%.3f",
                key=f"{form_key}_{name}",
            )
        st.write("Check the actual cut and assembled sample:")
        observations: dict[str, CheckResult] = {}
        options: list[CheckResult] = ["Not checked", "Pass", "Fail"]
        for name, label in CHECK_LABELS.items():
            observations[name] = st.selectbox(
                label, options, index=options.index(getattr(checks, name)), key=f"{form_key}_{name}"
            )
        notes = st.text_area(
            "Trial notes / changes to try",
            editing.notes if editing else "",
            max_chars=4000,
            help="Record glue access, cracks, tip quality, time taken or any change needed before another cut.",
        )
        save = st.form_submit_button("Save trial results", type="primary")
    if save:
        try:
            record = CalibrationRecord(
                **({"id": editing.id} if editing else {}),
                recorded_at=datetime.now(UTC),
                material=book.material,
                sample=sample,
                measurements=Measurements(**values),
                checks=PhysicalChecks(**observations),
                tolerance_mm=tolerance,
                notes=notes,
            )
            records = [r for r in book.records if r.id != record.id] + [record]
            _save_book(CalibrationBook(material=book.material, records=records))
            st.session_state.pop("cal_edit_record_id", None)
            st.session_state["cal_trial_version"] = st.session_state.get("cal_trial_version", 0) + 1
            st.session_state["cal_requested_step"] = STEPS[3]
            st.rerun()
        except ValueError as error:
            st.error(str(error))
    st.button("Continue to results", on_click=_step, args=(3,))


def _applicability(
    record: CalibrationRecord,
    book: CalibrationBook,
    artwork: Artwork,
    sample: SampleSnapshot | None,
) -> str:
    if record.material != book.material:
        return "Different material / setup"
    if record.sample.project_hash != artwork.project.geometry_hash():
        return "Different design"
    if record.sample.net_algorithm_version != NET_ALGORITHM_VERSION:
        return "Net algorithm changed; prepare again"
    if sample is not None and record_matches(record, book.material, sample):
        return "Matches prepared sample"
    return "Prepare this piece to compare the exact net"


def _results(artwork: Artwork, book: CalibrationBook) -> None:
    st.markdown("#### Physical trial history")
    st.write(
        "A sample pass records your measurements and observations for that exact piece and "
        "setup. It does not approve the whole artwork. Untested dimensions remain unmeasured."
    )
    if not book.records:
        st.info("No trials recorded yet. You can save an incomplete trial and finish it later.")
        return
    sample = _saved_sample(artwork)
    st.dataframe(
        [
            {
                "Piece": r.sample.piece_id,
                "Material": r.material.name,
                "Recorded (UTC)": r.recorded_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M"),
                "Result": assess_record(r).status,
                "Applies to": _applicability(r, book, artwork, sample),
            }
            for r in reversed(book.records)
        ],
        hide_index=True,
        width="stretch",
    )
    lookup = {r.id: r for r in book.records}
    record_id = st.selectbox(
        "Trial to review",
        list(reversed(lookup)),
        format_func=lambda key: (
            f"{lookup[key].sample.piece_id} · {lookup[key].recorded_at:%Y-%m-%d %H:%M:%S} · {assess_record(lookup[key]).status}"
        ),
    )
    record = lookup[record_id]
    assessment = assess_record(record)
    if assessment.status == "Sample passed":
        st.success("Sample passed the recorded checks and measurement tolerance.")
    elif assessment.status == "Needs attention":
        st.warning("This trial needs attention before another sample is cut.")
    else:
        st.info("This trial is incomplete.")
    for issue in assessment.issues:
        st.write(f"• {issue}")
    st.caption(_applicability(record, book, artwork, sample))
    st.dataframe(
        [
            {
                "Dimension": label,
                "Target (mm)": getattr(record.sample, name),
                "Measured (mm)": getattr(record.measurements, name),
                "Difference (mm)": (
                    getattr(record.measurements, name) - getattr(record.sample, name)
                )
                if getattr(record.measurements, name) is not None
                else None,
            }
            for name, label in DIMENSION_LABELS.items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(f"Recorded tolerance: ±{record.tolerance_mm:g} mm. Blank offsets were not measured.")
    if record.notes:
        st.text(record.notes)
    can_edit = sample is not None and record_matches(record, book.material, sample)
    if st.button("Continue this saved trial", disabled=not can_edit):
        st.session_state["cal_edit_record_id"] = record.id
        st.session_state["cal_requested_step"] = STEPS[2]
        st.rerun()
    if st.button("Start another trial", disabled=sample is None):
        st.session_state.pop("cal_edit_record_id", None)
        st.session_state["cal_trial_version"] = st.session_state.get("cal_trial_version", 0) + 1
        st.session_state["cal_requested_step"] = STEPS[2]
        st.rerun()
    st.download_button(
        "Download physical calibration report",
        calibration_report_html(book),
        "physical_calibration_report.html",
        "text/html",
    )
    st.info(
        "Next: repeat the suggested sample extremes, then dry-fit a small patch with varied "
        "directions to check neighbour clearance, board alignment and assembly order. "
        "Whole-artwork packing and production approval are still separate steps."
    )


def calibration_panel(artwork: Artwork, build_net: NetBuilder) -> None:
    st.markdown("### Guided physical calibration")
    st.caption(
        "Prepare → cut → fold → measure. Record real observations; the app cannot perform the physical test."
    )
    book = _book()
    _storage(book)
    if "cal_requested_step" in st.session_state:
        st.session_state["cal_step"] = st.session_state.pop("cal_requested_step")
    step = st.radio("Calibration step", STEPS, horizontal=True, key="cal_step")
    if step == STEPS[0]:
        _material(book)
    elif step == STEPS[1]:
        _prepare(artwork, book, build_net)
    elif step == STEPS[2]:
        _record(artwork, book)
    else:
        _results(artwork, book)

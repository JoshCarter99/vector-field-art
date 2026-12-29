"""Repeatable command-line access to the local design pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .collision import validate_artwork
from .fabrication import FabricationJob
from .geometry import build_artwork
from .labels import LabelSettings
from .models import MM_PER_INCH, Project
from .packing import SheetSettings
from .reports import calibration_zip, validation_payload
from .sheet_export import export_cutting_zip
from .svg_export import export_net_svg
from .unfolding import unfold_pyramid
from .visualization import artwork_figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Design hexagonal or square pyramid art in physical units."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser(
        "new", help="Save an editable project; defaults to 35 × 50 inches."
    )
    example.add_argument("--width", type=float, default=35.0)
    example.add_argument("--height", type=float, default=50.0)
    example.add_argument("--units", choices=["inches", "mm"], default="inches")
    example.add_argument("--columns", type=int, default=21)
    example.add_argument("--base-shape", choices=["hexagon", "square"], default="hexagon")
    example.add_argument("--output", type=Path, default=Path("artwork.json"))
    for name, help_text in [
        ("inspect", "Report dimensions and counts."),
        ("preview", "Save an interactive HTML preview."),
        ("check", "Check ideal 3D intersection and conservative clearance."),
        ("net", "Export a single-piece calibration SVG or ZIP."),
        ("sheets", "Validate all pieces and export a whole-artwork cutting ZIP."),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("project", type=Path)
        if name in ("preview", "check", "net", "sheets"):
            command.add_argument("--output", type=Path, required=True)
        if name in ("net", "sheets"):
            command.add_argument("--sheet-width", type=float, default=292.1)
            command.add_argument("--sheet-height", type=float, default=596.9)
            command.add_argument("--sheet-margin", type=float, default=3.0)
        if name == "net":
            command.add_argument("--piece", help="Piece ID; defaults to the first piece.")
        if name == "sheets":
            command.add_argument("--spacing", type=float, default=3.0)
            command.add_argument("--no-rotate", action="store_true")
            command.add_argument(
                "--labels",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Add verified pen IDs and orientation marks to concealed bases.",
            )
            command.add_argument("--label-height", type=float, default=2.5)
            command.add_argument("--pen-width", type=float, default=0.4)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "new":
            factor = MM_PER_INCH if arguments.units == "inches" else 1.0
            project = Project(
                board_width_mm=arguments.width * factor,
                board_height_mm=arguments.height * factor,
                display_units=arguments.units,
                columns=arguments.columns,
                base_shape=arguments.base_shape,
            )
            build_artwork(project)  # reject an impossible layout before saving it
            _write(arguments.output, project.model_dump_json(indent=2))
            print(f"Saved {arguments.output}")
            return 0
        project = Project.model_validate_json(arguments.project.read_text(encoding="utf-8"))
        artwork = build_artwork(project)
        if arguments.command == "inspect":
            print(json.dumps(artwork.metrics, indent=2))
        elif arguments.command == "preview":
            _write(arguments.output, artwork_figure(artwork).to_html(include_plotlyjs=True))
            print(f"Saved {arguments.output}")
        elif arguments.command == "check":
            report = validate_artwork(artwork, project.clearance_mm)
            payload = validation_payload(project, report)
            overhang = {
                key: value
                for key, value in artwork.metrics.items()
                if key.startswith("overhang_") and value > 1e-6
            }
            payload["board_overhang_mm"] = overhang
            payload["board_overhang_allowed"] = project.allow_overhang
            _write(arguments.output, json.dumps(payload, indent=2))
            print(
                f"Checked {report.checked_pairs} candidate pairs; {len(report.issues)} issues. "
                "Physical material calibration is pending."
            )
            return 0 if report.passed and (not overhang or project.allow_overhang) else 1
        elif arguments.command == "sheets":
            if arguments.output.suffix.lower() != ".zip":
                raise ValueError("Choose a .zip output for the whole-artwork cutting kit.")
            settings = SheetSettings(
                width_mm=arguments.sheet_width,
                height_mm=arguments.sheet_height,
                margin_mm=arguments.sheet_margin,
                spacing_mm=arguments.spacing,
                allow_rotate=not arguments.no_rotate,
            )
            print(
                f"Checking {len(artwork.pyramids)} pieces; this can take several minutes.",
                flush=True,
            )
            state = FabricationJob(artwork, settings).run()
            if state["error"]:
                raise ValueError(state["error"])
            report = state["validation"]
            report_path = arguments.output.with_suffix(".validation.json")
            _write(report_path, json.dumps(report, indent=2, allow_nan=False))
            if state["layout"] is None:
                print(f"{state['status']}. No new cutting kit written; see {report_path}.")
                return 1
            data = export_cutting_zip(
                artwork,
                state["layout"],
                report,
                label_settings=LabelSettings(
                    enabled=arguments.labels,
                    height_mm=arguments.label_height,
                    pen_width_mm=arguments.pen_width,
                ),
            )
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_bytes(data)
            print(
                f"Saved {state['layout'].sheet_count} cutting sheets to {arguments.output}; physical trials remain separate."
            )
        elif arguments.command == "net":
            if arguments.sheet_width > 292.1 or arguments.sheet_height > 596.9:
                raise ValueError("Maker 4 usable sheet area cannot exceed 292.1 × 596.9 mm.")
            piece = (
                next((p for p in artwork.pyramids if p.id == arguments.piece), None)
                if arguments.piece
                else artwork.pyramids[0]
            )
            if piece is None:
                raise ValueError(f"Unknown piece ID: {arguments.piece}")
            net = unfold_pyramid(
                piece,
                None if project.tab_sizing == "auto" else project.tab_width_mm,
                min_tab_width_mm=project.min_tab_width_mm,
                tab_edge_clearance_mm=project.tab_edge_clearance_mm,
                tip_setback_mm=project.tip_setback_mm,
                score_setback_mm=project.score_setback_mm,
                tip_trim_mm=project.tip_trim_mm,
                base_style=project.base_style,
                base_inset_mm=project.base_inset_mm,
            )
            if arguments.output.suffix.lower() == ".zip":
                data = calibration_zip(
                    artwork,
                    net,
                    arguments.sheet_width,
                    arguments.sheet_height,
                    arguments.sheet_margin,
                )
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_bytes(data)
            elif arguments.output.suffix.lower() == ".svg":
                _write(
                    arguments.output,
                    export_net_svg(
                        net,
                        arguments.sheet_width,
                        arguments.sheet_height,
                        arguments.sheet_margin,
                        draw_ids=project.draw_sample_ids,
                    ),
                )
            else:
                raise ValueError("Choose a .svg or .zip output for the calibration net.")
            print(
                f"Saved calibration sample {piece.id} to {arguments.output}; physical assembly is unverified."
            )
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

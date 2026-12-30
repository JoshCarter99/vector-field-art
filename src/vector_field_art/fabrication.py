"""Resumable whole-artwork checks and cutting layouts, without UI dependencies."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from itertools import combinations
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import unary_union

from . import jigsaw
from .collision import CollisionReport, validate_artwork
from .models import Artwork, Project, Pyramid
from .packing import SheetLayout, SheetSettings, layout_fingerprint, pack_nets, validate_layout
from .unfolding import NET_ALGORITHM_VERSION, Net, unfold_pyramid

FABRICATION_VERSION = "1-whole-artwork"


def settings_hash(settings: SheetSettings) -> str:
    return hashlib.sha256(settings.model_dump_json().encode()).hexdigest()[:16]


def input_key(artwork: Artwork, settings: SheetSettings) -> tuple[str, str, str, str]:
    return (
        artwork.project.geometry_hash(),
        settings_hash(settings),
        NET_ALGORITHM_VERSION,
        FABRICATION_VERSION,
    )


def validate_net_geometry(piece: Pyramid, net: Net, project: Project) -> list[str]:
    """Verify source lengths and reconstruct folded tabs in receiving-face frames."""
    errors: list[str] = []
    n = piece.base_side_count
    if net.metadata.get("piece_id") != piece.id:
        return ["The net belongs to a different piece."]
    expected = {"base", *(f"side_{i}" for i in range(n))}
    seam_id = net.metadata.get("apex_seam_vertex")
    hinge_id = net.metadata.get("base_hinge_side")
    if (
        not isinstance(seam_id, int)
        or not isinstance(hinge_id, int)
        or seam_id not in range(n)
        or hinge_id not in range(n)
    ):
        return ["Invalid seam or base hinge."]
    trim = project.tip_trim_mm
    tab_start = max(trim, project.tip_setback_mm)
    score_start = max(trim, project.score_setback_mm)
    seam_start = max(tab_start, score_start)
    tip_settings = {
        "tip_setback_mm": project.tip_setback_mm,
        "score_setback_mm": project.score_setback_mm,
        "tip_trim_mm": trim,
        "tab_start_mm": tab_start,
        "fan_score_start_mm": score_start,
        "seam_score_start_mm": seam_start,
    }
    if any(net.metadata.get(key) != value for key, value in tip_settings.items()):
        errors.append("Tip setbacks or trim differ from the current project.")
    braced = project.base_style == "jigsaw"
    mounting = project.base_style in ("mounting", "jigsaw")
    brace_keys = {f"apex_{seam_id}", "partition", "brace_foot"} if braced else {f"apex_{seam_id}"}
    if (
        net.metadata.get("base_style") != project.base_style
        or net.metadata.get("base_inset_mm") != project.base_inset_mm
    ):
        errors.append("Base closure differs from the current project.")
    lengths = np.linalg.norm(piece.base_vertices - piece.apex, axis=1)
    if lengths[seam_id] > lengths.min() + 1e-6:
        errors.append("The lateral seam must be on the shortest edge.")
    anchor = (hinge_id + n // 2) % n
    supports = {"support_left", "support_right"} if net.metadata.get("split_anchor") else set()
    tab_sides = {f"base_{i}": i for i in range(n) if i != hinge_id}
    tab_sides.update({key: anchor for key in supports})
    if net.metadata.get("side_supports"):
        tab_sides["support_near_left"] = (hinge_id - 1) % n
        tab_sides["support_near_right"] = (hinge_id + 1) % n
        supports.update({"support_near_left", "support_near_right"})
    if (
        set(net.faces) != expected
        or set(net.tabs) != {*tab_sides, *brace_keys}
        or len(net.score_segments) != n + len(net.tabs)
    ):
        return ["The net is missing a face, tab or fold, or contains duplicates."]
    try:
        indices = net.metadata["face_vertex_indices"]
        for name in expected:
            ids = indices[name]
            required = (
                set(range(n)) if name == "base" else {int(name[5:]), (int(name[5:]) + 1) % n, n}
            )
            face = np.asarray(net.faces[name])
            if set(ids) != required or len(ids) != len(required) or face.shape != (len(ids), 2):
                return [f"{name}: source face identity is incorrect."]
            source = piece.vertices[ids]
            distances2 = np.linalg.norm(face[:, None] - face[None, :], axis=2)
            distances3 = np.linalg.norm(source[:, None] - source[None, :], axis=2)
            if not np.allclose(distances2, distances3, atol=1e-6, rtol=0):
                errors.append(f"{name}: unfolded lengths differ from the source pyramid.")
        if errors:
            return errors
        if trim:
            boundary = Polygon(net.outline).boundary.buffer(1e-6)
            for name, face in net.faces.items():
                if name == "base":
                    continue
                apex = face[indices[name].index(n)]
                rays = np.delete(face, indices[name].index(n), axis=0) - apex
                rim = apex + trim * rays / np.linalg.norm(rays, axis=1)[:, None]
                if not boundary.covers(LineString(rim)):
                    return [f"{name}: missing physical tip cut."]
        panel = net.material_faces["base"]
        if project.base_inset_mm:
            border = Polygon(net.outline).boundary.buffer(1e-6)
            for i in range(n):
                if i != hinge_id and not border.covers(LineString([panel[i], panel[(i + 1) % n]])):
                    return ["Base panel inset differs from the cut."]
        hinges = []
        for first, second in combinations(sorted(expected), 2):
            shared = set(indices[first]) & set(indices[second])
            if len(shared) != 2:
                continue
            shared_ids = sorted(shared)
            a = np.array([net.faces[first][indices[first].index(i)] for i in shared_ids])
            b = np.array([net.faces[second][indices[second].index(i)] for i in shared_ids])
            if np.allclose(a, b, atol=1e-6, rtol=0):
                if shared_ids[1] == n:
                    a[1] += (a[0] - a[1]) * (score_start / lengths[shared_ids[0]])
                else:
                    a = panel[shared_ids]
                hinges.append(LineString(a))
        folded: dict[str, list[Polygon]] = {}
        if braced:
            if (
                n != 6
                or hinge_id != (seam_id + 2) % 6
                or len(supports) != 4
                or net.metadata.get("brace_extension_mm") != 0
            ):
                return ["Invalid jigsaw base or brace configuration."]
            parts = jigsaw.brace_parts(
                piece.vertices,
                seam_id,
                tab_start,
                project.min_tab_width_mm,
                max(5.0, project.min_tab_width_mm)
                if project.tab_sizing == "auto"
                else project.tab_width_mm,
                project.tab_edge_clearance_mm,
            )
            if parts is None or any(
                not np.allclose(net.tabs[key], points, atol=1e-6, rtol=0)
                for key, points in parts.items()
            ):
                return [
                    "Repeated face, diagonal brace or reverse fold differs from the source geometry."
                ]
            hinges.extend(
                [
                    LineString([[seam_start, 0], parts[f"apex_{seam_id}"][1]]),
                    LineString(parts["partition"][:2]),
                    LineString(parts["brace_foot"][[0, -1]]),
                ]
            )
        roots: dict[int, list[tuple[float, float]]] = {i: [] for i in set(tab_sides.values())}
        base_frame = np.empty((0, 2))
        for seam, tab in net.tabs.items():
            if braced and seam in brace_keys:
                continue
            host = net.metadata["tab_hosts"][seam]
            receiver = net.metadata["tab_receivers"][seam]
            if seam in tab_sides:
                if receiver != "base" or host != f"side_{tab_sides[seam]}":
                    return [f"{seam}: base tabs must wrap from their side onto the base."]
            elif {host, receiver} != {f"side_{seam_id}", f"side_{(seam_id - 1) % n}"}:
                return [f"{seam}: wrong host or receiver for the shortest seam."]
            host_ids, receiver_ids = indices[host], indices[receiver]
            shared = set(host_ids) & set(receiver_ids)
            if host == receiver or len(shared) != 2:
                return [f"{seam}: invalid receiving face."]
            edge = next(
                i
                for i in range(len(host_ids))
                if {host_ids[i], host_ids[(i + 1) % len(host_ids)]} == shared
            )
            start_id, end_id = host_ids[edge], host_ids[(edge + 1) % len(host_ids)]
            start = net.faces[host][edge]
            along2 = net.faces[host][(edge + 1) % len(host_ids)] - start
            along2 /= np.linalg.norm(along2)
            outward = np.array([-along2[1], along2[0]])
            if np.dot(net.faces[host].mean(axis=0) - start, outward) > 0:
                outward *= -1
            local = np.column_stack(((tab - start) @ along2, (tab - start) @ outward))
            if braced:
                length_scale = (
                    np.linalg.norm(net.faces[host][(edge + 1) % len(host_ids)] - start)
                    / jigsaw.SIDE
                )
                template = jigsaw.pattern(hinge_id)[seam][1]
                if not np.allclose(local, template * length_scale, atol=1e-6, rtol=0):
                    errors.append(f"{seam}: jigsaw contour differs from its mating pattern.")
            if np.min(local[:, 1]) < -1e-6:
                errors.append(f"{seam}: tab extends into its host face.")
            along3 = piece.vertices[end_id] - piece.vertices[start_id]
            along3 /= np.linalg.norm(along3)
            third = next(index for index in receiver_ids if index not in shared)
            inward = piece.vertices[third] - piece.vertices[start_id]
            inward -= np.dot(inward, along3) * along3
            inward /= np.linalg.norm(inward)
            folded3 = (
                piece.vertices[start_id]
                + np.outer(local[:, 0], along3)
                + np.outer(local[:, 1], inward)
            )
            source = piece.vertices[receiver_ids]
            rx = source[1] - source[0]
            rx /= np.linalg.norm(rx)
            ry = source[2] - source[0]
            ry -= np.dot(ry, rx) * rx
            ry /= np.linalg.norm(ry)
            face_points = np.column_stack(((source - source[0]) @ rx, (source - source[0]) @ ry))
            polygon = Polygon(
                np.column_stack(((folded3 - source[0]) @ rx, (folded3 - source[0]) @ ry))
            )
            if not polygon.is_valid or not Polygon(face_points).buffer(1e-6).covers(polygon):
                errors.append(f"{seam}: folded tab does not fit its receiving face.")
            body: Polygon | LineString = polygon
            lateral = seam not in tab_sides
            if lateral:
                if trim:
                    apex = face_points[receiver_ids.index(n)]
                    base = np.delete(face_points, receiver_ids.index(n), axis=0)
                    rays = base - apex
                    rim = apex + trim * rays / np.linalg.norm(rays, axis=1)[:, None]
                    remaining = Polygon([rim[0], *base, rim[1]])
                    if not remaining.buffer(1e-6).covers(polygon):
                        errors.append(f"{seam}: folded tab protrudes through the trimmed tip.")
                # Exclude the taper endpoints when checking seam body clearance.
                # Its distance from the apex is measured along the host edge.
                target = (
                    net.faces[host][host_ids.index(n)]
                    + (along2 if start_id == n else -along2) * tab_start
                )
                is_tip = np.linalg.norm(tab - target, axis=1) < 1e-6
                if is_tip.sum() != 1 or len(tab) < 4:
                    return [f"{seam}: incorrect tip tab setback."]
                if mounting:
                    at_corner = (
                        np.linalg.norm(tab - net.faces[host][host_ids.index(seam_id)], axis=1)
                        < 1e-6
                    )
                    if at_corner.sum() != 1:
                        return [f"{seam}: seam does not reach the base vertex."]
                    is_tip |= at_corner
                interior = np.asarray(polygon.exterior.coords)[:-1][~is_tip]
                body = Polygon(interior) if len(interior) > 2 else LineString(interior)
            else:
                base_frame = face_points
            for i, vertex in enumerate(receiver_ids):
                j = (i + 1) % len(receiver_ids)
                if mounting and not lateral:
                    continue
                if {vertex, receiver_ids[j]} != shared:
                    if (body if mounting or n in (vertex, receiver_ids[j]) else polygon).distance(
                        LineString([face_points[i], face_points[j]])
                    ) < project.tab_edge_clearance_mm - 1e-6:
                        errors.append(f"{seam}: receiving-edge clearance is too small.")
                        break
            folded.setdefault(receiver, []).append(polygon)
            # A useful rectangular glue patch must touch the hinge and reach
            # the configured depth, rather than just reaching it at one point.
            minimum = 2.0 if seam in supports else project.min_tab_width_mm
            required_length = 2.0 if seam in supports else 2 * minimum
            patch = Polygon(local).buffer(1e-7)
            if not lateral and mounting:
                minimum += project.base_inset_mm
            reach = float(np.max(np.abs(local[:, 0]))) + 10 * minimum
            bottom = patch.intersection(LineString([(-reach, 0), (reach, 0)]))
            top = patch.intersection(LineString([(-reach, minimum), (reach, minimum)]))
            if bottom.is_empty or top.is_empty:
                errors.append(f"{seam}: no usable glue patch against the fold.")
            else:
                on_fold = local[np.abs(local[:, 1]) < 1e-6, 0]
                if len(on_fold) < 2:
                    return [f"{seam}: missing tab hinge."]
                low, high = on_fold.min(), on_fold.max()
                if not lateral:
                    roots[tab_sides[seam]].append((low, high))
                if start_id == n:
                    low = seam_start
                elif end_id == n:
                    high = lengths[seam_id] - seam_start
                hinges.append(LineString([start + along2 * low, start + along2 * high]))
                left, right = (
                    max(bottom.bounds[0], top.bounds[0]),
                    min(bottom.bounds[2], top.bounds[2]),
                )
                rectangle = Polygon([(left, 0), (right, 0), (right, minimum), (left, minimum)])
                if right - left < required_length - 1e-6 or not Polygon(local).buffer(1e-6).covers(
                    rectangle
                ):
                    errors.append(f"{seam}: usable glue patch is below the requested minimum.")
        if mounting:
            for side, ranges in roots.items():
                edge_length = np.linalg.norm(
                    piece.base_vertices[side] - piece.base_vertices[(side + 1) % n]
                )
                intervals = sorted(ranges)
                if (
                    not intervals
                    or abs(intervals[0][0]) > 1e-6
                    or abs(intervals[-1][1] - edge_length) > 1e-6
                    or any(
                        abs(b[0] - a[1] - 0.6 * (edge_length / jigsaw.SIDE if braced else 1)) > 1e-6
                        for a, b in zip(intervals, intervals[1:])
                    )
                ):
                    errors.append(
                        f"Base edge {side} has a gap at a vertex or an invalid support slot."
                    )
        for receiver, polygons in folded.items():
            for a, b in combinations(polygons, 2):
                if a.distance(b) > 1e-6:
                    continue
                if mounting and receiver == "base":
                    # Only deliberate contact at a common outer vertex is allowed.
                    contact = a.intersection(b, grid_size=1e-8)
                    if (
                        contact.length <= 1e-6
                        and contact.difference(MultiPoint(base_frame).buffer(1e-6)).is_empty
                    ):
                        continue
                errors.append(f"Folded tabs interfere on {receiver}.")
                break
        expected_scores = unary_union(hinges)
        actual_scores = [LineString(segment) for segment in net.score_segments]
        joined_scores = unary_union(actual_scores)
        if (
            len(hinges) != n + len(net.tabs)
            or not expected_scores.buffer(1e-6).covers(joined_scores)
            or not joined_scores.buffer(1e-6).covers(expected_scores)
            or abs(sum(s.length for s in actual_scores) - expected_scores.length) > 1e-4
        ):
            errors.append("Score paths must cover the intended part of each hinge exactly once.")
    except (KeyError, IndexError, ValueError, StopIteration, FloatingPointError) as error:
        errors.append(f"The net could not be verified: {error}")
    return errors


class FabricationJob:
    """One design/settings run; cancellation retains completed nets in memory.

    The worker never accesses Streamlit. State copies are read under a lock;
    only one worker may run this job at a time. Stop is observed between nets
    and stages, so an individual geometric operation can finish first.
    """

    def __init__(self, artwork: Artwork, settings: SheetSettings):
        self.artwork = artwork
        self.settings = settings
        self.key = input_key(artwork, settings)
        self._lock = Lock()
        self._cancel = Event()
        self._thread: Thread | None = None
        self._running = False
        self._status = "Ready"
        self._current = ""
        self._elapsed = 0.0
        self._started = 0.0
        self._nets: dict[str, Net] = {}
        self._failures: dict[str, str] = {}
        self._geometry: CollisionReport | None = None
        self._layout: SheetLayout | None = None
        self._validation: dict | None = None
        self._error: str | None = None

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "status": self._status,
                "current": self._current,
                "checked_nets": len(self._nets) + len(self._failures),
                "valid_nets": len(self._nets),
                "total": len(self.artwork.pyramids),
                "failures": dict(self._failures),
                "elapsed_seconds": self._elapsed
                + (perf_counter() - self._started if self._running else 0),
                "layout": self._layout,
                "validation": self._validation,
                "error": self._error,
                "can_resume": not self._running and self._status in ("Cancelled", "Error"),
            }

    def cancel(self) -> None:
        self._cancel.set()

    def reuse_checked_nets(self, previous: FabricationJob) -> None:
        """Reuse completed geometric work when only sheet settings changed."""
        if (self.key[0], self.key[2:]) != (previous.key[0], previous.key[2:]):
            return
        with previous._lock:
            if previous._running:
                return
            self._geometry = previous._geometry
            self._nets = dict(previous._nets)
            self._failures = dict(previous._failures)

    def start(self) -> None:
        self._begin()
        self._thread = Thread(target=self._work, daemon=True, name="artwork-fabrication")
        self._thread.start()

    def run(self) -> dict:
        """Synchronous entry point used by the CLI and tests."""
        self._begin()
        self._work()
        return self.snapshot()

    def _begin(self) -> None:
        with self._lock:
            if self._running:
                raise ValueError("This cutting plan is already being prepared.")
            self._cancel.clear()
            self._running = True
            self._started = perf_counter()
            self._error = None
            self._layout = None
            self._validation = None

    def _stage(self, status: str, current: str = "") -> None:
        with self._lock:
            self._status, self._current = status, current

    def _cancelled(self) -> bool:
        if not self._cancel.is_set():
            return False
        self._stage("Cancelled")
        return True

    def _report(self, *, completed: bool, packing_errors: list[str] | None = None) -> dict:
        project = self.artwork.project
        overhang = {
            k: v for k, v in self.artwork.metrics.items() if k.startswith("overhang_") and v > 1e-6
        }
        geometry_pass = (
            self._geometry is not None
            and self._geometry.passed
            and (not overhang or project.allow_overhang)
        )
        return {
            "project_hash": project.geometry_hash(),
            "settings": self.settings.model_dump(),
            "settings_hash": settings_hash(self.settings),
            "fabrication_version": FABRICATION_VERSION,
            "net_algorithm_version": NET_ALGORITHM_VERSION,
            "completed": completed,
            "geometric_check_passed": geometry_pass,
            "geometry": asdict(self._geometry) if self._geometry else None,
            "geometry_method": "3D convex SAT; conservative projection lower bound for clearance",
            "requested_ideal_clearance_mm": project.clearance_mm,
            "board_overhang_mm": overhang,
            "board_overhang_allowed": project.allow_overhang,
            "expected_piece_count": len(self.artwork.pyramids),
            "valid_net_count": len(self._nets),
            "net_failures": dict(self._failures),
            "net_check_passed": len(self._nets) == len(self.artwork.pyramids)
            and not self._failures,
            "packing_check_passed": self._layout is not None and not packing_errors,
            "packing_errors": packing_errors or [],
            "layout_fingerprint": layout_fingerprint(self._layout) if self._layout else None,
            "sheet_count": self._layout.sheet_count if self._layout else 0,
            "physical_material_validated": False,
            "production_ready": False,
            "scope": "Ideal solids, true-length nets, tab fit and final tab interference, sheet containment and cut spacing. Physical material behaviour and assembly require trials.",
        }

    def _work(self) -> None:
        try:
            if self._geometry is None or not self._geometry.completed:
                self._stage("Checking 3D geometry")
                self._geometry = validate_artwork(
                    self.artwork, self.artwork.project.clearance_mm, max_seconds=120.0
                )
            if self._cancelled():
                return
            initial = self._report(completed=False)
            if not initial["geometric_check_passed"]:
                self._validation = initial
                self._stage("Geometry needs attention")
                return
            project = self.artwork.project
            for piece in self.artwork.pyramids:
                if self._cancelled():
                    return
                if piece.id in self._nets or piece.id in self._failures:
                    continue
                self._stage("Checking nets", piece.id)
                try:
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
                    errors = validate_net_geometry(piece, net, project)
                    if errors:
                        raise ValueError("; ".join(errors))
                    with self._lock:
                        self._nets[piece.id] = net
                except ValueError as error:
                    with self._lock:
                        self._failures[piece.id] = str(error)
            if self._cancelled():
                return
            if self._failures:
                self._validation = self._report(completed=True)
                self._stage("Nets need attention")
                return
            self._stage("Packing cutting sheets")
            try:
                layout = pack_nets(list(self._nets.values()), self.settings)
                errors = validate_layout(layout, [p.id for p in self.artwork.pyramids])
            except ValueError as error:
                layout, errors = None, [str(error)]
            if self._cancelled():
                return
            with self._lock:
                self._layout = layout if not errors else None
            self._validation = self._report(completed=True, packing_errors=errors)
            self._stage("Ready to export" if not errors else "Sheets need attention")
        except Exception as error:
            with self._lock:
                self._error = f"{type(error).__name__}: {error}"
            self._stage("Error")
        finally:
            with self._lock:
                self._elapsed += perf_counter() - self._started
                self._running = False

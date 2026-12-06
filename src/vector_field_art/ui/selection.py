"""One piece selection shared by artwork, fold sample and assembly views."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from streamlit.runtime.state.session_state_proxy import SessionStateProxy

from vector_field_art.models import Artwork, Project

State = MutableMapping[str, Any] | SessionStateProxy


def _sync(state: State, piece_id: str) -> None:
    ids = state["selection_piece_ids"]
    state["selected_piece_id"] = piece_id
    state["artwork_piece_id"] = piece_id
    state["assembly_piece_id"] = piece_id
    state["net_piece_index"] = ids.index(piece_id)


def ensure_selection(state: State, artwork: Artwork) -> str:
    """Reconcile new geometry before any selection widgets are instantiated."""
    ids = [piece.id for piece in artwork.pyramids]
    revision = artwork.project.geometry_hash()
    selected = state.get("selected_piece_id", state.get("assembly_piece_id"))
    if selected not in ids:
        selected = ids[0]
    if state.get("selection_project_hash") != revision:
        state.pop("sample_key", None)
    state["selection_project_hash"] = revision
    state["selection_piece_ids"] = ids
    _sync(state, selected)
    return selected


def select_piece(state: State, piece_id: str) -> bool:
    """Called from widget callbacks, before the next script execution."""
    if piece_id not in state.get("selection_piece_ids", []):
        return False
    if piece_id != state.get("selected_piece_id"):
        state.pop("sample_key", None)
    _sync(state, piece_id)
    return True


def select_from_widget(state: State, key: str) -> None:
    value = state[key]
    if key == "net_piece_index":
        ids = state.get("selection_piece_ids", [])
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < len(ids):
            return
        value = ids[value]
    select_piece(state, value)


def select_from_plot(state: State, payload: object) -> bool:
    """Ignore malformed events and delayed clicks on a previous design."""
    if not isinstance(payload, dict) or not isinstance(payload.get("piece_id"), str):
        return False
    revision = payload.get("project_hash")
    if not revision or revision != state.get("selection_project_hash"):
        return False
    serialized = state.get("project_json")
    if serialized and Project.model_validate_json(serialized).geometry_hash() != revision:
        return False
    return select_piece(state, payload["piece_id"])

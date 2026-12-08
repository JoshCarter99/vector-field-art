"""A Plotly preview whose DOM identity survives Streamlit appearance changes."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import lru_cache
from hashlib import sha256
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from plotly.offline import get_plotlyjs

# The definition is constant: only ``data`` changes on a Streamlit rerun. The
# installed Plotly bundle is embedded once in this module, with no CDN request.
_COMPONENT_JS = r"""
const plotly = window.Plotly;
const copy = value => JSON.parse(JSON.stringify(value));

export default function(component) {
    const {parentElement, data} = component;
    const chart = parentElement.querySelector('.vfa-artwork-plot');
    // Plotly's scroll zoom can update the GL camera without a relayout event.
    // Read its live camera before react can replace it; retain the public-layout
    // fallback for renderers without the GL scene accessor.
    const readCamera = () => chart?._fullLayout?.scene?._scene?.getCamera?.()
        ?? chart?.layout?.scene?.camera;
    const status = parentElement.querySelector('.vfa-artwork-status');
    if (!chart || !data || !data.figure) return;
    const measure = () => {
        const bounds = chart.getBoundingClientRect();
        // Round down: rounding a fractional CSS width up can create a
        // horizontal scrollbar inside Streamlit's fixed-height container.
        return {width: Math.floor(bounds.width), height: Math.floor(bounds.height)};
    };

    let state = chart.__vfaPreview;
    if (!state) {
        state = chart.__vfaPreview = {
            generation: 0, queue: Promise.resolve(), revision: undefined,
            camera: null, disposed: false, frame: null, size: null,
            renderedKey: null, plotSize: null,
        };
        state.resize = new ResizeObserver(() => {
            // Plotly relayouts can themselves notify ResizeObserver. Only a
            // real, visible pixel-size change should schedule another resize.
            const size = measure();
            if (size.width <= 0 || size.height <= 0) {
                state.size = null;
                state.plotSize = null;
                return;
            }
            if (state.size?.width === size.width && state.size?.height === size.height) return;
            state.size = size;
            if (state.frame !== null) cancelAnimationFrame(state.frame);
            state.frame = requestAnimationFrame(() => {
                state.frame = null;
                // Keep sizing in the same queue as figure updates. Plotly's
                // autosize can alternate between widths with/without a
                // scrollbar; give it the actual available width instead.
                state.queue = state.queue.catch(() => {}).then(async () => {
                    const current = measure();
                    if (state.disposed || !chart.isConnected || !chart.data ||
                        current.width <= 0 || current.height <= 0) return;
                    if (state.plotSize?.width === current.width &&
                        state.plotSize?.height === current.height) return;
                    await plotly.relayout(chart, current);
                    state.plotSize = current;
                }).catch(() => {});
            });
        });
        state.rememberCamera = event => {
            if (Object.keys(event).some(key => key.startsWith('scene.camera'))) {
                const camera = event['scene.camera'] || chart.layout?.scene?.camera;
                if (camera) state.camera = copy(camera);
            }
        };
        state.resize.observe(chart);
    }
    const previousPick = state.boundPick || state.pick;
    const previousUnpick = state.boundUnpick || state.unpick;
    state.commitPick = () => {
        const pick = state.hoverPick, pending = state.pendingPick;
        if (!pending || !pick || state.dragged || !state.pickEnabled || state.disposed) return;
        if (pick.hash !== pending.hash || Math.hypot(pick.x - pending.x, pick.y - pending.y) > 5) return;
        state.pendingPick = null;
        state.setTriggerValue('pick', {piece_id: pick.id, project_hash: pick.hash});
    };
    state.pick = event => {
        const point = event.points?.find(p => p.data?.meta?.vfa_selectable === true);
        const id = point && (point.customdata ?? point.data.customdata?.[point.pointNumber]);
        if (typeof id !== 'string' || !state.position) { state.hoverPick = null; return; }
        state.hoverPick = {id, ...state.position, hash: state.renderedProjectHash};
        state.commitPick();
    };
    state.unpick = () => { state.hoverPick = null; };
    // Mesh3d can report a face as hover rather than plotly_click (its click
    // distance is measured from a face pick point). Commit the current pick
    // on pointer release, never on press: orbiting must not select a piece.
    if (!state.mouseSelectionHandlers) {
        for (const type of ['pointerdown', 'mousedown']) chart.addEventListener(type, event => {
            state.pointer = {x: event.clientX, y: event.clientY};
            state.position = state.pointer;
            state.pendingPick = null;
            state.dragged = event.button !== 0;
            if (state.hoverPick && Math.hypot(state.hoverPick.x - event.clientX, state.hoverPick.y - event.clientY) > 5) {
                state.hoverPick = null;
            }
        }, true);
        for (const type of ['pointermove', 'mousemove']) chart.addEventListener(type, event => {
            state.position = {x: event.clientX, y: event.clientY};
            if (state.hoverPick && Math.hypot(state.hoverPick.x - event.clientX, state.hoverPick.y - event.clientY) > 5) {
                state.hoverPick = null;
                state.pendingPick = null;
            }
            if (state.pointer && event.buttons &&
                Math.hypot(event.clientX - state.pointer.x, event.clientY - state.pointer.y) > 5) {
                state.dragged = true;
            }
        }, true);
        // Plotly can capture the pointer or install a full-page drag cover.
        // Release must be observed on the document, not just the chart.
        const owner = chart.ownerDocument || chart;
        state.releasePick = event => {
            if (!state.pointer || event.button !== 0) return;
            const start = state.pointer;
            state.pointer = null;
            if (state.dragged || Math.hypot(event.clientX-start.x, event.clientY-start.y) > 5) {
                state.pendingPick = null;
                return;
            }
            state.pendingPick = {x: event.clientX, y: event.clientY, hash: state.renderedProjectHash};
            state.commitPick();
        };
        state.trackDrag = event => {
            if (state.pointer && event.buttons &&
                Math.hypot(event.clientX-state.pointer.x, event.clientY-state.pointer.y) > 5) {
                state.dragged = true;
            }
        };
        for (const type of ['pointerup', 'mouseup']) owner.addEventListener(type, state.releasePick, true);
        for (const type of ['pointermove', 'mousemove']) owner.addEventListener(type, state.trackDrag, true);
        state.removeDocumentHandlers = () => {
            for (const type of ['pointerup', 'mouseup']) owner.removeEventListener(type, state.releasePick, true);
            for (const type of ['pointermove', 'mousemove']) owner.removeEventListener(type, state.trackDrag, true);
        };
        const cancelPick = () => {
            state.pointer = null;
            state.pendingPick = null;
            state.hoverPick = null;
        };
        chart.addEventListener('pointercancel', cancelPick, true);
        // A temporary Plotly drag cover can also cause pointerleave. Preserve
        // a gesture already in progress; release/drag checks reject real drags.
        const leave = () => { if (!state.pointer) cancelPick(); };
        chart.addEventListener('pointerleave', leave, true);
        chart.addEventListener('mouseleave', leave, true);
        state.mouseSelectionHandlers = true;
    }

    state.setTriggerValue = component.setTriggerValue;
    state.pickEnabled = Boolean(data.pick_enabled);
    const generation = ++state.generation;
    chart.style.height = `${data.figure.layout?.height || 660}px`;
    const renderKey = JSON.stringify([data.figure, data.config, data.project_hash]);
    const baseKey = JSON.stringify([
        {...data.figure, data: data.figure.data.filter(t => !t.meta?.vfa_selection)},
        data.config, data.project_hash
    ]);

    // Serialise renders and skip superseded work. Plotly.react mutates its
    // inputs, so each update receives its own copy of the incoming figure.
    state.queue = state.queue.catch(() => {}).then(async () => {
        if (generation !== state.generation || state.disposed || !chart.isConnected) return;
        // Streamlit may invoke the component again for context/size updates
        // without changing its figure. Repeating react would redraw WebGL and
        // can feed back into the component's layout notifications.
        if (state.renderedKey === renderKey) return;
        const liveCamera = readCamera();
        if (liveCamera) state.camera = copy(liveCamera);
        if (state.baseKey === baseKey) {
            const index = data.figure.data.findIndex(t => t.meta?.vfa_selection);
            if (index >= 0 && chart.data?.[index]?.meta?.vfa_selection) {
                const t = data.figure.data[index];
                // A trace-only restyle can reuse Plotly's stale layout camera.
                // Apply the live camera in the SAME update as the highlight.
                await plotly.update(chart,
                    {x:[t.x], y:[t.y], z:[t.z], customdata:[t.customdata]},
                    liveCamera ? {'scene.camera': copy(liveCamera)} : {}, [index]);
                state.renderedKey = renderKey;
                return;
            }
        }
        const figure = copy(data.figure);
        figure.layout = figure.layout || {};
        const size = measure();
        figure.layout.autosize = false;
        figure.layout.width = size.width > 0 ? size.width : (figure.layout.width || 700);
        const revision = JSON.stringify(
            figure.layout.scene?.uirevision ?? figure.layout.uirevision ?? null
        );
        if (figure.layout.scene && state.revision === revision && state.camera) {
            const camera = copy(state.camera);
            const old = state.sceneFrame, next = figure.layout.scene;
            if (old && next.aspectratio) {
                for (const part of ['eye', 'center']) {
                    const point = camera[part] || {x:0, y:0, z:0};
                    camera[part] = {...point};
                    for (const axis of ['x','y','z']) {
                        const before = old[axis+'axis']?.range, after = next[axis+'axis']?.range;
                        if (!before || !after) continue;
                        const f0 = old.aspectratio[axis]/(before[1]-before[0]);
                        const f1 = next.aspectratio[axis]/(after[1]-after[0]);
                        camera[part][axis] = (point[axis] || 0)*f1/f0
                            + ((before[0]+before[1])-(after[0]+after[1]))*0.5*f1;
                    }
                }
            }
            figure.layout.scene.camera = camera;
        }
        await plotly.react(chart, figure.data || [], figure.layout,
            {...data.config, responsive: false});
        if (state.disposed) return;
        state.renderedKey = renderKey;
        state.baseKey = baseKey;
        state.sceneFrame = figure.layout.scene ? copy(figure.layout.scene) : null;
        state.plotSize = size.width > 0 && size.height > 0 ? size : null;
        state.revision = revision;
        if (state.renderedProjectHash !== data.project_hash) {
            state.hoverPick = null;
            state.pendingPick = null;
        }
        state.renderedProjectHash = data.project_hash;
        const renderedCamera = readCamera();
        state.camera = renderedCamera ? copy(renderedCamera) : null;
        chart.removeListener('plotly_relayout', state.rememberCamera);
        chart.removeListener('plotly_relayouting', state.rememberCamera);
        chart.on('plotly_relayout', state.rememberCamera);
        chart.on('plotly_relayouting', state.rememberCamera);
        // Rebind after react: a hot-reloaded Plotly bundle can replace the
        // emitter while the chart DOM (and saved camera) survives.
        if (previousPick) {
            chart.removeListener('plotly_click', previousPick);
            chart.removeListener('plotly_hover', previousPick);
        }
        if (previousUnpick) chart.removeListener('plotly_unhover', previousUnpick);
        chart.on('plotly_click', state.pick);
        chart.on('plotly_hover', state.pick);
        chart.on('plotly_unhover', state.unpick);
        state.boundPick = state.pick;
        state.boundUnpick = state.unpick;
        status.textContent = '';
    }).catch(error => {
        if (generation === state.generation && !state.disposed) {
            status.textContent = `The artwork preview could not be drawn: ${error.message || error}`;
        }
    });

    return () => {
        // Cleanup can accompany a data update. Purging a connected plot would
        // destroy its camera, so release resources only after DOM removal.
        // Streamlit may retain the first cleanup across subsequent renders.
        requestAnimationFrame(() => {
            if (chart.isConnected || state.disposed) return;
            state.disposed = true;
            state.resize.disconnect();
            state.removeDocumentHandlers?.();
            if (state.frame !== null) cancelAnimationFrame(state.frame);
            state.frame = null;
            state.queue.finally(() => plotly.purge(chart)).catch(() => {});
        });
    };
}
"""


@lru_cache(maxsize=1)
def _component() -> Any:
    js = get_plotlyjs() + "\n" + _COMPONENT_JS
    # A code update gets a new component identity; changing figure data keeps
    # the same one. This prevents a long-lived session retaining old JS/state.
    version = sha256(js.encode()).hexdigest()[:12]
    return st.components.v2.component(
        f"vector_field_art_artwork_preview_{version}",
        html=(
            f'<div class="vfa-artwork-plot" data-preview-version="{version}" '
            'aria-label="Interactive artwork preview"></div>'
            '<div class="vfa-artwork-status" role="status"></div>'
        ),
        css=".vfa-artwork-plot { width: 100%; min-width: 0; }",
        js=js,
        # Plotly inserts some of its styles into the document head.
        isolate_styles=False,
    )


def artwork_preview(
    figure: go.Figure | dict,
    *,
    key: str = "artwork_preview",
    project_hash: str | None = None,
    on_pick: Callable[[object], object] | None = None,
) -> None:
    """Keep orbit and zoom across updates until the figure's uirevision changes."""

    def picked() -> None:
        value = st.session_state.get(key)
        if on_pick is not None and value is not None:
            on_pick(value.get("pick"))

    spec = json.loads(figure.to_json()) if isinstance(figure, go.Figure) else figure
    _component()(
        key=key,
        on_pick_change=picked,
        data={
            "figure": spec,
            "config": {"responsive": True, "displaylogo": False},
            "project_hash": project_hash,
            "pick_enabled": on_pick is not None,
        },
        width="stretch",
        height=int(spec.get("layout", {}).get("height", 660)),
    )

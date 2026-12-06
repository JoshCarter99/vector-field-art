"""Exercise the component's event lifecycle without a browser dependency."""

import shutil
import subprocess

import pytest

from vector_field_art.ui import artwork_preview as preview


def test_preview_code_updates_get_a_new_component_identity(monkeypatch):
    definitions = []

    def register(name, **definition):
        definitions.append((name, definition))
        return object()

    monkeypatch.setattr(preview.st.components.v2, "component", register)
    monkeypatch.setattr(preview, "get_plotlyjs", lambda: "test Plotly bundle")
    preview._component.cache_clear()
    try:
        first = preview._component()
        assert preview._component() is first
        assert len(definitions) == 1

        # Model re-importing edited component code into a running studio.
        monkeypatch.setattr(preview, "_COMPONENT_JS", preview._COMPONENT_JS + "\n// updated")
        preview._component.cache_clear()
        assert preview._component() is not first
        assert definitions[0][0] != definitions[1][0]
        assert definitions[0][1]["html"] != definitions[1][1]["html"]
    finally:
        preview._component.cache_clear()


def test_python_pick_callback_reads_transient_component_value(monkeypatch):
    calls, received = {}, []
    monkeypatch.setattr(preview, "_component", lambda: lambda **kwargs: calls.update(kwargs))
    monkeypatch.setattr(preview.st, "session_state", {"test": {"pick": {"piece_id": "R001-C001"}}})
    preview.artwork_preview(
        preview.go.Figure(), key="test", project_hash="current", on_pick=received.append
    )
    calls["on_pick_change"]()
    assert received == [{"piece_id": "R001-C001"}]
    assert calls["data"]["pick_enabled"] is True


def test_js_clicks_drags_and_camera_lifecycle():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the JavaScript event bridge")
    # Mock only the rendering boundary: run the real event and update code.
    script = (
        r"""
const assert = require('node:assert/strict');
const rendered = [], triggers = [], dom = {}, events = {}, frames = new Map();
let observeCount = 0, disconnectCount = 0, resizeCount = 0, purgeCount = 0, nextFrame = 0;
let observer;
const chart = {isConnected: true, style: {}, clientWidth: 800, clientHeight: 660,
    getBoundingClientRect: () => ({width: chart.clientWidth + (chart.clientWidth ? 0.6 : 0), height: chart.clientHeight}),
    addEventListener: (name, fn) => dom[name] = fn,
    removeListener: (name, fn) => {if (events[name] === fn) delete events[name];},
    on: (name, fn) => events[name] = fn};
const status = {};
global.ResizeObserver = class {
    constructor(callback) { observer = callback; }
    observe() { observeCount++; }
    disconnect() { disconnectCount++; }
};
global.requestAnimationFrame = fn => {frames.set(++nextFrame, fn); return nextFrame;};
global.cancelAnimationFrame = id => frames.delete(id);
const flushFrames = () => {
    const work = [...frames.values()]; frames.clear();
    for (const fn of work) fn();
};
global.window = {Plotly: {
    react: async (el, data, layout, config) => {
      assert.equal(layout.autosize, false);
      assert.equal(config.responsive, false);
      assert.ok(layout.width <= chart.getBoundingClientRect().width);
      el.data = data; el.layout = layout; rendered.push(layout);
      // Simulate replacing the event emitter during a hot update.
      for (const name of Object.keys(events)) delete events[name];
    },
    purge: () => {purgeCount++;},
    relayout: async (el, size) => {
      assert.ok(size.width <= chart.getBoundingClientRect().width);
      resizeCount++; Object.assign(el.layout, size); observer();
    }
}};
const parentElement = {querySelector: name => name.includes('plot') ? chart : status};
"""
        + preview._COMPONENT_JS.replace(
            "export default function(component)", "function render(component)"
        )
        + r"""
(async () => {
  const send = (name, value) => triggers.push([name, value]);
  const payload = (revision, hash, scene=true) => ({parentElement, setTriggerValue: send,
    data: {figure: {data: [], layout: {uirevision: revision, ...(scene ? {scene:{camera:{eye:{x:1}}}} : {})}},
           pick_enabled: true, project_hash: hash}});
  const firstCleanup = render(payload('a', 'project-a'));
  await chart.__vfaPreview.queue;
  observer(); flushFrames();
  await chart.__vfaPreview.queue;
  assert.equal(resizeCount, 0);
  // Resize notifications induced by Plotly itself must settle, not loop.
  for (let i=0; i<20; i++) {observer(); flushFrames(); await chart.__vfaPreview.queue;}
  assert.equal(resizeCount, 0);
  // Framework/context updates with identical data must not redraw the plot.
  for (let i=0; i<20; i++) {
    render(payload('a', 'project-a'));
    await chart.__vfaPreview.queue;
  }
  assert.equal(rendered.length, 1);
  assert.equal(observeCount, 1);
  // An actual resize, or showing a hidden tab, still resizes once.
  chart.clientWidth = 600; observer(); flushFrames();
  await chart.__vfaPreview.queue;
  assert.equal(resizeCount, 1);
  chart.clientWidth = 0; observer(); flushFrames();
  await chart.__vfaPreview.queue;
  assert.equal(resizeCount, 1);
  chart.clientWidth = 600; observer(); flushFrames();
  await chart.__vfaPreview.queue;
  assert.equal(resizeCount, 2);
  const point = {data: {meta:{vfa_selectable:true}, customdata:['R001-C001', 'R002-C002']}, pointNumber:1};
  const pointer = {clientX:0, clientY:0, button:0};
  dom.pointerdown(pointer);
  events.plotly_click({points:[{data:{name:'Board'}}]});
  dom.pointerup(pointer);
  assert.equal(triggers.length, 0);
  dom.pointerdown(pointer);
  events.plotly_click({points:[point]});
  assert.equal(triggers.length, 0); // Plotly may emit on press: wait for release.
  dom.pointerup(pointer);
  assert.deepEqual(triggers.pop(), ['pick', {piece_id:'R002-C002', project_hash:'project-a'}]);
  dom.pointerdown({clientX:0, clientY:0, button:0});
  dom.pointermove({clientX:20, clientY:1, buttons:1});
  events.plotly_click({points:[point]});
  dom.pointerup({clientX:20, clientY:1, button:0});
  assert.equal(triggers.length, 0);
  // Mesh faces may emit hover only, even on a click.
  dom.pointerdown({clientX:20, clientY:1, button:0});
  events.plotly_hover({points:[point]});
  dom.pointerup({clientX:20, clientY:1, button:0});
  assert.equal(triggers.pop()[1].piece_id, 'R002-C002');
  events.plotly_hover({points:[point]});
  assert.equal(triggers.length, 0); // Hover alone never selects.
  // Desktop embedded browser input can use the mouse event family alone.
  dom.mousedown(pointer);
  events.plotly_hover({points:[point]});
  dom.mouseup(pointer);
  assert.equal(triggers.pop()[1].piece_id, 'R002-C002');
  chart.layout.scene.camera = {eye:{x:7}};
  events.plotly_relayout({'scene.camera': chart.layout.scene.camera});
  const appearance = payload('a', 'project-a');
  appearance.data.figure.data = [{color:'blue'}];
  render(appearance);
  await chart.__vfaPreview.queue;
  assert.equal(rendered.at(-1).scene.camera.eye.x, 7);
  render(payload('b', 'project-b'));
  await chart.__vfaPreview.queue;
  assert.equal(rendered.at(-1).scene.camera.eye.x, 1);
  dom.pointerdown(pointer);
  events.plotly_click({points:[point]});
  dom.pointerup(pointer);
  assert.equal(triggers.pop()[1].project_hash, 'project-b');
  render(payload('b', 'project-b', false));
  await chart.__vfaPreview.queue;
  assert.equal(rendered.at(-1).scene, undefined);
  const updated = payload('b', 'project-b', false);
  updated.data.pick_enabled = false;
  render(updated);
  await chart.__vfaPreview.queue;
  dom.pointerdown(pointer);
  events.plotly_click({points:[point]});
  dom.pointerup(pointer);
  assert.equal(triggers.length, 0);
  // An old cleanup must leave a connected chart alone, and still release it
  // on real unmount even though many data updates have happened since mount.
  firstCleanup(); flushFrames();
  assert.equal(purgeCount, 0);
  assert.equal(disconnectCount, 0);
  chart.isConnected = false;
  firstCleanup(); flushFrames();
  await chart.__vfaPreview.queue;
  assert.equal(purgeCount, 1);
  assert.equal(disconnectCount, 1);
})().catch(err => {console.error(err); process.exitCode=1;});
"""
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr

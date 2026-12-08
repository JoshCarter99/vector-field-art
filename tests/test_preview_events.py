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
const restyled = [], rendered = [], triggers = [], dom = {}, events = {}, frames = new Map();
let observeCount = 0, disconnectCount = 0, resizeCount = 0, purgeCount = 0, nextFrame = 0;
let observer;
const chart = {isConnected: true, style: {}, clientWidth: 800, clientHeight: 660,
    getBoundingClientRect: () => ({width: chart.clientWidth + (chart.clientWidth ? 0.6 : 0), height: chart.clientHeight}),
    addEventListener: (name, fn) => dom[name] = fn,
    removeListener: (name, fn) => {if (events[name] === fn) delete events[name];},
    on: (name, fn) => events[name] = fn};
const documentEvents = {};
chart.ownerDocument = {
  addEventListener: (name, fn) => documentEvents[name] = fn,
  removeEventListener: (name, fn) => {if(documentEvents[name] === fn) delete documentEvents[name];}
};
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
    update: async (el, update, layout, indices) => {
      // Plotly can otherwise rebuild its GL scene from the stale layout camera.
      assert.deepEqual(layout['scene.camera'], el._fullLayout?.scene?._scene?.getCamera?.() ?? el.layout.scene.camera);
      el.layout.scene.camera = layout['scene.camera'];
      restyled.push(indices);
      for (const key of Object.keys(update)) el.data[indices[0]][key] = update[key][0];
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
  documentEvents.pointerup(pointer);
  assert.equal(triggers.length, 0);
  dom.pointerdown(pointer);
  events.plotly_click({points:[point]});
  assert.equal(triggers.length, 0); // Plotly may emit on press: wait for release.
  documentEvents.pointerup(pointer);
  assert.deepEqual(triggers.pop(), ['pick', {piece_id:'R002-C002', project_hash:'project-a'}]);
  dom.pointerdown({clientX:0, clientY:0, button:0});
  dom.pointermove({clientX:20, clientY:1, buttons:1});
  events.plotly_click({points:[point]});
  documentEvents.pointerup({clientX:20, clientY:1, button:0});
  assert.equal(triggers.length, 0);
  // Mesh faces may emit hover only, even on a click.
  dom.pointerdown({clientX:20, clientY:1, button:0});
  events.plotly_hover({points:[point]});
  documentEvents.pointerup({clientX:20, clientY:1, button:0});
  assert.equal(triggers.pop()[1].piece_id, 'R002-C002');
  events.plotly_hover({points:[point]});
  assert.equal(triggers.length, 0); // Hover alone never selects.
  // Desktop embedded browser input can use the mouse event family alone.
  dom.mousedown(pointer);
  events.plotly_hover({points:[point]});
  documentEvents.mouseup(pointer);
  assert.equal(triggers.pop()[1].piece_id, 'R002-C002');
  // Slight hand jitter still counts as a click, even with a drag cover.
  dom.pointerdown(pointer);
  events.plotly_hover({points:[point]});
  dom.pointerleave();
  documentEvents.pointerup({clientX:2,clientY:1,button:0});
  assert.equal(triggers.pop()[1].piece_id, 'R002-C002');
  // A drag on that cover must not select, even if it returns to its start.
  dom.pointerdown(pointer);
  documentEvents.pointermove({clientX:30,clientY:0,buttons:1});
  documentEvents.pointerup(pointer);
  assert.equal(triggers.length,0);
  // A delayed face result after release can complete the same click once.
  dom.pointerdown({clientX:50,clientY:50,button:0});
  documentEvents.pointerup({clientX:50,clientY:50,button:0});
  events.plotly_hover({points:[point]});
  assert.equal(triggers.pop()[1].piece_id,'R002-C002');
  events.plotly_hover({points:[point]});
  assert.equal(triggers.length,0);
  chart.layout.scene.camera = {eye:{x:7}};
  events.plotly_relayout({'scene.camera': chart.layout.scene.camera});
  const appearance = payload('a', 'project-a');
  appearance.data.figure.data = [{color:'blue'}];
  render(appearance);
  await chart.__vfaPreview.queue;
  assert.equal(rendered.at(-1).scene.camera.eye.x, 7);
  // Wheel zoom may only reach the GL camera, without either relayout event.
  let glCamera = {eye:{x:3,y:-2,z:1},center:{x:.2,y:.1,z:0},up:{x:0,y:0,z:1}};
  chart._fullLayout = {scene:{_scene:{getCamera:() => glCamera}}};
  const zoomed = payload('a', 'project-a');
  zoomed.data.figure.data = [{color:'ivory'}];
  render(zoomed); await chart.__vfaPreview.queue;
  assert.deepEqual(rendered.at(-1).scene.camera, glCamera);
  delete chart._fullLayout;
  const selection = payload('a', 'project-a');
  selection.data.figure.data = [{type:'mesh3d'}, {meta:{vfa_selection:true}, x:[1],y:[2],z:[3],customdata:['one']}];
  render(selection); await chart.__vfaPreview.queue;
  const fullRenders = rendered.length;
  const selectedCamera = {eye:{x:1,y:-.8,z:.4},center:{x:.1,y:.2,z:.3},up:{x:0,y:0,z:1}};
  chart._fullLayout = {scene:{_scene:{getCamera:() => selectedCamera}}};
  selection.data.figure.data[1].x = [9];
  render(selection); await chart.__vfaPreview.queue;
  assert.equal(rendered.length, fullRenders);
  assert.deepEqual(restyled.at(-1), [1]);
  assert.deepEqual(chart.data[1].x, [9]);
  assert.deepEqual(chart.layout.scene.camera,selectedCamera);
  delete chart._fullLayout;
  const frame = payload('a', 'project-a');
  Object.assign(frame.data.figure.layout.scene, {aspectratio:{x:1,y:1,z:1},
    xaxis:{range:[-100,100]},yaxis:{range:[-100,100]},zaxis:{range:[-100,100]}});
  render(frame); await chart.__vfaPreview.queue;
  const oldEye = chart.layout.scene.camera.eye.x;
  const changed = JSON.parse(JSON.stringify(frame.data));
  changed.project_hash = 'changed-geometry';
  for (const axis of ['x','y','z']) changed.figure.layout.scene[axis+'axis'].range = [-200,200];
  render({parentElement,setTriggerValue:send,data:changed}); await chart.__vfaPreview.queue;
  assert.ok(Math.abs(chart.layout.scene.camera.eye.x - oldEye/2) < 1e-10);
  render(payload('b', 'project-b'));
  await chart.__vfaPreview.queue;
  assert.equal(rendered.at(-1).scene.camera.eye.x, 1);
  dom.pointerdown(pointer);
  events.plotly_click({points:[point]});
  documentEvents.pointerup(pointer);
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
  documentEvents.pointerup(pointer);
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
  assert.equal(Object.keys(documentEvents).length,0);
})().catch(err => {console.error(err); process.exitCode=1;});
"""
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr

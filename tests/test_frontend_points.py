"""Frontend point-layer regression using the real draw() implementation."""
import shutil
import subprocess
from pathlib import Path

import pytest


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is only needed for frontend syntax/state checks")
def test_screen_point_layer_maps_to_actual_image_size():
    source = (Path(__file__).parents[1] / "web" / "app.js").read_text(encoding="utf-8")
    start = source.index("function draw()")
    end = source.index("function segDist2", start)
    script = r"""
const assert = require('node:assert/strict');
const calls = [];
const ctx = {
  setTransform() {}, fillRect() {}, save() {}, beginPath() {}, rect() {}, clip() {},
  restore() {}, drawImage(...args) { calls.push(args.slice(1)); },
};
const controls = {'#showPts': {checked: true}, '#showAnn': {checked: false}};
const $ = (selector) => controls[selector];
const S = {
  img: {naturalWidth: 1280, naturalHeight: 720}, ov: {width: 640, height: 360, points: {}},
  zoom: 0.5, panX: 0, panY: 0, pointLayer: {naturalWidth: 1280, naturalHeight: 720},
};
const canvas = {width: 1280, height: 720};
const window = {devicePixelRatio: 1};
""" + source[start:end] + r"""
draw();
assert.equal(calls.length, 2);
assert.deepEqual(calls[0], [0, 0]);
assert.deepEqual(calls[1], [0, 0, 1280, 720, 0, 0, 1280, 720]);
console.log('point-draw-ok');
"""
    result = subprocess.run([NODE, "-"], input=script.encode("utf-8"), capture_output=True, timeout=30)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    assert result.returncode == 0, stdout + stderr
    assert "point-draw-ok" in stdout

"""Per-lidar overlay statistics must not leak counters between sensors."""
import json

import numpy as np
import pytest
from PIL import Image

from sensorlens.dataset import open_dataset
from sensorlens.geometry import make_T
from sensorlens.pointcloud import write_pcd
from sensorlens.render import overlay


def test_overlay_filter_counters_are_independent_per_lidar(tmp_path):
    Image.new("RGB", (64, 48), (90, 100, 110)).save(tmp_path / "front.png")
    K = [[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]
    doc = {
        "frame_id": "f0",
        "sequence": "seq",
        "cameras": {"C": {"image": "front.png", "width": 64, "height": 48, "intrinsic": K,
                          "extrinsic": {"matrix": make_T(np.eye(3), [1.0, 0.0, 0.0]).tolist()}}},
        "lidars": {},
    }
    clouds = {
        "first": np.tile(np.array([[0.0, 0.0, 10.0, 1.0]], dtype=np.float32), (2, 1)),
        "second": np.tile(np.array([[0.0, 0.0, 12.0, 1.0]], dtype=np.float32), (3, 1)),
    }
    for name, cloud in clouds.items():
        (tmp_path / f"{name}.pcd").write_bytes(write_pcd(cloud))
        doc["lidars"][name] = {"file": f"{name}.pcd", "extrinsic": {"matrix": np.eye(4).tolist()}}
    (tmp_path / "frame.json").write_text(json.dumps(doc), encoding="utf-8")
    ds = open_dataset(tmp_path, workers=1)
    result = overlay(ds, ds.get_frame(0), "C", sync=False)
    assert result["stats"]["first"]["total"] == 2
    assert result["stats"]["second"]["total"] == 3
    assert result["stats"]["first"]["filters"]["in_view"] == 2
    assert result["stats"]["second"]["filters"]["in_view"] == 3
    assert result["points"]["filters"]["total"] == 5
    assert result["points"]["filters"]["in_view"] == 5
    assert result["points"]["filters"]["sampled"] == 5


def test_render_rejects_output_over_pixel_budget_without_silent_resize(tmp_path, monkeypatch):
    import sensorlens.render as render

    Image.new("RGB", (64, 48), (90, 100, 110)).save(tmp_path / "front.png")
    K = [[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]
    doc = {"frame_id": "f0", "cameras": {"C": {"image": "front.png", "width": 64, "height": 48,
           "intrinsic": K, "extrinsic": {"matrix": np.eye(4).tolist()}}}}
    (tmp_path / "frame.json").write_text(json.dumps(doc), encoding="utf-8")
    ds = open_dataset(tmp_path, workers=1)
    monkeypatch.setattr(render, "MAX_LAYER_PIXELS", 1000)
    with pytest.raises(ValueError, match="像素预算"):
        render.render_png(ds, ds.get_frame(0), "C", lidars=False, annotations=False)
    assert render.render_png(ds, ds.get_frame(0), "C", lidars=False, annotations=False,
                             max_w=32)[:2] == b"\xff\xd8"

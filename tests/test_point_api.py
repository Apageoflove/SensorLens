import json

import numpy as np
import pytest

from sensorlens.pointstyle import PointStyle
from sensorlens.projection import ProjectionCache


def test_projection_cache_is_bounded_and_counts_arrays():
    c = ProjectionCache(variants=2, max_bytes=1000)
    value = {"points": {"u": np.zeros(32), "v": np.zeros(32)}}
    assert c.size_of(value) == 512
    c.put(("a",), value)
    c.put(("b",), {"n": np.zeros(8)})
    c.put(("c",), {"n": np.zeros(8)})
    assert c.get(("a",)) is None  # 最早的投影被淘汰
    assert c.get(("b",))["n"].shape == (8,)
    c.put(("big",), {"n": np.zeros(1024)})
    assert len(c._d) == 1 and c._bytes == 8192
    c.clear()
    assert c.get(("big",)) is None and c._bytes == 0


def test_dataset_projection_key_reuses_pixels_but_not_geometry(demo_ds):
    f = demo_ds.get_frame(0)
    base = dict(color_by="depth", max_points=150000, sync=True)
    a = demo_ds.projection_key(0, "CAM_FRONT", PointStyle(alpha=0.2, size=1, cmap="gray"), **base)
    b = demo_ds.projection_key(0, "CAM_FRONT", PointStyle(alpha=0.9, size=4, density=0.1, cmap="viridis"), **base)
    assert a == b
    for change in ({"near": 2.0}, {"max_depth": 10.0}, {"ego_filter": False}):
        assert demo_ds.projection_key(0, "CAM_FRONT", PointStyle(**change), **base) != a
    assert demo_ds.projection_key(0, "CAM_FRONT", PointStyle(), **dict(base, color_by="intensity")) != a
    assert demo_ds.projection_key(1, "CAM_FRONT", PointStyle(), **base) != a


def test_point_style_validation_rejects_nonfinite_and_bad_ranges():
    for kw in ({"density": float("nan")}, {"alpha": float("inf")}, {"near": -1}, {"max_depth": float("nan")},
               {"size": 1.5}, {"size": 9}, {"near": 2, "max_depth": 1}, {"cmap": "unknown"},
               {"alpha": "0.5"}, {"near": None}, {"ego_filter": "yes"}, {"zbuffer": 1}, {"size": True}):
        with pytest.raises(ValueError):
            PointStyle(**kw).validate()


def test_cli_point_defaults_match_screen_and_export(demo_root, tmp_path, monkeypatch):
    import sensorlens.cli as cli

    seen = {}

    def fake_open(path, adapter, **kwargs):
        class DS:
            frames = [type("Ref", (), {"cameras": ["CAM_FRONT"]})()]
            skipped = []
            def get_frame(self, idx):
                return type("Frame", (), {"frame_id": "0"})()
        return DS()

    def fake_job(ds, out, frames, cameras, kinds, style, sync, cats):
        seen["style"] = style
        class Job:
            state = "done"
            error = None
            counts = {"written": 1, "skipped": 0, "failed": 0}
            def run(self):
                pass
        return Job()

    monkeypatch.setattr(cli, "_open", fake_open)
    monkeypatch.setattr("sensorlens.export.ExportJob", fake_job)
    assert cli.main(["export", str(demo_root / "demo"), "--out", str(tmp_path / "out")]) == 0
    want = PointStyle().as_dict()
    assert {k: seen["style"][k] for k in want} == want

    def fake_render(ds, f, cam, **kw):
        seen["render"] = kw
        return b"jpg"

    ds = fake_open(str(demo_root / "demo"), "auto")
    monkeypatch.setattr(cli, "_ds", ds)
    monkeypatch.setattr("sensorlens.render.render_png", fake_render)
    monkeypatch.setattr(cli, "_run_pool", lambda ds, args, fn, jobs, workers: map(fn, jobs))
    assert cli.main(["render", str(demo_root / "demo"), "--out", str(tmp_path / "out"), "--frames", "0",
                     "--point-size", "2", "--alpha", "0.5", "--cmap", "viridis", "--farthest"]) == 0
    assert seen["render"]["style"].size == 2
    assert seen["render"]["style"].alpha == 0.5
    assert seen["render"]["style"].cmap == "viridis"
    assert seen["render"]["style"].zbuffer is False


def test_cli_export_accepts_shading_and_filters(demo_root, tmp_path, monkeypatch):
    import sensorlens.cli as cli
    seen = {}
    class Job:
        state = "done"
        error = None
        counts = {"written": 1, "skipped": 0, "failed": 0}
        def run(self):
            pass

    def fake_job(ds, out, frames, cameras, kinds, style, sync, cats):
        seen["style"] = style
        return Job()

    monkeypatch.setattr(cli, "_open", lambda *a, **kw: type("DS", (), {"frames": [], "skipped": []})())
    monkeypatch.setattr("sensorlens.export.ExportJob", fake_job)
    assert cli.main(["export", str(demo_root / "demo"), "--out", str(tmp_path / "out"), "--density", "0.2",
                     "--tone", "vivid", "--cmap", "gray", "--depth-scale", "linear", "--near", "1",
                     "--max-depth", "50", "--no-ego-filter"]) == 0
    assert seen["style"]["density"] == 0.2 and seen["style"]["cmap"] == "gray"
    assert seen["style"]["near"] == 1 and seen["style"]["max_depth"] == 50 and seen["style"]["ego_filter"] is False


def test_cli_invalid_point_style_is_a_usage_error(monkeypatch):
    import sensorlens.cli as cli

    monkeypatch.setattr(cli, "_open", lambda *a, **kw: pytest.fail("invalid style must fail before opening data"))
    with pytest.raises(SystemExit) as e:
        cli.main(["render", "unused", "--out", "unused", "--alpha", "2"])
    assert e.value.code == 2


def test_point_layer_size_is_bounded_on_both_axes():
    from sensorlens.server import _point_layer_size

    assert _point_layer_size(1920, 1080, 960) == (960, 540)
    assert _point_layer_size(100, 100000) == (8, 8192)
    assert _point_layer_size(100000, 100) == (8192, 8)
    # 两边都在上限内，但仍超过总像素预算时继续等比缩小。
    assert _point_layer_size(20000, 10000) == (5793, 2896)
    assert _point_layer_size(8000, 8000) == (4096, 4096)
    # 前端同时指定实际图像宽高时，图层按该尺寸重采样，不再限制为投影尺寸。
    assert _point_layer_size(640, 360, 1280, 720) == (1280, 720)
    assert _point_layer_size(640, 360, 1280, 1280) == (1280, 1280)
    assert _point_layer_size(2000, 1000, 8192, 512) == (8192, 512)
    assert _point_layer_size(640, 360, 20000, 10000) == (5793, 2896)
    # 实际图像可以超过 8192，由服务端预算决定最终图层，而不是请求校验直接拒绝。
    assert _point_layer_size(640, 360, 20000, 12000) == (5288, 3172)


@pytest.mark.parametrize("size,expected", [(0, 1), (1, 1), (4, 1), (8, 2)])
def test_point_layer_point_size_follows_budget_reduction(size, expected):
    from sensorlens.server import _point_layer_point_size, _point_layer_size

    # 20000x12000 原图自动点径为 2；16 Mi 预算等比缩小后应变为 1。
    output = _point_layer_size(640, 360, 20000, 12000)
    assert _point_layer_point_size(PointStyle(size=size), (640, 360), 20000, 12000, output) == expected
    assert _point_layer_point_size(PointStyle(size=size), (640, 360), 1280, 720, (1280, 720)) == (size or 1)
    # 未触发预算裁剪时，4K 实际图像的自动点径仍为 2，显式点径不变。
    assert _point_layer_point_size(PointStyle(size=size), (640, 360), 3840, 2160, (3840, 2160)) == (size or 2)


def test_point_layer_oversized_request_is_accepted_and_bounded(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    from PIL import Image
    import sensorlens.server as server

    points = {"u": np.array([320.0]), "v": np.array([180.0]), "depth": np.array([10.0]),
              "value": np.array([10.0]), "vmin": 0.0, "vmax": 20.0}
    fake_ds = type("DS", (), {"get_frame": lambda self, _idx: object()})()
    monkeypatch.setattr(server, "_session", lambda _sid: fake_ds)
    monkeypatch.setattr(server, "_point_projection", lambda *a, **kw: {
        "points": points, "width": 20000, "height": 12000})
    client = TestClient(server.app)
    response = client.get("/api/sessions/s/frames/0/point_layer/C", params={
        "width": 20000, "height": 12000, "point_size": 0, "alpha": 1, "density": 1})
    assert response.status_code == 200, response.text
    layer = np.asarray(Image.open(io.BytesIO(response.content)))
    assert layer.shape == (3172, 5288, 4)
    yy, xx = np.nonzero(layer[:, :, 3])
    assert len(xx) == 1 and (xx[0], yy[0]) == (84, 47)


def test_point_layer_resamples_projection_to_requested_image_size(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    from PIL import Image
    import sensorlens.server as server

    points = {"u": np.array([320.0]), "v": np.array([180.0]), "depth": np.array([10.0]),
              "value": np.array([10.0]), "vmin": 0.0, "vmax": 20.0}
    fake_ds = type("DS", (), {"get_frame": lambda self, _idx: object()})()
    monkeypatch.setattr(server, "_session", lambda _sid: fake_ds)
    monkeypatch.setattr(server, "_point_projection", lambda *a, **kw: {
        "points": points, "width": 640, "height": 360})
    client = TestClient(server.app)
    response = client.get("/api/sessions/s/frames/0/point_layer/C", params={
        "width": 1280, "height": 720, "point_size": 1, "alpha": 1, "density": 1})
    assert response.status_code == 200, response.text
    layer = np.asarray(Image.open(io.BytesIO(response.content)))
    assert layer.shape == (720, 1280, 4)
    yy, xx = np.nonzero(layer[:, :, 3])
    assert len(xx) == 1 and (xx[0], yy[0]) == (640, 360)


def test_render_style_overrides_and_legacy_near(demo_ds):
    import sensorlens.render as render

    f = demo_ds.get_frame(0)
    ov = render.overlay(demo_ds, f, "CAM_FRONT", style=PointStyle(alpha=0.2, size=3), alpha=0.7, near=0.5)
    assert ov["point_style"]["alpha"] == 0.7
    assert ov["point_style"]["size"] == 3
    assert ov["point_style"]["near"] == 0.5

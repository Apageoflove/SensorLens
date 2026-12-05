import numpy as np
import pytest

from sensorlens.pointstyle import PointStyle, colormap, normalize, sample_mask
from sensorlens.screen import MAX_LAYER_PIXELS, pixel_layer, point_layer_from_overlay


def test_colormap_endpoints_and_monotonic_luma():
    t = np.linspace(0, 1, 256)
    turbo = colormap(t, "turbo")
    assert turbo.shape == (256, 3) and turbo.dtype == np.uint8
    assert turbo[0].tolist() == [48, 18, 59]
    assert turbo[-1].tolist() == [122, 4, 3]
    assert turbo[-1].mean() > turbo[0].mean(), "近端到远端的整体亮度应提高"
    viridis = colormap(t, "viridis")
    assert viridis.shape == turbo.shape


def test_depth_normalization_modes():
    v = np.array([0, 1, 10, 100.0])
    for mode in ("linear", "sqrt", "log"):
        t = normalize(v, 0, 100, mode)
        assert np.all(np.diff(t) >= 0)
        assert t[0] == 0 and abs(t[-1] - 1) < 1e-9


def test_density_is_deterministic_and_nested():
    a = sample_mask(10000, 0.3)
    b = sample_mask(10000, 0.3)
    c = sample_mask(10000, 0.6)
    assert np.array_equal(a, b)
    assert np.all(~a | c)
    assert 0.28 < a.mean() < 0.32


def test_pixel_layer_keeps_nearest_and_single_alpha():
    # 同一像素：远点是红色，近点是绿色；近点必须覆盖远点。
    layer = pixel_layer(np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                        np.array([50.0, 2.0]), np.array([100.0, 0.0]),
                        3, 3, vmin=0, vmax=100, color_by="depth", depth_scale="linear",
                        cmap="turbo", point_size=1, density=1, alpha=0.5, zbuffer=True, tone="vivid")
    a = np.asarray(layer)
    assert a[1, 1, 3] == 128
    assert np.all(a[1, 1, :3] == colormap(np.array([0.0]), "turbo")[0])
    assert np.count_nonzero(a[:, :, 3]) == 1


def test_pixel_layer_point_size_and_scale():
    layer = pixel_layer(np.array([10.0]), np.array([10.0]), np.array([5.0]), np.array([5.0]),
                        20, 20, vmin=0, vmax=10, point_size=3, alpha=1)
    a = np.asarray(layer)
    assert a[:, :, 3].sum() == 9 * 255
    small = pixel_layer(np.array([10.0]), np.array([10.0]), np.array([5.0]), np.array([5.0]),
                        20, 20, vmin=0, vmax=10, point_size=1, output_size=(10, 10), origin_scale=(0.5, 0.5), alpha=1)
    assert np.asarray(small)[5, 5, 3] == 255


def test_pointstyle_defaults():
    ps = PointStyle()
    assert ps.size == 0 and ps.zbuffer and ps.ego_filter
    assert 0 < ps.alpha < 1 and 0 < ps.density < 1


def test_even_point_size_is_not_rounded_down():
    layer = pixel_layer(np.array([1.0]), np.array([1.0]), np.array([5.0]), np.array([5.0]),
                        4, 4, vmin=0, vmax=10, point_size=2, alpha=1)
    assert np.count_nonzero(np.asarray(layer)[:, :, 3]) == 4


def test_point_layer_from_overlay_accepts_style_instance_and_public_dict():
    ov = {"width": 4, "height": 4, "points": {"u": np.array([1.0]), "v": np.array([1.0]),
          "depth": np.array([2.0]), "value": np.array([2.0]), "vmin": 0.0, "vmax": 10.0,
          "color_by": "depth", "filters": {}, "max_points": 1000}, "point_style": PointStyle().public()}
    a = point_layer_from_overlay(ov, style=PointStyle(size=2, density=1))
    b = point_layer_from_overlay(ov, style=dict(ov["point_style"], size=2, density=1))
    assert np.count_nonzero(np.asarray(a)[:, :, 3]) == 4
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_zbuffer_false_keeps_farthest():
    layer = pixel_layer(np.array([1.0, 1.0]), np.array([1.0, 1.0]), np.array([2.0, 50.0]),
                        np.array([0.0, 100.0]), 3, 3, vmin=0, vmax=100, color_by="depth",
                        depth_scale="linear", cmap="turbo", point_size=1, density=1, alpha=1,
                        tone="vivid", zbuffer=False)
    assert np.all(np.asarray(layer)[1, 1, :3] == colormap(np.array([1.0]), "turbo")[0])


def test_pixel_layer_rejects_oversized_output_before_allocating():
    side = int(np.ceil(MAX_LAYER_PIXELS ** 0.5)) + 1
    with pytest.raises(ValueError, match="输出"):
        pixel_layer(np.array([1.0]), np.array([1.0]), np.array([5.0]), np.array([5.0]),
                    side, side, vmin=0, vmax=10)

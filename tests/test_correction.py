"""Synthetic regressions for manual projection correction and 3D picking."""
import copy
import json

import numpy as np
import pytest
from PIL import Image

from sensorlens.autocalib import rot_deg
from sensorlens.correction import (
    camera_matrix,
    compose_fix,
    confirmed_fix,
    from_json,
    manual_delta,
    matrix_to_delta,
    overrides_for,
    pick_3d,
    roundtrip_error,
)
from sensorlens.dataset import open_dataset
from sensorlens.geometry import inv_T, make_T, transform_points
from sensorlens.pointcloud import write_pcd
from sensorlens.render import overlay

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])


def _dataset(tmp_path, *, cloud=None, unknown_size=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (90, 100, 110)).save(tmp_path / "front.png")
    cam = {"image": "front.png", "intrinsic": K.tolist(),
           "extrinsic": {"matrix": make_T(np.eye(3), [1.0, 0.0, 0.0]).tolist()}}
    if not unknown_size:
        cam.update(width=64, height=48)
    doc = {"frame_id": "f0", "sequence": "seq", "conventions": {"euler_degrees": True},
           "cameras": {"C": cam},
           "annotations": [{"type": "points", "frame": "ego", "label": "point", "points": [[0, 0, 10]]}]}
    if cloud is not None:
        (tmp_path / "top.pcd").write_bytes(write_pcd(cloud))
        doc["lidars"] = {"top": {"file": "top.pcd", "extrinsic": {"matrix": np.eye(4).tolist()}}}
    (tmp_path / "frame.json").write_text(json.dumps(doc), encoding="utf-8")
    return open_dataset(tmp_path, workers=1)


def _expected_uv(frame, fix):
    T = overrides_for(frame, "C", fix)["C"]
    point = transform_points(inv_T(T), frame.annotations[0].points)[0]
    uv, _, valid = frame.cameras["C"].camera.project(point[None])
    assert valid.all()
    return uv[0]


def test_manual_delta_validation_and_json_round_trip():
    assert manual_delta() is None
    assert manual_delta([0, 0, 0], [0, 0, 0]) is None
    delta = manual_delta([1, -2, 3], [0.1, 0, -0.2], "parent")
    assert from_json(json.dumps(delta)) == delta
    assert from_json(None) is None and from_json("") is None and from_json({}) is None
    for value in ([1, 2], [1, 2, 3, 4], [[1, 2, 3]], [True, 0, 0], ["1", 0, 0],
                  [np.nan, 0, 0], [np.inf, 0, 0], [16, 0, 0]):
        with pytest.raises(ValueError):
            manual_delta(value)
    for value in ([0, 0, 11], {"x": 1}, "1,2,3", 3):
        with pytest.raises(ValueError):
            manual_delta(delta_m=value)
    with pytest.raises(ValueError):
        manual_delta(frame="world")
    with pytest.raises(ValueError):
        from_json({"unknown": 1})
    with pytest.raises(ValueError):
        from_json("not-json")


def test_compose_fix_preserves_persisted_manual_delta_without_mutation():
    base = {"delta_deg": [0.0, 1.0, 0.0], "manual_delta": {"delta_deg": [1.0, 0.0, 0.0],
                                                            "delta_m": [0.0, 0.0, 0.0], "frame": "camera"}}
    before = copy.deepcopy(base)
    assert compose_fix(base, None) == base
    replacement = manual_delta([0, 0, 2], [0, 0, 0.1], "parent")
    combined = compose_fix(base, replacement)
    assert base == before and combined["manual_delta"] == base["manual_delta"]
    assert combined["preview_delta"] == replacement
    assert compose_fix(None, replacement) == {"manual_delta": replacement}
    assert compose_fix(None, None) is None
    assert compose_fix(dict(base, preview_delta=replacement), None) == base


def test_confirmed_fix_keeps_preview_equivalent_with_existing_manual(tmp_path):
    ds = _dataset(tmp_path)
    frame = ds.get_frame(0)
    base = {"delta_deg": [0.0, 1.0, 0.0], "manual_delta": manual_delta([2, 0, 0], [0, 0, 0], "camera")}
    preview = manual_delta([0, 1, 0], [0.1, 0, 0], "parent")
    expected = overrides_for(frame, "C", compose_fix(base, preview))["C"]
    saved = confirmed_fix(frame, "C", base, preview)
    assert "preview_delta" not in saved
    assert np.allclose(overrides_for(frame, "C", saved)["C"], expected, atol=2e-5, rtol=0)
    assert np.allclose(overrides_for(frame, "C", saved)["C"],
                       make_T(rot_deg(preview["delta_deg"]), preview["delta_m"]) @
                       overrides_for(frame, "C", base)["C"], atol=2e-5, rtol=0)


def test_confirmed_fix_preserves_camera_matrix_and_preview_equivalence(tmp_path):
    ds = _dataset(tmp_path)
    frame = ds.get_frame(0)
    original = frame.cameras["C"].T_parent_sensor
    absolute = original @ make_T(rot_deg([3, 0, 0]), [0, 0, 0.2])
    base = {"delta_deg": [0, 1, 0], "camera_matrix": absolute.tolist()}
    preview = manual_delta([0, 1, 0], [0, 0, 0], "camera")
    expected = overrides_for(frame, "C", compose_fix(base, preview))["C"]
    saved = confirmed_fix(frame, "C", base, preview)
    assert "preview_delta" not in saved
    assert np.allclose(overrides_for(frame, "C", saved)["C"], expected, atol=2e-5, rtol=0)


def test_cumulative_correction_outside_manual_limits_persists_absolute_matrix(tmp_path):
    ds = _dataset(tmp_path)
    frame = ds.get_frame(0)
    original = frame.cameras["C"].T_parent_sensor
    base = {"manual_delta": manual_delta([15, 0, 0], [0, 0, 0], "parent")}
    preview = manual_delta([15, 0, 0], [0, 0, 0], "parent")
    expected = overrides_for(frame, "C", compose_fix(base, preview))["C"]
    saved = confirmed_fix(frame, "C", base, preview)
    assert "preview_delta" not in saved and "manual_delta" not in saved
    assert "camera_matrix" in saved
    assert np.allclose(camera_matrix(saved["camera_matrix"]), expected, atol=2e-5, rtol=0)
    assert not np.allclose(expected, original, atol=2e-5, rtol=0)


def test_pnp_delta_from_persisted_camera_matrix_keeps_target(tmp_path):
    ds = _dataset(tmp_path)
    frame = ds.get_frame(0)
    original = frame.cameras["C"].T_parent_sensor
    absolute = original @ make_T(rot_deg([8, -2, 1]), [0.1, 0.2, -0.1])
    base = {"camera_matrix": absolute.tolist()}
    target = absolute @ make_T(rot_deg([3, 1, -2]), [0.2, -0.1, 0.05])
    delta = matrix_to_delta(absolute, target)
    saved = confirmed_fix(frame, "C", base, delta)
    assert "preview_delta" not in saved
    assert np.allclose(overrides_for(frame, "C", saved)["C"], target, atol=2e-5, rtol=0)


def test_manual_override_frames_and_round_trip(tmp_path):
    ds = _dataset(tmp_path)
    frame = ds.get_frame(0)
    base = frame.cameras["C"].T_parent_sensor
    camera_delta = manual_delta([2, -3, 4], [0.2, 0.3, 0.4], "camera")
    parent_delta = manual_delta([-1, 3, 2], [0.1, 0.2, 0.3], "parent")
    D_camera = make_T(rot_deg(camera_delta["delta_deg"]), camera_delta["delta_m"])
    D_parent = make_T(rot_deg(parent_delta["delta_deg"]), parent_delta["delta_m"])
    assert np.allclose(overrides_for(frame, "C", {"manual_delta": camera_delta})["C"], base @ D_camera)
    assert np.allclose(overrides_for(frame, "C", {"manual_delta": parent_delta})["C"], D_parent @ base)
    targets = [(camera_delta, base @ D_camera), (parent_delta, D_parent @ base)]
    for original, target in targets:
        recovered = matrix_to_delta(base, target)
        rebuilt = make_T(rot_deg(recovered["delta_deg"]), recovered["delta_m"])
        assert np.allclose(target @ inv_T(base), rebuilt, atol=2e-5)
        if original == parent_delta:
            assert recovered == parent_delta
    assert roundtrip_error(make_T(rot_deg([1, 2, 3]), [4, 5, 6])) < 1e-12
    for target in (make_T(rot_deg([0, 0, 16])), make_T(np.eye(3), [0, 0, 11])):
        with pytest.raises(ValueError):
            matrix_to_delta(base, target)
    with pytest.raises(ValueError):
        matrix_to_delta(base, base)
    bad = np.eye(4)
    bad[2, 2] = -1
    with pytest.raises(ValueError):
        matrix_to_delta(base, bad)


def test_camera_matrix_rejects_non_rigid_and_unknown_manual_fields(tmp_path):
    assert camera_matrix(np.eye(4)).shape == (4, 4)
    for value in (np.eye(3), np.full((4, 4), np.nan), np.diag([2.0, 1.0, 1.0, 1.0]),
                  np.full((4, 4), True), np.full((4, 4), "1"), ["1", 0, 0, 0],
                  [[True if i == j == 0 else int(i == j) for j in range(4)] for i in range(4)]):
        with pytest.raises(ValueError):
            camera_matrix(value)
    ds = _dataset(tmp_path, cloud=np.array([[0, 0, 10, 1]], dtype=np.float32))
    frame = ds.get_frame(0)
    with pytest.raises(ValueError):
        overrides_for(frame, "C", {"manual_delta": {"unknown": 1}})


def test_overlay_preview_uses_snapshot_and_can_bypass_suspect_guard(tmp_path):
    cloud = np.array([[0, 0, 10, 1]], dtype=np.float32)
    ds = _dataset(tmp_path, cloud=cloud)
    frame = ds.get_frame(0)
    fix = {"delta_deg": [0.0, 1.0, 0.0]}
    snapshot = {"fix": fix, "status": "suspect", "show_anyway": False, "calib": {"status": "suspect", "message": "bad"}}
    blocked = overlay(ds, frame, "C", sync=False, lidars=True, annotations=True, projection=snapshot)
    assert blocked["points"] is None and blocked["annotations"] == []
    delta = manual_delta([1, 0, 0], [0, 0, 0.1], "parent")
    preview = overlay(ds, frame, "C", sync=False, lidars=True, annotations=True,
                      projection=snapshot, manual_delta=delta)
    assert preview["points"] is not None
    assert preview["calib"]["preview"] is True and preview["calib"]["manual_delta"] == delta
    assert preview["annotations"][0]["kind"] == "points"
    expected_fix = compose_fix(fix, delta)
    assert np.allclose(preview["annotations"][0]["points"][0], _expected_uv(frame, expected_fix), atol=0.01)
    assert any("原自动结论仍为疑似有误" in w for w in preview["warnings"])
    empty = overlay(ds, frame, "C", sync=False, lidars=True, annotations=True,
                    projection=snapshot, manual_delta={})
    assert empty["points"] is None and empty["annotations"] == []
    assert empty["calib"]["preview"] is False
    # 没有临时预览时，已经确认的手动修正仍然生效。
    confirmed = overlay(ds, frame, "C", sync=False, lidars=False, annotations=True,
                        projection=dict(snapshot, status="confirmed", fix=expected_fix))
    assert np.allclose(confirmed["annotations"][0]["points"][0], _expected_uv(frame, expected_fix), atol=0.01)


def test_pick_returns_clicked_pixel_and_camera_parent_point(tmp_path):
    ds = _dataset(tmp_path, cloud=np.array([[0, 0, 10, 1]], dtype=np.float32), unknown_size=True)
    frame = ds.get_frame(0)
    # 直接构造未知分辨率，绕过 Dataset.with_sizes 的自动补齐。
    frame.cameras["C"].camera = frame.cameras["C"].camera.at_size(None, None)
    frame.cameras["C"].width = frame.cameras["C"].height = None
    picked = pick_3d(ds, 0, "C", "top", [20.0, 20.0], sync=False,
                     projection={"fix": {"delta_deg": [0.0, 0.0, 0.0]}})
    assert picked["pixel"] == [20.0, 20.0]
    assert picked["projected_pixel"] != picked["pixel"]
    assert picked["parent"] == "ego"
    assert np.allclose(picked["point_parent"], [0, 0, 10])
    assert np.allclose(picked["point_camera"], [-1, 0, 10])
    assert picked["distance_px"] == pytest.approx(np.linalg.norm(np.asarray(picked["projected_pixel"]) - [20, 20]), abs=0.001)
    assert frame.cameras["C"].camera.width is None  # 不修改原帧
    with pytest.raises(ValueError):
        pick_3d(ds, 0, "C", "top", [0, 0], radius_px=0.4, projection={"fix": None})
    with pytest.raises(ValueError):
        pick_3d(ds, 0, "C", "top", [0, 0, 1], projection={"fix": None})


def test_pick_3d_rejects_temporary_previews_at_helper_boundary(tmp_path):
    ds = _dataset(tmp_path / "data", cloud=np.array([[0, 0, 10, 1]], dtype=np.float32))
    for kw in ({"manual_delta": manual_delta([1, 0, 0])}, {"camera_matrix": np.eye(4)}):
        with pytest.raises(ValueError, match="基准/已确认投影"):
            pick_3d(ds, 0, "C", "top", [22, 24], sync=False, **kw)

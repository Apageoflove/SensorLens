"""通用格式识别的生产回归：不依赖任何公司数据，全部在内存或 pytest 临时目录构造。"""
import json

import numpy as np
import pytest
from PIL import Image

from sensorlens import automap
from sensorlens.adapter import apply_adapter
from sensorlens.dataset import open_dataset
from sensorlens.geometry import euler_to_rot, make_T
from sensorlens.pointcloud import load_points
from sensorlens.render import overlay
from sensorlens.schema import R_BODY_OPT, SchemaError, parse_frame

K = np.array([[800.0, 0, 320], [0, 810, 240], [0, 0, 1]])
T = make_T(euler_to_rot(0.01, 0.03, -0.05) @ R_BODY_OPT, [1.5, 0.2, 1.4])


def _image(root, name="images/front.jpg", size=(640, 480)):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (80, 90, 100)).save(p)
    return name


def _inferred_frame(doc):
    ad = automap.infer([doc])
    assert ad is not None
    return parse_frame(apply_adapter(doc, ad)[0])


@pytest.mark.parametrize("points", [
    [[1, 2], [3, 4], [5, 6], [7, 8]],
    [[1, 3, 5, 7], [2, 4, 6, 8]],
    [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
    [[1, 4, 7, 10], [2, 5, 8, 11], [3, 6, 9, 12]],
])
def test_point_arrays_accept_rows_and_unambiguous_columns(points):
    want = np.asarray(points, float)
    if want.shape[1] not in (2, 3):
        want = want.T
    a = parse_frame({"annotations": [{"type": "polyline", "points": points}]}).annotations[0]
    assert np.allclose(a.points[:, :want.shape[1]], want)


def test_empty_geometry_and_null_type_are_retained_with_warnings():
    f = parse_frame({"annotations": [
        {"label": "ROADSIDE", "type": None, "geo_3d": [], "geo_2d_contourpoints": {"x": [], "y": []}},
        {"type": "box2d", "label": "empty", "bbox": [1, 2, 3, 4], "empty": True},
    ]})
    assert len(f.annotations) == 2
    assert all(a.attrs.get("empty") for a in f.annotations)
    assert all(len(a.points) == 0 for a in f.annotations)
    assert any("没有有效点/几何" in w for w in f.warnings)
    assert not parse_frame({"annotations": [{"type": "polyline", "points": [[0, 0], [1, 1]]}]}).warnings


def test_numeric_string_timestamp_is_inferred_from_framename(tmp_path):
    for stamp in ("1727701596999999760", "1727701597000000000", "1727701597001000000"):
        img = _image(tmp_path, f"{stamp}.jpg")
        (tmp_path / f"{stamp}.json").write_text(json.dumps({"framename": stamp, "image": img}))
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 3, ds.skipped
    assert [f.timestamp for f in (ds.get_frame(i) for i in range(3))] == pytest.approx(
        [1727701596.99999976, 1727701597.0, 1727701597.001])


def test_camera_internal_external_row_major_and_fish_are_inferred():
    doc = {"rig": {"front": {
        "image": "front.jpg", "camera_internal": K.T.ravel().tolist(),
        "camera_external": T.T.ravel().tolist(), "rowMajor": False,
        "distortion": [0.01, -0.02, 0.001, -0.001], "fish": True,
    }}}
    f = _inferred_frame(doc)
    s = f.cameras["front"]
    assert np.allclose(s.camera.K, K)
    assert np.allclose(s.T_parent_sensor, T, atol=1e-7)
    assert s.camera.model == "fisheye"
    assert s.conventions["matrix_order"] == "col"
    assert (s.width, s.height) == (None, None)


def test_nested_intrinsic_distortion_is_not_lost():
    f = parse_frame({"cameras": [{"name": "C", "width": 640, "height": 480,
                                  "intrinsic": {"fx": 800, "fy": 810, "cx": 320, "cy": 240,
                                                "k1": 0.01, "k2": -0.02, "p1": 0.001, "p2": -0.001}}]})
    c = f.cameras["C"].camera
    assert c.model == "opencv"
    assert np.allclose(c.dist[:4], [0.01, -0.02, 0.001, -0.001])


@pytest.mark.parametrize("fmt,box,want", [
    ("xyxy_norm", [0.1, 0.2, 0.5, 0.8], [64, 96, 320, 384]),
    ("xywh_norm", [0.1, 0.2, 0.4, 0.6], [64, 96, 320, 384]),
    ("cxcywh_norm", [0.3, 0.5, 0.4, 0.6], [64, 96, 320, 384]),
])
def test_normalized_boxes_with_known_image_size(fmt, box, want):
    f = parse_frame({"cameras": [{"name": "C", "width": 640, "height": 480}],
                     "annotations": [{"type": "box2d", "camera": "C", "bbox_format": fmt, "bbox": box}]})
    a = f.annotations[0]
    assert np.allclose(a.points.min(0), want[:2]) and np.allclose(a.points.max(0), want[2:])


def test_normalized_box_without_image_size_is_retained_not_fabricated():
    f = parse_frame({"annotations": [{"type": "box2d", "bbox_format": "xywh_norm", "bbox": [0.1, 0.2, 0.3, 0.4]}]})
    a = f.annotations[0]
    assert a.attrs["bbox_format"] == "xywh_norm" and a.attrs["bbox"] == [0.1, 0.2, 0.3, 0.4]
    assert a.attrs["unresolved"] == "normalized_bbox_without_image_size"
    assert len(a.points) == 0 and any("缺少图像宽高" in w for w in f.warnings)


def test_unknown_camera_resolution_uses_actual_image_for_overlay(tmp_path):
    img = _image(tmp_path)
    doc = {"cameras": [{"name": "C", "image": img, "intrinsic": K.tolist(),
                        "extrinsic": {"matrix": np.eye(4).tolist()}}],
           "annotations": [{"type": "points", "points": [[0, 0, 10]]}]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    f = ds.get_frame(0)
    assert ds._canonical("frame.json")[0]["cameras"][0].get("width") is None
    assert f.cameras["C"].camera.width == 640  # with_sizes 从实际图片补齐
    ov = overlay(ds, f, "C", auto_calib=False)
    assert (ov["width"], ov["height"]) == (640, 480)
    assert np.allclose(ov["annotations"][0]["points"], [[320, 240]])


def test_multimodal_sensor_container_does_not_create_bogus_cameras():
    doc = {"sensors": {
        "lidars": {"top": {"file": "top.pcd", "extrinsic": {"matrix": np.eye(4).tolist()}}},
        "cams": {"front": {"file": "front.jpg", "intrinsic": K.tolist(),
                            "extrinsic": {"matrix": T.tolist()}}},
    }}
    f = _inferred_frame(doc)
    assert list(f.cameras) == ["front"]
    assert list(f.lidars) == ["top"]


def test_camera_less_2d_box_survives_dataset_scan_with_separate_warning(tmp_path):
    img = _image(tmp_path)
    doc = {"cameras": [{"name": "C", "image": img}],
           "annotations": [{"type": "box2d", "bbox": [10, 20, 100, 200], "label": "car"}]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1 and not ds.skipped
    assert ds.get_frame(0).annotations[0].camera == "C"  # 单相机帧自动绑定唯一相机
    strict = parse_frame(doc, tolerate_invalid=False)
    assert strict.annotations[0].camera is None  # 显式不存在的相机仍严格报错；无 camera 字段可正常解析
    unknown = dict(doc, annotations=[dict(doc["annotations"][0], camera="MISSING")])
    with pytest.raises(SchemaError):
        parse_frame(unknown, tolerate_invalid=False)


def test_bad_annotation_item_does_not_drop_its_section(tmp_path):
    img = _image(tmp_path)
    doc = {"image": img, "objects": [
        {"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0},
        {"class": "truck", "center": [20, 0, 1], "yaw": 0},
    ]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    f = ds.get_frame(0)
    assert len(f.annotations) == 1 and f.annotations[0].label == "car"
    assert f.warnings == []  # 映射 where 条件已排除缺 size 的项，整节不会被丢弃


def test_transposed_uv_and_xyz_are_classified_as_2d_and_3d(tmp_path):
    img = _image(tmp_path)
    doc = {"image": img, "lane_lines": [
        {"label": "lane", "uv": [[10, 20, 30, 40], [100, 110, 120, 130]],
         "xyz": [[1, 2, 3, 4], [0, 0, 0, 0], [5, 6, 7, 8]]},
        {"label": "lane", "uv": [[10, 20, 30, 40], [100, 110, 120, 130]],
         "xyz": [[1, 2, 3, 4], [0, 0, 0, 0], [5, 6, 7, 8]]},
    ]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    f = ds.get_frame(0)
    lines = [a for a in f.annotations if a.kind == "polyline2d"]
    assert len(lines) == 2 and lines[0].points.shape == (4, 2)
    assert np.allclose(lines[0].points[0], [10, 100])
    points = [a for a in f.annotations if a.kind == "polyline"]
    assert len(points) == 2 and points[0].points.shape == (4, 3)


def test_frame_named_like_calibration_is_not_removed_from_frame_pool(tmp_path):
    img = _image(tmp_path)
    doc = {"image": img, "annotations": [{"type": "box2d", "bbox": [10, 20, 30, 40]}]}
    (tmp_path / "calibration_260122.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1 and not ds.skipped


@pytest.mark.parametrize("name,data", [
    ("pose.txt", b"1 0 0 2 0 1 0 3 0 0 1 4\n"),
    ("calibration.txt", b"1 0 0 2 0 1 0 3 0 0 1 4 0 0 0 1\n"),
    ("trajectory.csv", b"timestamp,x,y,z\n1,2,3,4\n"),
])
def test_pose_and_log_text_is_rejected_as_pointcloud(name, data):
    with pytest.raises(ValueError):
        load_points(data, name)


def test_text_pointcloud_bom_comments_header_and_wide_rows(tmp_path):
    data = b"\xef\xbb\xbf# comment\nx,y,z,intensity\n" + b"1,2,3,0.5\n4,5,6,0.2\n"
    assert np.allclose(load_points(data, "cloud.csv"), [[1, 2, 3, 0.5], [4, 5, 6, 0.2]])
    wide = b"\n".join(b" ".join([b"1"] * 12) for _ in range(10))
    assert load_points(wide, "wide.xyz").shape == (10, 4)


def test_automap_does_not_invent_resolution_for_validation(tmp_path):
    img = _image(tmp_path)
    doc = {"front": {"image": img, "intrinsic": K.tolist(),
                     "extrinsic": {"matrix": T.tolist()}}}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    raw = ds._canonical("frame.json")[0]
    assert (raw["cameras"][0].get("width"), raw["cameras"][0].get("height")) == (None, None)
    assert (ds.get_frame(0).cameras["camera"].width, ds.get_frame(0).cameras["camera"].height) == (640, 480)


@pytest.mark.parametrize("prefix", ["camera", "sensor", "lidar"])
def test_flat_sensor_rotation_translation_remains_a_transform_candidate(prefix):
    rot = euler_to_rot(0.01, -0.02, 0.03)
    cands = automap._transforms({f"{prefix}_rotation": rot.tolist(),
                                 f"{prefix}_translation": [1.0, 2.0, 3.0]})
    assert len(cands) == 1
    assert cands[0]["rotation"] == f"{prefix}_rotation"
    assert cands[0]["translation"] == f"{prefix}_translation"


def test_flat_camera_extrinsic_is_inferred_without_becoming_ego_pose():
    T = make_T(euler_to_rot(0.01, -0.02, 0.03), [1.0, 0.2, 1.4])
    f = _inferred_frame({"image": "front.jpg", "intrinsic": K.tolist(),
                         "camera_rotation": T[:3, :3].ravel().tolist(),
                         "camera_translation": T[:3, 3].tolist()})
    s = f.cameras["camera"]
    assert np.allclose(s.T_parent_sensor, T)
    assert f.T_world_ego is None


def test_sensor_ego_pose_is_not_consumed_as_extrinsic():
    ext = make_T(euler_to_rot(0.01, -0.02, 0.03), [1.0, 0.2, 1.4])
    pose = make_T(euler_to_rot(0, 0, 0.4), [20.0, 3.0, 0.5])
    f = _inferred_frame({"rig": {"front": {
        "image": "front.jpg", "intrinsic": K.tolist(),
        "camera_external": ext.T.ravel().tolist(), "ego_pose": pose.tolist(),
    }}})
    assert np.allclose(f.cameras["front"].T_parent_sensor, ext)
    assert f.cameras["front"].T_world_ego is not None and np.allclose(f.cameras["front"].T_world_ego, pose)


def test_normalized_box_without_intrinsics_uses_actual_image_size(tmp_path):
    img = _image(tmp_path)
    doc = {"image": img, "annotations": [
        {"type": "box2d", "bbox_format": "xywh_norm", "bbox": [0.1, 0.2, 0.4, 0.6]},
    ]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    a = ds.get_frame(0).annotations[0]
    assert np.allclose(a.points.min(0), [64, 96])
    assert np.allclose(a.points.max(0), [320, 384])


def test_overlay_unknown_resolution_falls_back_to_actual_image(tmp_path):
    img = _image(tmp_path)
    doc = {"cameras": [{"name": "C", "image": img, "intrinsic": K.tolist(),
                        "extrinsic": {"matrix": np.eye(4).tolist()}}],
           "annotations": [{"type": "points", "points": [[0, 0, 10]]}]}
    (tmp_path / "frame.json").write_text(json.dumps(doc))
    ds = open_dataset(tmp_path, workers=1)
    f = parse_frame(doc)  # 绕过 with_sizes，直接验证 overlay 自身的兜底
    assert (f.cameras["C"].width, f.cameras["C"].height) == (None, None)
    ov = overlay(ds, f, "C", auto_calib=False)
    assert (ov["width"], ov["height"]) == (640, 480)
    assert np.allclose(ov["annotations"][0]["points"], [[320, 240]])


def test_parse_frame_populates_caller_warning_list():
    warnings = []
    f = parse_frame({"annotations": [{"type": "box3d", "center": [0, 0, 0]}]},
                    warnings=warnings, tolerate_invalid=True)
    assert f.warnings is warnings
    assert len(warnings) == 1 and "annotations[0] 无效" in warnings[0]


@pytest.mark.parametrize("points", [[[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]]])
def test_ambiguous_3d_point_arrays_require_explicit_dimensions(points):
    with pytest.raises(SchemaError, match="维度有歧义"):
        parse_frame({"annotations": [{"type": "polyline", "points": points}]})
    a = parse_frame({"annotations": [{"type": "polyline", "points": points, "points_dims": 3}]}).annotations[0]
    assert a.points.shape == (2, 3)


def test_ltwh_bbox_hint_is_preserved():
    f = _inferred_frame({"image": "front.jpg", "objects": [
        {"label": "car", "bbox_ltwh": [10, 20, 30, 40]},
    ]})
    a = f.annotations[0]
    assert a.kind == "box2d"
    assert np.allclose(a.points.min(0), [10, 20])
    assert np.allclose(a.points.max(0), [40, 60])


def test_valid_cloud_in_pose_directory_is_not_rejected_by_parent_name():
    data = b"1,2,3,0.5\n4,5,6,0.2\n"
    assert np.allclose(load_points(data, "pose/cloud.csv"), [[1, 2, 3, 0.5], [4, 5, 6, 0.2]])


def test_nested_intrinsic_matrix_honors_sensor_matrix_order():
    f = parse_frame({"cameras": [{"name": "C", "rowMajor": False,
                                  "intrinsic": {"K": K.T.ravel().tolist()}}]})
    assert np.allclose(f.cameras["C"].camera.K, K)

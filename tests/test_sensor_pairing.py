"""通用格式的传感器关联回归；只构造合成数据，不读取公司数据。"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sensorlens import automap, rig
from sensorlens.adapter import apply_adapter
from sensorlens.dataset import _image_frames, open_dataset
from sensorlens.schema import parse_frame


K = np.array([[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]])
T = np.eye(4)
STAMP = 1740691505.0


def _write_image(root: Path, name: str, size=(640, 480)) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (80, 90, 100)).save(path)
    return name


def _write_json(root: Path, name: str, doc) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return name


def _calib_list(fx=800.0, n=2) -> list[dict]:
    intrinsic = K.copy()
    intrinsic[0, 0] *= fx / 800.0
    intrinsic[1, 1] *= fx / 800.0
    intrinsic[0, 2] *= fx / 800.0
    intrinsic[1, 2] *= fx / 800.0
    intrinsic = intrinsic.T.ravel().tolist()
    return [{"camera_internal": intrinsic, "camera_external": T.T.ravel().tolist(),
             "rowMajor": False, "fish": True} for _ in range(n)]


def test_nv_cams_container_is_one_frame_and_lane_render_paths_are_not_cameras():
    doc = {"timestamp": 1740691505099999820, "cams": {
        name: {"aws_path": f"s3://raw/{name}.jpg", "cam_intrinsic": K.tolist(),
               "extrinsic": T.tolist(), "timestamp": 1740691505099999820}
        for name in ("front", "rear", "left")}, "lanelines": {
            "front": {"aws_path": {"lane": "s3://render/front_lane.png"}},
            "left": {"aws_path": {"edge": "s3://render/left_edge.png"}}},
        "occ": "s3://raw/occ.npy", "center2lidar": T.tolist()}
    ad = automap.infer([doc])
    assert ad is not None and not ad.get("frames")
    parsed = parse_frame(apply_adapter(doc, ad)[0])
    assert set(parsed.cameras) == {"front", "rear", "left"}
    assert parsed.timestamp == pytest.approx(STAMP)
    assert list(parsed.lidars) == ["LIDAR"]
    assert np.allclose(parsed.lidars["LIDAR"].T_parent_sensor, T)


def test_transposed_lane_geometry_survives_nv_style_inference(tmp_path):
    _write_image(tmp_path, "front.jpg")
    doc = {"cams": {"front": {"aws_path": "front.jpg", "cam_intrinsic": K.tolist(),
                              "extrinsic": T.tolist()}},
           "lanelines": {"front": {"lines": [
               {"category": "lane", "uv": [[10, 20, 30, 40], [100, 110, 120, 130]],
                "xyz": [[1, 2, 3, 4], [0, 0, 0, 0], [5, 6, 7, 8]]}]}}}
    _write_json(tmp_path, "frame.json", doc)
    parsed = open_dataset(tmp_path, workers=1).get_frame(0)
    assert any(a.kind == "polyline2d" and np.allclose(a.points[0], [10, 100])
               for a in parsed.annotations)
    assert any(a.kind == "polyline" and np.allclose(a.points[0], [1, 0, 5])
               for a in parsed.annotations)


def test_one_image_cannot_be_claimed_by_two_camera_names(tmp_path):
    _write_image(tmp_path, "images/shared.jpg")
    _write_json(tmp_path, "frames.json", {"frames": [
        {"cams": {"front": {"intrinsic": K.tolist()}, "rear": {"intrinsic": K.tolist()}},
         "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]}
        for _ in range(2)]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    for i in range(2):
        frame = ds.get_frame(i)
        assert len(frame.cameras) == 2
        found = [ds.find_image(frame, cam) for cam in frame.cameras]
        assert found.count("images/shared.jpg") <= 1
    assert all(ds.get_frame(i).timestamp is None for i in range(2))


@pytest.mark.parametrize("unit,value", [("s", STAMP), ("ms", STAMP * 1000),
                                       ("us", STAMP * 1_000_000), ("ns", STAMP * 1_000_000_000)])
def test_filename_timestamp_fallback_and_explicit_timestamp_preservation(tmp_path, unit, value):
    _write_image(tmp_path, "images/front.jpg")
    _write_json(tmp_path, f"{int(value)}.json", {
        "image": "images/front.jpg", "conventions": {"time_unit": unit}})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.get_frame(0).timestamp == pytest.approx(STAMP)

    _write_json(tmp_path, "explicit.json", {"image": "images/front.jpg", "timestamp": 123.25})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2
    assert ds.get_frame(1).timestamp == pytest.approx(123.25)
    assert ds.get_frame(1).conventions["time_unit"] == "auto"


def test_raw_image_is_ranked_over_render_result_and_visual_copies(tmp_path):
    _write_image(tmp_path, "raw/front.jpg")
    for directory in ("render", "visual", "results", "projection_results"):
        _write_image(tmp_path, f"{directory}/front.jpg")
    _write_json(tmp_path, "1740691505.0.json", {
        "cameras": [{"name": "front", "intrinsic": K.tolist()}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    frame = ds.get_frame(0)
    assert ds.find_image(frame, "front") == "raw/front.jpg"


def test_sensor_only_pairs_chronologically_and_keeps_unmatched_images(tmp_path):
    stamps = (1780474138.6500697, 1780474171.1500697, 1780474430.15007)
    for i, stamp in enumerate(stamps):
        _write_image(tmp_path, f"imgs/{stamp:.7f}.png")
        (tmp_path / "pc").mkdir(exist_ok=True)
        (tmp_path / f"pc/{stamp:.7f}.pcd").write_bytes(b"placeholder")
    _write_image(tmp_path, "imgs/1780474500.0.png")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 4, ds.skipped
    assert [r.timestamp for r in ds.frames] == pytest.approx([*stamps, 1780474500.0])
    assert [len(r.lidars) for r in ds.frames] == [1, 1, 1, 0]
    assert ds.index_info["timestamp_pairing"] is True
    assert ds.index_info["image_only"] is False
    for i in range(4):
        frame = ds.get_frame(i)
        cam = next(iter(frame.cameras))
        ds.image_name(frame, cam)
        if frame.lidars:
            ds.lidar_name(frame, next(iter(frame.lidars)))


def test_pairing_rejects_duplicate_and_equidistant_cloud_timestamps():
    image = ["imgs/1740691505.0.jpg"]
    assert rig.pair_streams(image, ["pc/1740691505.0.pcd"])[0]["cloud"].endswith(".pcd")
    assert rig.pair_streams(image, ["pc/1740691504.8.pcd", "pc/1740691505.2.pcd"]) == []
    assert rig.pair_streams(image, ["pc/1740691505.0.pcd", "pc/1740691505.0.pcd"]) == []
    assert rig.pair_streams(["imgs/1740691505.0.jpg", "imgs/1740691505.0.png"],
                            ["pc/1740691505.0.pcd"]) == []


def test_pairing_isolates_sequences_and_supports_single_nested_streams():
    images = ["clipA/imgs/1740691505.0.jpg", "clipB/imgs/1740691505.0.jpg"]
    clouds = ["clipA/pc/1740691505.0.pcd", "clipB/pc/1740691505.0.pcd"]
    assert {p["image"].split("/")[0] for p in rig.pair_streams(images, clouds)} == {"clipA", "clipB"}
    assert rig.pair_streams(["clip/imgs/1740691505.0.jpg"], ["clip/data/pc/1740691505.0.pcd"])
    assert rig.pair_streams(["clipA/imgs/1740691505.0.jpg"], ["clipB/pc/1740691505.0.pcd"]) == []
    assert rig.pair_streams(["clip/imgs/1740691505.0.jpg"], ["clip/pc/1740691505.0.pcd"],
                            tolerance=0.2)


def test_pairing_skips_rendered_images():
    images = ["clip/imgs/1740691505.0.jpg", "clip/render/imgs/1740691505.0.jpg"]
    clouds = ["clip/pc/1740691505.0.pcd"]
    pairs = rig.pair_streams(images, clouds)
    assert len(pairs) == 1 and pairs[0]["image"] == "clip/imgs/1740691505.0.jpg"


def test_rig_frame_snapshots_keep_chronological_unique_image_assignments(tmp_path):
    def build():
        ds = open_dataset(tmp_path, workers=1)
        refs = ds._rig_frames()
        return ds, refs, [ds._rig_doc(r.json_name[len("@rig:"):]) for r in refs]

    _write_json(tmp_path, "clip/calib/front.json", {
        "intrinsic": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False})
    _write_json(tmp_path, "clip/calib/rear.json", {
        "intrinsic": _calib_list(fx=900.0, n=1)[0]["camera_internal"], "rowMajor": False})
    for stamp in (1740691505000000000, 1740691506000000000):
        _write_image(tmp_path, f"clip/front/{stamp}.jpg")
        _write_image(tmp_path, f"clip/rear/{stamp}.jpg")
    ds, refs, docs = build()
    assert ds.index_info["rig_only"] is True
    assert [r.timestamp for r in refs] == pytest.approx([STAMP, STAMP + 1])
    assert [[c["image"].split("/")[-1] for c in d["cameras"]] for d in docs] == [
        ["1740691505000000000.jpg", "1740691505000000000.jpg"],
        ["1740691506000000000.jpg", "1740691506000000000.jpg"]]
    assert all(len(c["cameras"]) == 2 for c in docs)


def test_image_only_fallback_is_grouped_and_chronological():
    refs = _image_frames(["seq/front/1740691506.0.jpg", "seq/front/1740691505.0.jpg",
                          "seq/rear/1740691505.0.jpg"])
    assert [r.timestamp for r in refs] == pytest.approx([STAMP, STAMP + 1])
    assert refs[0].cameras == ["front", "rear"]


def test_bev_shared_calibration_list_creates_no_frames_and_preserves_identities(tmp_path):
    name = _write_json(tmp_path, "clip/calib/calibration.json", _calib_list())
    for i in range(2):
        for stamp in (1740691505000000000, 1740691506000000000):
            _write_image(tmp_path, f"clip/image{i}/{stamp}.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    assert ds.frames[0].cameras == ["image0", "image1"]
    cams = ds._calib_map()[name]
    assert [c["name"] for c in cams] == ["image0", "image1"]
    for frame in (ds.get_frame(i) for i in range(2)):
        assert set(frame.cameras) == {"image0", "image1"}
        assert all(np.allclose(s.camera.K, K) for s in frame.cameras.values())
        assert all(s.camera.model == "fisheye" for s in frame.cameras.values())
    assert all(name != r.json_name for r in ds.frames)


def test_per_timestamp_shared_calibration_changes_intrinsics(tmp_path):
    for stamp, fx in ((1740691505000000000, 700.0), (1740691506000000000, 900.0)):
        _write_json(tmp_path, f"clip/calib/{stamp}.json", _calib_list(fx))
        for i in range(2):
            _write_image(tmp_path, f"clip/image{i}/{stamp}.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    assert [ds.get_frame(i).cameras["image0"].camera.K[0, 0] for i in range(2)] == pytest.approx([700, 900])
    assert ds.rigs()[0].cameras_at(1740691506.0)[0]["intrinsic"][0] == pytest.approx(900)
    assert ds.rigs()[0].cameras_at(1740691507.0) == []


def test_duplicate_timestamp_shared_calibrations_are_not_selected(tmp_path):
    for suffix, fx in (("a", 700.0), ("b", 900.0)):
        _write_json(tmp_path, f"clip/calib/{suffix}_1740691505000000000.json", _calib_list(fx))
    _write_image(tmp_path, "clip/image0/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.calib_files()) == 2
    assert ds.rigs()[0].cameras_at(1740691505.0) == []
    assert ds.rigs()[0].frame_times() == [1740691505.0]
    assert len(ds.frames) == 1
    assert ds.frames[0].cameras == ["image0"]
    assert ds.get_frame(0).cameras["image0"].camera is None


def test_calibration_named_json_with_real_payload_stays_a_frame(tmp_path):
    _write_image(tmp_path, "front.jpg")
    _write_json(tmp_path, "calibration_1740691505.json", {
        "image": "front.jpg", "intrinsic": K.tolist(),
        "annotations": [{"type": "box2d", "bbox": [10, 20, 30, 40]}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].json_name == "calibration_1740691505.json"


def test_csv_artifact_sensor_name_falls_back_to_camera_file_identity(tmp_path):
    fx = 812.5
    intrinsic = [[fx, 0, 320], [0, fx, 240], [0, 0, 1]]
    _write_json(tmp_path, "clip/calib/camera_10.0.129.11.json", {
        "camera_id": "11", "sensor_name": "10.0.129.11_merge.csv", "camera_internal": intrinsic,
        "camera_external": T.tolist(), "rowMajor": False})
    _write_image(tmp_path, "clip/10.0.129.11/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].cameras == ["10.0.129.11"]
    assert ds.get_frame(0).cameras["10.0.129.11"].camera.K[0, 0] == pytest.approx(fx)


def test_generic_camera_prefix_only_matches_unique_image_stream():
    def stream(name):
        return rig.Stream(name, [f"{name}/1740691505.0.jpg"])
    streams = [stream("10.0.129.11"), stream("rear")]
    assert rig.Rig._match("camera_10.0.129.11", streams, set()) is streams[0]
    assert rig.Rig._match("camera_01", [stream("camera_01"), stream("01")], set()) is None
    only = stream("camera_01")
    assert rig.Rig._match("camera_01", [only], set()) is only


def test_filename_timestamp_ignores_parent_directory_and_preserves_decimal_stem():
    assert rig.stamp_of("1740691505/frame.json") is None
    assert rig.stamp_of("1740691505/front_1740691506.25.json") == pytest.approx(1740691506.25)
    assert rig.stamp_of("1740691505/1740691506.25.json") == pytest.approx(1740691506.25)


def test_dotted_identity_stems_keep_full_identity_and_json_suffix_is_dropped():
    # 10.0.129.11.json 里的点属于身份，只有真正的 .json 才是扩展名。
    assert rig._stem("clip/calib/10.0.129.11.json") == "10.0.129.11"
    assert rig._stem("clip/calib/camera_10.0.129.11.json") == "10.0.129.11"
    # 无扩展名的纯小数 IP 身份同样不能被 splitext 截断成 10.0.129。
    assert rig._stem("clip/calib/10.0.129.11") == "10.0.129.11"
    assert not rig._is_generic_name(rig._stem("clip/calib/10.0.129.11.json"))
    # 无扩展名的纯小数 IP 身份同样不能被 splitext 截断成 10.0.129。
    assert rig._stem("clip/calib/10.0.129.11") == "10.0.129.11"
    # 无扩展名的时间戳文件名只会是通用身份，不能冒充真实相机名。
    assert rig._is_generic_name(rig._stem("clip/calib/1740691505.25"))


def test_plain_ip_calibration_filename_matches_its_own_image_stream(tmp_path):
    _write_json(tmp_path, "clip/calib/10.0.129.11.json", {
        "camera_id": "11", "sensor_name": "10.0.129.11_merge.csv",
        "camera_internal": _calib_list(n=1)[0]["camera_internal"],
        "camera_external": T.tolist(), "rowMajor": False})
    _write_image(tmp_path, "clip/10.0.129.11/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].cameras == ["10.0.129.11"]
    assert ds.rigs()[0].unmatched == []
    assert ds.get_frame(0).cameras["10.0.129.11"].camera.K[0, 0] == pytest.approx(800)


def test_arbitrary_calibration_does_not_match_unrelated_image_streams():
    def stream(name):
        return rig.Stream(name, [f"{name}/1740691505.0.jpg"])
    streams = [stream("front"), stream("rear")]
    assert rig.Rig._match("mystery", streams, set()) is None
    assert rig.Rig._match("front", [stream("images")], set()) is None


def test_same_timestamp_calibration_does_not_cross_clips(tmp_path):
    for clip, fx in (("clipA", 700.0), ("clipB", 900.0)):
        _write_json(tmp_path, f"{clip}/calib/calib/1740691505000000000.json", {
            "camera_internal": _calib_list(fx)[0]["camera_internal"],
            "camera_external": _calib_list(fx)[0]["camera_external"], "rowMajor": False})
        _write_json(tmp_path, f"{clip}/annotations/1740691505000000000.json", {
            "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
        _write_image(tmp_path, f"{clip}/images/front/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    by_seq = {ds.frames[i].sequence.split("/")[0]: ds.get_frame(i) for i in range(2)}
    assert by_seq["clipA"].cameras["front"].camera.K[0, 0] == pytest.approx(700)
    assert by_seq["clipB"].cameras["front"].camera.K[0, 0] == pytest.approx(900)


def test_ambiguous_untimed_shared_calibration_skips_annotation_only_frame(tmp_path):
    for suffix, fx in (("a", 700.0), ("b", 900.0)):
        _write_json(tmp_path, f"clip/calib/{suffix}.json", _calib_list(fx))
    for i in range(2):
        _write_image(tmp_path, f"clip/image{i}/1740691505000000000.jpg")
    name = _write_json(tmp_path, "clip/annotations/frame.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.calib_files()) == 2
    assert ds.rigs()[0].cameras_at(None) == []
    assert ds._calib_entry(name) is None
    assert not any(r.json_name == name for r in ds.frames)
    assert all(r.json_name.startswith("@") and r.cameras == ["image0", "image1"] for r in ds.frames)
    assert (name, "没有相机或雷达") in ds.skipped
    for frame in (ds.get_frame(i) for i in range(len(ds.frames))):
        assert all(sensor.camera is None for sensor in frame.cameras.values())


def test_annotation_only_frame_selects_exact_timestamp_shared_calibration(tmp_path):
    expected = {}
    for stamp, fx in ((1740691505000000000, 700.0), (1740691506000000000, 900.0)):
        name = _write_json(tmp_path, f"clip/calib/{stamp}.json", _calib_list(fx))
        expected[stamp / 1e9] = (name, fx)
        for i in range(2):
            _write_image(tmp_path, f"clip/image{i}/{stamp}.jpg")
        _write_json(tmp_path, f"clip/annotations/{stamp}.json", {
            "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    for i, ref in enumerate(ds.frames):
        name, fx = expected[ref.timestamp]
        assert ds._calib_entry(ref.json_name)[0] == name
        assert ds.get_frame(i).cameras["image0"].camera.K[0, 0] == pytest.approx(fx)


def test_ambiguous_shared_calibration_does_not_suppress_single_camera_calibration(tmp_path):
    for suffix in ("a", "b"):
        _write_json(tmp_path, f"clip/shared/{suffix}_1740691505000000000.json", _calib_list())
    _write_json(tmp_path, "clip/calib/front.json", {
        "intrinsic": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False})
    _write_image(tmp_path, "clip/front/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.get_frame(0).cameras["front"].camera.K[0, 0] == pytest.approx(700)
    assert ds.rigs()[0].cameras_at(1740691505.0)[0]["name"] == "front"


def test_ambiguous_shared_calibration_keeps_annotation_single_camera_fallback(tmp_path):
    for suffix in ("a", "b"):
        _write_json(tmp_path, f"clip/shared/{suffix}_1740691505000000000.json", _calib_list())
    _write_json(tmp_path, "clip/calib/front.json", {
        "intrinsic": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False})
    _write_image(tmp_path, "clip/front/1740691505000000000.jpg")
    name = _write_json(tmp_path, "clip/annotations/1740691505000000000.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert ds._calib_entry(name)[0] == "clip/calib/front.json"
    ref = next(r for r in ds.frames if r.json_name == name)
    assert ds.get_frame(ds.frames.index(ref)).cameras["front"].camera.K[0, 0] == pytest.approx(700)


def test_scoped_calibration_without_timestamp_match_does_not_borrow_from_another_clip(tmp_path):
    _write_json(tmp_path, "clipA/calib/front_1740691505000000000.json", {
        "intrinsic": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False})
    _write_json(tmp_path, "clipB/calib/front.json", {
        "intrinsic": _calib_list(fx=900.0, n=1)[0]["camera_internal"], "rowMajor": False})
    for clip in ("clipA", "clipB"):
        _write_json(tmp_path, f"{clip}/annotations/1740691506000000000.json", {
            "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
        _write_image(tmp_path, f"{clip}/front/1740691506000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    by_seq = {ds.frames[i].sequence: ds.get_frame(i) for i in range(2)}
    assert by_seq["clipA"].cameras["front"].camera.K[0, 0] == pytest.approx(700)
    assert by_seq["clipB"].cameras["front"].camera.K[0, 0] == pytest.approx(900)
    assert ds._calib_entry("clipA/annotations/1740691506000000000.json")[0] == "clipA/calib/front_1740691505000000000.json"


def test_rig_frames_do_not_borrow_timestamp_calibration_from_another_clip(tmp_path):
    for clip, stamp, fx in (("clipA", 1740691505000000000, 700.0),
                            ("clipB", 1740691506000000000, 900.0)):
        _write_json(tmp_path, f"{clip}/calib/front_{stamp}.json", {
            "intrinsic": _calib_list(fx=fx, n=1)[0]["camera_internal"], "rowMajor": False})
        _write_image(tmp_path, f"{clip}/front/1740691506000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert ds.index_info.get("rig_only") is True, ds.skipped
    assert {rg.scope for rg in ds.rigs()} == {"clipA", "clipB"}
    assert len(ds.frames) == 2, ds.skipped
    by_seq = {ds.frames[i].sequence: ds.get_frame(i) for i in range(2)}
    # clipA 的作用域标定没有匹配时刻时，只保留自己的静态内参，不借用 clipB 的同帧标定。
    assert by_seq["clipA"].cameras["front"].camera.K[0, 0] == pytest.approx(700)
    assert by_seq["clipB"].cameras["front"].camera.K[0, 0] == pytest.approx(900)
    assert ds._calib_entry("clipA/annotations/1740691506000000000.json")[0] == \
        "clipA/calib/front_1740691505000000000.json"


def test_generic_single_camera_calibration_matches_only_unique_stream(tmp_path):
    _write_json(tmp_path, "clip/calib/calib.json", {
        "intrinsic": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False})
    _write_image(tmp_path, "clip/images/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].cameras == ["images"]
    assert ds.get_frame(0).cameras["images"].camera.K[0, 0] == pytest.approx(700)


def test_root_shared_calibration_applies_to_frame_in_subdirectory(tmp_path):
    _write_json(tmp_path, "calib.json", {"rig": {"front": {
        "intrinsic_matrix": _calib_list(fx=700.0, n=1)[0]["camera_internal"], "rowMajor": False}}})
    _write_image(tmp_path, "annotations/front.jpg")
    _write_json(tmp_path, "annotations/frame.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds._calib_entry("annotations/frame.json")[0] == "calib.json"
    assert ds.get_frame(0).cameras["front"].camera.K[0, 0] == pytest.approx(700)


def test_metadata_only_camera_json_is_not_a_frame(tmp_path):
    _write_json(tmp_path, "clip/calib/camera_10.0.129.11.json", {
        "camera_id": "11", "sensor_name": "10.0.129.11_merge.csv",
        "camera_internal": _calib_list(n=1)[0]["camera_internal"],
        "camera_external": T.tolist(), "rowMajor": False})
    _write_image(tmp_path, "clip/10.0.129.11/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].json_name.startswith("@")
    assert ds.frames[0].cameras == ["10.0.129.11"]
    assert ds.get_frame(0).cameras["10.0.129.11"].camera.K[0, 0] == pytest.approx(800)


def test_metadata_only_camera_json_does_not_override_real_stream_name(tmp_path):
    _write_json(tmp_path, "clip/camera/front.json", {
        "camera_id": "11", "sensor_name": "10.0.129.11_merge.csv",
        "camera_internal": _calib_list(n=1)[0]["camera_internal"],
        "camera_external": T.tolist(), "rowMajor": False})
    _write_image(tmp_path, "clip/10.0.129.11/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].cameras == ["front"]
    assert ds._calib_map()["clip/camera/front.json"][0]["name"] == "front"


def test_generic_calibration_filename_keeps_meaningful_sensor_name(tmp_path):
    _write_json(tmp_path, "clip/calib/calib.json", {
        "sensor_name": "front",
        "camera_internal": _calib_list(fx=700.0, n=1)[0]["camera_internal"],
        "camera_external": T.tolist(), "rowMajor": False})
    for name in ("front", "rear"):
        _write_image(tmp_path, f"clip/{name}/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert "front" in ds.frames[0].cameras
    assert ds._calib_map()["clip/calib/calib.json"][0]["name"] == "front"
    assert [(name, stream.name) for name, _, stream in ds.rigs()[0].links] == [("front", "front")]
    assert ds.get_frame(0).cameras["front"].camera.K[0, 0] == pytest.approx(700)


def test_generic_calibration_filename_does_not_steal_another_calibration_identity(tmp_path):
    for name, fx in (("front", 700.0), ("rear", 900.0)):
        _write_json(tmp_path, f"clip/calib/{name}.json", {
            "intrinsic": _calib_list(fx=fx, n=1)[0]["camera_internal"], "rowMajor": False})
    # 通用文件名即使带相同传感器 ID，也不能覆盖同目录里已有的 front 标定。
    _write_json(tmp_path, "clip/calib/calib.json", {
        "sensor_name": "front",
        "intrinsic": _calib_list(fx=750.0, n=1)[0]["camera_internal"], "rowMajor": False})
    for name in ("front", "rear"):
        _write_image(tmp_path, f"clip/{name}/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert [c["name"] for c in ds._calib_map()["clip/calib/front.json"]] == ["front"]
    # _calib_map 保留文档身份，rig 构建时不能让通用文件名抢走已有的 front 标定。
    assert [c["name"] for c in ds._calib_map()["clip/calib/calib.json"]] == ["front"]
    links = {name: stream.name for name, _, stream in ds.rigs()[0].links}
    assert links == {"front": "front", "rear": "rear"}
    assert ds.rigs()[0].unmatched == ["calib"]
    assert ds.get_frame(0).cameras["front"].camera.K[0, 0] == pytest.approx(700)
    assert ds.get_frame(0).cameras["rear"].camera.K[0, 0] == pytest.approx(900)


def test_flat_calibration_list_without_images_is_not_a_frame(tmp_path):
    _write_json(tmp_path, "clip/calib/calibration.json", _calib_list())
    _write_image(tmp_path, "clip/front/1740691505000000000.jpg")
    _write_json(tmp_path, "clip/annotations/1740691505000000000.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].json_name == "clip/annotations/1740691505000000000.json"
    assert ds._calib_map()["clip/calib/calibration.json"][0]["name"] == "image0"


def test_top_level_camera_identity_map_preserves_all_entries(tmp_path):
    entries = {f"image{i}": {"camera_internal": _calib_list(n=1)[0]["camera_internal"],
                             "camera_external": T.tolist(), "rowMajor": False} for i in range(3)}
    _write_json(tmp_path, "clip/calib/calibration.json", entries)
    for i in range(3):
        _write_image(tmp_path, f"clip/image{i}/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert set(ds.get_frame(0).cameras) == {"image0", "image1", "image2"}
    assert [c["name"] for c in ds._calib_map()["clip/calib/calibration.json"]] == [
        "image0", "image1", "image2"]


def test_v2x_nested_intrinsic_and_distortion_remain_separate(tmp_path):
    _write_json(tmp_path, "clip/calib/camera_10.0.129.11.json", {
        "sensor_name": "10.0.129.11_merge.csv", "camera_id": "11",
        "intrinsic": {"fx": 6269.04, "fy": 5903.36, "cx": 2045.69, "cy": 1166.91},
        "distortion": {"k1": -0.045848, "k2": -0.849341, "k3": 0.0, "p1": -0.023623, "p2": 0.00116},
        "R": T[:3, :3].tolist(), "T": T[:3, 3].reshape(3, 1).tolist()})
    _write_image(tmp_path, "clip/10.0.129.11/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    camera = ds.get_frame(0).cameras["10.0.129.11"].camera
    assert camera.K[0, 0] == pytest.approx(6269.04)
    assert np.allclose(camera.dist[:5], [-0.045848, -0.849341, -0.023623, 0.00116, 0.0])


def test_root_frame_does_not_borrow_a_child_clip_calibration(tmp_path):
    for clip, fx in (("clipA", 700.0), ("clipB", 900.0)):
        _write_json(tmp_path, f"{clip}/calib/front.json", {
            "intrinsic": _calib_list(fx=fx, n=1)[0]["camera_internal"], "rowMajor": False})
        _write_image(tmp_path, f"{clip}/front/1740691505000000000.jpg")
    _write_json(tmp_path, "1740691505000000000.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    ds = open_dataset(tmp_path, workers=1)
    assert ds._calib_entry("1740691505000000000.json") is None
    assert not any(r.json_name == "1740691505000000000.json" for r in ds.frames)


def test_unrelated_sibling_calibration_is_not_a_global_fallback(tmp_path):
    for clip, fx in (("clipA", 700.0), ("clipB", 900.0)):
        _write_json(tmp_path, f"{clip}/calib/front.json", {
            "intrinsic": _calib_list(fx=fx, n=1)[0]["camera_internal"], "rowMajor": False})
        _write_json(tmp_path, f"{clip}/annotations/1740691506000000000.json", {
            "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
        _write_image(tmp_path, f"{clip}/front/1740691506000000000.jpg")
    _write_json(tmp_path, "unrelated/annotations/1740691505000000000.json", {
        "objects": [{"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]})
    _write_image(tmp_path, "unrelated/front/1740691505000000000.jpg")
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 2, ds.skipped
    assert ds._calib_entry("unrelated/annotations/1740691505000000000.json") is None
    assert ("unrelated/annotations/1740691505000000000.json", "没有相机或雷达") in ds.skipped


def test_frame_contract_remains_stable_after_probe_image_claims_are_consumed(tmp_path):
    _write_image(tmp_path, "front.jpg")
    _write_json(tmp_path, "frame.json", {"cameras": [{"name": "front", "intrinsic": K.tolist()}]})
    ds = open_dataset(tmp_path, workers=1)
    assert ds._calib_entry("frame.json") is None
    frame = ds.get_frame(0)
    assert ds.find_image(frame, "front") == "front.jpg"
    assert ds.find_image(frame, "front") == "front.jpg"


def test_calibration_with_matching_annotation_is_not_skipped_as_shared_calibration(tmp_path):
    _write_image(tmp_path, "front.jpg")
    _write_json(tmp_path, "calibration.json", {
        "cameras": {"front": {"image": "front.jpg", "intrinsic": K.tolist()}},
        "annotations": [{"type": "box2d", "camera": "front", "bbox": [10, 20, 30, 40]}]})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 1, ds.skipped
    assert ds.frames[0].json_name == "calibration.json"
    assert not any(name == "calibration.json" for name, _ in ds.skipped)


def test_numeric_camera_stream_matching_is_exact_and_ambiguous_prefixes_are_rejected():
    def stream(name):
        return rig.Stream(name, [f"{name}/1740691505.0.jpg"])
    streams = [stream("front"), stream("rear")]
    assert rig.Rig._match("123", streams, set()) is None
    assert rig.Rig._match("front", streams, set()) is streams[0]
    assert rig.Rig._match("center", streams, set()) is streams[0]
    assert rig.Rig._match("right", streams, set()) is None
    numeric = [stream("01"), stream("02")]
    assert rig.Rig._match("", numeric, set()) is None
    assert rig.Rig._match("", numeric[:1], set()) is numeric[0]
    assert rig.Rig._match("1", numeric, set()) is None


def test_large_listing_json_with_local_images_is_not_dropped(tmp_path):
    for i in range(25):
        _write_image(tmp_path, f"local/{i}.jpg")
    rows = [{"image": f"/remote/{i}.jpg", "objects": [
        {"class": "car", "center": [10, 0, 1], "size": [4, 2, 1.5], "yaw": 0}]} for i in range(25)]
    _write_json(tmp_path, "listing.json", {"frames": rows})
    _write_json(tmp_path, "single.json", {"image": "local/0.jpg"})
    ds = open_dataset(tmp_path, workers=1)
    assert len(ds.frames) == 26, ds.skipped
    assert sum(r.json_name == "listing.json" for r in ds.frames) == 25
    assert not any(name == "listing.json" for name, _ in ds.skipped)

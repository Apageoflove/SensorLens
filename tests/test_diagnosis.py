"""投影诊断的合成回归：只使用内存/pytest 临时数据，不读取真实业务数据。"""
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image

from sensorlens import diagnosis
from sensorlens.autocalib import for_dataset
from sensorlens.correction import compose_fix, matrix_preview_fix, overrides_for
from sensorlens.dataset import Dataset, FrameRef
from sensorlens.decisions import Decisions
from sensorlens.diagnosis import diagnose
from sensorlens.geometry import inv_T, transform_points
from sensorlens.pointcloud import write_pcd
from sensorlens.render import Timing, overlay
from sensorlens.schema import R_BODY_OPT, box_corners, parse_frame

K = np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])


class MemoryStore:
    def __init__(self, files):
        self.files = files

    def names(self):
        return list(self.files)

    def read(self, name):
        if name not in self.files:
            raise FileNotFoundError(name)
        return self.files[name]


class SyntheticDataset(Dataset):
    """用标准 parse_frame 构造内存帧，不依赖扫描器/适配器的并行改动。"""

    def __init__(self, docs, files=None):
        docs = docs if isinstance(docs, list) else [docs]
        frames, refs = [], []
        for i, doc in enumerate(docs):
            f = parse_frame(doc)
            f.sequence = doc.get("sequence") or "seq"
            f.frame_id = f.frame_id or f"f{i}"
            frames.append(f)
            refs.append(FrameRef(f"frame{i}.json", 0, f.frame_id, list(f.cameras), list(f.lidars), f.sequence))
        self._synthetic_frames = frames
        super().__init__(MemoryStore(files or {}), index=refs, workers=1)

    def get_frame(self, idx):
        return self._synthetic_frames[idx]


def _dataset(*, size=(64, 48), unknown_size=False, cloud=None, with_3d=False,
             frame_count=1, vary_intrinsic=False):
    buf = io.BytesIO()
    Image.new("RGB", size, (100, 110, 120)).save(buf, "PNG")
    files = {"front.png": buf.getvalue()}
    docs = []
    for i in range(frame_count):
        intrinsic = K * ((i + 1) if vary_intrinsic else 1)
        cam = {"image": "front.png", "intrinsic": intrinsic.tolist(),
               "extrinsic": {"matrix": np.eye(4).tolist()}}
        if not unknown_size:
            cam.update(width=size[0], height=size[1])
        doc = {"frame_id": f"f{i}", "sequence": "seq", "cameras": {"C": cam}}
        if cloud is not None:
            files["top.pcd"] = write_pcd(cloud)
            doc["lidars"] = {"top": {"file": "top.pcd", "extrinsic": {"matrix": np.eye(4).tolist()}}}
        if with_3d:
            doc["annotations"] = [
                {"type": "box3d", "id": "obj", "frame": "C", "label": "car",
                 "center": [0, 0, 10], "size": [2, 2, 2], "box_axes": "camera"},
                {"type": "box2d", "id": "obj", "camera": "C", "label": "car", "bbox": [22, 14, 42, 34]},
            ]
        docs.append(doc)
    ds = SyntheticDataset(docs, files)
    if unknown_size:
        for f in ds._synthetic_frames:
            cs = f.cameras["C"]
            cs.camera = cs.camera.at_size(None, None)
            cs.width = cs.height = None
    return ds


def _frame(ds, idx=0):
    return ds.get_frame(idx)


def _set_decision(ds, record):
    ds.decisions = Decisions(None, None)
    fp = ds.projection_decision(0, "C")[1]
    ds.decisions._load = lambda _path: {fp: record}
    return fp


def test_unknown_camera_resolution_uses_actual_image_without_mutation():
    ds = _dataset(unknown_size=True, with_3d=True)
    f = _frame(ds)
    out = diagnose(ds, 0, "C", sync=False)
    intr = next(c for c in out["checks"] if c["name"] == "内参")
    assert intr["evidence"]["width"] == 64 and intr["evidence"]["height"] == 48
    assert intr["evidence"]["size_source"] == "image"
    assert f.cameras["C"].camera.width is None
    assert out["summary"]["residuals"]["paired_boxes"] == 1
    assert out["summary"]["status"] in ("ok", "suspect", "uncertain")
    json.dumps(out, allow_nan=False)


def test_known_camera_size_does_not_require_image_for_metadata_or_residuals():
    ds = _dataset(with_3d=True)
    ds.store.files.pop("front.png")
    out = diagnose(ds, 0, "C", sync=False)
    intr = next(c for c in out["checks"] if c["name"] == "内参")
    assert intr["status"] == "ok" and intr["evidence"]["size_source"] == "metadata"
    assert out["summary"]["residuals"]["paired_boxes"] == 1
    assert out["summary"]["status"] == "unknown"
    json.dumps(out, allow_nan=False)


def test_sequence_level_decision_and_fingerprint_are_used():
    ds = _dataset(frame_count=2, vary_intrinsic=True)
    rec = {"action": "confirm", "origin": "batch", "batch": "b", "time": "t", "note": "n",
           "fix": {"delta_deg": [0.0, 1.0, 0.0]}}
    fp = _set_decision(ds, rec)
    assert ds.projection_decision(0, "C")[0]["action"] == "confirm"
    assert ds.projection_decision(1, "C")[0]["action"] == "confirm"
    assert ds.projection_decision(1, "C")[1] == fp
    public = {k: rec[k] for k in ("action", "origin", "batch", "time", "note")}
    for idx in (0, 1):
        out = diagnose(ds, idx, "C", sync=False)
        assert out["fingerprint"] == fp
        assert out["decision"] == public


def test_cloud_sampling_is_bounded_deterministic_and_keeps_point_times(monkeypatch):
    cloud = np.column_stack([np.arange(1000, dtype=np.float32), np.zeros(1000),
                             np.full(1000, 10), np.arange(1000, dtype=np.float32)])
    ds = _dataset(cloud=cloud)
    f = _frame(ds)
    f.lidars["top"].timestamp = 10.0
    timing = Timing(ds, f, enabled=True)
    seen = []

    def fake_deskew(points, times, *args):
        seen.append((points.copy(), times.copy()))
        return points, None

    import sensorlens.render as render
    monkeypatch.setattr(render, "deskew", fake_deskew)
    monkeypatch.setattr(Timing, "traj", lambda self: type("Traj", (), {
        "__len__": lambda s: 2, "pose": lambda s, t: np.eye(4)})())
    # 有逐点时间时，抽样必须发生在去畸变之前，而不是之后才截断。
    raw, _ = ds.load_lidar_ex(f, "top")
    raw_t = np.linspace(0.0, 0.1, len(raw))
    monkeypatch.setattr(ds, "load_lidar_ex", lambda frame, name: (raw, raw_t))
    first = diagnosis._residuals(ds, f, "C", timing, max_cloud_points=37)
    second = diagnosis._residuals(ds, f, "C", timing, max_cloud_points=37)
    assert first == second
    assert first["clouds"][0]["total"] == 1000
    assert first["clouds"][0]["used"] == 37 and first["clouds"][0]["sampled"] is True
    assert len(seen[0][0]) == len(seen[0][1]) == 37
    monkeypatch.setattr(ds, "load_lidar_ex", lambda frame, name: (raw, None))
    out = diagnosis._residuals(ds, f, "C", Timing(ds, f, enabled=False), max_cloud_points=37)
    assert out["clouds"][0]["used"] == 37
    empty = diagnosis._residuals(ds, f, "C", Timing(ds, f, enabled=False), max_cloud_points=0)
    assert empty["clouds"] == [] and empty["cloud_sample_limit"] == 0


@pytest.mark.parametrize("value", [-1, 1.5, True, "3"])
def test_invalid_cloud_sample_limit_is_rejected(value):
    ds = _dataset()
    with pytest.raises(ValueError, match="max_cloud_points"):
        diagnose(ds, 0, "C", sync=False, max_cloud_points=value)


def test_automatic_fix_is_used_for_displayed_score_and_preview(monkeypatch):
    cloud = np.array([[0.0, 0.0, 2.0, 1]], dtype=np.float32)
    ds = _dataset(cloud=cloud, with_3d=True)
    auto_fix = {"camera": None, "lidar": None, "lidar_name": None, "delta_deg": [0.0, 1.0, 0.0]}
    monkeypatch.setattr(for_dataset(ds), "get", lambda *args, **kwargs: {
        "fix": auto_fix, "status": "verified"})
    scored = []

    class FakeEvidence:
        method = "box_iou"

        def variants(self):
            yield {}, [], {}
            yield {"camera": {"camera_axes": "ros_body"}}, ["C 相机轴约定改为 ros_body"], {}

        def score(self, ov):
            scored.append(copy.deepcopy(ov))
            return 0.8, 1, 1.0, ""

    monkeypatch.setattr(diagnosis, "prepare", lambda *args, **kwargs: FakeEvidence())
    delta = {"delta_deg": [1.0, 0.0, 0.0], "delta_m": [0.0, 0.0, 0.0], "frame": "camera"}
    out = diagnose(ds, 0, "C", sync=False, manual_delta=delta)
    expected = overrides_for(_frame(ds), "C", {**auto_fix, "manual_delta": delta})
    assert out["projection"]["fix_source"] == "automatic"
    assert out["projection"]["preview_applied"] is True
    assert out["summary"]["score_scope"] == "displayed_projection"
    assert out["summary"]["current"]["scope"] == "displayed_projection"
    assert out["summary"]["raw_current"]["scope"] == "raw_convention_candidates"
    assert scored[-1].keys() == expected.keys()
    assert np.allclose(scored[-1]["C"], expected["C"])
    # 原始点没有前向深度；自动+预览旋转后进入图像并具有正深度。
    assert out["summary"]["residuals"]["clouds"][0]["visible_fraction"] == 1.0
    expected_residuals = diagnosis._residuals(
        ds, _frame(ds), "C", Timing(ds, _frame(ds), enabled=False, overrides=expected))
    assert out["summary"]["residuals"] == expected_residuals
    assert auto_fix == {"camera": None, "lidar": None, "lidar_name": None, "delta_deg": [0.0, 1.0, 0.0]}


def test_absolute_matrix_preview_matches_overlay_and_is_read_only(monkeypatch):
    ds = _dataset(cloud=np.array([[0.0, 0.0, 10.0, 1]], dtype=np.float32), with_3d=True)
    fix = {"delta_deg": [0.0, 1.0, 0.0], "manual_delta": {
        "delta_deg": [1.0, 0.0, 0.0], "delta_m": [0.0, 0.0, 0.0], "frame": "camera"}}
    target = overrides_for(_frame(ds), "C", fix)["C"].copy()
    target[:3, 3] += [0.0, 0.0, 0.25]
    before = copy.deepcopy(fix)
    out = diagnose(ds, 0, "C", sync=False, camera_matrix=target, fix_override=fix,
                   calibration_status="confirmed")
    assert out["projection"]["preview_applied"] is True
    assert out["projection"]["camera_matrix"] == target.tolist()
    assert out["projection"]["manual_delta"] is None
    assert out["projection"]["calibration_status"] == "confirmed"
    assert fix == before
    expected_fix = matrix_preview_fix(fix, target)
    expected_residuals = diagnosis._residuals(
        ds, _frame(ds), "C", Timing(ds, _frame(ds), enabled=False,
                                    overrides=overrides_for(_frame(ds), "C", expected_fix)))
    assert out["summary"]["residuals"] == expected_residuals
    with pytest.raises(ValueError, match="不能同时提供"):
        diagnose(ds, 0, "C", sync=False, camera_matrix=target,
                 manual_delta={"delta_deg": [1, 0, 0]})


def test_manual_preview_and_fix_snapshot_are_read_only(monkeypatch):
    cloud = np.array([[0, 0, 10, 0.5], [0, 0, 10, 1.0], [0, 0, 10, 1.5]], dtype=np.float32)
    ds = _dataset(cloud=cloud, with_3d=True)
    saved_delta = {"delta_deg": [0.0, 2.0, 0.0], "delta_m": [0.0, 0.0, 0.0], "frame": "camera"}
    fix = {"camera": None, "lidar": None, "lidar_name": None,
           "delta_deg": [0.0, 1.0, 0.0], "manual_delta": saved_delta}
    rec = {"action": "confirm", "origin": "batch", "fix": fix}
    fp = _set_decision(ds, rec)
    before_fix = copy.deepcopy(fix)
    before_record = copy.deepcopy(ds.decisions._load(ds.decisions.batch_file))
    frame_before = _frame(ds).cameras["C"].T_parent_sensor.copy()
    delta = {"delta_deg": [0.0, 0.0, 0.0], "delta_m": [0.0, 10.0, 0.0], "frame": "parent"}
    preview = diagnose(ds, 0, "C", sync=False, manual_delta=delta, fix_override=fix)
    assert preview["projection"]["read_only"] is True and preview["projection"]["preview_applied"] is True
    assert preview["projection"]["fix_source"] == "override"
    assert preview["summary"]["residuals"]["clouds"][0]["visible_fraction"] == 0.0
    assert preview["summary"]["score_scope"] == "displayed_projection"
    assert fix == before_fix
    assert ds.decisions._load(ds.decisions.batch_file) == before_record
    assert np.array_equal(_frame(ds).cameras["C"].T_parent_sensor, frame_before)

    # 用明确的相机几何证明 compose_fix 的叠加顺序真的进入残差计算。
    f = _frame(ds)
    expected = overrides_for(f, "C", compose_fix(fix, delta))["C"]
    translation = overrides_for(f, "C", compose_fix(fix, None))["C"] - expected
    assert np.allclose(translation[:3, 3], [0.0, -10.0, 0.0])
    assert np.allclose(translation[:3, :3], 0.0)
    assert not np.allclose(expected, overrides_for(f, "C", compose_fix(fix, None))["C"])
    timing = Timing(ds, f, enabled=False, overrides={"C": expected})
    assert np.allclose(timing.T("C", "ego"), inv_T(expected))
    points = box_corners([0, 0, 10], [2, 2, 2], R_BODY_OPT) @ expected[:3, :3].T + expected[:3, 3]
    f.annotations[0].frame = "ego"
    f.annotations[0].points = points
    residuals = diagnosis._residuals(ds, f, "C", timing)
    assert residuals["paired_boxes"] == 1
    uv, _, valid = f.cameras["C"].camera.project(transform_points(inv_T(expected), points))
    assert valid.any()
    target = f.annotations[1].points.mean(axis=0)
    center = uv[valid].mean(axis=0)
    width = max(1.0, float(np.ptp(f.annotations[1].points[:, 0])))
    height = max(1.0, float(np.ptp(f.annotations[1].points[:, 1])))
    outside = max(0.0, target[0] - center[0] - width / 2, center[0] - target[0] - width / 2,
                  target[1] - center[1] - height / 2, center[1] - target[1] - height / 2)
    assert residuals["box_center_outside_mean_px"] == round(float(outside), 4)
    assert residuals["max_cloud_visible_fraction"] == 0.0
    assert residuals["clouds"][0]["used"] == 3

    monkeypatch.setattr(ds, "annotation_yaw", lambda *args, **kwargs: None)
    ov = overlay(ds, f, "C", sync=False, lidars=False, auto_calib=False,
                 fix_override=fix, manual_delta=delta)
    assert not ov["warnings"]
    assert any(a["kind"] == "box2d" for a in ov["annotations"])
    assert all(a["kind"] == "box2d" for a in ov["annotations"] if a.get("camera") == "C")
    assert ov["calib"]["preview"] is True
    assert ov["calib"]["manual_delta"] == delta
    # 默认诊断没有临时预览，也不会自动应用/持久化 preview。
    plain = diagnose(ds, 0, "C", sync=False)
    assert plain["projection"]["manual_delta"] is None and not plain["projection"]["preview_applied"]
    assert plain["projection"]["fix_source"] == "decision"
    assert plain["summary"]["score_scope"] == "displayed_projection"
    assert plain["summary"]["residuals"]["clouds"][0]["visible_fraction"] == 1.0
    assert fix == before_fix
    assert ds.decisions._load(ds.decisions.batch_file) == before_record
    assert ds.projection_decision(0, "C")[1] == fp


def test_residuals_are_computed_once_when_image_evidence_exists(monkeypatch):
    ds = _dataset(cloud=np.array([[0, 0, 10, 1]], dtype=np.float32), with_3d=True)
    calls = []
    real = diagnosis._residuals

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(diagnosis, "_residuals", counted)
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["method"] == "depth_edges"
    assert len(calls) == 1


def test_empty_evidence_has_structured_unknown_result():
    ds = _dataset()
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["status"] == "unknown"
    assert out["summary"]["current"] is None and out["summary"]["best"] is None
    assert out["summary"]["residuals"]["paired_boxes"] == 0
    assert out["summary"]["residuals"]["clouds"] == []
    evidence = next(c for c in out["checks"] if c["name"] == "图像证据")
    assert evidence["status"] == "unknown" and "没有点云" in evidence["detail"]
    assert any("不能把低分" in c["summary"] for c in out["likely_causes"])
    json.dumps(out, allow_nan=False)


def test_low_score_is_uncertain_not_a_direct_error(monkeypatch):
    ds = _dataset(with_3d=True)
    _set_decision(ds, {"action": "keep_original", "origin": "batch", "fix": None})

    class FlatEvidence:
        method = "box_iou"

        def variants(self):
            yield {}, [], {}
            yield {"camera": {"camera_axes": "ros_body"}}, ["C 相机轴约定改为 ros_body"], {}

        def score(self, ov):
            return (0.0, 1, 1.0, "") if not ov else (0.1, 1, 1.0, "")

    monkeypatch.setattr(diagnosis, "prepare", lambda *args, **kwargs: FlatEvidence())
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["status"] == "uncertain"
    assert out["summary"]["current"]["score"] == 0.0
    assert out["summary"]["residuals"]["paired_boxes"] == 1
    assert out["projection"]["score_basis"] == "displayed_projection"
    assert not any(c["kind"] == "direction" for c in out["likely_causes"])
    assert any("不能把低分" in c["summary"] for c in out["likely_causes"])

    class BetterEvidence(FlatEvidence):
        def score(self, ov):
            # 原始约定候选没有改动，但 displayed fix 会产生显式相机覆盖。
            return (0.0, 1, 1.0, "") if "C" in ov else (0.8, 1, 1.0, "")

    monkeypatch.setattr(diagnosis, "prepare", lambda *args, **kwargs: BetterEvidence())
    fix = {"camera": {"camera_axes": "opencv"}, "lidar": None, "lidar_name": None}
    out = diagnose(ds, 0, "C", sync=False, fix_override=fix)
    assert out["summary"]["status"] == "suspect"
    assert out["summary"]["current"]["score"] == 0.0
    assert any(c["kind"] == "projection" for c in out["likely_causes"])

    class DirectionEvidence(FlatEvidence):
        def variants(self):
            yield {}, [], {}
            yield {"camera": {"camera_axes": "ros_body"}}, ["C 相机轴约定改为 ros_body"], {"C": np.eye(4)}

        def score(self, ov):
            # 第二个候选约定有改动；displayed 无修正，因此也是空覆盖。
            return (0.0, 1, 1.0, "") if not ov else (0.8, 1, 1.0, "")

    monkeypatch.setattr(diagnosis, "prepare", lambda *args, **kwargs: DirectionEvidence())
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["status"] == "suspect"
    assert any(c["kind"] == "direction" for c in out["likely_causes"])


def test_verdict_uses_unrounded_scores(monkeypatch):
    ds = _dataset(with_3d=True)
    _set_decision(ds, {"action": "keep_original", "origin": "batch", "fix": None})
    # 原始约定 0.39996、另一约定 0.40004、展示快照 0.39996：四舍五入后都等于参考线 0.4。
    values = iter([(0.39996, 1, 1.0, ""), (0.40004, 1, 1.0, ""), (0.39996, 1, 1.0, "")])

    class BoundaryEvidence:
        method = "box_iou"

        def variants(self):
            yield {}, [], {}
            yield {"camera": {"camera_axes": "ros_body"}}, ["C 相机轴约定改为 ros_body"], {"C": np.eye(4)}

        def score(self, ov):
            return next(values)

    monkeypatch.setattr(diagnosis, "prepare", lambda *args, **kwargs: BoundaryEvidence())
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["current"]["score"] == 0.4
    assert out["summary"]["raw_current"]["score"] == 0.4
    assert out["summary"]["best"]["score"] == 0.4
    assert out["summary"]["best"]["changes"] == ["C 相机轴约定改为 ros_body"]
    # 若用四舍五入后的分数比较，会把恰好等于参考线的当前快照误判为 ok。
    assert out["summary"]["status"] == "uncertain"
    assert "_raw_score" not in out["summary"]["current"]
    json.dumps(out, allow_nan=False)


def test_keep_original_uses_decision_without_automatic_fix(monkeypatch):
    ds = _dataset(with_3d=True)
    _set_decision(ds, {"action": "keep_original", "origin": "batch", "fix": None})
    monkeypatch.setattr(for_dataset(ds), "get", lambda *args, **kwargs: {
        "status": "confirmed", "fix": None})
    out = diagnose(ds, 0, "C", sync=False)
    assert out["projection"]["fix_source"] == "decision"
    assert out["projection"]["calibration_status"] == "confirmed"
    assert out["projection"]["manual_delta"] is None

    ds2 = _dataset(with_3d=True)
    auto_fix = {"delta_deg": [0.0, 1.0, 0.0]}
    monkeypatch.setattr(for_dataset(ds2), "get", lambda *args, **kwargs: {
        "status": "verified", "fix": auto_fix})
    auto = diagnose(ds2, 0, "C", sync=False)
    assert auto["projection"]["fix_source"] == "automatic"
    assert auto["projection"]["calibration_status"] == "verified"
    assert auto["summary"]["score_scope"] == "displayed_projection"


def test_missing_metadata_and_files_keep_diagnosis_readable():
    ds = _dataset()
    _frame(ds).cameras["C"].camera = None
    out = diagnose(ds, 0, "C", sync=False)
    assert out["summary"]["residuals"] is None
    assert out["summary"]["status"] == "unknown"
    assert next(c for c in out["checks"] if c["name"] == "内参")["status"] == "missing"
    assert any(c["kind"] == "metadata" for c in out["likely_causes"])

    ds2 = _dataset(unknown_size=True)
    ds2.store.files.pop("front.png")
    out = diagnose(ds2, 0, "C", sync=False)
    assert out["summary"]["status"] == "unknown"
    assert out["summary"]["residuals"] is None
    json.dumps(out, allow_nan=False)

    ds_corrupt = _dataset(unknown_size=True, with_3d=True)
    ds_corrupt.store.files["front.png"] = b"not-an-image"
    out = diagnose(ds_corrupt, 0, "C", sync=False)
    assert out["summary"]["status"] == "unknown"
    assert out["summary"]["residuals"] is None
    assert next(c for c in out["checks"] if c["name"] == "内参")["status"] == "missing"
    json.dumps(out, allow_nan=False)

    ds3 = _dataset(unknown_size=True, with_3d=True)
    ds3.store.files.pop("front.png")
    out = diagnose(ds3, 0, "C", sync=False)
    assert out["summary"]["status"] == "unknown"
    assert out["summary"]["residuals"] is None
    json.dumps(out, allow_nan=False)


def test_http_endpoint_accepts_preview_and_preserves_response_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSORLENS_DATA", str(tmp_path / "server-data"))
    import importlib
    import sensorlens.server as server
    importlib.reload(server)
    from fastapi.testclient import TestClient

    ds = _dataset()
    sid = "0" * 32
    server._sessions[sid] = ds
    try:
        client = TestClient(server.app)
        base = f"/api/sessions/{sid}/frames/0/diagnosis/C"
        plain = client.get(base)
        assert plain.status_code == 200, plain.text
        body = plain.json()
        assert {"frame_index", "frame_id", "camera", "sequence", "fingerprint", "checks", "summary",
                "likely_causes", "ordered_tests", "projection", "decision", "limitations"} <= body.keys()
        preview = client.get(base, params={"sync": False, "manual_delta": json.dumps(
            {"delta_deg": [1, 0, 0], "delta_m": [0, 0, 0], "frame": "camera"})})
        assert preview.status_code == 200, preview.text
        assert preview.json()["projection"]["preview_applied"] is True
        assert client.get(base).json()["projection"]["preview_applied"] is False
        assert client.get(base, params={"manual_delta": "not-json"}).status_code == 400
    finally:
        server._sessions.pop(sid, None)

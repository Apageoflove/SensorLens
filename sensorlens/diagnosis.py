"""可解释、可复核的投影诊断。

不是只给一个总分，而是分别回答：数据是否足够、当前投影是否自洽、图像证据支持什么、
最强反证是什么、下一步应做哪种便宜且可证伪的检查。保留帧索引，界面可以逐项复核。
诊断只读取数据与调用方提供的快照，不修改或持久化任何参数。
"""
from __future__ import annotations

import io
import operator

import numpy as np
from PIL import Image

from .calibcheck import THRESHOLDS, prepare, verdict_of
from .correction import camera_matrix_json, compose_fix, from_json, overrides_for
from .geometry import inv_T, transform_points
from .integrity import ImageCorrupt
from .render import Timing, lidar_points

ORDERED_TESTS = [
    ("metadata", "元数据、坐标链与单位", "核对方向、轴、矩阵顺序、单位，做 T⁻¹T 往返恒等检查"),
    ("geometry", "已知几何投影", "用直边网格检查畸变、缩放和像素中心约定"),
    ("static", "静态跨模态对齐", "静态数据仍不对齐时优先查外参，而不是继续调图像参数"),
    ("motion", "动态时间同步", "静态通过、运动失败时扫描时间偏移，区分固定残差与逐行残差"),
    ("annotations", "标注顶点与框", "比较框的 8 个顶点，不要只看中心点"),
    ("refine", "留出帧验证", "只接受未参与拟合帧上的得分也提高的修正"),
]

FAILURES = {
    "direction": ("方向/轴/四元数/矩阵/单位", "用非对称刚性装置检查完整坐标链与往返恒等"),
    "distortion": ("畸变、去畸变或缩放", "投影直边网格，检查弯曲方向和边缘误差"),
    "time": ("时间戳或 Rolling Shutter", "静态通过而运动失败时，扫描固定时间偏移并检查逐行残差"),
    "annotation": ("标注坐标系或 yaw", "比较 3D 框顶点投影与 2D 框，不只比较中心"),
    "double_transform": ("点云被重复变换", "对比原始点云与已合并点云的逆变换一致性"),
    "image": ("图片或相机配对错误", "核对相机 ID、文件路径和时间戳"),
    "pose": ("轨迹或位姿不完整", "检查时间戳覆盖、位姿插值与逐点时间"),
}

# 覆盖率是抽样估计，不应为了一个诊断请求投影无界点云。
CLOUD_SAMPLE_LIMIT = 40_000
SAMPLE_SEED = 0


def _r(x, n=4):
    return round(float(x), n)


def _sample_limit(value) -> int:
    """抽样上限只接受非负整数，并在响应中回报同一个规范化值。"""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("max_cloud_points 必须是非负整数")
    try:
        limit = operator.index(value)
    except TypeError as e:
        raise ValueError("max_cloud_points 必须是非负整数") from e
    if limit < 0:
        raise ValueError("max_cloud_points 必须是非负整数")
    return limit


def _temporal(frame, cam: str, lidar: str | None) -> dict:
    c = frame.cameras[cam]
    l = frame.lidars.get(lidar) if lidar else None
    tc, tl = c.timestamp, l.timestamp if l else None
    try:
        graph = frame.graph()
        roundtrip = max((np.max(np.abs(inv_T(graph.get(a, b)) @ graph.get(b, a) - np.eye(4)))
                         for a, b in (("ego", cam), ("ego", lidar))
                         if a != b and graph.has(a) and graph.has(b)), default=None)
    except KeyError:
        roundtrip = None
    out = {
        "camera_timestamp": tc, "lidar_timestamp": tl,
        "delta_ms": None if tc is None or tl is None else (tc - tl) * 1000,
        "graph_roundtrip_max": None if roundtrip is None else _r(roundtrip, 10),
        "camera_has_pose": c.T_world_ego is not None,
        "lidar_has_pose": bool(l and l.T_world_ego is not None),
        "frame_has_pose": frame.T_world_ego is not None,
        "flags": [],
    }
    if out["delta_ms"] is not None and abs(out["delta_ms"]) > 500:
        out["flags"].append("传感器时间差超过 500 ms，需要确认是否属于同一采集时刻")
    return out


def _counts(frame, cam: str) -> dict:
    from .schema import KINDS_2D
    anns = frame.annotations
    return {"points": sum(len(a.points) for a in anns),
            "annotations": len(anns),
            "annotations_3d": sum(a.kind not in KINDS_2D for a in anns),
            "boxes_3d": sum(a.kind == "box3d" for a in anns),
            "boxes_2d": sum(a.kind == "box2d" for a in anns),
            "lines_3d": sum(a.kind in ("polyline", "polygon") for a in anns)}


def _camera_at_image_size(ds, frame, cam: str):
    """内参分辨率缺失时，按实际显示的图片补齐，且不修改帧内的相机对象。"""
    camera = frame.cameras[cam].camera
    if camera is None:
        raise ValueError("相机没有内参")
    if camera.width is not None and camera.height is not None:
        return camera
    cs = frame.cameras[cam]
    if cs.width is not None and cs.height is not None:
        return camera.at_size(cs.width, cs.height)
    with Image.open(io.BytesIO(ds.read_image(frame, cam))) as im:
        return camera.at_size(*im.size)


def _sample_indices(total: int, limit: int) -> np.ndarray | None:
    total = max(0, int(total))
    limit = max(0, int(limit))
    if total <= limit:
        return None
    idx = np.random.default_rng(SAMPLE_SEED).choice(total, limit, replace=False)
    idx.sort()
    return idx


class _SampledLidar:
    """给 lidar_points 的只读视图，使运动去畸变也只处理抽样点。"""

    def __init__(self, points: np.ndarray, times):
        self.points, self.times = points, times

    def load_lidar_ex(self, frame, name):
        return self.points, self.times


def _cloud_points(ds, frame, name: str, timing, limit: int):
    raw, raw_t = ds.load_lidar_ex(frame, name)
    idx = _sample_indices(len(raw), limit)
    pts = raw if idx is None else raw[idx]
    times = raw_t if idx is None or raw_t is None else raw_t[idx]
    sampling = {"total": len(raw), "used": len(pts), "limit": limit, "sampled": idx is not None}
    # 空抽样不必进入去畸变；逐点时间也不能与点数组失去对齐。
    if not len(pts):
        return pts, sampling
    return lidar_points(_SampledLidar(pts, times), frame, name, timing), sampling


def _residuals(ds, frame, cam: str, timing, *, max_cloud_points: int = CLOUD_SAMPLE_LIMIT,
               camera=None) -> dict:
    """框顶点重投影误差与点云覆盖率，区分“有数据但无证据”。"""
    limit = _sample_limit(max_cloud_points)
    if camera is None:
        try:
            camera = _camera_at_image_size(ds, frame, cam)
        except (FileNotFoundError, KeyError, ImageCorrupt):
            return {"available": False, "paired_boxes": 0, "box_center_outside_mean_px": None,
                    "max_cloud_visible_fraction": 0.0, "clouds": [], "cloud_sample_limit": limit,
                    "message": "相机分辨率未知且实际图片不可读，无法计算残差",
                    "basis": "至少一个顶点可见的框，其可见顶点均值到 2D 框边界之外的距离，以及抽样点云在图像内的比例；只作定位线索，不是标定精度"}
    vals, paired = [], 0
    boxes2d = [a for a in frame.annotations if a.kind == "box2d" and (a.camera == cam or
                                                                     (a.camera is None and len(frame.cameras) == 1))]
    boxes3d = [a for a in frame.annotations if a.kind == "box3d"]
    for b in boxes2d:
        cands = [a for a in boxes3d if (b.id is not None and a.id == b.id) or (b.id is None and a.label == b.label)]
        if not cands or not len(b.points):
            continue
        a = cands[0]
        P = transform_points(timing.T(cam, a.frame), a.points)
        uv, _, valid = camera.project(P)
        if not valid.any():
            continue
        q = uv[valid]
        bb = b.points
        target = np.array([bb[:, 0].mean(), bb[:, 1].mean()])
        center = q.mean(axis=0)
        width = max(1.0, float(bb[:, 0].max() - bb[:, 0].min()))
        height = max(1.0, float(bb[:, 1].max() - bb[:, 1].min()))
        outside = max(0.0, target[0] - center[0] - width / 2, center[0] - target[0] - width / 2,
                      target[1] - center[1] - height / 2, center[1] - target[1] - height / 2)
        vals.append(float(outside))
        paired += 1
    coverage = 0.0
    clouds = []
    seen = set()
    for name in frame.lidars:
        try:
            fname = ds.lidar_name(frame, name)
            if fname in seen:
                continue  # 多个传感器名指向同一个文件时，覆盖率只算一次。
            seen.add(fname)
            pts, sampling = _cloud_points(ds, frame, name, timing, limit)
            if not len(pts):
                continue
            pts = transform_points(timing.T(cam, name), pts[:, :3])
            _, _, valid = camera.project(pts)
            visible = float(valid.mean())
            coverage = max(coverage, visible)
            clouds.append({"lidar": name, "visible_fraction": _r(visible), **sampling})
        except (FileNotFoundError, KeyError):
            continue
    return {"available": True, "paired_boxes": paired, "box_center_outside_mean_px": _r(np.mean(vals)) if vals else None,
            "max_cloud_visible_fraction": _r(coverage), "clouds": clouds,
            "cloud_sample_limit": limit,
            "basis": "框中心到 2D 框边界之外的距离，以及抽样点云在图像内的比例；只作定位线索，不是标定精度"}


def _decision_snapshot(ds, idx: int, cam: str, frame) -> tuple[dict | None, str | None]:
    query = getattr(ds, "projection_decision", None)
    if callable(query):
        # 与预览/确认后的屏幕投影共用序列级指纹，不能用逐帧 fingerprint 查决策。
        return query(idx, cam)
    # 最小数据集/旧对象没有查询接口时，也优先使用序列级指纹。
    from .autocalib import for_dataset
    ac = for_dataset(ds)
    fp = ac.fingerprint(frame.sequence, cam)
    records = getattr(ds, "decisions", None)
    decision = records.get(fp) if records is not None else None
    return decision, fp


def _has_intr(frame, cam: str) -> bool:
    return frame.cameras[cam].camera is not None


def _has_ext(frame, cam: str) -> bool:
    return frame.cameras[cam].T_parent_sensor is not None


def _delta(value, name: str) -> dict | None:
    """快照可以是规范对象或 JSON 字符串；解析不修改原对象，也不写决策。"""
    try:
        return from_json(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} 无效: {e}") from e


def _delta_fix(value) -> dict | None:
    """校验调用方提供的 fix 快照，但不规范化其中自动修正字段或修改原对象。"""
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if isinstance(value, str):
        import json
        try:
            value = json.loads(value)
        except ValueError as e:
            raise ValueError("fix_override 不是有效 JSON") from e
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("fix_override 必须是对象")
    if "manual_delta" in value and value["manual_delta"] is not None:
        _delta(value["manual_delta"], "fix_override.manual_delta")
    return value


def _paired_lidar(ds, frame) -> str | None:
    for name in frame.lidars:
        try:
            if ds.lidar_name(frame, name):
                return name
        except (FileNotFoundError, KeyError):
            continue
    return None


def _displayed_fix(ds, frame, cam: str, sync: bool, decision, override):
    """解析与 overlay 相同的基准 fix；快照优先，其次才是自动/已确认结果。"""
    if override is not None:
        return override, "override", None
    from .autocalib import for_dataset
    from .schema import KINDS_2D
    has_3d = bool(frame.lidars) or any(a.kind not in KINDS_2D for a in frame.annotations)
    calib = (for_dataset(ds).get(frame.sequence, cam, sync, decision=decision)
             if has_3d else None)
    source = "decision" if decision and decision.get("action") in ("confirm", "keep_original") else "automatic"
    return (calib or {}).get("fix"), source, calib


def _score_row(match, n, prior, notes, scope: str, *, force=None, changes=None) -> dict:
    score = float(match) * float(prior)
    return {"force": force, "changes": changes or [], "match": _r(match), "in_view": n,
            "prior": _r(prior), "notes": notes, "score": _r(score), "_raw_score": score, "scope": scope}


def _public_score(row):
    return {k: v for k, v in row.items() if k != "_raw_score"}


def diagnose(ds, idx: int, cam: str, sync: bool = True, *, manual_delta=None, camera_matrix=None,
             fix_override=None, calibration_status=None, max_cloud_points: int = CLOUD_SAMPLE_LIMIT) -> dict:
    """当前帧的结构化诊断；只读，可选未保存的增量/绝对矩阵预览和当前 fix 快照。

    manual_delta 与 camera_matrix 互斥，表示覆盖在快照上的临时预览；fix_override 是调用方提供的当前
    fix 快照。两者都只用于本次残差、覆盖率与图像证据中“当前显示投影”的打分，不会保存或自动应用。
    原始约定候选仍单独列出，不能与当前快照混为一谈。
    """
    limit = _sample_limit(max_cloud_points)
    frame = ds.get_frame(idx)
    if cam not in frame.cameras:
        raise KeyError(f"相机 {cam!r} 不存在")
    delta = _delta(manual_delta, "manual_delta")
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    override = _delta_fix(fix_override)
    decision, fp = _decision_snapshot(ds, idx, cam, frame)
    cs = frame.cameras[cam]
    checks = []

    def add(name, status, detail, evidence=None):
        checks.append({"name": name, "status": status, "detail": detail, "evidence": evidence or {}})

    intr, ext = _has_intr(frame, cam), _has_ext(frame, cam)
    camera = None
    size = [cs.width, cs.height]
    size_source = "unknown"
    if intr:
        size = [cs.camera.width, cs.camera.height]
        try:
            camera = _camera_at_image_size(ds, frame, cam)
            size = [camera.width, camera.height]
            if cs.camera.width is not None and cs.camera.height is not None:
                size_source = "metadata"
            elif cs.width is not None and cs.height is not None:
                size_source = "metadata"
            else:
                size_source = "image"
        except (FileNotFoundError, KeyError, ImageCorrupt):
            size_source = "unknown"
    if not intr:
        detail = "缺少内参，只能显示 2D 标注"
    elif camera is None:
        detail = "内参分辨率未知且实际图片不可读，无法判断投影是否落在图像内"
    else:
        detail = "内参可用于投影"
    add("内参", "ok" if camera is not None else "missing", detail,
        {"width": size[0], "height": size[1], "model": cs.camera.model if intr else None,
         "declared_size": [cs.camera.width, cs.camera.height] if intr else [cs.width, cs.height],
         "size_source": size_source})
    add("外参与坐标链", "ok" if ext else "missing", "外参与父坐标系可解析" if ext else "缺少外参，无法投影 3D 数据")
    lidar = _paired_lidar(ds, frame)
    temporal = _temporal(frame, cam, lidar)
    add("时间与位姿", "warn" if temporal.get("flags") else "ok",
        "；".join(temporal["flags"]) or "未发现明显的时间差或坐标链往返误差", temporal)
    if lidar:
        add("点云配对", "warn" if temporal.get("flags") else "ok",
            f"{lidar} 已配对；时间差 {temporal['delta_ms']:.1f} ms" if temporal["delta_ms"] is not None else f"{lidar} 已配对",
            temporal)

    base_fix, fix_source, calib = _displayed_fix(ds, frame, cam, sync, decision, override)
    fix = compose_fix(base_fix, delta)
    if matrix is not None:
        from .correction import matrix_preview_fix
        fix = matrix_preview_fix(base_fix, matrix)
    display_ov = overrides_for(frame, cam, fix) or {}
    residuals = None
    if intr and ext and camera is not None:
        # 只在这里计算一次：图像证据的准备/打分不读取整份点云来做覆盖率。
        residuals = _residuals(ds, frame, cam, Timing(ds, frame, enabled=sync, overrides=display_ov),
                               max_cloud_points=limit, camera=camera)
    try:
        ev = prepare(ds, frame, cam, lidar_name=lidar, sync=sync)
    except (FileNotFoundError, KeyError, ImageCorrupt):
        ev = {"message": "图像或点云文件缺失或不可读，无法准备图像证据"}
    method = None
    verdict, current, best, raw_current = "unknown", None, None, None
    if isinstance(ev, dict):
        add("图像证据", "unknown", ev["message"])
    else:
        method = ev.method
        rows = []
        for force, changes, ov in ev.variants():
            match, n, prior, notes = ev.score(ov)
            rows.append(_score_row(match, n, prior, notes, "raw_convention_candidates",
                                   force=force, changes=changes))
        rows.sort(key=lambda r: (-r["_raw_score"], len(r["changes"])))
        raw_current = next(r for r in rows if not r["changes"])
        best = rows[0]
        # “当前”始终是实际显示/预览/已确认的快照；候选表仍是原始约定假设。
        match, n, prior, notes = ev.score(display_ov)
        current = _score_row(match, n, prior, notes, "displayed_projection")
        current_score, best_score = current["_raw_score"], best["_raw_score"]
        min_ok = THRESHOLDS[method][0]
        if current_score >= min_ok:
            # 已显示快照达到内部参考线时，不因原始候选略高就把它重新判成疑似错误。
            verdict = "ok"
        elif best_score > current_score and best_score >= min_ok:
            verdict = verdict_of(method, current_score, best_score, False)
        else:
            # 两者都低、或最佳候选没有改进时只表示证据不足；不能把低分直接当成外参错误。
            verdict = "uncertain"
        add("图像证据", "ok" if verdict == "ok" else ("suspect" if verdict == "suspect" else "uncertain"),
            f"当前显示/预览 {current['score']:.4f}，最佳原始约定假设 {best['score']:.4f}，内部参考线 {min_ok:.4f}",
            {"method": method, "current": _public_score(current), "best": _public_score(best),
             "raw_current": _public_score(raw_current),
             "hypotheses": [_public_score(r) for r in rows[:8]], "threshold": min_ok,
             "current_scope": "displayed_projection", "hypothesis_scope": "raw_convention_candidates",
             "basis": "current 按实际显示/预览/已确认快照打分；hypotheses 按原始外参约定打分；分数只用于同一数据内的相对比较，不是通用 OEM 标定精度阈值"})
    projection = {"fix_source": fix_source, "preview_applied": delta is not None or matrix is not None,
                  "manual_delta": delta, "camera_matrix": matrix.tolist() if matrix is not None else None,
                  "read_only": True, "score_basis": "displayed_projection" if current else None,
                  "calibration_status": calibration_status if calibration_status is not None else (calib or {}).get("status")}
    summary = {"status": verdict, "method": method,
               "current": _public_score(current) if current else None,
               "best": _public_score(best) if best else None,
               "raw_current": _public_score(raw_current) if raw_current else None,
               "score_scope": "displayed_projection" if current else None,
               "hypothesis_scope": "raw_convention_candidates" if current else None,
               "counts": _counts(frame, cam), "residuals": residuals}
    likely = []
    if verdict == "suspect" and best:
        if best["changes"]:
            changes = "；".join(best["changes"])
            likely.append({"kind": "direction", "confidence": "medium", "summary": f"优先排查外参约定：{changes}",
                           "test": FAILURES["direction"][1]})
        if not raw_current or best["_raw_score"] <= raw_current["_raw_score"]:
            # 候选最好也只是原始约定：当前快照变差并不证明“换约定”能修好。
            likely = [c for c in likely if c["kind"] != "direction"]
            likely.append({"kind": "projection", "confidence": "low",
                           "summary": "最佳候选仍是原始约定，当前显示/预览/已确认快照得分较低；先核对快照",
                           "test": "关闭预览并对比原始约定、已确认修正与当前快照"})
    elif verdict == "suspect":
        likely.append({"kind": "projection", "confidence": "low",
                       "summary": "当前快照得分低于内部参考线，但没有更好的原始约定候选",
                       "test": "关闭预览并对比原始约定、已确认修正与当前快照"})
    if not intr or not ext or camera is None:
        likely.append({"kind": "metadata", "confidence": "high", "summary": "投影必需元数据不完整",
                       "test": "先补齐内参、外参、图片尺寸和可读图片，再判断投影是否正确"})
    if temporal.get("flags"):
        likely.append({"kind": "time", "confidence": "medium", "summary": temporal["flags"][0], "test": FAILURES["time"][1]})
    if verdict in ("unknown", "uncertain"):
        likely.append({"kind": "metadata", "confidence": "low", "summary": "图像证据不足，不能把低分直接当成外参错误",
                       "test": "增加静态、有纹理且包含直边的帧；或补充 2D/3D 对应框"})
    public_decision = {k: decision.get(k) for k in ("action", "origin", "batch", "time", "note")} if decision else None
    return {"frame_index": idx, "frame_id": frame.frame_id, "camera": cam, "sequence": frame.sequence,
            "fingerprint": fp, "checks": checks, "summary": summary, "likely_causes": likely,
            "ordered_tests": [{"key": k, "title": t, "action": a} for k, t, a in ORDERED_TESTS],
            "projection": projection,
            "decision": public_decision,
            "limitations": [
                "自动分数不是通用 OEM 精度阈值",
                "没有留出帧验证时，不应把自动微调当成标定精度证明",
                "候选约定只枚举外参方向、四元数顺序和相机轴约定，不代表已定位根因；它们不会被自动应用",
                "summary.current 对应实际显示/预览/已确认快照；hypotheses 对应原始外参约定，两者可能不同",
                "manual_delta/camera_matrix 仅用于本次只读诊断，不保存、不改变后续预览或确认结果",
                "低分只表示证据不足或需要复核，不直接等同于外参错误",
                f"点云覆盖率使用每份雷达文件最多 {limit} 个确定性抽样点，是估计值；抽样限制投影与去畸变工作量，不限制首次读取完整点云文件",
            ]}

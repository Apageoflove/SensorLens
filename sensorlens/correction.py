"""投影修正的通用数据模型与校验。

手动修正保存在标定决策里：相对“当前采用的基准外参”再叠加一个刚体变换。
camera 表示在相机光学系内叠加，parent 表示在父坐标系内叠加。PnP 可以直接给出
T_parent_camera；两种方式最终都走 autocalib.overrides_for，屏幕、导出和点云缓存一致。
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import inv_T, is_rotation, make_T, transform_points

MAX_DELTA_DEG = 15.0
MAX_DELTA_M = 10.0


def _vec3(value, what: str, limit: float) -> list[float]:
    if value is None:
        return [0.0, 0.0, 0.0]
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"{what} 需要 3 个有限数值")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{what} 需要 3 个有限数值") from e
    # 不接受数字字符串、布尔值或对象数组，避免 HTTP/配置层把坏输入静默转成有效修正。
    if raw.shape != (3,) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{what} 需要 3 个有限数值")
    # np.asarray([True, 0, 0]) 会提升成整数数组，需在提升前检查原始标量类型。
    if any(isinstance(v, (bool, np.bool_)) for v in value):
        raise ValueError(f"{what} 需要 3 个有限数值")
    a = raw.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{what} 需要 3 个有限数值")
    if np.max(np.abs(a)) > limit:
        raise ValueError(f"{what} 各分量必须在 ±{limit:g} 之间")
    return [round(float(x), 6) for x in a]


def manual_delta(delta_deg=None, delta_m=None, frame: str = "camera") -> dict | None:
    """规范化手动修正；全零返回 None，避免无意义地使投影缓存失效。"""
    if frame not in ("camera", "parent"):
        raise ValueError("manual_frame 只能是 camera 或 parent")
    deg = _vec3(delta_deg, "delta_deg", MAX_DELTA_DEG)
    meters = _vec3(delta_m, "delta_m", MAX_DELTA_M)
    if not any(deg) and not any(meters):
        return None
    return {"delta_deg": deg, "delta_m": meters, "frame": frame}


def from_json(value) -> dict | None:
    """解析 HTTP 预览参数，允许 None / JSON null / 空对象。"""
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if isinstance(value, str):
        import json
        try:
            value = json.loads(value)
        except ValueError as e:
            raise ValueError("手动修正预览不是有效 JSON") from e
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("手动修正预览必须是对象")
    unknown = set(value) - {"delta_deg", "delta_m", "frame"}
    if unknown:
        raise ValueError(f"未知手动修正字段: {', '.join(sorted(unknown))}")
    return manual_delta(value.get("delta_deg"), value.get("delta_m"), value.get("frame", "camera"))


def compose_fix(base: dict | None, delta: dict | None) -> dict | None:
    """把预览/手动修正叠到当前决策的修正上，不修改原对象。

    delta=None 表示“没有预览覆盖”，必须保留已经持久化的 manual_delta；
    否则普通重绘会把用户确认过的手动修正悄悄删掉。需要撤销时用 keep_original / clear。
    首次修正直接保存为 manual_delta；已有手动修正时，新预览放在内部 preview_delta 字段，
    相对当前生效投影叠加，避免预览或确认过程中悄悄替换掉上一次修正。
    """
    out = {k: v for k, v in (base or {}).items() if k != "preview_delta"}
    if delta is not None:
        if out.get("manual_delta") or out.get("camera_matrix") is not None:
            out["preview_delta"] = dict(delta)
        else:
            out["manual_delta"] = dict(delta)
    return out or None


def camera_matrix(value) -> np.ndarray:
    """校验 PnP/手填矩阵给出的 T_parent_camera。"""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as e:
        raise ValueError("camera_matrix 必须是 4x4 数值矩阵") from e
    if raw.shape != (4, 4) or raw.dtype.kind not in "iuf":
        raise ValueError("camera_matrix 必须是 4x4 数值矩阵")
    # np.asarray 会把混合布尔/整数提升成整数，必须在提升前检查原始标量。
    objects = np.asarray(value, dtype=object)
    if any(isinstance(v, (bool, np.bool_)) for v in objects.flat):
        raise ValueError("camera_matrix 必须是 4x4 数值矩阵，不能包含布尔值")
    T = raw.astype(np.float64)
    if not np.isfinite(T).all():
        raise ValueError("camera_matrix 必须是有限的 4x4 数值矩阵")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("camera_matrix 的最后一行必须是 [0,0,0,1]")
    if not is_rotation(T[:3, :3], tol=1e-4):
        raise ValueError("camera_matrix 的旋转部分必须是合法旋转矩阵")
    return T


def camera_matrix_json(value) -> np.ndarray | None:
    """解析 HTTP/配置中的绝对相机矩阵；空值表示没有矩阵预览。"""
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if isinstance(value, str):
        import json
        try:
            value = json.loads(value)
        except ValueError as e:
            raise ValueError("camera_matrix 不是有效 JSON") from e
    if value is None:
        return None
    return camera_matrix(value)


def matrix_preview_fix(base: dict | None, target) -> dict | None:
    """用绝对 T_parent_camera 构建只读预览 fix，不叠在旧手动修正之上。"""
    T = camera_matrix(target)
    out = {k: v for k, v in (base or {}).items() if k != "preview_delta"}
    out.pop("manual_delta", None)
    out["camera_matrix"] = T.tolist()
    return out or None


def confirmed_matrix(frame, cam: str, base: dict | None, target) -> dict | None:
    """把 PnP 的绝对目标保存为确认结果，保留自动约定修正且不引入预览字段。"""
    T = camera_matrix(target)
    automatic = {k: v for k, v in (base or {}).items() if k != "preview_delta"}
    automatic.pop("manual_delta", None)
    automatic.pop("camera_matrix", None)
    automatic_ov = overrides_for(frame, cam, automatic)
    automatic_T = (automatic_ov or {}).get(cam, frame.cameras[cam].T_parent_sensor)
    if np.allclose(T, automatic_T, atol=1e-12, rtol=0):
        return automatic or None
    return dict(automatic, camera_matrix=T.tolist())


def compose_projection(base: dict | None, delta: dict | None = None, absolute_matrix=None) -> dict | None:
    """组合一次请求的基准修正与互斥的增量/绝对矩阵预览。"""
    delta = from_json(delta)
    matrix = camera_matrix_json(absolute_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    if matrix is not None:
        return matrix_preview_fix(base, matrix)
    return compose_fix(base, delta)


def overrides_for(frame, cam: str, fix: dict | None) -> dict | None:
    """计算最终外参覆盖，支持自动约定、PnP 矩阵和手动刚体修正。"""
    from .autocalib import overrides_for as auto_overrides
    from .autocalib import rot_deg

    ov = auto_overrides(frame, cam, fix)
    if not fix or cam not in frame.cameras or frame.cameras[cam].T_parent_sensor is None:
        return ov
    T = (ov or {}).get(cam, frame.cameras[cam].T_parent_sensor)
    if fix.get("camera_matrix") is not None:
        T = camera_matrix(fix["camera_matrix"])
    delta = fix.get("manual_delta")
    preview = fix.get("preview_delta")
    if preview is not None and not isinstance(preview, dict):
        raise ValueError("preview_delta 必须是对象")
    if preview is not None:
        unknown = set(preview) - {"delta_deg", "delta_m", "frame"}
        if unknown:
            raise ValueError(f"未知手动修正字段: {', '.join(sorted(unknown))}")
        # 先应用已保存的手动变换，再叠加当前请求的临时预览。
        T = overrides_for(frame, cam, {k: v for k, v in fix.items() if k != "preview_delta"})[cam]
        d = manual_delta(preview.get("delta_deg"), preview.get("delta_m"), preview.get("frame", "camera"))
        if d:
            D = make_T(rot_deg(d["delta_deg"]), d["delta_m"])
            T = T @ D if d["frame"] == "camera" else D @ T
        out = dict(ov or {})
        out[cam] = T
        return out
    if delta:
        if not isinstance(delta, dict):
            raise ValueError("manual_delta 必须是对象")
        unknown = set(delta) - {"delta_deg", "delta_m", "frame"}
        if unknown:
            raise ValueError(f"未知手动修正字段: {', '.join(sorted(unknown))}")
        d = manual_delta(delta.get("delta_deg"), delta.get("delta_m"), delta.get("frame", "camera"))
        if d:
            D = make_T(rot_deg(d["delta_deg"]), d["delta_m"])
            T = T @ D if d["frame"] == "camera" else D @ T
    out = dict(ov or {})
    out[cam] = T
    return out


def projection_snapshot(ds, idx: int, cam: str, sync: bool = True) -> dict:
    """返回一次投影请求共用的只读标定快照。

    屏幕、选点、PnP、诊断和点云缓存必须在同一请求里看到同一份自动/已确认修正。
    快照还保留会影响“是否显示 3D”的状态，避免缓存把被保护而隐藏的结果误用于后续显示。
    """
    from .autocalib import for_dataset, public

    frame = ds.get_frame(idx)
    if cam not in frame.cameras:
        raise KeyError(f"相机 {cam!r} 不存在")
    decision, fp = ds.projection_decision(idx, cam)
    calib = for_dataset(ds).get(frame.sequence, cam, sync, decision=decision)
    return {"fingerprint": fp, "decision": decision, "sync": bool(sync),
            "calib": public(calib), "status": calib.get("status"), "show_anyway": bool(calib.get("show_anyway")),
            "fix": calib.get("fix"), "manual": bool(calib.get("manual")),
            "corrected": bool(calib.get("corrected")), "refined": bool(calib.get("refined"))}


def roundtrip_error(T: np.ndarray) -> float:
    return float(np.max(np.abs(inv_T(T) @ T - np.eye(4))))


def rotation_delta_deg(a: np.ndarray, b: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度）。"""
    R = np.asarray(a)[:3, :3] @ np.asarray(b)[:3, :3].T
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def matrix_to_delta(base: np.ndarray, target: np.ndarray) -> dict:
    """把 T_parent_camera 的相对修正转成父系 Rz(yaw)Ry(pitch)Rx(roll) 欧拉角和平移。

    只接受界面明确支持的 ±15° / ±10 m 修正范围。大修正、负行列式或近似万向锁时明确报错，
    不静默截断或给出一组无法重建目标矩阵的角度。
    """
    from .autocalib import rot_deg

    base, target = camera_matrix(base), camera_matrix(target)
    D = target @ inv_T(base)
    R, t = D[:3, :3], D[:3, 3]
    if np.linalg.det(R) < 0:
        raise ValueError("PnP 旋转不是合法右手变换，不能转换为手动修正")
    # D = Rz(yaw) @ Ry(pitch) @ Rx(roll)，与 autocalib.rot_deg 的 xyz 顺序一致。
    cp = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if cp < 1e-7:
        raise ValueError("PnP 修正处于欧拉角万向锁附近，请改用完整 camera_matrix")
    pitch = math.atan2(float(-R[2, 0]), cp)
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    deg = [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]
    delta = manual_delta(deg, t, "parent")
    if delta is None:
        raise ValueError("PnP 结果与当前外参相同，没有需要应用的修正")
    rebuilt = make_T(rot_deg(delta["delta_deg"]), delta["delta_m"])
    if not np.allclose(rebuilt, D, atol=2e-5, rtol=0):
        raise ValueError("PnP 修正超出当前可精确表示的范围，请改用完整 camera_matrix")
    return delta


def confirmed_fix(frame, cam: str, base: dict | None, delta: dict | None) -> dict | None:
    """把一次预览转换成可持久化且与预览完全等价的修正。

    首次修正保留用户输入的 camera/parent 表达。已有手动修正时，预览是相对“当前生效投影”
    叠加的，不能直接替换旧 manual_delta，否则确认后投影会跳变。这里先求出预览目标，再相对
    自动修正后的基准重建一个替代修正；无法用 ±15°/±10 m 精确表示时保存绝对 camera_matrix。
    """
    delta = from_json(delta)
    if delta is None:
        return {k: v for k, v in (base or {}).items() if k != "preview_delta"} or None
    if not base or not (base.get("manual_delta") or base.get("camera_matrix") is not None):
        return compose_fix(base, delta)
    target = overrides_for(frame, cam, compose_fix(base, delta))[cam]
    automatic = dict(base)
    automatic.pop("manual_delta", None)
    automatic.pop("camera_matrix", None)
    automatic.pop("preview_delta", None)
    automatic_ov = overrides_for(frame, cam, automatic)
    automatic_T = (automatic_ov or {}).get(cam, frame.cameras[cam].T_parent_sensor)
    if np.allclose(target, automatic_T, atol=1e-12, rtol=0):
        return automatic or None
    try:
        replacement = matrix_to_delta(automatic_T, target)
    except ValueError:
        return dict(automatic, camera_matrix=target.tolist())
    return compose_fix(automatic, replacement)


def pick_3d(ds, idx: int, cam: str, lidar: str, pixel, radius_px: float = 8.0,
            max_points: int = 250_000, *, sync: bool = True, projection=None,
            manual_delta: dict | None = None, camera_matrix=None, fix_override: dict | None = None) -> dict:
    """在当前投影里找离点击位置最近的 3D 点；用于人工选取 PnP 对应点。

    ``pixel`` 必须保留用户实际点击位置。返回投影点只是距离诊断，若把它当作对应像素，
        PnP 会重新拟合当前外参，而不是修正它。
    """
    from .render import Timing, image_size, lidar_points
    from types import SimpleNamespace

    if idx < 0 or idx >= len(ds.frames):
        raise IndexError("帧序号越界")
    frame = ds.get_frame(idx)
    if cam not in frame.cameras or lidar not in frame.lidars:
        raise KeyError("相机或雷达不存在")
    if isinstance(radius_px, bool) or not np.isfinite(radius_px) or not 0.5 <= radius_px <= 100:
        raise ValueError("radius_px 必须在 0.5~100 之间")
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or not 1 <= max_points <= 2_000_000:
        raise ValueError("max_points 必须是 1~2000000 的整数")
    try:
        uv = np.asarray(pixel, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError("pixel 需要 [u,v]") from e
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError("pixel 需要有限的 [u,v]")
    delta = from_json(manual_delta)
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None or matrix is not None:
        raise ValueError("PnP 选点只接受基准/已确认投影；请先恢复显示再选点")
    if projection is None:
        projection = projection_snapshot(ds, idx, cam, sync)
    base_fix = projection.get("fix") if projection.get("fix") is not None else fix_override
    timing = Timing(ds, frame, enabled=sync, overrides=overrides_for(frame, cam, compose_fix(base_fix, None)))
    raw, raw_t = ds.load_lidar_ex(frame, lidar)
    if len(raw) > max_points:
        keep = np.sort(np.random.default_rng(0).choice(len(raw), max_points, replace=False))
        sampled = SimpleNamespace(load_lidar_ex=lambda _frame, _name: (raw[keep], None if raw_t is None else raw_t[keep]))
    else:
        sampled = ds
    pts = lidar_points(sampled, frame, lidar, timing)
    pts = pts[np.isfinite(pts[:, :3]).all(axis=1)]
    if not len(pts):
        raise ValueError("该雷达没有有限点")
    parent = frame.cameras[cam].parent
    # lidar_points 返回雷达系坐标；PnP 接口的 point_parent 必须与相机外参的父系一致。
    P_parent = transform_points(timing.T(parent, lidar), pts[:, :3])
    P_cam = transform_points(timing.T(cam, lidar), pts[:, :3])
    camera = frame.cameras[cam].camera
    if camera is None:
        raise ValueError("相机缺少内参")
    if camera.width is None or camera.height is None:
        camera = camera.at_size(*image_size(ds, frame, cam))
    uv_all, depth, valid = camera.project(P_cam, near=0.1)
    dist2 = np.sum((uv_all - uv) ** 2, axis=1)
    dist2[~valid] = np.inf
    j = int(np.argmin(dist2))
    if not np.isfinite(dist2[j]) or math.sqrt(dist2[j]) > radius_px:
        raise ValueError("点击位置附近没有可投影的 3D 点，请降低不透明度或选择点云边缘")
    return {"lidar": lidar, "parent": parent, "point_parent": P_parent[j].tolist(),
            "point_camera": P_cam[j].tolist(), "pixel": uv.tolist(),
            "projected_pixel": uv_all[j].tolist(), "depth": float(depth[j]),
            "distance_px": round(math.sqrt(dist2[j]), 3)}

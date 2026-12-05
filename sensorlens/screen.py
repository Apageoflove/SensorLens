"""屏幕空间点云渲染：每像素保留最近点，整层只做一次 alpha 合成。"""
from __future__ import annotations

import numpy as np

from .pointstyle import PointStyle, auto_point_size, hash_mask, normalize, tone_colors

# best_rank 与 RGBA 各占一份输出像素缓冲；避免 8192x8192 等极端请求瞬间占用数百 MB。
MAX_LAYER_PIXELS = 36 * 1024 * 1024


def _stamp_radius(size: int) -> tuple[int, int]:
    """返回像素点前后扩展量，偶数边长也保持精确（2px = 2x2，不会变成 1px）。"""
    size = max(1, int(size))
    before = size // 2
    return before, size - before - 1


def pixel_layer(u, v, depth, value, width, height, *, vmin, vmax, color_by="depth",
                point_size=1, density=1.0, alpha=0.72, tone="soft", cmap="turbo", depth_scale="sqrt",
                origin_scale=(1.0, 1.0), output_size=None, zbuffer=True):
    """返回 RGBA PIL 图像。坐标以 (0,0) 为左上，像素中心在整数坐标。

    先按深度选出每个像素可见的点，再做确定性抽样。最终整层一次 alpha 合成，
    重叠点不会累积成不透明色块。zbuffer=False 时同像素保留最远点，用于检查被遮挡的点。
    """
    from PIL import Image

    u, v, depth, value = (np.asarray(x, dtype=np.float64).reshape(-1) for x in (u, v, depth, value))
    ow, oh = output_size or (width, height)
    ow, oh = max(1, int(ow)), max(1, int(oh))
    if ow * oh > MAX_LAYER_PIXELS:
        raise ValueError(f"点云图层输出不能超过 {MAX_LAYER_PIXELS} 个像素，请降低宽度")
    sx, sy = origin_scale
    finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(depth) & np.isfinite(value)
    px = np.rint(np.where(finite, (u + 0.5) * sx - 0.5, -1)).astype(np.int64)
    py = np.rint(np.where(finite, (v + 0.5) * sy - 0.5, -1)).astype(np.int64)
    ok = finite & (px >= 0) & (px < ow) & (py >= 0) & (py < oh)
    idx = np.nonzero(ok)[0]
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if not len(idx) or alpha <= 0:
        return None
    if point_size is None or point_size <= 0:
        point_size = auto_point_size(ow, oh)
    point_size = max(1, int(point_size))

    # idx 已按深度排序，排序位置就是可见性优先级。用 minimum.at 直接更新整数秩图，
    # 同时解决“同一偏移内多点落同像素”和“重复索引后写覆盖前写”，无需展开 size² 份坐标。
    order = np.lexsort((idx, depth[idx] if zbuffer else -depth[idx]))
    idx = idx[order]
    before, after = _stamp_radius(point_size)
    best_rank = np.full(ow * oh, len(idx), dtype=np.int32)
    for dy in range(-before, after + 1):
        for dx in range(-before, after + 1):
            x, y = px[idx] + dx, py[idx] + dy
            m = (x >= 0) & (x < ow) & (y >= 0) & (y < oh)
            if m.any():
                np.minimum.at(best_rank, y[m] * ow + x[m], np.nonzero(m)[0])
    occupied = best_rank < len(idx)
    target = np.nonzero(occupied)[0]
    ids = idx[best_rank[target]]
    keep = hash_mask(ids, density)
    target, ids = target[keep], ids[keep]
    if not len(target):
        return None

    t = normalize(value[ids], vmin, vmax, depth_scale if color_by == "depth" else "linear")
    rgb = tone_colors(t, tone, cmap)
    rgba = np.zeros((oh * ow, 4), np.uint8)
    rgba[target, :3] = rgb
    rgba[target, 3] = int(round(alpha * 255))
    return Image.fromarray(rgba.reshape(oh, ow, 4), "RGBA")


def point_layer_from_overlay(ov: dict, *, output_size=None, origin_scale=(1.0, 1.0), style=None, **overrides):
    """从 overlay 的投影点构建像素层；屏幕和导出使用同一套规则。"""
    p = ov.get("points")
    if p is None or not len(p.get("u", [])):
        return None
    values = style.as_dict() if isinstance(style, PointStyle) else dict(style or {})
    kw = {k: v for k, v in values.items() if k in PointStyle.__dataclass_fields__ and v is not None}
    if overrides:
        kw.update(overrides)
    ps = PointStyle(**kw).validate()
    return pixel_layer(p["u"], p["v"], p["depth"], p["value"], ov["width"], ov["height"],
                       vmin=p["vmin"], vmax=p["vmax"], color_by=p["color_by"],
                       output_size=output_size, origin_scale=origin_scale, **ps.render_kwargs())

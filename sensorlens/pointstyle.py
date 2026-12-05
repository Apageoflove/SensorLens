"""点云投影的着色与抽样，服务端渲染和测试共用的唯一实现。

颜色不改变几何：normalize 只把深度/强度/高度映射到 0..1；sample 用固定哈希抽样，
拖动密度滑块时点不会随机跳动。自动点大小按输出分辨率计算，避免 4K 原图上的 1 像素点
缩小后消失，也避免缩略图上原来的 2 像素点被放大成色块。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Google Turbo 官方 256 级色表的代表色（Apache-2.0），分段线性插值。
# https://gist.github.com/mikhailov-work/ee72ba4191942acecc03fe6da94fc73f
# 使用色表而不是多项式近似：近端和远端都保持官方颜色，不会出现端点偏色。
_TURBO_X = np.linspace(0, 1, 19)
_TURBO_RGB = np.array([
    [48, 18, 59], [65, 69, 171], [70, 107, 227], [62, 153, 254], [40, 188, 236],
    [21, 210, 193], [22, 226, 129], [65, 232, 63], [134, 237, 22], [201, 241, 39],
    [253, 248, 132], [251, 222, 66], [245, 184, 47], [236, 136, 44], [224, 90, 41],
    [212, 53, 39], [191, 26, 39], [156, 16, 35], [122, 4, 3],
], dtype=np.float64)

# Viridis 的关键控制点，线性插值即可；比 turbo 更克制，适合检查图像细节。
_VIRIDIS_X = np.array([0.0, 0.13, 0.25, 0.38, 0.5, 0.63, 0.75, 0.88, 1.0])
_VIRIDIS_RGB = np.array([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
                        [53, 154, 127], [109, 178, 84], [180, 204, 37], [253, 231, 37]], dtype=np.float64)


def colormap(t: np.ndarray, name: str = "turbo") -> np.ndarray:
    """输入 0..1，输出 uint8 RGB。turbo 接近 Foxglove 默认，viridis 更柔和，gray 只保留明暗。"""
    t = np.clip(np.asarray(t, dtype=np.float64), 0, 1)
    if name == "gray":
        g = np.round(t * 255).astype(np.uint8)
        return np.repeat(g[..., None], 3, axis=-1)
    if name == "viridis":
        return np.stack([np.interp(t, _VIRIDIS_X, _VIRIDIS_RGB[:, i]) for i in range(3)], axis=-1).astype(np.uint8)
    if name != "turbo":
        raise ValueError(f"未知色表 {name!r}")
    return np.stack([np.interp(t, _TURBO_X, _TURBO_RGB[:, i]) for i in range(3)], axis=-1).astype(np.uint8)


def normalize(value: np.ndarray, vmin: float, vmax: float, mode: str = "linear") -> np.ndarray:
    """深度归一化。log 适合同时看近处障碍和远处道路，sqrt 是两者的折中。"""
    v = np.asarray(value, dtype=np.float64)
    if mode == "log":
        lo = np.log1p(max(0.0, vmin))
        hi = np.log1p(max(lo + 1e-9, vmax))
        return (np.log1p(np.maximum(v, 0.0)) - lo) / (hi - lo)
    if mode == "sqrt":
        lo = np.sqrt(max(0.0, vmin))
        hi = np.sqrt(max(lo + 1e-9, vmax))
        return (np.sqrt(np.maximum(v, 0.0)) - lo) / (hi - lo)
    if mode != "linear":
        raise ValueError(f"未知深度映射 {mode!r}")
    return (v - vmin) / max(1e-9, vmax - vmin)


def tone_colors(t: np.ndarray, tone: str = "soft", cmap: str = "turbo") -> np.ndarray:
    c = colormap(t, cmap).astype(np.float32)
    if tone == "vivid":
        return c.astype(np.uint8)
    if tone == "mono":
        return np.tile(np.array([205, 230, 242], np.uint8), (*c.shape[:-1], 1))
    if tone == "soft":
        # 只混 18% 白色：保留深度层次，又不会像旧 jet 那样刺眼。
        return (c + (255 - c) * 0.18).astype(np.uint8)
    raise ValueError(f"未知色调 {tone!r}")


def sample_mask(n: int, density: float, seed: int = 0) -> np.ndarray:
    """固定哈希抽样；同一批点在不同密度下是嵌套子集，不会闪烁。"""
    density = float(np.clip(density, 0, 1))
    if density >= 1 or n == 0:
        return np.ones(n, dtype=bool)
    return hash_mask(np.arange(n, dtype=np.int64), density, seed)


def hash_mask(indices: np.ndarray, density: float, seed: int = 0) -> np.ndarray:
    """对任意点序号抽样；屏幕空间先用深度保留可见点，再抽稀，避免先抽稀把近处表面抹掉。"""
    density = float(np.clip(density, 0, 1))
    i = np.asarray(indices, dtype=np.int64)
    if density >= 1:
        return np.ones(len(i), dtype=bool)
    if density <= 0:
        return np.zeros(len(i), dtype=bool)
    h = (i.astype(np.uint64) + np.uint64(seed)) * np.uint64(2654435761)
    h ^= h >> np.uint64(16)
    h *= np.uint64(2246822507)
    h ^= h >> np.uint64(13)
    return (h % np.uint64(10_000)) < np.uint64(round(density * 10_000))


def auto_point_size(width: int, height: int) -> int:
    """按输出分辨率选择 1~2px 点；4K 导出相应使用更大的原图像素点。"""
    return int(np.clip(np.ceil(min(width, height) / 1200), 1, 2))


@dataclass
class PointStyle:
    """一套点云显示设置。size=0 表示按输出分辨率自动选择。"""
    density: float = 0.30
    size: int = 0
    alpha: float = 0.68
    tone: str = "soft"
    cmap: str = "turbo"
    depth_scale: str = "sqrt"
    max_depth: float = 120.0
    near: float = 0.8
    ego_filter: bool = True
    zbuffer: bool = True

    def render_kwargs(self) -> dict:
        return self.render_style()

    def validate(self) -> "PointStyle":
        """所有入口共用同一套校验，避免坏参数穿过缓存或绕过 overlay。"""
        for name in ("density", "alpha", "near", "max_depth"):
            v = getattr(self, name)
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) \
                    or not np.isfinite(v):
                raise ValueError(f"点云 {name} 必须是有限数值")
        if not 0 <= self.density <= 1:
            raise ValueError("点云 density 必须在 0~1 之间")
        if not 0 <= self.alpha <= 1:
            raise ValueError("点云 alpha 必须在 0~1 之间")
        if isinstance(self.size, (bool, np.bool_)) or not isinstance(self.size, (int, np.integer)) or not 0 <= self.size <= 8:
            raise ValueError("点大小必须是 0~8 的整数（0 表示自动）")
        if self.near < 0:
            raise ValueError("近裁剪必须是非负有限数")
        if self.max_depth > 0 and self.near >= self.max_depth:
            raise ValueError("最大深度必须是有限数，且大于近裁剪（<=0 表示不限）")
        if not isinstance(self.ego_filter, (bool, np.bool_)) or not isinstance(self.zbuffer, (bool, np.bool_)):
            raise ValueError("点云 ego_filter / zbuffer 必须是布尔值")
        if self.cmap not in ("turbo", "viridis", "gray"):
            raise ValueError("点云 cmap 可选: turbo, viridis, gray")
        if self.depth_scale not in ("linear", "sqrt", "log"):
            raise ValueError("点云 depth_scale 可选: linear, sqrt, log")
        if self.tone not in ("soft", "vivid", "mono"):
            raise ValueError("点云 tone 可选: soft, vivid, mono")
        return self

    def render_style(self) -> dict:
        """只取像素渲染参数，不把 overlay 的裁剪 / 自车过滤参数重复传进去。"""
        return dict(density=self.density, point_size=self.size, alpha=self.alpha, tone=self.tone,
                    cmap=self.cmap, depth_scale=self.depth_scale, zbuffer=self.zbuffer)

    def kwargs(self) -> dict:
        return self.as_dict()

    def as_dict(self) -> dict:
        return asdict(self)

    def public(self) -> dict:
        """给前端的设置和图例。色阶由同一份色表生成，图例不会和实际点色脱节。"""
        out = asdict(self)
        colors = tone_colors(np.linspace(0.0, 1.0, 17), self.tone, self.cmap)
        out["ramp"] = ["#" + "".join(f"{int(c):02x}" for c in rgb) for rgb in colors]
        return out

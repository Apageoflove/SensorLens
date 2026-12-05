"""数据集内的有界点云投影缓存。

只缓存在内存中，不写磁盘。每个 Dataset 有数量/字节上限，所有 Dataset 还共享一个进程级
字节预算，避免打开很多批次后累计耗尽内存。纯绘制参数不使几何投影失效。

预算只统计 ndarray 缓冲区；它不是 Python、NumPy 或图像解码器的精确 RSS 计量。不同缓存项
共享同一缓冲区时会保守地重复计数。死缓存由下一次 put/global_stats 惰性清理。
"""
from __future__ import annotations

import threading
import weakref
from collections import OrderedDict

import numpy as np

# 所有缓存共用一把锁：条目很少，锁竞争可忽略；统一锁序也避免跨缓存淘汰死锁。
_LOCK = threading.RLock()
_GLOBAL_LRU: OrderedDict[tuple, tuple[weakref.ref, int]] = OrderedDict()
_GLOBAL_BYTES = 0
GLOBAL_MAX_BYTES = 256 * 1024 * 1024


def _array_storage(value: np.ndarray) -> tuple[int, int]:
    """返回条目的数组身份和需保留的字节数。

    小视图也可能让整个上游数组继续驻留内存，因此按最底层 ndarray 的 nbytes 计数，而不是
    只数视图逻辑元素。同一条目内共享底层的多个视图只计一次。对象数组引用的 Python 对象和
    ndarray 外壳开销不计入；非 ndarray 的自定义缓冲区无法可靠计量。
    """
    root = value
    while isinstance(root.base, np.ndarray):
        root = root.base
    return id(root), int(root.nbytes)


def _remember_arrays(value) -> dict[int, int]:
    """迭代收集条目中的 ndarray 存储，避免循环容器导致递归崩溃。"""
    arrays: dict[int, int] = {}
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, np.ndarray):
            identity, size = _array_storage(item)
            arrays[identity] = max(size, arrays.get(identity, 0))
            continue
        if isinstance(item, (dict, list, tuple)):
            ident = id(item)
            if ident in seen:
                continue
            seen.add(ident)
            pending.extend(item.values() if isinstance(item, dict) else item)
    return arrays


def _evict_global() -> None:
    """在 _LOCK 下清理死缓存，并淘汰最久未使用的缓存项。"""
    global _GLOBAL_BYTES
    # 不能只检查最旧项：它可能仍存活，而后面的缓存已经销毁并占着预算。
    for token, (ref, size) in list(_GLOBAL_LRU.items()):
        cache = ref()
        if cache is None or token[1] not in cache._d:
            # 缓存已销毁、条目已移除，或缓存 id 被复用：不能继续占用全局预算。
            _GLOBAL_LRU.pop(token, None)
            _GLOBAL_BYTES -= size
    while _GLOBAL_BYTES > GLOBAL_MAX_BYTES and _GLOBAL_LRU:
        (cid, key), (ref, size) = _GLOBAL_LRU.popitem(last=False)
        cache = ref()
        if cache is not None:
            cache._remove(key)
        _GLOBAL_BYTES -= size


def global_stats() -> dict:
    with _LOCK:
        _evict_global()
        return {"bytes": _GLOBAL_BYTES, "max_bytes": GLOBAL_MAX_BYTES, "entries": len(_GLOBAL_LRU)}


class ProjectionCache:
    """按最近使用顺序保留少量投影，并用字节数上限防止大点集占满内存。"""

    def __init__(self, variants=8, max_bytes=128 * 1024 * 1024):
        self.variants = max(1, int(variants))
        self.max_bytes = max(1, int(max_bytes))
        self._d: OrderedDict[tuple, tuple[object, int]] = OrderedDict()
        self._bytes = 0
        self._self_ref: weakref.ref = weakref.ref(self)

    @staticmethod
    def size_of(value) -> int:
        return sum(_remember_arrays(value).values())

    def _remove(self, key, *, global_remove: bool = True) -> None:
        global _GLOBAL_BYTES
        old = self._d.pop(key, None)
        if old is None:
            return
        self._bytes -= old[1]
        if global_remove:
            entry = _GLOBAL_LRU.pop((id(self), key), None)
            if entry is not None:
                _GLOBAL_BYTES -= entry[1]

    def get(self, key: tuple):
        with _LOCK:
            entry = self._d.get(key)
            if entry is None:
                return None
            self._d.move_to_end(key)
            token = (id(self), key)
            if token in _GLOBAL_LRU:
                _GLOBAL_LRU.move_to_end(token)
            return entry[0]

    def put(self, key: tuple, value) -> None:
        global _GLOBAL_BYTES
        size = self.size_of(value)
        with _LOCK:
            _evict_global()
            self._remove(key)
            self._d[key] = (value, size)
            self._bytes += size
            token = (id(self), key)
            _GLOBAL_LRU[token] = (self._self_ref, size)
            _GLOBAL_LRU.move_to_end(token)
            _GLOBAL_BYTES += size
            # 保留既有契约：超过单缓存上限的条目若已淘汰其他项，可以单独存在。
            # 不特殊丢弃它，否则会破坏现有测试；下一次插入时它作为最旧项先被淘汰。
            while len(self._d) > self.variants or (self._bytes > self.max_bytes and len(self._d) > 1):
                self._remove(next(iter(self._d)))
            _evict_global()

    def clear(self) -> None:
        with _LOCK:
            for key in list(self._d):
                self._remove(key)

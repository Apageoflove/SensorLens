"""投影缓存的进程预算、销毁清理和并发合成回归。"""
import gc
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from sensorlens import projection
from sensorlens.autocalib import AutoCalib
from sensorlens.correction import manual_delta, projection_snapshot
from sensorlens.dataset import Dataset
from sensorlens.pointstyle import PointStyle
from sensorlens.projection import ProjectionCache, global_stats


def _reset_global(monkeypatch):
    projection._GLOBAL_LRU.clear()
    projection._GLOBAL_BYTES = 0
    monkeypatch.setattr(projection, "GLOBAL_MAX_BYTES", 256 * 1024 * 1024)


def test_global_budget_evicts_lru_and_updates_each_cache(monkeypatch):
    _reset_global(monkeypatch)
    monkeypatch.setattr(projection, "GLOBAL_MAX_BYTES", 96)
    a = ProjectionCache(variants=4, max_bytes=1000)
    b = ProjectionCache(variants=4, max_bytes=1000)
    a_value = {"n": np.zeros(6, dtype=np.float32)}  # 24 bytes
    b_value = {"n": np.zeros(6, dtype=np.float32)}
    c_value = {"n": np.zeros(6, dtype=np.float32)}
    d_value = {"n": np.zeros(6, dtype=np.float32)}
    a.put(("a",), a_value)
    b.put(("b",), b_value)
    assert global_stats() == {"bytes": 48, "max_bytes": 96, "entries": 2}
    assert a.get(("a",)) is a_value  # a becomes MRU
    c = ProjectionCache(variants=4, max_bytes=1000)
    c.put(("c",), c_value)
    d = ProjectionCache(variants=4, max_bytes=1000)
    d.put(("d",), d_value)  # 96 total, exactly at budget
    assert global_stats()["bytes"] == 96 and global_stats()["entries"] == 4
    assert a.get(("a",)) is a_value
    c.put(("extra",), d_value)  # 120 total: b is LRU and must be evicted
    assert b.get(("b",)) is None
    assert b._bytes == 0
    assert a.get(("a",)) is a_value
    assert c.get(("c",)) is c_value
    assert d.get(("d",)) is d_value
    assert global_stats() == {"bytes": 96, "max_bytes": 96, "entries": 4}
    a.clear()
    b.clear()
    c.clear()
    d.clear()
    assert global_stats() == {"bytes": 0, "max_bytes": 96, "entries": 0}


def test_destroyed_cache_is_not_counted_and_cannot_evict_live_entries(monkeypatch):
    _reset_global(monkeypatch)
    cache = ProjectionCache(max_bytes=1000)
    cache.put(("dead",), {"n": np.zeros(8)})  # 64 bytes
    assert global_stats()["bytes"] == 64
    cache_ref = weakref.ref(cache)
    dead_ref = cache_ref
    del cache
    gc.collect()
    assert cache_ref() is None

    # 一个已销毁的缓存索引即使排在 LRU 最前，也不能丢掉活缓存的数据。
    live = ProjectionCache(max_bytes=1000)
    live.put(("live",), {"n": np.zeros(8)})
    with projection._LOCK:
        # Inject bookkeeping-only residue with no corresponding counted bytes, so the
        # stale index must be removed without touching the live entry or subtracting again.
        projection._GLOBAL_LRU[(id(dead_ref), ("dead",))] = (dead_ref, 0)
        projection._GLOBAL_LRU.move_to_end((id(dead_ref), ("dead",)))
        stats = projection.global_stats()  # nested RLock acquisition is safe
    assert stats == {"bytes": 64, "max_bytes": 256 * 1024 * 1024, "entries": 1}
    assert live.get(("live",)) is not None


def test_array_sizes_count_shared_views_and_retained_storage(monkeypatch):
    _reset_global(monkeypatch)
    base = np.arange(20, dtype=np.float64)
    contiguous = base[2:10]
    strided = base[::2]
    assert ProjectionCache.size_of({"a": contiguous, "b": contiguous.copy()}) == base.nbytes + contiguous.nbytes
    assert ProjectionCache.size_of({"a": strided}) == base.nbytes
    # 同一底层存储的多个视图（含负跨度）只计一次，避免漏算保活的上游数组。
    assert ProjectionCache.size_of({"a": strided[::-1]}) == base.nbytes
    assert ProjectionCache.size_of({"a": base[::2], "b": base[1::2]}) == base.nbytes
    # 同一 ndarray 对象反复出现只算一次。
    assert ProjectionCache.size_of([contiguous, contiguous, {"again": contiguous}]) == base.nbytes

    cache = ProjectionCache(variants=1, max_bytes=base.nbytes)
    cache.put(("views",), {"a": base[::2], "b": base[1::2]})
    assert cache._bytes == base.nbytes
    del base, contiguous, strided
    gc.collect()
    assert global_stats()["bytes"] == cache._bytes
    assert cache.get(("views",)) is not None
    cache.clear()
    assert global_stats()["bytes"] == 0


def test_per_cache_byte_limit_and_oversized_replacement(monkeypatch):
    _reset_global(monkeypatch)
    cache = ProjectionCache(variants=4, max_bytes=100)
    a = {"n": np.zeros(6, dtype=np.float32)}  # 24
    b = {"n": np.zeros(6, dtype=np.float32)}
    cache.put(("a",), a)
    cache.put(("b",), b)
    assert global_stats()["bytes"] == 48
    cache.put(("big",), {"n": np.zeros(101, dtype=np.float32)})  # 404, over per-entry limit
    # Preserve the existing public contract: a single over-limit entry may be retained,
    # but it must replace older entries; any following insert evicts the old big entry first.
    assert cache.get(("big",)) is not None
    assert cache.get(("a",)) is None and cache.get(("b",)) is None
    assert len(cache._d) == 1 and cache._bytes == 404
    assert global_stats()["bytes"] == 404
    cache.put(("big",), {"n": np.zeros(101, dtype=np.float32)})
    assert len(cache._d) == 1 and cache._bytes == 404
    cache.put(("next",), a)
    assert cache.get(("big",)) is None
    assert len(cache._d) == 1 and cache._bytes == 24
    assert global_stats()["bytes"] == 24
    cache.clear()
    assert global_stats()["bytes"] == 0

    # 跨缓存共享同一底层存储时，两个可独立淘汰的条目都占预算。
    owner = ProjectionCache(variants=1, max_bytes=1000)
    shared = np.zeros(8)
    view = shared[::2]
    owner.put(("owner",), view)
    assert global_stats()["bytes"] == shared.nbytes
    del owner
    gc.collect()
    assert global_stats()["bytes"] == 0


def test_shared_array_budget_counts_each_cached_reference(monkeypatch):
    _reset_global(monkeypatch)
    shared = np.zeros(16, dtype=np.float32)
    a = ProjectionCache(max_bytes=128)
    b = ProjectionCache(max_bytes=128)
    a.put(("a",), {"n": shared})
    b.put(("b",), {"n": shared})
    # Same storage, two independently evictable cache entries: count both.
    assert global_stats()["bytes"] == 128
    b.clear()
    assert global_stats()["bytes"] == 64
    assert a.get(("a",)) is not None


def test_cyclic_containers_do_not_break_size_accounting():
    value = {"n": np.zeros(4)}
    value["self"] = value
    assert ProjectionCache.size_of(value) == 32


def test_concurrent_put_clear_and_stats_keep_accounting_consistent(monkeypatch):
    _reset_global(monkeypatch)
    monkeypatch.setattr(projection, "GLOBAL_MAX_BYTES", 8192)
    caches = [ProjectionCache(variants=8, max_bytes=4096) for _ in range(4)]
    errors = []
    barrier = threading.Barrier(5)

    def worker(index):
        try:
            cache = caches[index]
            barrier.wait(timeout=5)
            for i in range(300):
                cache.put((index, i % 12), {"n": np.full(32, i, dtype=np.float32)})
                cache.get((index, (i + 1) % 12))
                if i % 7 == 0:
                    cache.clear()
                if i % 11 == 0:
                    stats = global_stats()
                    assert 0 <= stats["bytes"] <= stats["max_bytes"]
                    assert stats["entries"] >= 0
        except BaseException as exc:  # surfaced in the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not errors, errors
    stats = global_stats()
    assert stats["bytes"] == sum(cache._bytes for cache in caches)
    assert stats["entries"] == sum(len(cache._d) for cache in caches)
    assert stats["bytes"] <= projection.GLOBAL_MAX_BYTES
    for cache in caches:
        cache.clear()
    assert global_stats()["bytes"] == 0 and global_stats()["entries"] == 0


def test_projection_snapshot_reuses_exact_decision_without_reread(monkeypatch):
    frame = SimpleNamespace(sequence="seq", cameras={"C": object()})
    decision = {"action": "confirm", "fix": {"delta_deg": [0.0, 1.0, 0.0]}, "origin": "batch"}
    ds = SimpleNamespace(frames=[frame], get_frame=lambda idx: frame,
                         projection_decision=lambda idx, cam: (decision, "fingerprint"))
    calls = []

    class FakeCalib:
        def get(self, sequence, cam, sync, *, decision):
            calls.append((sequence, cam, sync, decision))
            return {"status": "confirmed", "fix": decision["fix"], "decision": decision}

    monkeypatch.setattr("sensorlens.autocalib.for_dataset", lambda _ds: FakeCalib())
    snapshot = projection_snapshot(ds, 0, "C", sync=False)
    assert snapshot["decision"] is decision
    assert snapshot["fix"] == decision["fix"]
    assert calls == [("seq", "C", False, decision)]
    assert calls[0][3] is decision


def test_projection_key_includes_full_decision_snapshot():
    frame = SimpleNamespace(sequence="seq", cameras={"C": object()}, lidars={})
    ds = SimpleNamespace(frames=[frame], get_frame=lambda idx: frame, _clouds_in_ann=set(), _ann_yaw=None)
    ds.annotation_yaw = lambda: None
    ds.lidar_name = lambda frame, name: name
    first_decision = {"action": "confirm", "fix": {"delta_deg": [0.0, 1.0, 0.0]}, "time": "first"}
    second_decision = {"action": "confirm", "fix": {"delta_deg": [0.0, 1.0, 0.0]}, "time": "second"}
    common = dict(color_by="depth", max_points=150000, sync=False)
    first = {
        "fingerprint": "fingerprint", "sync": False, "status": "confirmed", "show_anyway": False,
        "fix": first_decision["fix"], "manual": False, "corrected": True, "refined": True,
        "decision": first_decision,
    }
    second = dict(first, decision=second_decision)
    delta = manual_delta([1, 0, 0])
    a = Dataset.projection_key(ds, 0, "C", PointStyle(), projection=first, manual_delta=delta, **common)
    b = Dataset.projection_key(ds, 0, "C", PointStyle(), projection=second, manual_delta=delta, **common)
    assert a != b
    assert Dataset.projection_key(ds, 0, "C", PointStyle(), projection=first, manual_delta=delta, **common) == a


def test_projection_key_distinguishes_absolute_matrix_previews():
    frame = SimpleNamespace(sequence="seq", cameras={"C": object()}, lidars={})
    ds = SimpleNamespace(frames=[frame], get_frame=lambda idx: frame, _clouds_in_ann=set(), _ann_yaw=None)
    ds.annotation_yaw = lambda: None
    ds.projection_decision = lambda idx, cam: (None, "fingerprint")
    common = dict(color_by="depth", max_points=150000, sync=False)
    base = Dataset.projection_key(ds, 0, "C", PointStyle(), **common)
    identity = Dataset.projection_key(ds, 0, "C", PointStyle(), camera_matrix=np.eye(4), **common)
    shifted = np.eye(4)
    shifted[0, 3] = 0.5
    target = Dataset.projection_key(ds, 0, "C", PointStyle(), camera_matrix=shifted.tolist(), **common)
    assert len({base, identity, target}) == 3
    assert Dataset.projection_key(ds, 0, "C", PointStyle(), camera_matrix=shifted.tolist(), **common) == target
    with pytest.raises(ValueError, match="不能同时提供"):
        Dataset.projection_key(ds, 0, "C", PointStyle(), manual_delta=manual_delta([1, 0, 0]),
                               camera_matrix=shifted, **common)


def test_sequence_fingerprint_uses_first_nonmissing_frame_and_is_cached(monkeypatch):
    refs = [
        SimpleNamespace(sequence="seq", cameras={"C": object()}, missing={"C"}),
        SimpleNamespace(sequence="seq", cameras={"C": object()}, missing=set()),
        SimpleNamespace(sequence="other", cameras={"C": object()}, missing=set()),
    ]
    ds = SimpleNamespace(frames=refs)
    calls = []

    def fake_fingerprint(frame, cam):
        calls.append((id(frame), cam))
        return f"fp-{len(calls)}"

    monkeypatch.setattr("sensorlens.autocalib.fingerprint", fake_fingerprint)
    ac = AutoCalib(ds)
    ds.get_frame = lambda idx: refs[idx]
    assert ac.fingerprint("seq", "C") == "fp-1"
    assert calls == [(id(refs[1]), "C")]
    assert ac.fingerprint("seq", "C") == "fp-1"
    assert calls == [(id(refs[1]), "C")]
    assert ac.fingerprint("other", "C") == "fp-2"
    assert calls[-1] == (id(refs[2]), "C")

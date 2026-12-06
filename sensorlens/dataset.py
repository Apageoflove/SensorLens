"""数据集：目录、zip（不解压，按需随机读取）或二者组合；建立帧索引并按需加载。

大数据集：JSON 很多时用多进程并行建索引；索引结果按“文件清单 + 适配器 + 版本”缓存到磁盘，
再次打开同一份数据时直接读缓存。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import re
import threading
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import annframe, automap, rig
from .adapter import apply_adapter, detect, looks_canonical
from .integrity import ImageChecker, ImageCorrupt, ZipCopies
from .motion import Trajectory
from .pointcloud import load_points_ex
from .schema import DEFAULT_CONVENTIONS, Frame, SchemaError, iter_named, merge_conventions, normalize_doc, parse_frame, sensor_names

INDEX_VERSION = 13
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
POINTS_EXT = (".bin", ".pcd", ".ply", ".npy")
DATA_EXT = IMAGE_EXT + POINTS_EXT + (".json",)
PARALLEL_MIN_JSON = 400
# 单帧 JSON 一般几 KB 到几 MB；再大的多半是整个数据集的元数据表（如 nuScenes 的 sample_data.json），
# 整个读进内存会卡死甚至耗尽内存
MAX_FRAME_JSON = 64 * 1024 * 1024
CALIB_PATH = re.compile(r"(^|/)[^/]*(calib|param|intrinsic|extrinsic)[^/]*/|calib[^/]*\.json$", re.I)
MAX_CALIB_FILES = 4000
JUNK_DIRS = {"__MACOSX", "__pycache__", "node_modules", "$RECYCLE.BIN", "System Volume Information", "venv"}
JUNK_FILES = {"thumbs.db", "desktop.ini"}


def _junk_dir(d: str) -> bool:
    return d.startswith(".") or d in JUNK_DIRS


def _ignored(name: str) -> bool:
    parts = name.split("/")
    base = parts[-1]
    return base.startswith(".") or base.lower() in JUNK_FILES or any(_junk_dir(p) for p in parts[:-1])


class Noise:
    """记录被忽略的无关文件（按扩展名计数），供界面提示“文件夹里有多少噪音”。"""

    def __init__(self):
        self.count = 0
        self.bytes = 0
        self.by_ext: dict[str, int] = {}

    def add(self, name: str, size: int) -> None:
        self.count += 1
        self.bytes += size
        ext = posixpath.splitext(name)[1].lower() or "(无扩展名)"
        self.by_ext[ext] = self.by_ext.get(ext, 0) + 1

    def merge(self, other: "Noise") -> None:
        self.count += other.count
        self.bytes += other.bytes
        for k, v in other.by_ext.items():
            self.by_ext[k] = self.by_ext.get(k, 0) + v

    def describe(self) -> dict:
        top = sorted(self.by_ext.items(), key=lambda kv: -kv[1])[:8]
        return {"count": self.count, "bytes": self.bytes, "by_ext": dict(top)}


class DirStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._stat: dict[str, tuple[int, int]] = {}
        self.noise = Noise()
        for dirpath, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if not _junk_dir(d)]
            for fn in files:
                p = Path(dirpath) / fn
                if p.suffix.lower() == ".zip":
                    continue
                rel = p.relative_to(self.root).as_posix()
                if _ignored(rel):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if not rel.lower().endswith(DATA_EXT):
                    self.noise.add(rel, st.st_size)
                    continue
                self._stat[rel] = (st.st_size, st.st_mtime_ns)
        self._names = sorted(self._stat)

    def names(self) -> list[str]:
        return self._names

    def read(self, name: str) -> bytes:
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root):
            raise FileNotFoundError(name)
        return p.read_bytes()

    def size(self, name: str) -> int:
        return self._stat[name][0]

    def spec(self):
        return ["dir", str(self.root)]

    def signature(self) -> str:
        h = hashlib.sha1()
        for n in self._names:
            h.update(f"{n}|{self._stat[n][0]}|{self._stat[n][1]}\n".encode("utf-8"))
        return h.hexdigest()


class ZipStore:
    def __init__(self, path: str | Path, base: str = ""):
        self.path = Path(path).resolve()
        # zip 所在目录相对数据根目录的路径，用来判断它是不是目录里已有文件的备份
        self.base = base
        self._zf = zipfile.ZipFile(self.path)
        self._lock = threading.Lock()
        self.noise = Noise()
        self._size: dict[str, int] = {}
        for i in self._zf.infolist():
            if i.is_dir() or _ignored(i.filename):
                continue
            if i.filename.lower().endswith(DATA_EXT):
                self._size[i.filename] = i.file_size
            else:
                self.noise.add(i.filename, i.file_size)
        self._names = sorted(self._size)

    def names(self) -> list[str]:
        return self._names

    def read(self, name: str) -> bytes:
        with self._lock:
            return self._zf.read(name)

    def size(self, name: str) -> int:
        return self._size[name]

    def info(self, name: str) -> zipfile.ZipInfo:
        return self._zf.getinfo(name)

    def close(self) -> None:
        self._zf.close()

    def spec(self):
        return ["zip", str(self.path), self.base]

    def signature(self) -> str:
        st = self.path.stat()
        return hashlib.sha1(f"{self.path}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()


class CompositeStore:
    """把多个存储合成一个命名空间。

    后加入的 zip 和已有文件同名时分两种情况：
    - 抽查的重名文件至少一半内容相同（CRC 一致）：这个 zip 是已有文件的备份（例如数据目录里同时有 samples/ 和 samples.zip），
      重名条目登记为副本，读图时用来校验和替换损坏的文件；
    - 否则（例如两个目录结构相同的序列 zip）：给它的全部文件名加上 "<zip 文件名>/" 前缀，避免后一个被静默覆盖。
    """

    COPY_RATIO = 0.5
    COPY_SAMPLE = 24

    def __init__(self, stores: list):
        self.stores = stores
        self._map: dict[str, tuple[object, str]] = {}
        self.prefixes: list[str] = []
        self.copies = ZipCopies()
        for s in stores:
            names = s.names()
            base = getattr(s, "base", "")
            keyed = [(n, posixpath.join(base, n) if base and posixpath.join(base, n) in self._map else n)
                     for n in names]
            overlap = [(n, k) for n, k in keyed if k in self._map]
            prefix = ""
            if overlap and isinstance(s, ZipStore):
                step = max(1, len(overlap) // self.COPY_SAMPLE)
                sample = overlap[::step][:self.COPY_SAMPLE]
                same = sum(1 for n, k in sample if s.info(n).CRC == self._crc_of(k))
                if same >= self.COPY_RATIO * len(sample):
                    for n, k in overlap:
                        self.copies.add(k, s.path.name, s.info(n).CRC, lambda _s=s, _n=n: _s.read(_n))
                    taken = {n for n, _ in overlap}
                    for n, k in keyed:
                        if n not in taken:
                            self._map.setdefault(n, (s, n))
                    continue
            if overlap:
                label = getattr(s, "path", None)
                prefix = (label.name if label is not None else f"store{len(self.prefixes)}") + "/"
                while any(k.startswith(prefix) for k in self._map):
                    prefix = "_" + prefix
                self.prefixes.append(prefix)
            for n in names:
                self._map.setdefault(prefix + n, (s, n))
        self._names = sorted(self._map)

    def _crc_of(self, name: str) -> int | None:
        s, n = self._map[name]
        try:
            return s.info(n).CRC if isinstance(s, ZipStore) else zlib.crc32(s.read(n))
        except (KeyError, OSError):
            return None
    def names(self) -> list[str]:
        return self._names

    def prefix_of(self, name: str) -> str:
        return next((p for p in self.prefixes if name.startswith(p)), "")

    def read(self, name: str) -> bytes:
        if name not in self._map:
            raise FileNotFoundError(name)
        s, n = self._map[name]
        return s.read(n)

    def size(self, name: str) -> int:
        s, n = self._map[name]
        return s.size(n)

    @property
    def noise(self) -> Noise:
        out = Noise()
        for s in self.stores:
            if hasattr(s, "noise"):
                out.merge(s.noise)
        return out

    def close(self) -> None:
        for s in self.stores:
            if hasattr(s, "close"):
                s.close()

    def spec(self):
        return ["composite", [s.spec() for s in self.stores]]

    def signature(self) -> str:
        return hashlib.sha1("|".join(s.signature() for s in self.stores).encode()).hexdigest()


def store_from_spec(spec):
    kind = spec[0]
    if kind == "dir":
        return DirStore(spec[1])
    if kind == "zip":
        return ZipStore(spec[1], spec[2] if len(spec) > 2 else "")
    if kind == "composite":
        return CompositeStore([store_from_spec(s) for s in spec[1]])
    raise ValueError(f"未知存储类型 {kind}")


class LRU:
    def __init__(self, size: int):
        self.size = size
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, factory):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        val = factory()
        with self._lock:
            self._d[key] = val
            while len(self._d) > self.size:
                self._d.popitem(last=False)
        return val

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@dataclass
class FrameRef:
    json_name: str
    sub: int
    frame_id: str
    cameras: list[str] = field(default_factory=list)
    lidars: list[str] = field(default_factory=list)
    sequence: str = ""
    timestamp: float | None = None
    poses: list = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def _frame_ref(name: str, sub: int, fid: str, d: dict, f: Frame, missing: list[str]) -> FrameRef:
    seq = f.sequence or posixpath.dirname(name)
    poses = [[t, np.round(T, 9).tolist()] for t, T in f.pose_samples()]
    return FrameRef(name, sub, fid, sensor_names(d, "cameras"), sensor_names(d, "lidars"), seq, f.timestamp, poses,
                    missing)


def _calibration_list_entry(entry) -> bool:
    """BEV 式无图无标注的标定条目；真实帧即使文件名叫 calibration 也不能走这条捷径。"""
    if not isinstance(entry, dict):
        return False
    if automap._find(entry, automap.IMAGE_KEYS, automap._img, 2, any_key=True) or automap._find(
            entry, automap.PC_KEYS, automap._pc, 2, any_key=True):
        return False
    # 静态共享标定可以有标定列表直接写相机内参，也可以放在 camera_internal 下。
    has_intrinsic = bool(automap._find(entry, automap.INTR_KEYS, automap._intr, 2))
    if not has_intrinsic:
        return False
    for _, members, _ in automap._collections(entry, 2):
        if automap._ann_kinds(members):
            return False
    return True


def _scan(ds: "Dataset", names: list[str]) -> list[dict]:
    """读取一批 JSON，返回每个文件的 extends 目标和其中的帧（或错误）。"""
    out = []
    for n in names:
        item: dict = {"name": n, "extends": None, "error": None, "frames": [], "skipped": [], "warnings": [], "used": []}
        size = ds.store.size(n) if hasattr(ds.store, "size") else 0
        if size > MAX_FRAME_JSON:
            item["error"] = (f"文件 {size / 1048576:.0f} MB，太大，不像单帧 JSON，已跳过（若是 nuScenes 元数据，"
                             "请用“打开本地文件夹”指向数据根目录）")
            out.append(item)
            continue
        try:
            raw = json.loads(ds.store.read(n).decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError) as e:
            item["error"] = f"JSON 解析失败: {e}"
            out.append(item)
            continue
        if isinstance(raw, dict) and isinstance(raw.get("extends"), str):
            item["extends"] = ds.resolve(raw["extends"], posixpath.dirname(n))
        try:
            docs = ds._canonical(n)
        except Exception as e:  # noqa: BLE001 - 单个文件出错不影响整个数据集
            item["error"] = str(e)
            out.append(item)
            continue
        stem = posixpath.splitext(posixpath.basename(n))[0]
        cm = ds.calib_files()
        calib_only = n in cm and all(
            not d.get("annotations") and not d.get("lidars") and not any(
                c.get("image") or c.get("path") for _, c in iter_named(d.get("cameras"))) for d in docs if isinstance(d, dict))
        if calib_only:
            item["skipped"].append([n, "只有相机标定，作为同目录各帧的公共标定使用"])
            out.append(item)
            continue
        for i, d in enumerate(docs):
            label = n if len(docs) == 1 else f"{n}#{i}"
            d = normalize_doc(d)
            if not sensor_names(d, "cameras") and not sensor_names(d, "lidars") \
                    and d.get("annotations"):
                # 纯标注文档也交给同 clip 的标定/图片流关联，不能先作为无传感器错误丢弃。
                d = ds._merge_calib(ds._attach_rig([d], n)[0], n)
                if not sensor_names(d, "cameras") and not sensor_names(d, "lidars"):
                    item["skipped"].append([label, "没有相机或雷达"])
                    continue
            try:
                d = ds.with_sizes(d, posixpath.dirname(n), n)
                parse_notes: list[str] = []
                f = parse_frame(d, source=n, base_dir=posixpath.dirname(n), warnings=parse_notes,
                                tolerate_invalid=True)
                # 原始规范没有写 camera 的单个相机帧，2D 标注仍应显示在该唯一相机上。
                if len(f.cameras) == 1 and any(a.kind in ("box2d", "polyline2d", "polygon2d", "points2d")
                                               and a.camera is None for a in f.annotations):
                    cam = next(iter(f.cameras))
                    for a in f.annotations:
                        if a.kind in ("box2d", "polyline2d", "polygon2d", "points2d") and a.camera is None:
                            a.camera = cam
            except (SchemaError, ValueError, TypeError) as e:
                item["skipped"].append([label, str(e)])
                continue
            fid = str(d.get("frame_id") or (stem if len(docs) == 1 else f"{stem}#{i}"))
            missing = []
            for cam in f.cameras:
                img = ds.find_image(f, cam, n)
                if img is None:
                    missing.append(cam)
                else:
                    item["used"].append(img)
            item["frames"].append(asdict(_frame_ref(n, i, fid, d, f, missing)))
            item["warnings"].extend([label, note] for note in parse_notes)
        out.append(item)
    return out


def _scan_worker(store_spec, adapter, adapters, names):
    ds = Dataset(store_from_spec(store_spec), adapter, adapters, index=[])
    try:
        return _scan(ds, names)
    finally:
        if hasattr(ds.store, "close"):
            ds.store.close()


class Dataset:
    def __init__(self, store, adapter: str = "auto", adapters: dict | None = None,
                 only: list[str] | None = None, index: list[FrameRef] | None = None,
                 cache_path: str | Path | None = None, workers: int | None = None, virtual=None):
        self.store = store
        # virtual：不是逐帧 JSON 的数据源（如 nuScenes 元数据表），由它直接提供帧索引和每帧的标准格式文档
        self.virtual = virtual
        self.adapter_name = adapter or "auto"
        self.adapters = adapters or {}
        if self.adapter_name != "auto" and self.adapter_name not in self.adapters:
            raise SchemaError(f"适配器 {self.adapter_name!r} 不存在，可用: {list(self.adapters)}")
        names = store.names()
        self._names = set(names)
        self._by_base: dict[str, list[str]] = {}
        for n in names:
            self._by_base.setdefault(posixpath.basename(n).lower(), []).append(n)
        self.images = [n for n in names if n.lower().endswith(IMAGE_EXT)]
        self.pointclouds = [n for n in names if n.lower().endswith(POINTS_EXT)]
        self._docs = LRU(16)
        self._frames = LRU(64)
        self._image_claims: dict[str, set[tuple[str, tuple[str, str, str, int]]]] = {}
        self._points = LRU(6)
        self._projection_lock = threading.Lock()
        self._traj: dict[str, Trajectory] = {}
        self._traj_lock = threading.Lock()
        self.images_checked = ImageChecker(store)
        self._inferred: dict[str, dict | None] = {}
        self._infer_lock = threading.Lock()
        self._calib: dict[str, list[dict]] | None = None
        self._rig_list: list | None = None
        self._sizes: dict[str, tuple[int, int]] = {}
        self._ann_yaw: float | None = None
        self._ann_yaw_done = False
        self._clouds_in_ann: set[str] = set()
        self._ann_yaw_lock = threading.Lock()
        self.skipped: list[tuple[str, str]] = []
        self.index_info: dict = {}
        if index is not None:
            self.frames: list[FrameRef] = index
        elif virtual is not None:
            self.frames = virtual.refs()
            self.skipped = list(virtual.skipped)
            self.index_info = dict(virtual.info)
        else:
            self.frames = self._load_or_build_index(only, cache_path, workers)
        noise = getattr(store, "noise", None)
        if noise is not None and noise.count:
            self.index_info["ignored_files"] = noise.describe()
        copies = getattr(store, "copies", None)
        copies = copies() if callable(copies) else copies
        if copies is not None and len(copies):
            self.index_info["image_copies"] = copies.describe()
        if self.virtual is None and self.frames:
            # 建索引可能在子进程里完成，或者直接读了缓存；这里在本进程里把用到的格式再识别一遍（结果相同）
            seen = []
            for r in self.frames:
                if not r.json_name.startswith("@") and r.json_name not in seen:
                    seen.append(r.json_name)
                    if len(seen) >= 4:
                        break
            for n in seen:
                try:
                    self._canonical(n)
                except Exception:  # noqa: BLE001
                    pass
            fmt = self.inferred_formats()
            if fmt:
                self.index_info["inferred_formats"] = fmt

    # ---------- 路径解析 ----------
    def resolve(self, path: str, base_dir: str = "") -> str | None:
        if not path:
            return None
        path = str(path).replace("\\", "/")
        prefix = self.store.prefix_of(base_dir + "/") if hasattr(self.store, "prefix_of") else ""
        rel = posixpath.normpath(path).lstrip("/")
        for cand in (posixpath.normpath(posixpath.join(base_dir, path)), prefix + rel, rel):
            if cand in self._names:
                return cand
        hits = self._by_base.get(posixpath.basename(path).lower(), [])
        if prefix:
            hits = [h for h in hits if h.startswith(prefix)]
        if len(hits) <= 1:
            return hits[0] if hits else None
        # 路径前缀对不上（s3:// 地址、采集机上的绝对路径、多一层上级目录）时，按最长的公共后缀确定唯一的文件
        parts = [p for p in rel.lower().split("/") if p and p != ".."]
        for k in range(len(parts), 1, -1):
            suf = "/".join(parts[-k:])
            m = [h for h in hits if h.lower() == suf or h.lower().endswith("/" + suf)]
            if m:
                return m[0] if len(m) == 1 else None
        return None

    # ---------- JSON 与索引 ----------
    def _raw_json(self, name: str, depth: int = 0) -> dict:
        if depth > 8:
            raise SchemaError(f"{name}: extends 嵌套过深")
        doc = json.loads(self.store.read(name).decode("utf-8-sig"))
        if isinstance(doc, dict) and "extends" in doc:
            ref = self.resolve(doc["extends"], posixpath.dirname(name))
            if ref is None:
                raise SchemaError(f"{name}: extends 指向的文件 {doc['extends']!r} 不存在")
            over = {k: v for k, v in doc.items() if k != "extends"}
            doc = deep_merge(self._raw_json(ref, depth + 1), over)
        return doc

    def _pick_adapter(self, doc) -> dict | None:
        if self.adapter_name != "auto":
            return self.adapters[self.adapter_name]
        if looks_canonical(doc):
            return None
        for spec in self.adapters.values():
            if detect(doc, spec):
                return spec
        ad = self._infer(doc)
        if ad is None:
            if isinstance(doc, dict) and (isinstance(doc.get("image"), str) or isinstance(doc.get("camera"), dict)):
                return None  # 单图简写即使带少量未知元数据，也仍可按图片浏览
            raise SchemaError("无法识别 JSON 格式：没有找到相机、图片路径、点云或标注（可以在 adapters/ 下写一个适配器）")
        return ad

    # ---------- 未知格式自动识别 ----------
    INFER_SAMPLE = 8
    INFER_SCAN = 48

    def _json_names(self) -> list[str]:
        return [n for n in self.store.names() if n.lower().endswith(".json")]

    def _peek(self, name: str):
        try:
            if hasattr(self.store, "size") and self.store.size(name) > MAX_FRAME_JSON:
                return None
            return json.loads(self.store.read(name).decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError, OSError, KeyError):
            return None

    def _sample_names(self) -> list[str]:
        """抽样的 JSON：均匀取一些，再加上名字像标定文件的。结果只取决于文件清单，各进程一致。"""
        names = self._json_names()
        step = max(1, len(names) // self.INFER_SCAN)
        pick = names[::step][:self.INFER_SCAN]
        calibish = [n for n in names if re.search(r"calib|sensor|param|extrinsic|intrinsic|rig",
                                                   posixpath.basename(n), re.I)][:16]
        return list(dict.fromkeys(pick + calibish))

    def _infer(self, doc) -> dict | None:
        sig = automap.signature(doc)
        with self._infer_lock:
            if sig in self._inferred:
                return self._inferred[sig]
        same = [doc]
        for n in self._sample_names():
            if len(same) > self.INFER_SAMPLE:
                break
            d = self._peek(n)
            if d is not None and d is not doc and automap.signature(d) == sig and d != doc:
                same.append(d)
        try:
            ad = automap.infer(same)
        except (ValueError, TypeError, KeyError, IndexError) as e:
            ad = None
            self.index_info.setdefault("infer_errors", []).append(str(e))
        with self._infer_lock:
            self._inferred[sig] = ad
        return ad

    def calib_files(self) -> set[str]:
        return set(self._calib_map())

    def _calib_map(self) -> dict[str, list[dict]]:
        """未知格式里“只有相机标定”的 JSON（文件名 -> 标准格式的相机列表），供同目录 / 上级目录的帧共用。"""
        if self._calib is not None:
            return self._calib
        out: dict[str, list[dict]] = {}
        if self.adapter_name == "auto" and self.virtual is None:
            names = self._json_names()
            # 抽样之外，路径或文件名像标定的小 JSON 也全部检查，覆盖逐帧相机标定文件。
            extra = [n for n in names if (CALIB_PATH.search(n) or re.search(
                r"camera|sensor|calib", posixpath.basename(n), re.I)) and (
                not hasattr(self.store, "size") or self.store.size(n) <= 256 * 1024)][:MAX_CALIB_FILES]
            for n in dict.fromkeys(self._sample_names() + extra):
                d = self._peek(n)
                if d is None or looks_canonical(d) or any(detect(d, a) for a in self.adapters.values()) \
                        or automap.is_coco(d):
                    continue
                ad = self._infer(d)
                if ad and automap.role(ad) == "calib":
                    cams = [c for fr in apply_adapter(d, ad) for c in fr.get("cameras", [])]
                    # 共享标定列表用稳定条目序号保留 image0/image1… 身份；普通单相机文件用文件名。
                    if isinstance(d, list) and d and all(isinstance(x, dict) for x in d) \
                            and all(_calibration_list_entry(x) for x in d):
                        # 通用自动识别对匿名列表只能给出同一个占位名；共享标定按条目序号保持身份。
                        cams = [dict(c, name=c.get("name") if c.get("name") not in (None, "camera")
                                     else f"image{i}") for i, c in enumerate(cams)]
                    else:
                        for c in cams:
                            if not c.get("name"):
                                c["name"] = "camera"
                        # 单相机标定优先保留可信的 sensor/camera ID；只有通用或产物身份才退回文件名。
                        if len(cams) == 1:
                            stem = rig._stem(n)
                            if all(sec.get("items") != "rig.*" and not sec.get("items", "").endswith(".*")
                                   for sec in ad.get("cameras", [])) and not isinstance(d, list):
                                if rig._is_generic_name(cams[0].get("name")):
                                    path = automap._camera_name([d])
                                    candidate = automap._get(d, path) if path else None
                                    if candidate is not None and not rig._is_generic_name(candidate):
                                        cams[0]["name"] = str(candidate)
                                if rig._is_generic_name(cams[0].get("name")):
                                    if re.fullmatch(r"(?:cam|camera)[_-]?(?:\d+(?:\.\d+){3})", stem, re.I):
                                        stem = re.sub(r"^(?:cam|camera)[_-]?", "", stem, flags=re.I)
                                    cams[0]["name"] = stem
                    if cams:
                        out[n] = cams
        self._calib = out
        return out

    def _calib_entry(self, name: str) -> tuple[str, list[dict]] | None:
        """返回某帧对应的标定文件和相机列表；同时间戳优先，且只在帧所属 clip 内查找。"""
        cm = self._calib_map()
        if not cm:
            return None
        t = rig.stamp_of(name) or rig.to_seconds_auto(posixpath.splitext(posixpath.basename(name))[0])
        fscope = rig.scope_of(posixpath.dirname(name) + "/x")
        if fscope:
            scopes = {rig.scope_of(k) for k in cm}
            ancestors = [s for s in scopes if not s or fscope == s or fscope.startswith(s + "/")]
            if not ancestors:
                return None
            scope = max(ancestors, key=lambda s: (s.count("/"), len(s)))
            scoped = [k for k in cm if rig.scope_of(k) == scope]
        else:
            scoped = list(cm)
            roots = [k for k in cm if not rig.scope_of(k)]
            if roots:
                scoped = roots
            elif len(cm) != 1:
                return None  # 根目录帧不能任意借用某个子 clip 的标定
        scoped_shared = [k for k in scoped if len(cm[k]) > 1]
        if len(scoped_shared) > 1:
            timed = [fname for fname in scoped_shared if (ft := rig.stamp_of(fname)) is not None and abs(ft - t) <= 1e-6] \
                if t is not None else []
            if len(timed) != 1:
                # 多套共享标定无法唯一选择时只拒绝共享候选，独立单相机标定仍可继续匹配。
                scoped = [k for k in scoped if len(cm[k]) == 1]
                if not scoped:
                    return None
        near = sorted(scoped, key=lambda k: (rig.stamp_of(k) is not None, k))[0]
        if t is not None:
            timed = [fname for fname in scoped if (ft := rig.stamp_of(fname)) is not None and abs(ft - t) <= 1e-6]
            if len(timed) == 1:
                return timed[0], cm[timed[0]]
            if timed:
                return None  # 同一作用域内出现重复时间戳，不能任意选一个
        return near, cm[near]

    def rigs(self) -> list:
        if self._rig_list is None:
            self._rig_list = rig.build_rigs(self._calib_map(), self.images, self.pointclouds) \
                if self.adapter_name == "auto" and self.virtual is None else []
        return self._rig_list

    def _attach_rig(self, docs: list[dict], name: str) -> list[dict]:
        """帧 JSON 里没有标定的相机时，按目录结构和时间戳补上同一 clip 的标定和图片（见 rig 模块）。"""
        rg = rig.rig_for(self.rigs(), name)
        if rg is None:
            return docs
        out = []
        for doc in docs:
            doc = normalize_doc(doc)
            if not isinstance(doc, dict):
                out.append(doc)
                continue
            cams = [c for _, c in iter_named(doc.get("cameras"))]
            if any(c.get("intrinsic", c.get("K", c.get("intrinsics"))) is not None for c in cams):
                out.append(doc)
                continue
            t = rig.to_seconds_auto(doc.get("timestamp")) or rig.stamp_of(name)
            new = rg.cameras_at(t)
            if not new and t is None:
                new = []
                stem = posixpath.splitext(posixpath.basename(name))[0]
                for _, spec, stream in rg.links:
                    same = [f for f in stream.files if posixpath.splitext(posixpath.basename(f))[0] == stem]
                    if len(same) == 1:
                        new.append(dict(spec, name=rig._display_name(spec.get("name"), stream.name),
                                        image="/" + same[0]))
            if not new:
                out.append(doc)
                continue
            doc = dict(doc, cameras=new)
            lids = [c for _, c in iter_named(doc.get("lidars"))]
            base = posixpath.dirname(name)
            if not any(self.resolve(str(c.get("path") or ""), base) for c in lids):
                cloud = rg.cloud_at(t)
                if cloud:
                    doc["lidars"] = [cloud]
            doc.setdefault("sequence", rg.scope)
            out.append(doc)
        return out

    def _rig_frames(self) -> list[FrameRef]:
        """没有逐帧 JSON、只有标定和按相机分目录的图片时，按同步时刻建立帧并避免重复用图。"""
        refs = []
        reserved: set[str] = set()
        for i, rg in enumerate(self.rigs()):
            for t in rg.frame_times():
                cams = rg.cameras_at(t, reserved)
                if not cams:
                    continue
                reserved.update(c["image"].lstrip("/") for c in cams)
                key = json.dumps({"rig": i, "timestamp": t, "cameras": cams}, ensure_ascii=False)
                cloud = rg.cloud_at(t)
                refs.append(FrameRef(f"{RIG_FRAME}{key}", 0, f"{t:.6f}", [c["name"] for c in cams],
                                     [cloud["name"]] if cloud else [], rg.scope, t))
        return refs

    def _rig_doc(self, key: str) -> dict:
        item = json.loads(key)
        rg = self.rigs()[item["rig"]]
        t = item["timestamp"]
        cloud = rg.cloud_at(t)
        return {"frame_id": f"{t:.6f}", "timestamp": t, "sequence": rg.scope,
                "cameras": item["cameras"], "lidars": [cloud] if cloud else []}

    def _merge_calib(self, docs: list[dict], name: str) -> list[dict]:
        entry = self._calib_entry(name)
        if entry is None:
            return docs
        _, near = entry
        out = []
        for doc in docs:
            doc = dict(doc)
            cams = [dict(c) for c in doc.get("cameras") or []] if isinstance(doc.get("cameras"), list) else None
            if cams is None:
                cams = []
            by = {str(c.get("name")): c for c in near}
            if not cams:
                cams = [dict(c) for c in near]
            else:
                for c in cams:
                    base = by.get(str(c.get("name"))) or (near[0] if len(near) == 1 and len(cams) == 1 else None)
                    if base:
                        for k, v in base.items():
                            c.setdefault(k, v)
            doc["cameras"] = cams
            out.append(doc)
        return out

    def inferred_formats(self) -> list[dict]:
        out = []
        for sig, ad in self._inferred.items():
            if ad:
                out.append({"notes": ad.get("notes", []), "role": automap.role(ad),
                            "adapter": {k: v for k, v in ad.items() if k not in ("notes", "inferred")}})
        if self._calib:
            out.append({"notes": [f"公共标定文件：{'、'.join(sorted(self._calib))}"], "role": "calib", "adapter": None})
        return out

    def with_sizes(self, d: dict, base_dir: str, source: str = "") -> dict:
        """没写 width/height 时从图片文件头补齐；归一化 2D 框即使没有内参也需要实际尺寸。"""
        d = normalize_doc(d)
        if not isinstance(d, dict):
            return d
        annotations = d.get("annotations") or []
        normalized = any(isinstance(a, dict) and str(a.get("bbox_format", "")).endswith("_norm")
                         for a in annotations) if isinstance(annotations, list) else False
        normalized = normalized or str((d.get("conventions") or {}).get("bbox_format", "")).endswith("_norm")
        need = [(k, spec) for k, spec in iter_named(d.get("cameras"))
                if (spec.get("width") is None or spec.get("height") is None) and (normalized or spec.get(
                    "intrinsic", spec.get("K", spec.get("intrinsics"))) is not None)]
        if not need:
            return d
        d = dict(d)
        cams = d["cameras"]
        cams = dict(cams) if isinstance(cams, dict) else list(cams)
        for k, spec in need:
            name = str(spec.get("name", k or ""))
            img = self.resolve(spec["image"], base_dir) if spec.get("image") else None
            img = img or self._match_by_stem(name, source)
            if img is None:
                continue
            wh = self._image_size(img)
            if wh is None:
                continue
            new = dict(spec, width=wh[0], height=wh[1])
            if isinstance(cams, dict):
                cams[k] = new
            else:
                cams[cams.index(spec)] = new
        d["cameras"] = cams
        return d

    def _image_size(self, name: str) -> tuple[int, int] | None:
        if name not in self._sizes:
            try:
                from PIL import Image
                with Image.open(io.BytesIO(self.store.read(name))) as im:
                    self._sizes[name] = im.size
            except Exception:  # noqa: BLE001 - 读不了就保留未知分辨率，投影时从实际图片补齐
                return None
        return self._sizes[name]

    def _with_timestamp_fallback(self, docs: list[dict], name: str) -> list[dict]:
        """文档没写时间戳时用来源 JSON 文件名补齐，并明确换算为秒，不覆盖显式时间戳。"""
        if not any(isinstance(doc, dict) and doc.get("timestamp") is None for doc in docs):
            return docs
        t = rig.stamp_of(name)
        if t is None:
            base = posixpath.splitext(posixpath.basename(name))[0]
            if base.lower().endswith(".json"):
                base = base[:-5]
            t = rig.to_seconds_auto(base)
        if t is None:
            return docs
        out = []
        for doc in docs:
            if not isinstance(doc, dict) or doc.get("timestamp") is not None:
                out.append(doc)
                continue
            conv = merge_conventions(merge_conventions(DEFAULT_CONVENTIONS, doc.get("conventions")),
                                     {"time_unit": "s"})
            out.append(dict(doc, timestamp=t, conventions=conv))
        return out

    def _canonical(self, name: str) -> list[dict]:
        def load():
            if name.startswith(IMAGE_FRAME):
                return [_image_frame_doc(name[len(IMAGE_FRAME):])]
            if name.startswith(RIG_FRAME):
                return [self._rig_doc(name[len(RIG_FRAME):])]
            if name.startswith(PAIR_FRAME):
                return [_pair_frame_doc(name[len(PAIR_FRAME):])]
            if self.virtual is not None and name.startswith(self.virtual.prefix):
                return [self.virtual.doc(int(name[len(self.virtual.prefix):]))]
            doc = self._raw_json(name)
            if self.adapter_name == "auto" and not looks_canonical(doc) and automap.is_coco(doc):
                return automap.convert_coco(doc)
            ad = self._pick_adapter(doc)
            if not ad:
                return self._with_timestamp_fallback([doc], name)
            docs = apply_adapter(doc, ad)
            if ad.get("inferred") and automap.role(ad) == "frames":
                docs = self._merge_calib(self._attach_rig(docs, name), name)
            return self._with_timestamp_fallback(docs, name)
        return self._docs.get(name, load)

    def _cache_key(self, only) -> str | None:
        if not hasattr(self.store, "signature"):
            return None
        ad = self.adapters.get(self.adapter_name) if self.adapter_name != "auto" else self.adapters
        blob = json.dumps([INDEX_VERSION, self.store.signature(), self.adapter_name, ad, only],
                          sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _load_or_build_index(self, only, cache_path, workers) -> list[FrameRef]:
        key = self._cache_key(only) if cache_path else None
        if key:
            p = Path(cache_path)
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if data.get("key") == key:
                        self.skipped = [tuple(x) for x in data["skipped"]]
                        self.index_info = {**data.get("info", {}), "cached": True}
                        return [FrameRef(**r) for r in data["frames"]]
                except (ValueError, KeyError, TypeError):
                    pass
        refs = self._index(only, workers)
        if key:
            p = Path(cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"key": key, "frames": [asdict(r) for r in refs], "skipped": self.skipped,
                                       "info": self.index_info}, ensure_ascii=False),
                           encoding="utf-8")
            os.replace(tmp, p)
        return refs

    def _drop_dangling(self, refs: list[FrameRef]) -> list[FrameRef]:
        """去掉展开成大量“帧”、但图片一张都不在也没有雷达的 JSON（如拷图日志、问题图片清单），前提是别的 JSON 有可用的帧。"""
        def dead(r: FrameRef) -> bool:
            return bool(r.cameras) and not r.lidars and set(r.missing) >= set(r.cameras)
        by_json: dict[str, list[FrameRef]] = {}
        for r in refs:
            by_json.setdefault(r.json_name, []).append(r)
        # 只对一个文件展开成很多“帧”的清单类 JSON 生效；单帧 JSON 缺图仍按缺图报告
        bad = {j for j, rs in by_json.items() if len(rs) >= 20 and all(dead(r) for r in rs)}
        if not bad or len(bad) == len(by_json):
            return refs
        # 先解析帧里声明的图片：能唯一落到本地的 /remote/0.jpg 等不是无图日志。
        for j in sorted(bad):
            rows = by_json[j]
            docs = self._canonical(j)
            resolves = []
            for r in rows:
                try:
                    f = parse_frame(docs[r.sub], tolerate_invalid=True)
                    resolves.append(any(self.find_image(f, cam, j) for cam in f.cameras))
                except Exception:  # noqa: BLE001
                    resolves.append(False)
            if any(resolves):
                bad.remove(j)
                continue
            self.skipped.append((j, f"{len(rows)} 帧引用的图片都不在数据里，也没有点云，像是清单或日志，未作为帧"))
        return [r for r in refs if r.json_name not in bad]

    def _index(self, only: list[str] | None, workers: int | None) -> list[FrameRef]:
        jsons = [n for n in self.store.names() if n.lower().endswith(".json")]
        if only is not None:
            keep = set(only)
            jsons = [n for n in jsons if n in keep]
        workers = workers if workers is not None else min(8, os.cpu_count() or 1)
        parallel = workers > 1 and len(jsons) >= PARALLEL_MIN_JSON and hasattr(self.store, "spec")
        if parallel:
            chunks = [jsons[i::workers * 4] for i in range(workers * 4)]
            with ProcessPoolExecutor(workers) as ex:
                futs = [ex.submit(_scan_worker, self.store.spec(), self.adapter_name, self.adapters, c)
                        for c in chunks if c]
                items = [it for f in futs for it in f.result()]
            items.sort(key=lambda it: it["name"])
        else:
            items = _scan(self, jsons)
        self.index_info = {"cached": False, "json_files": len(jsons), "parallel": parallel}
        referenced = {it["extends"] for it in items if it["extends"]}
        refs: list[FrameRef] = []
        used: set[str] = set()
        for it in items:
            if it["error"]:
                self.skipped.append((it["name"], it["error"]))
                continue
            if it["name"] in referenced:
                self.skipped.append((it["name"], "被 extends 引用的公共配置，不作为单独的帧"))
                continue
            if it.get("warnings"):
                self.index_info.setdefault("scan_warnings", []).extend(it["warnings"])
            self.skipped.extend(tuple(s) for s in it["skipped"])
            refs.extend(FrameRef(**r) for r in it["frames"])
            used.update(it["used"])
        refs = self._drop_dangling(refs)
        if not refs and only is None and self.images:
            # 标定按文件读取过，可能已经占用 basename 图片；回退建索引时清空这些探测性占用。
            self._image_claims.clear()
            refs = self._rig_frames()
            if refs:
                self.index_info["rig_only"] = True
            else:
                refs = _image_frames(self.images, self.pointclouds)
                if refs:
                    self.index_info["image_only"] = not any(r.lidars for r in refs)
                    if self.pointclouds and not self.index_info["image_only"]:
                        self.index_info["timestamp_pairing"] = True
        else:
            unused = [n for n in self.images if n not in used]
            if unused:
                self.index_info["unused_images"] = {"count": len(unused), "examples": unused[:5]}
        missing = [r for r in refs if r.missing]
        if missing:
            self.index_info["missing_images"] = {"frames": len(missing),
                                                 "examples": [[r.frame_id, r.missing] for r in missing[:5]]}
        return refs

    def get_frame(self, idx: int) -> Frame:
        if not 0 <= idx < len(self.frames):
            raise IndexError(f"帧序号 {idx} 越界，共 {len(self.frames)} 帧")

        def load():
            f = self._parse_frame(idx)
            yaw = self.annotation_yaw()
            R = annframe.rot_z(yaw or 0)
            if yaw:
                for a in f.annotations:
                    if a.frame == "ego" and a.points.ndim == 2 and a.points.shape[1] == 3:
                        a.points = a.points @ R.T
            for name in self._clouds_in_ann & set(f.lidars):
                T = np.eye(4)
                T[:3, :3] = R
                f.lidars[name].T_parent_sensor, f.lidars[name].parent = T, "ego"
            return f
        return self._frames.get(idx, load)

    def _parse_frame(self, idx: int) -> Frame:
        ref = self.frames[idx]
        d = self._canonical(ref.json_name)[ref.sub]
        base = "" if ref.json_name.startswith("@") else posixpath.dirname(ref.json_name)
        d = self.with_sizes(d, base, ref.json_name)
        if isinstance(d, dict) and d.get("timestamp") is None:
            d = self._with_timestamp_fallback([d], ref.json_name)[0]
        f = parse_frame(d, source=ref.json_name, base_dir=base, tolerate_invalid=True)
        if len(f.cameras) == 1:
            cam = next(iter(f.cameras))
            for a in f.annotations:
                if a.kind in ("box2d", "polyline2d", "polygon2d", "points2d") and a.camera is None:
                    a.camera = cam
        f.frame_id = f.frame_id or ref.frame_id
        f.sequence = ref.sequence
        return f

    def annotation_yaw(self, samples: int = 10) -> float | None:
        """自车系 3D 标注实际的轴约定与自车系差的转角（绕 z），用几帧点云验证；没证据或不需要转时为 None。

        同时找出“已经在标注坐标系里”的点云（如拼接后的 merge.pcd）：原样就能套上框的，不再乘该雷达的外参。
        """
        if self._ann_yaw_done or self.virtual is not None:
            return self._ann_yaw
        with self._ann_yaw_lock:
            if self._ann_yaw_done:
                return self._ann_yaw
            sensor_hits: dict[str, dict[int, int]] = {}
            raw_hits: dict[str, int] = {}
            cand = [i for i, r in enumerate(self.frames) if r.lidars]
            n = len(cand)
            for idx in sorted({cand[int(i)] for i in np.linspace(0, n - 1, min(samples, n))}) if n else []:
                try:
                    f = self._parse_frame(idx)
                except Exception:
                    continue
                boxes = [a.points for a in f.annotations if a.kind == "box3d" and a.frame == "ego"]
                if len(boxes) < 2:
                    continue
                g, seen = f.graph(), set()
                for name in f.lidars:
                    try:
                        fname = self.lidar_name(f, name)
                        if fname in seen:
                            continue
                        seen.add(fname)
                        T = g.get("ego", name)
                        pts = self.load_lidar(f, name)[:, :3]
                    except Exception:
                        continue
                    raw_hits[name] = raw_hits.get(name, 0) + annframe.boxes_hit(boxes, annframe.subsample(pts))
                    h = sensor_hits.setdefault(name, {})
                    for y, k in annframe.yaw_hits(boxes, pts @ T[:3, :3].T + T[:3, 3]).items():
                        h[y] = h.get(y, 0) + k
            in_ann = {nm for nm, r in raw_hits.items() if annframe.prefer_raw(r, sensor_hits[nm])}
            total: dict[int, int] = {}
            for nm, h in sensor_hits.items():
                if nm not in in_ann:
                    for y, k in h.items():
                        total[y] = total.get(y, 0) + k
            yaw = annframe.decide(total) if total else None
            if yaw:
                self.index_info["annotation_yaw"] = {
                    "yaw_deg": yaw, "hits": total,
                    "message": f"3D 标注写的是自车系，但框与点云对不上；绕 z 轴转 {yaw}° 后对上了"
                               f"（{total[yaw]} 个框里有点，不转时 {total[0]} 个），已按此显示"}
            if in_ann:
                self.index_info["clouds_in_annotation_frame"] = sorted(in_ann)
            self._clouds_in_ann = in_ann
            self._ann_yaw, self._ann_yaw_done = yaw, True
            return yaw

    def trajectory(self, sequence: str) -> Trajectory:
        """同一序列所有帧（含传感器级）的位姿样本组成的轨迹，用于时间插值。"""
        with self._traj_lock:
            if sequence not in self._traj:
                samples = [(t, np.asarray(T)) for r in self.frames if r.sequence == sequence for t, T in r.poses]
                self._traj[sequence] = Trajectory(samples)
            return self._traj[sequence]

    # ---------- 传感器数据 ----------
    def find_image(self, frame: Frame, cam: str, source: str | None = None) -> str | None:
        s = frame.cameras[cam]
        r = self.resolve(s.path, frame.base_dir) if s.path else None
        if r:
            return r  # 显式路径优先，不能被 basename 安全规则或其它相机占用规则拦截
        source = source or frame.source
        r = self._match_by_stem(cam, source, frame)
        if r:
            return r
        if len(self.images) == 1:
            r = self.images[0]
            return self._claim_image(r, cam, frame, source)
        hits = sorted((n for n in self.images if cam.lower() in n.lower()), key=self._image_rank)
        same = [n for n in hits if not any(rig._RESULT_DIR.search(p) for p in n.lower().split("/")[:-1])]
        if len(same) == 1:
            r = same[0]
            return self._claim_image(r, cam, frame, source)
        if len(hits) == 1:
            r = hits[0]
            return self._claim_image(r, cam, frame, source)
        return None

    def _claim_image(self, image: str, cam: str, frame: Frame | None, source: str | None) -> str | None:
        """basename 匹配防止同帧一图多名；不同帧/序列允许复用，显式路径不经过这里。"""
        if frame is None:
            return image
        claims = self._image_claims.setdefault(image, set())
        # 索引阶段 Frame.frame_id 可能尚未补齐，用来源文件和文档序号共同标识当前帧。
        key = (frame.frame_id, frame.sequence, source or frame.source, id(frame.raw))
        claim = (cam, key)
        if claim in claims:
            return image
        names: set[str] = set()
        for c, k in claims:
            if k == key:
                names.add(c)
        if names and cam not in names:
            return None
        claims.add(claim)
        return image

    def _image_rank(self, name: str) -> tuple:
        parts = name.lower().split("/")[:-1]
        derived = any(rig._RESULT_DIR.search(p) for p in parts)
        return (derived, len(parts), name.lower())

    def _match_by_stem(self, cam: str, source: str | None, frame: Frame | None = None) -> str | None:
        """同名图片优先原始目录；只允许唯一图片，或相机标识唯一的同名图片。"""
        if not source or source.startswith("@"):
            return None
        stem = posixpath.splitext(posixpath.basename(source))[0].lower()
        hits = sorted(self._by_stem().get(stem, []), key=self._image_rank)
        raw = [n for n in hits if not any(rig._RESULT_DIR.search(p) for p in n.lower().split("/")[:-1])]
        if len(raw) == 1:
            r = raw[0]
            return self._claim_image(r, cam, frame, source) if frame is not None else r
        for candidates in (raw, hits):
            named = [n for n in candidates if cam.lower() in n.lower()]
            if len(named) == 1:
                r = named[0]
                return self._claim_image(r, cam, frame, source) if frame is not None else r
        if len(hits) == 1:
            r = hits[0]
            return self._claim_image(r, cam, frame, source) if frame is not None else r
        return None

    def _by_stem(self) -> dict[str, list[str]]:
        if not hasattr(self, "_stems"):
            st: dict[str, list[str]] = {}
            for n in self.images:
                st.setdefault(posixpath.splitext(posixpath.basename(n))[0].lower(), []).append(n)
            self._stems = st
        return self._stems

    def image_name(self, frame: Frame, cam: str) -> str:
        s = frame.cameras.get(cam)
        if s is None:
            raise KeyError(f"相机 {cam!r} 不存在，可用: {list(frame.cameras)}")
        r = self.find_image(frame, cam)
        if r:
            return r
        raise FileNotFoundError(f"找不到相机 {cam} 的图片（JSON 中写的是 {s.path!r}）。"
                                "图片和 JSON 可以分开上传：在当前会话里用“追加文件”补上图片即可")

    def read_image_checked(self, frame: Frame, cam: str) -> tuple[bytes, dict]:
        """返回 (图片字节, 完整性状态)。损坏但有 zip 副本时返回副本内容。"""
        return self.images_checked.read(self.image_name(frame, cam))

    def read_image(self, frame: Frame, cam: str) -> bytes:
        """只返回可用的图片；文件损坏且没有完好副本时抛出 ImageCorrupt，不能在坏图上叠加投影。"""
        data, st = self.read_image_checked(frame, cam)
        if st["status"] == "corrupt":
            raise ImageCorrupt(f"{cam}: {st['message']}（{st['file']}）")
        return data

    def lidar_name(self, frame: Frame, name: str) -> str:
        s = frame.lidars.get(name)
        if s is None:
            raise KeyError(f"雷达 {name!r} 不存在，可用: {list(frame.lidars)}")
        r = self.resolve(s.path, frame.base_dir) if s.path else None
        if r:
            return r
        if len(self.pointclouds) == 1:
            return self.pointclouds[0]
        raise FileNotFoundError(f"找不到雷达 {name} 的点云（JSON 中写的是 {s.path!r}）")

    def projection_decision(self, idx: int, cam: str):
        """返回当前序列实际使用的决策与序列级标定指纹。"""
        from .autocalib import for_dataset
        f = self.get_frame(idx)
        ac = for_dataset(self)
        fp = ac.fingerprint(f.sequence, cam)
        dec = getattr(self, "decisions", None)
        return (dec.get(fp) if dec is not None else None), fp

    def projection_key(self, idx: int, cam: str, style, *, color_by: str, max_points: int, sync: bool,
                       manual_delta: dict | None = None, camera_matrix=None, decision_snapshot=None, projection=None) -> tuple:
        """缓存键包含实际点云文件、标定快照和几何筛选参数；纯绘制参数不使投影失效。"""
        from .correction import camera_matrix_json, from_json as normalize_manual_delta
        f = self.get_frame(idx)
        delta = normalize_manual_delta(manual_delta)
        matrix = camera_matrix_json(camera_matrix)
        if delta is not None and matrix is not None:
            raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
        # 标注轴向和已合并点云坐标系只在首次校验时推断，先让结果稳定再生成键。
        self.annotation_yaw()
        if projection is not None:
            decision = projection.get("decision")
            state = projection
        else:
            decision = decision_snapshot if decision_snapshot is not None else self.projection_decision(idx, cam)[0]
            # 允许调用方只传决策快照；没有完整快照时保守地使用未确认状态。
            state = {"decision": decision, "fix": decision.get("fix") if decision and decision.get("action") == "confirm" else None,
                     "status": "confirmed" if decision and decision.get("action") in ("confirm", "keep_original") else None,
                     "show_anyway": bool(decision and decision.get("action") == "show_anyway"),
                     "corrected": bool(decision and decision.get("fix")), "refined": bool(decision and decision.get("fix")),
                     "manual": bool(decision and decision.get("fix") and (decision["fix"].get("manual_delta") or decision["fix"].get("camera_matrix")))}
        geom = {k: getattr(style, k) for k in ("near", "max_depth", "ego_filter")}
        lidars = []
        for n in f.lidars:
            try:
                lidars.append((n, self.lidar_name(f, n)))
            except FileNotFoundError:
                lidars.append((n, None))  # 缺文件也进入缓存键，让 overlay 返回提示而不是在这里 404
        state_key = {k: state.get(k) for k in ("fingerprint", "sync", "status", "show_anyway", "fix", "manual",
                                              "corrected", "refined", "decision")}
        return (idx, cam, json.dumps(geom, sort_keys=True), color_by, max_points, bool(sync),
                tuple(sorted(self._clouds_in_ann)), self._ann_yaw, tuple(sorted(lidars)),
                json.dumps(state_key, sort_keys=True, ensure_ascii=False, default=str),
                json.dumps(delta, sort_keys=True, ensure_ascii=False, default=str),
                json.dumps(matrix.tolist(), separators=(",", ":")) if matrix is not None else None)

    def projection_get(self, key: tuple):
        from .projection import ProjectionCache
        if not hasattr(self, "_projection_cache"):
            with self._projection_lock:
                if not hasattr(self, "_projection_cache"):
                    self._projection_cache = ProjectionCache()
        return self._projection_cache.get(key)

    def projection_put(self, key: tuple, value) -> None:
        from .projection import ProjectionCache
        if not hasattr(self, "_projection_cache"):
            with self._projection_lock:
                if not hasattr(self, "_projection_cache"):
                    self._projection_cache = ProjectionCache()
        self._projection_cache.put(key, value)

    def load_lidar_ex(self, frame: Frame, name: str):
        """返回 (points[N,4], 原始逐点时间或 None)。"""
        fname = self.lidar_name(frame, name)
        s = frame.lidars[name]
        pt = s.point_time or {}
        key = (fname, s.dims, pt.get("column"), pt.get("field"))
        return self._points.get(key, lambda: load_points_ex(self.store.read(fname), fname, s.dims,
                                                            pt.get("column"), pt.get("field")))

    def load_lidar(self, frame: Frame, name: str) -> np.ndarray:
        return self.load_lidar_ex(frame, name)[0]


IMAGE_FRAME = "@image:"
RIG_FRAME = "@rig:"
PAIR_FRAME = "@pair:"


def _image_frame_doc(key: str) -> dict:
    cams = json.loads(key)
    stem = posixpath.splitext(posixpath.basename(next(iter(cams.values()))))[0]
    return {"frame_id": stem, "timestamp": rig.stamp_of(next(iter(cams.values()))),
            "cameras": {c: {"image": p} for c, p in cams.items()}}


def _pair_frame_doc(key: str) -> dict:
    item = json.loads(key)
    return {"frame_id": f"{item['timestamp']:.6f}", "timestamp": item["timestamp"],
            "cameras": {item["camera"]: {"image": item["image"]}},
            "lidars": {item["lidar"]: {"path": item["cloud"],
                                       "extrinsic": {"translation": [0, 0, 0], "parent": "ego"}}}}


def _image_frames(images: list[str], clouds: list[str] = ()) -> list[FrameRef]:
    """没有可用 JSON 时，优先按时间戳一一配对图片和点云；其余图片按目录归组或逐张成帧。"""
    pairs = [dict(p, camera=posixpath.basename(posixpath.dirname(p["image"])) or "camera",
                  lidar=posixpath.basename(posixpath.dirname(p["cloud"])) or "lidar")
             for p in (rig.pair_streams(images, list(clouds)) if clouds else [])]
    refs = [FrameRef(PAIR_FRAME + json.dumps(p, ensure_ascii=False), 0, f"{p['timestamp']:.6f}",
                     [p["camera"]], [p["lidar"]], posixpath.dirname(posixpath.dirname(p["image"])), p["timestamp"])
            for p in pairs]
    used = {p["image"] for p in pairs}
    groups: dict[tuple[str, str], dict[str, str]] = {}
    for n in images:
        if n in used:
            continue
        d = posixpath.dirname(n)
        cam = posixpath.basename(d) or "camera"
        key = (posixpath.dirname(d), posixpath.splitext(posixpath.basename(n))[0])
        g = groups.setdefault(key, {})
        if cam in g:
            g = groups.setdefault((d, n), {})
        g[cam] = n
    for (seq, stem), cams in sorted(groups.items()):
        key = json.dumps(dict(sorted(cams.items())), ensure_ascii=False)
        t = rig.stamp_of(next(iter(cams.values())))
        refs.append(FrameRef(IMAGE_FRAME + key, 0, stem, sorted(cams), [], seq, t))
    return sorted(refs, key=lambda r: (r.timestamp is None, r.timestamp or 0.0, r.json_name))


def rel_dir(f: Path, root: Path) -> str:
    """f 所在目录相对 root 的 posix 路径，root 本身为空串。"""
    rel = f.parent.relative_to(root).as_posix()
    return "" if rel == "." else rel


def open_store(path: str | Path):
    p = Path(path)
    if p.is_dir():
        zips = sorted(p.rglob("*.zip"))
        return CompositeStore([DirStore(p)] + [ZipStore(z, rel_dir(z, p)) for z in zips])
    if p.suffix.lower() == ".zip":
        return ZipStore(p)
    if p.suffix.lower() == ".json":
        return DirStore(p.parent)
    raise ValueError(f"不支持的输入: {path}（支持目录、.zip、.json；其他压缩包请在界面里打开，或先解压）")


def open_dataset(path: str | Path, adapter: str = "auto", adapters: dict | None = None,
                 cache_path: str | Path | None = None, workers: int | None = None,
                 nusc_cache: str | Path | None = None, index: list[FrameRef] | None = None) -> Dataset:
    """打开目录、zip 或单个 json。目录若是 nuScenes 数据根目录（含 v1.0-*/ 元数据），直接按 nuScenes 读取。"""
    from . import nuscenes
    p = Path(path)
    found = nuscenes.find_meta(p)
    if found is not None:
        # 索引缓存不写进数据目录本身（可能是只读盘或别人的数据），默认放到 SensorLens 自己的数据/缓存目录
        default = Path(os.environ.get("SENSORLENS_DATA") or Path(__file__).resolve().parent.parent / "data")
        cache = Path(nusc_cache) if nusc_cache else default / "cache" / "nuscenes"
        src = nuscenes.NuScenes.open(found[0], found[1], cache)
        return Dataset(src.store, "auto", adapters, index=index, virtual=src)
    only = [p.name] if p.suffix.lower() == ".json" else None
    return Dataset(open_store(p), adapter, adapters, only=only, index=index, cache_path=cache_path, workers=workers)


def parse_frame_spec(spec: str, n: int, limit: int | None = None) -> list[int]:
    """解析 "0-4,7" 这样的帧序号写法。"""
    out: list[int] = []
    for part in (spec or "0").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = (int(x) for x in part.split("-", 1))
                if not (0 <= a < n and 0 <= b < n):
                    raise ValueError(f"帧序号越界: {part}，共 {n} 帧")
                if b < a:
                    raise ValueError(f"帧范围起点大于终点: {part}")
                if limit is not None and len(out) + (b - a + 1) > limit:
                    raise ValueError(f"一次最多处理 {limit} 帧")
                out.extend(range(a, b + 1))
            else:
                out.append(int(part))
        except ValueError as e:
            if "帧" in str(e):
                raise
            raise ValueError(f"帧序号写法错误: {part!r}") from e
    bad = [i for i in out if not 0 <= i < n]
    if bad:
        raise ValueError(f"帧序号越界: {bad[:5]}，共 {n} 帧")
    if limit is not None and len(out) > limit:
        raise ValueError(f"一次最多处理 {limit} 帧")
    return out

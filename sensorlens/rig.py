"""目录结构关联：标定文件、图片目录、逐帧标注 JSON 分开存放、互相不引用时，按目录和文件名把它们关联成帧。

常见的采集数据目录（每个 clip 一套）：

    clip/calib/cam_calib/<相机>.json     只有 K / D / T 的标定
    clip/camera/<相机>/<相机>_<时间戳>.jpg  按相机分目录的图片
    clip/annotations/xxx/<时间戳>.json   标注（不写图片路径、也不写标定）

关联规则：
- 标定的作用范围：标定文件向上跳过名字含 calib / cam / param 的目录，剩下的那一级目录（clip）；
  帧 JSON 只用祖先目录里最近的那套标定，不借用兄弟 clip 的标定。
- 标定 ↔ 图片目录：标定身份来自相机目录名、标定文件名或文档里的可信传感器 ID，
  与图片目录名做唯一匹配（忽略大小写和 -_ 分隔，去掉通用 cam/camera 前缀；front / center 视为同义）。
  身份有歧义时宁可 unmatched，也不猜；结果目录（projection_results、visual 等）不参与。
- 帧 ↔ 图片：文件名里的时间戳（10 位秒 + 可选的小数或毫秒/微秒/纳秒位）取最近的一张，
  误差不超过该相机帧间隔的一半（只有一张图时不超过 0.2 秒）。
"""
from __future__ import annotations

import posixpath
import re
from bisect import bisect_left, bisect_right

_TS = re.compile(r"(?<!\d)(1\d{9})(?:\.(\d{1,9})|(\d{3,9}))?(?!\d)")
_SCOPE_DIR = re.compile(r"calib|^cams?([_-]|$)|camera|param|intrinsic|extrinsic|sensor", re.I)
_CALIB_DIR = re.compile(r"calib|param|intrinsic|extrinsic", re.I)
_RESULT_DIR = re.compile(r"result|visual|^vis(_|-|$)|output|render|debug|error|check|projection|overlay|draw", re.I)
_PREFER = re.compile(r"new|refine|latest|final|updated", re.I)
_MERGED = re.compile(r"concat|merge|fused|stitch", re.I)
SINGLE_TOL = 0.2


def stamp_of(name: str) -> float | None:
    """文件名里的 Unix 时间戳（秒）。有多个时取位数最多的。"""
    base = posixpath.basename(name)
    stem = base[:-5] if base.lower().endswith(".json") else posixpath.splitext(base)[0]
    best = None
    for m in _TS.finditer(stem):
        frac = m.group(2) or m.group(3) or ""
        if best is None or len(frac) > best[0]:
            best = (len(frac), int(m.group(1)) + (int(frac) / 10 ** len(frac) if frac else 0.0))
    return best[1] if best else None


def to_seconds_auto(v) -> float | None:
    """按数量级把时间戳换算成秒（10 位秒、13 位毫秒、16 位微秒、19 位纳秒）。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    for scale in (1.0, 1e3, 1e6, 1e9):
        if 9.0e8 <= x / scale < 4.2e9:
            return x / scale
    return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _alias(s: str) -> str:
    return re.sub(r"righ(?!t)", "right", s.replace("center", "front").replace("rear", "back"))


def _camera_id(s: str) -> str:
    """只去通用相机前缀；IP/数字等身份保持完整。"""
    return re.sub(r"^(?:cam(?:era)?)[_-]?", "", _norm(s))


def _is_generic_name(name) -> bool:
    """没有真实传感器身份的占位名；不能把 front 之类的真实身份强行关联到唯一图片流。"""
    name = str(name or "")
    return not name or _norm(name) in {"cam", "camera", "calib", "calibration", "config", "params"} \
        or name.isdigit() or stamp_of(name) is not None or name.lower().endswith(
            (".csv", ".json", ".txt", ".xml", ".yaml", ".yml", ".jpg", ".jpeg", ".png",
             ".pcd", ".bin", ".ply", ".npy"))


def _display_name(name, stream_name: str) -> str:
    """标定身份优先；匿名、时间戳或产物文件名退回真实图片流名。"""
    return stream_name if _is_generic_name(name) else str(name)


def _stem(path: str) -> str:
    name = posixpath.basename(path)
    if name.lower().endswith(".json"):
        stem, sliced = name[:-5], True  # .json 一定是扩展名，切掉后的小数身份是完整的
    else:
        stem, sliced = posixpath.splitext(name)[0], False
    # IP/小数身份中的点不是扩展名；camera_ 前缀只在这种完整身份上剥离。
    for value in (name, stem):
        match = re.fullmatch(r"(?:cam|camera)[_-]?(\d+(?:[._]\d+){3})", value, re.I)
        if match:
            return match.group(1)
    if not sliced and "." in stem and not re.search(r"[_\-\s]", stem):
        return name  # 无扩展名的纯小数文件名（10.0.129.11）不能被 splitext 截断
    return stem


def scope_of(calib_file: str) -> str:
    d = posixpath.dirname(calib_file)
    while d and _SCOPE_DIR.search(posixpath.basename(d)):
        d = posixpath.dirname(d)
    return d.rstrip("/")


def _is_under(path: str, root: str) -> bool:
    return not root or path.startswith(root + "/")


def _image_under(path: str, root: str) -> bool:
    if root:
        return path.startswith(root + "/")
    return not any(_CALIB_DIR.search(p) for p in path.split("/")[:-1])


class Stream:
    def __init__(self, dir_: str, files: list[str]):
        self.dir = dir_
        self.name = posixpath.basename(dir_) or "camera"
        pairs = sorted((t, f) for f in files if (t := stamp_of(f)) is not None)
        self.files = files
        self.times = [t for t, _ in pairs]
        self.timed = [f for _, f in pairs]
        self.unique_times = len(self.times) == len(set(self.times))
        gaps = sorted(b - a for a, b in zip(self.times, self.times[1:]) if b > a)
        self.tol = gaps[len(gaps) // 2] / 2 if gaps else SINGLE_TOL

    def nearest(self, t: float | None) -> str | None:
        if t is None:
            return self.files[0] if len(self.files) == 1 else None
        if not self.times:
            return None
        if not self.unique_times:
            return None  # 重复时间戳无法唯一确定文件
        i = bisect_left(self.times, t)
        js = [j for j in (i - 1, i) if 0 <= j < len(self.times)]
        best = min((abs(self.times[j] - t) for j in js), default=float("inf"))
        nearest = [j for j in js if abs(self.times[j] - t) <= best + 1e-9]
        if len(nearest) != 1:
            return None
        j = nearest[0]
        return self.timed[j] if abs(self.times[j] - t) <= self.tol + 1e-6 else None


def _nearest_index(times: list[float], t: float) -> int | None:
    if not times:
        return None
    i = bisect_left(times, t)
    js = [j for j in (i - 1, i) if 0 <= j < len(times)]
    best = min((abs(times[j] - t) for j in js), default=float("inf"))
    nearest = [j for j in js if abs(times[j] - t) <= best + 1e-9]
    return nearest[0] if len(nearest) == 1 else None


def _ambiguous(a: list[float], b: list[float], index: int) -> bool:
    """源时间戳重复，或目标流中存在距离相同、身份不同的最近邻。"""
    t = a[index]
    if (index and abs(a[index - 1] - t) <= 1e-9) or (
            index + 1 < len(a) and abs(a[index + 1] - t) <= 1e-9):
        return True
    if bisect_right(b, t) - bisect_left(b, t) > 1:
        return True
    i = bisect_left(b, t)
    js = [j for j in (i - 1, i) if 0 <= j < len(b)]
    if not js:
        return False
    best = min(abs(b[j] - t) for j in js)
    return sum(abs(b[j] - t) <= best + 1e-9 for j in js) > 1


def pair_streams(images: list[str], clouds: list[str], tolerance: float = SINGLE_TOL) -> list[dict]:
    """按文件名时间戳一一配对图片和点云；候选必须互为最近邻，且每个文件最多使用一次。

    只使用原始目录中的时间戳文件。正常 <序列>/<传感器>/ 布局按传感器父目录分组；
    每个分组只剩一个图片目录和一个点云目录时，才允许两者嵌套深度不同。
    """
    def timed(files):
        return sorted((t, f) for f in files if (t := stamp_of(f)) is not None)

    def median_gap(pairs):
        gaps = sorted(b[0] - a[0] for a, b in zip(pairs, pairs[1:]) if b[0] > a[0])
        return gaps[len(gaps) // 2] if gaps else None

    def scope(path):
        parts = path.split("/")[:-1]
        return "/".join(parts[:-1]) if len(parts) > 1 else ""

    def raw(files):
        return [f for f in files if stamp_of(f) is not None and not any(
            _RESULT_DIR.search(p) for p in f.split("/")[:-1])]

    def grouped_pair(img_files, pc_files):
        # 一个序列中的多个相机/雷达流不跨目录配对，避免把相同时间戳的不同传感器误关联。
        if len({posixpath.dirname(f) for f in img_files}) != 1 or len({
                posixpath.dirname(f) for f in pc_files}) != 1:
            return []
        imgs, pcs = timed(img_files), timed(pc_files)
        if not imgs or not pcs:
            return []
        # 默认 0.2s 会漏掉固定偏置的异步采集；以较小序列的典型间隔为上限。
        gaps = [g for g in (median_gap(imgs), median_gap(pcs)) if g is not None]
        tol = max(0.0, min(max(float(tolerance), min(gaps) * 0.5 if gaps else 0.0), 1.0))
        itimes, ptimes = [x[0] for x in imgs], [x[0] for x in pcs]
        candidates = []
        for i, ti in enumerate(itimes):
            j = _nearest_index(ptimes, ti)
            if j is None or abs(ptimes[j] - ti) > tol + 1e-6 or _nearest_index(itimes, ptimes[j]) != i:
                continue
            candidates.append((abs(ptimes[j] - ti), i, j))
        out, used_i, used_p = [], set(), set()
        for _, i, j in sorted(candidates):
            if i in used_i or j in used_p or _ambiguous(itimes, ptimes, i) or _ambiguous(ptimes, itimes, j):
                continue
            used_i.add(i)
            used_p.add(j)
            out.append({"timestamp": itimes[i], "image": imgs[i][1], "cloud": pcs[j][1]})
        return out

    images, clouds = raw(images), raw(clouds)
    groups: dict[str, tuple[list[str], list[str]]] = {}
    for kind, files in enumerate((images, clouds)):
        for f in files:
            groups.setdefault(scope(f), ([], []))[kind].append(f)
    out, used = [], set()
    for key in sorted(groups):
        pairs = grouped_pair(*groups[key])
        out += pairs
        used.update(p["image"] for p in pairs)
        used.update(p["cloud"] for p in pairs)
    left_i = [f for f in images if f not in used]
    left_p = [f for f in clouds if f not in used]
    i_dirs, p_dirs = {posixpath.dirname(f) for f in left_i}, {posixpath.dirname(f) for f in left_p}
    if len(i_dirs) == len(p_dirs) == 1:
        i_dir, p_dir = next(iter(i_dirs)), next(iter(p_dirs))
        i_parent, p_parent = posixpath.dirname(i_dir), posixpath.dirname(p_dir)
        if i_parent != p_parent:
            a, b = i_parent.split("/"), p_parent.split("/")
            common = []
            for x, y in zip(a, b):
                if x != y:
                    break
                common.append(x)
            ancestor = "/".join(common)
            # 只接受“一个目录是另一个目录的父目录”的单流布局；兄弟 clip 不能跨序列配对。
            if ancestor and ancestor in (i_parent, p_parent):
                out += grouped_pair(left_i, left_p)
    return sorted(out, key=lambda p: (p["timestamp"], p["image"], p["cloud"]))


class Rig:
    """一套标定（同一目录下的若干个相机标定文件）和它作用范围内的图片目录。"""

    def __init__(self, scope: str, calib_dir: str, cams: dict[str, dict], streams: list[Stream],
                 clouds: list[Stream] | None = None, shared_calib: list[tuple[str, list[dict]]] | None = None,
                 shared_only: bool = False):
        self.scope = scope
        self.calib_dir = calib_dir
        self.shared_calib = list(shared_calib or [])
        self.shared_only = shared_only
        # 拼接好的点云（已在自车系）：目录名或文件名带 concat / merge / fused；只有一个点云目录时也用它
        clouds = clouds or []
        merged = [s for s in clouds if _MERGED.search(s.dir) or all(_MERGED.search(posixpath.basename(f))
                                                                     for f in s.files[:5])]
        self.cloud = merged[0] if len(merged) == 1 else (clouds[0] if len(clouds) == 1 else None)
        self.links: list[tuple[str, dict, Stream]] = []
        self.unmatched: list[str] = []
        used: set[str] = set()
        for cname, spec in sorted(cams.items(), key=lambda kv: str(kv[0])):
            cname = str(cname)
            s = self._match(cname, streams, used)
            if s is None:
                self.unmatched.append(cname)
                continue
            used.add(s.dir)
            self.links.append((cname, spec, s))

    @staticmethod
    def _match(cname: str, streams: list[Stream], used: set[str]) -> Stream | None:
        free = [s for s in streams if s.dir not in used]
        if not free:
            return None
        n = _norm(cname)
        cid = _camera_id(cname)
        # 通用前缀只用于唯一匹配：camera_01 与 01 同时存在时不能凭精确名任意选一个。
        equivalent = [s for s in free if _camera_id(s.name) == cid]
        if len(equivalent) > 1:
            return None
        for key in (lambda x: x, _alias):
            hit = [s for s in free if key(_norm(s.name)) == key(n)]
            if len(hit) == 1:
                return hit[0]
            if len(hit) > 1:
                return None
        if cid != n and len(equivalent) == 1:
            return equivalent[0]
        if len(free) == 1 and (not n or n.isdigit()):
            return free[0]
        return None

    def cloud_at(self, t: float | None) -> dict | None:
        if self.cloud is None:
            return None
        f = self.cloud.nearest(t)
        if f is None:
            return None
        return {"name": self.cloud.name, "path": "/" + f, "extrinsic": {"translation": [0, 0, 0], "parent": "ego"}}

    def reference_times(self) -> list[float]:
        return list(self.frame_times())

    def _timed_shared(self) -> list[tuple[float, list[dict]]]:
        return sorted(((stamp, cams) for name, cams in self.shared_calib if (stamp := stamp_of(name)) is not None),
                      key=lambda item: item[0])

    def _shared_at(self, t: float | None) -> dict[str, dict] | None:
        """同一 scope 内多套共享标定按时间戳选择；None 表示有标定但无法唯一选择。"""
        entries = sorted(self.shared_calib, key=lambda item: (stamp_of(item[0]) is None, item[0]))
        if not entries:
            return {}
        if len(entries) == 1:
            return {c.get("name") or f"image{i}": c for i, c in enumerate(entries[0][1])}
        if t is None:
            return None
        timed = [(stamp, cams) for stamp, cams in self._timed_shared() if abs(stamp - t) <= 1e-6]
        if len(timed) != 1:
            # 无匹配、重复时间戳或同一时刻多套标定时，身份有歧义，不能任意取一套。
            return None
        return {c.get("name") or f"image{i}": c for i, c in enumerate(timed[0][1])}

    def cameras_at(self, t: float | None, reserved: set[str] | None = None) -> list[dict]:
        out = []
        reserved = reserved if reserved is not None else set()
        shared = self._shared_at(t)
        if shared is None and self.links:
            if self.shared_only:
                return out
            shared = {}  # 共享标定有歧义时，仍保留可独立匹配的单相机标定
        shared = shared or {}
        # 同一时刻多相机目录若时间戳相同，按相机名字典序稳定占用；不重复使用一张图。
        for cname, spec, s in sorted(self.links, key=lambda link: link[0]):
            img = s.nearest(t)
            if img is None or img in reserved:
                continue
            reserved.add(img)
            c = dict(shared.get(cname) or spec)
            c["image"] = "/" + img
            c["name"] = _display_name(c.get("name"), s.name)
            out.append(c)
        return out

    def frame_times(self) -> list[float]:
        """所有相机共同覆盖的最近时刻；重复时间戳只生成一帧，无法唯一选图的流不会贡献帧。"""
        streams = [s for _, _, s in self.links]
        if not streams or any(not s.times or not s.unique_times for s in streams):
            return []
        if self.shared_calib and len(self.shared_calib) > 1:
            times = sorted({t for t, _ in self._timed_shared()})
            return [t for t in times if all(s.nearest(t) is not None for s in streams)]
        ref = max(streams, key=lambda s: len(s.times))
        return [t for t in dict.fromkeys(ref.times)
                if all(s.nearest(t) is not None for s in streams)]


def _dirs(files: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for n in files:
        d = posixpath.dirname(n)
        if any(_RESULT_DIR.search(p) for p in d.split("/")):
            continue
        out.setdefault(d, []).append(n)
    return out


def _calib_identity(fname: str, spec_name: str) -> tuple[str, bool]:
    """单相机标定的路径身份：相机目录名优先，其次非标定文件名里的名字，最后是文件名本身。

    返回 (身份, 是否来自上级目录)；来自目录的身份（camera/ 等容器名）不能被文档里的名字覆盖。
    """
    stem = _stem(fname)
    d = posixpath.dirname(fname)
    if d and not _CALIB_DIR.search(posixpath.basename(d)):
        parent = posixpath.basename(d)
        if parent.lower() not in ("rig", "cams", "cameras", "sensors"):
            return parent, True
    if spec_name and not _CALIB_DIR.search(fname):
        return spec_name, False
    return stem, False


def build_rigs(calib: dict[str, list[dict]], images: list[str], clouds: list[str] = ()) -> list[Rig]:
    """calib：标定文件名 -> 标准格式的相机列表（每个文件一个相机时，用文件名作相机名）。"""
    by_dir: dict[str, dict[str, dict]] = {}
    shared: dict[str, list[tuple[str, list[dict]]]] = {}
    named: list[tuple[str, str, dict, bool]] = []
    for fname, cams in calib.items():
        if len(cams) != 1:
            shared.setdefault(scope_of(fname), []).append((fname, cams))
            continue
        name, from_parent = _calib_identity(fname, _display_name(cams[0].get("name"), ""))
        named.append((fname, name, dict(cams[0]), from_parent))
    path_names = {(posixpath.dirname(fname), name) for fname, name, _, _ in named}
    taken = set(path_names)
    for fname, name, spec, from_parent in named:
        d = posixpath.dirname(fname)
        alt = _display_name(spec.get("name"), "")
        # calib.json 这类通用文件名不能盖掉文档里可信的传感器 ID；与同目录其它标定身份冲突时保持原名。
        if not from_parent and alt and _is_generic_name(name) and (d, alt) not in taken:
            name = alt
        taken.add((d, name))
        by_dir.setdefault(d, {})[name] = spec
    by_scope: dict[str, list[str]] = {}
    for d in by_dir:
        by_scope.setdefault(scope_of(d + "/x"), []).append(d)
    img_dirs = _dirs(images)
    pc_dirs = _dirs(list(clouds))
    rigs = []
    scopes = dict(by_scope)
    for scope in shared:
        if scope not in scopes and any(_image_under(d, scope) for d in img_dirs):
            scopes[scope] = []
    for scope, dirs in scopes.items():
        streams = [Stream(d, fs) for d, fs in img_dirs.items() if _image_under(d, scope)]
        if not streams:
            continue
        if dirs:
            # 同一 clip 有多套标定时，优先使用名字像“新版”的目录，并合并缺失的相机条目。
            dirs.sort(key=lambda d: (not _PREFER.search(posixpath.basename(d)), d))
            cams = {}
            for d in dirs:
                for name, spec in by_dir[d].items():
                    cams.setdefault(name, spec)
            calib_dir = dirs[0]
            shared_only = False
            if not any(Rig._match(name, streams, set()) is not None for name in cams):
                # 只有匿名/数字/时间戳命名的单相机标定才能安全关联唯一图片流；front 等真实身份不能乱配。
                name = next(iter(cams))
                if len(cams) == 1 and len(streams) == 1 and _is_generic_name(name):
                    cams = {streams[0].name: next(iter(cams.values()))}
                else:
                    continue
        else:
            # 共享标定列表以 image0/image1 等稳定身份关联到图片流，不用目录序号代替身份。
            timed = next(((fname, cams) for fname, cams in shared[scope] if stamp_of(fname) is not None),
                         shared[scope][0])
            specs = timed[1]
            cams = {c.get("name") or f"image{i}": c for i, c in enumerate(specs)}
            calib_dir = scope
            shared_only = True
            # 不相关的可视化/标定图片目录不能占用 image0/image1 等共享标定身份。
            used: set[str] = set()
            allowed = set()
            for name in cams:
                match = Rig._match(str(name), streams, used)
                if match is not None:
                    allowed.add(match)
                    used.add(match.dir)
            streams = [s for s in streams if s in allowed]
            if not streams:
                continue
        rig = Rig(scope, calib_dir, cams, streams,
                  [Stream(d, fs) for d, fs in pc_dirs.items() if _is_under(d, scope)],
                  shared.get(scope, []), shared_only=shared_only)
        if rig.links:
            rigs.append(rig)
    return rigs


def rig_for(rigs: list[Rig], json_name: str) -> Rig | None:
    anc = [r for r in rigs if _is_under(json_name, r.scope)]
    if anc:
        return max(anc, key=lambda r: len(r.scope))

    def common(r):
        a, b = r.scope.split("/"), posixpath.dirname(json_name).split("/")
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        return k
    if not rigs:
        return None
    best = max(common(r) for r in rigs)
    hits = [r for r in rigs if common(r) == best]
    return hits[0] if len(hits) == 1 else None

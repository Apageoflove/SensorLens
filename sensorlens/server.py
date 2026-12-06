"""Web 服务。默认只监听 127.0.0.1。"""
from __future__ import annotations

import json
import io
import os
import re
import secrets
import shutil
import tempfile
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import archives
from .adapter import load_adapters
from .calibcheck import check_camera
from .categories import load_categories
from .correction import (camera_matrix_json, confirmed_fix, confirmed_matrix, from_json as manual_delta_json,
                         projection_snapshot)
from .autocalib import for_dataset, public
from .dataset import Dataset, open_dataset, parse_frame_spec
from .decisions import ACTIONS as DECISION_ACTIONS, Decisions
from .export import KINDS as EXPORT_KINDS, ExportJob
from .integrity import ImageCorrupt
from .plan import viz_plan
from .pointstyle import PointStyle, auto_point_size
from .pointcloud import write_ply
from .screen import pixel_layer
from .render import (annotations_in, bev_png, filter_groups, overlay, overlay_to_json, render_png, scene_frames,
                     stitch)
from .schema import SchemaError

ROOT = Path(__file__).resolve().parent.parent
# RES：只读资源（网页、适配器、示例），桌面版打包后由入口程序指定；DATA：用户数据，可写
RES = Path(os.environ.get("SENSORLENS_RES", ROOT)).resolve()
DATA = Path(os.environ.get("SENSORLENS_DATA", ROOT / "data")).resolve()
SESSIONS = DATA / "sessions"
CALIB_LIBRARY = DATA / "calib_library.json"
TMP = DATA / "tmp"
WEB = RES / "web"
SAMPLES = RES / "samples"
ADAPTERS_DIR = RES / "adapters"
USER_ADAPTERS_DIR = DATA / "adapters"
CONVERSION_DIR = DATA / "conversion_profiles"
CATEGORIES_FILE = DATA / "categories.json" if (DATA / "categories.json").is_file() else RES / "config" / "categories.json"
MAX_STITCH_FRAMES = 300
# 桌面版用随机令牌保护本机端口，防止同机其他网页或程序访问；命令行直接启动时不设置，保持原行为
TOKEN = os.environ.get("SENSORLENS_TOKEN") or None

for d in (SESSIONS, TMP, USER_ADAPTERS_DIR, CONVERSION_DIR):
    d.mkdir(parents=True, exist_ok=True)
# 上传的大文件会先落到临时目录，这里固定到数据目录内，避免写到系统盘。
tempfile.tempdir = str(TMP)

app = FastAPI(title="SensorLens", version="0.10.2")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.middleware("http")
async def _auth(request: Request, call_next):
    if TOKEN is None:
        return await call_next(request)
    q = request.query_params.get("token")
    ok = secrets.compare_digest(request.cookies.get("sensorlens_token", ""), TOKEN) or (
        q is not None and secrets.compare_digest(q, TOKEN))
    if not ok:
        return JSONResponse(status_code=403, content={"detail": "未授权"})
    resp = await call_next(request)
    if q is not None:
        resp.set_cookie("sensorlens_token", TOKEN, httponly=True, samesite="strict")
    return resp

@app.middleware("http")
async def _no_stale_assets(request: Request, call_next):
    # 页面和脚本每次都向后端确认是否有新版本，避免升级后浏览器 / WebView 继续用缓存里的旧 app.js
    resp = await call_next(request)
    p = request.url.path
    if p == "/" or p.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


_sessions: dict[str, Dataset] = {}
_lock = threading.Lock()
_SID = re.compile(r"^[0-9a-f]{32}$")


@app.exception_handler(ImageCorrupt)
async def _corrupt(_: Request, exc: Exception):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(SchemaError)
@app.exception_handler(ValueError)
async def _bad_request(_: Request, exc: Exception):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
@app.exception_handler(FileNotFoundError)
@app.exception_handler(IndexError)
async def _not_found(_: Request, exc: Exception):
    msg = exc.args[0] if exc.args else str(exc)
    return JSONResponse(status_code=404, content={"detail": str(msg)})


def _adapters() -> dict:
    out = load_adapters(ADAPTERS_DIR)
    if USER_ADAPTERS_DIR.is_dir():
        out.update(load_adapters(USER_ADAPTERS_DIR))
    return out


def _profile_file(name: str) -> Path:
    """转换配置只接受安全文件名，不能借名称穿越数据目录。"""
    if not re.fullmatch(r"[\w.-]{1,120}", name, re.UNICODE) or name in (".", ".."):
        raise ValueError("转换配置名称只能包含文字、数字、下划线、点或连字符（最长 120）")
    return CONVERSION_DIR / f"{name}.json"


@app.get("/api/conversion/profiles")
def conversion_profiles():
    out = []
    from .conversion import validate_profile
    for p in sorted(CONVERSION_DIR.glob("*.json")):
        try:
            profile = validate_profile(json.loads(p.read_text(encoding="utf-8")))
            out.append({"name": profile["name"], "description": profile["description"],
                        "file": p.name, "profile": profile})
        except (OSError, ValueError):
            continue
    return {"profiles": out, "directory": str(CONVERSION_DIR)}


@app.post("/api/conversion/profiles")
async def save_conversion_profile(request: Request):
    """保存可复用的字段映射与约定；只写配置，不执行代码，也不修改源数据。"""
    from .conversion import validate_profile
    _require_json(request)
    body = await request.json()
    try:
        profile = validate_profile(body)
        path = _profile_file(profile["name"])
        create_only = body.get("create_if_missing") is True
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", delete=False,
                dir=CONVERSION_DIR, prefix=path.name + ".", suffix=".tmp",
            ) as stream:
                tmp = Path(stream.name)
                json.dump(profile, stream, ensure_ascii=False, indent=1, allow_nan=False)
            if create_only:
                try:
                    os.link(tmp, path)
                except FileExistsError as e:
                    raise HTTPException(409, "同名转换配置已存在；请重新读取名称并更换名称后重试") from e
            else:
                tmp.replace(path)
                tmp = None
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    except (OSError, TypeError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return {"saved": True, "name": profile["name"], "file": path.name}


@app.get("/api/conversion/profiles/{name}/script")
def conversion_profile_script(name: str):
    from .conversion import generate_script
    p = _profile_file(name)
    if not p.is_file():
        raise FileNotFoundError("转换配置不存在")
    try:
        profile = json.loads(p.read_text(encoding="utf-8"))
        script = generate_script(profile)
    except (OSError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return Response(script, media_type="text/x-python; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name + '_convert.py')}"})


@app.delete("/api/conversion/profiles/{name}")
def delete_conversion_profile(name: str):
    p = _profile_file(name)
    if not p.is_file():
        raise FileNotFoundError("转换配置不存在")
    p.unlink()
    return {"deleted": name}


def _cats():
    return load_categories(CATEGORIES_FILE)


def _groups(spec: str | None) -> set[str] | None:
    """groups 参数：逗号分隔的大类名；不传表示全部。"""
    if spec is None:
        return None
    return {g for g in spec.split(",") if g}


def _safe_rel(name: str) -> str:
    parts = [p.replace(":", "_") for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"非法文件名: {name!r}")
    return "/".join(parts)


def _meta(sdir: Path) -> dict:
    return json.loads((sdir / "meta.json").read_text(encoding="utf-8"))


def _write_meta(sdir: Path, meta: dict) -> None:
    tmp = sdir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sdir / "meta.json")


_NAME_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _clean_name(s: str) -> str:
    s = _NAME_BAD.sub("_", str(s)).strip(" ._")
    return s[:80] or "未命名"


def _batch_name(label: str) -> str:
    """批次名：上传日期 + 文件夹 / 压缩包名；同名时加序号。"""
    base = f"{time.strftime('%Y-%m-%d')}_{_clean_name(label)}"
    used = {m.get("name") for m in (_meta_or_none(d) for d in SESSIONS.iterdir() if d.is_dir()) if m}
    name, k = base, 2
    while name in used:
        name, k = f"{base} ({k})", k + 1
    return name


def _meta_or_none(sdir: Path) -> dict | None:
    try:
        return _meta(sdir)
    except (OSError, ValueError):
        return None


def _label_stem(name: str) -> str:
    st = archives._stem(name)
    return st if st != name else (Path(name).stem if Path(name).suffix.lower() in (".zip", ".json") else name)


def _upload_label(files: list) -> str:
    names = [(f.filename or "").replace("\\", "/").strip("/") for f in files]
    tops = {n.split("/", 1)[0] for n in names if n}
    if len(tops) == 1:
        top = tops.pop()
        return _label_stem(top) if "/" not in names[0] else top
    return f"上传的 {len(files)} 个文件"


def _new_meta(adapter: str, kind: str, label: str, **extra) -> dict:
    return {"adapter": adapter, "kind": kind, "name": _batch_name(label),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}


def _build(sdir: Path, meta: dict) -> Dataset:
    # source：直接打开本机目录（不复制）；否则打开上传到会话目录里的文件
    src = Path(meta["source"]) if meta.get("source") else sdir / "files"
    if not src.exists():
        raise FileNotFoundError(f"数据位置不存在或已被移走：{src}。可在批次目录里“重新指定位置”")
    ds = open_dataset(src, meta.get("adapter", "auto"), _adapters(), cache_path=sdir / "index.json",
                      nusc_cache=DATA / "cache" / "nuscenes")
    ds.decisions = Decisions(sdir / "decisions.json", CALIB_LIBRARY, meta.get("name", ""), sdir.name)
    stats = {"frames": len(ds.frames), "sequences": len({r.sequence for r in ds.frames}),
             "cameras": sorted({c for r in ds.frames for c in r.cameras})[:50]}
    if meta.get("stats") != stats:
        meta["stats"] = stats
        _write_meta(sdir, meta)
    return ds


_build_locks: dict[str, threading.Lock] = {}


def _session(sid: str) -> Dataset:
    if not _SID.match(sid):
        raise HTTPException(400, "非法会话 ID")
    with _lock:
        if sid in _sessions:
            return _sessions[sid]
        blk = _build_locks.setdefault(sid, threading.Lock())
    # 每个会话一把构建锁：重启后多个请求同时到达时只建一次索引
    with blk:
        with _lock:
            if sid in _sessions:
                return _sessions[sid]
        sdir = SESSIONS / sid
        if not (sdir / "meta.json").exists():
            raise HTTPException(404, "会话不存在")
        ds = _build(sdir, _meta(sdir))
        with _lock:
            _sessions[sid] = ds
        return ds


def _summary(sid: str, ds: Dataset) -> dict:
    meta = _meta(SESSIONS / sid)
    return {"session_id": sid, "source": meta.get("source"), "name": meta.get("name"),
            "frames": [{"index": i, "frame_id": r.frame_id, "source": r.json_name, "cameras": r.cameras,
                        "lidars": r.lidars, "sequence": r.sequence, "timestamp": r.timestamp,
                        "has_pose": bool(r.poses)} for i, r in enumerate(ds.frames)],
            "skipped": [{"file": n, "reason": why} for n, why in ds.skipped],
            "index_info": ds.index_info, "categories": _cats().describe(), "plan": viz_plan(ds)}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/adapters")
def adapters():
    return [{"name": k, "description": v.get("description", "")} for k, v in _adapters().items()]


@app.get("/api/categories")
def categories():
    return _cats().describe()


MAX_UPLOAD_FILES = 200_000


@app.post("/api/sessions")
async def create_session(request: Request):
    # 不用 File(...) 参数：Starlette 默认 max_files=1000，整个文件夹上传会直接 400
    form = await request.form(max_files=MAX_UPLOAD_FILES, max_fields=MAX_UPLOAD_FILES + 100)
    files = [f for f in form.getlist("files") if hasattr(f, "filename")]
    adapter = str(form.get("adapter") or "auto")
    if not files:
        raise HTTPException(400, "没有上传文件")
    if adapter != "auto" and adapter not in _adapters():
        raise HTTPException(400, f"适配器 {adapter!r} 不存在")
    return await run_in_threadpool(_create_session, files, adapter)


def _save_uploads(fdir: Path, files: list) -> None:
    fdir.mkdir(parents=True, exist_ok=True)
    for f in files:
        rel = _safe_rel(f.filename or "upload")
        dst = fdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as out:
            shutil.copyfileobj(f.file, out, 4 * 1024 * 1024)
        if archives.kind(rel) not in (None, "zip"):
            try:
                archives.extract_tree(dst)
            except archives.ArchiveError as e:
                raise HTTPException(400, str(e)) from e


def _create_session(files: list, adapter: str) -> dict:
    sid = uuid.uuid4().hex
    sdir = SESSIONS / sid
    try:
        _save_uploads(sdir / "files", files)
        meta = _new_meta(adapter, "upload", _upload_label(files))
        _write_meta(sdir, meta)
        ds = _build(sdir, meta)
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise
    with _lock:
        _sessions[sid] = ds
    return _summary(sid, ds)


@app.post("/api/sessions/local")
async def open_local(request: Request):
    """打开本机上的目录 / zip / json，原地读取不复制。大数据集（几十 GB）不必经过浏览器上传。"""
    # 只接受 application/json：跨站网页能发出的“简单请求”不能带这个类型，避免别的网页替用户打开本机任意目录
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "需要 application/json")
    body = await request.json()
    path = str(body.get("path") or "").strip().strip('"')
    adapter = str(body.get("adapter") or "auto")
    if not path:
        raise HTTPException(400, "请填写本机路径")
    p = Path(os.path.expandvars(os.path.expanduser(path)))
    if not p.is_absolute():
        raise HTTPException(400, "请填写完整的绝对路径（从盘符或 / 开始）")
    if not p.exists():
        raise HTTPException(404, f"路径不存在：{p}")
    if p.is_file() and p.suffix.lower() not in (".zip", ".json") and archives.kind(p.name) is None:
        raise HTTPException(400, "只能打开目录、.json 或压缩包（zip、tar、tar.gz、7z、rar 等）")
    if adapter != "auto" and adapter not in _adapters():
        raise HTTPException(400, f"适配器 {adapter!r} 不存在")
    return await run_in_threadpool(_open_local, p.resolve(), adapter)


def _open_local(p: Path, adapter: str) -> dict:
    sid = uuid.uuid4().hex
    sdir = SESSIONS / sid
    sdir.mkdir(parents=True)
    try:
        if p.is_file() and archives.kind(p.name) not in (None, "zip"):
            # zip 以外的压缩包不能原地读取：解压到会话目录，原文件不动
            try:
                archives.extract_tree(archives.extract(p, into=sdir / "files"))
            except archives.ArchiveError as e:
                raise HTTPException(400, str(e)) from e
            meta = _new_meta(adapter, "archive", _label_stem(p.name), extracted_from=str(p))
        else:
            meta = _new_meta(adapter, "local", _label_stem(p.name) if p.is_file() else p.name, source=str(p))
        _write_meta(sdir, meta)
        ds = _build(sdir, meta)
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise
    with _lock:
        _sessions[sid] = ds
    return _summary(sid, ds)


def _release_dataset(ds) -> None:
    """关闭数据集并立即释放投影缓存，避免删除/重建会话后继续占用内存。"""
    cache = getattr(ds, "_projection_cache", None)
    if cache is not None:
        cache.clear()
    if hasattr(ds.store, "close"):
        ds.store.close()


def _drop(sid: str) -> None:
    with _lock:
        ds = _sessions.pop(sid, None)
    if ds is not None:
        _release_dataset(ds)


@app.post("/api/sessions/{sid}/files")
async def append_files(sid: str, request: Request):
    """往已有会话里追加文件（例如先传了 JSON，再补图片），然后重建索引。"""
    if not _SID.match(sid) or not (SESSIONS / sid / "meta.json").exists():
        raise HTTPException(404, "会话不存在")
    if _meta(SESSIONS / sid).get("source"):
        raise HTTPException(400, "这个会话直接读取本机目录，把文件放进该目录后点“重新扫描”即可")
    form = await request.form(max_files=MAX_UPLOAD_FILES, max_fields=MAX_UPLOAD_FILES + 100)
    files = [f for f in form.getlist("files") if hasattr(f, "filename")]
    if not files:
        raise HTTPException(400, "没有上传文件")

    def run():
        _drop(sid)
        _save_uploads(SESSIONS / sid / "files", files)
        return _summary(sid, _session(sid))
    return await run_in_threadpool(run)


@app.post("/api/sessions/{sid}/rescan")
def rescan(sid: str):
    """重新扫描数据位置；文件没变时索引直接来自缓存。"""
    if not _SID.match(sid):
        raise HTTPException(400, "非法会话 ID")
    _drop(sid)
    return _summary(sid, _session(sid))


_SAMPLE_NAMES = {"demo": "demo.zip", "image_only": "image_only", "mono3d": "mono3d", "vendor_demo": "vendor_demo"}


@app.get("/api/samples")
def list_samples():
    return [k for k, v in _SAMPLE_NAMES.items() if (SAMPLES / v).exists()]


@app.post("/api/samples/{name}")
def open_sample(name: str):
    """把内置示例复制成一个新会话，桌面版用户不必去安装目录里找示例文件。"""
    src = SAMPLES / _SAMPLE_NAMES.get(name, "\0")
    if name not in _SAMPLE_NAMES or not src.exists():
        raise HTTPException(404, f"示例 {name!r} 不存在")
    sid = uuid.uuid4().hex
    sdir = SESSIONS / sid
    fdir = sdir / "files"
    try:
        if src.is_dir():
            shutil.copytree(src, fdir / src.name)
        else:
            fdir.mkdir(parents=True)
            shutil.copy2(src, fdir / src.name)
        meta = _new_meta("auto", "sample", f"示例-{name}")
        _write_meta(sdir, meta)
        ds = _build(sdir, meta)
    except Exception:
        shutil.rmtree(sdir, ignore_errors=True)
        raise
    with _lock:
        _sessions[sid] = ds
    return _summary(sid, ds)


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    return _summary(sid, _session(sid))


@app.delete("/api/sessions/{sid}")
def delete_session(sid: str):
    if not _SID.match(sid):
        raise HTTPException(400, "非法会话 ID")
    sdir = SESSIONS / sid
    with _lock:
        ds = _sessions.pop(sid, None)
        _build_locks.pop(sid, None)
    if ds is None and not sdir.exists():
        raise HTTPException(404, "会话不存在")
    if ds is not None:
        _release_dataset(ds)
    # 先改名再删：即使部分文件被占用删不掉，会话也不会处于“meta 没了、文件还在”的半删除状态
    trash = sdir.with_name(sdir.name + ".deleting")
    try:
        sdir.rename(trash)
    except OSError:
        trash = sdir
    errors: list[str] = []
    shutil.rmtree(trash, onerror=lambda f, p, e: errors.append(p))
    if errors:
        raise HTTPException(409, f"会话已关闭，但有 {len(errors)} 个文件暂时无法删除（可能仍被占用）")
    return {"deleted": sid}


def _require_json(request: Request) -> None:
    # 与 /api/sessions/local 相同：跨站网页的“简单请求”带不了 application/json
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "需要 application/json")


def _batch_row(sdir: Path) -> dict | None:
    meta = _meta_or_none(sdir)
    if meta is None:
        return None
    src = meta.get("source")
    created = meta.get("created") or time.strftime("%Y-%m-%d %H:%M:%S",
                                                   time.localtime((sdir / "meta.json").stat().st_mtime))
    dec = _meta_or_none_file(sdir / "decisions.json")
    return {"id": sdir.name, "name": meta.get("name") or f"{created[:10]}_未命名", "created": created,
            "kind": meta.get("kind") or ("local" if src else "upload"),
            "location": src or meta.get("extracted_from") or str(sdir / "files"),
            "copied": not src, "available": Path(src).exists() if src else (sdir / "files").exists(),
            "stats": meta.get("stats") or {}, "decisions": len(dec or {})}


def _meta_or_none_file(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError):
        return None


@app.get("/api/batches")
def list_batches():
    """批次目录：所有打开过的数据（上传的、本机目录、压缩包、示例），新的在前。"""
    rows = [r for d in SESSIONS.iterdir() if d.is_dir() and _SID.match(d.name) and (r := _batch_row(d))]
    rows.sort(key=lambda r: r["created"], reverse=True)
    return {"batches": rows, "data_dir": str(SESSIONS), "library": len(_meta_or_none_file(CALIB_LIBRARY) or {})}


@app.patch("/api/batches/{sid}")
async def update_batch(sid: str, request: Request):
    """改名，或为本机目录类批次重新指定数据位置（数据被移动、换了盘符时）。"""
    _require_json(request)
    if not _SID.match(sid) or not (SESSIONS / sid / "meta.json").exists():
        raise HTTPException(404, "批次不存在")
    body = await request.json()
    sdir = SESSIONS / sid
    meta = _meta(sdir)
    if "name" in body:
        name = _clean_name(body.get("name") or "")
        others = {r.get("name") for d in SESSIONS.iterdir() if d.is_dir() and d.name != sid
                  for r in [_meta_or_none(d)] if r}
        if name in others:
            raise HTTPException(409, f"已有同名批次：{name}")
        meta["name"] = name
    if "location" in body:
        if not meta.get("source"):
            raise HTTPException(400, "这个批次的数据已复制在软件的数据目录里，不需要重新指定位置")
        p = Path(os.path.expandvars(os.path.expanduser(str(body.get("location") or "").strip().strip('"'))))
        if not p.is_absolute() or not p.exists():
            raise HTTPException(404, f"路径不存在：{p}")
        meta["source"] = str(p.resolve())
        _drop(sid)
    _write_meta(sdir, meta)
    if sid in _sessions:
        _sessions[sid].decisions.batch_name = meta.get("name", "")
    return _batch_row(sdir)


@app.post("/api/batches/{sid}/reveal")
def reveal_batch(sid: str, request: Request):
    """在文件管理器里打开批次的数据位置（只在本机后端上有意义）。"""
    _require_json(request)
    row = _batch_row(SESSIONS / sid) if _SID.match(sid) else None
    if row is None:
        raise HTTPException(404, "批次不存在")
    p = Path(row["location"])
    if not p.exists():
        raise HTTPException(404, f"数据位置不存在：{p}")
    target = p if p.is_dir() else p.parent
    if sys.platform == "win32":
        os.startfile(str(target))  # noqa: S606
    else:
        raise HTTPException(501, f"当前系统不支持自动打开，请手动打开：{target}")
    return {"opened": str(target)}


def _calib_row(ac, seq: str, cam: str, sync: bool) -> dict:
    return {"sequence": seq, "camera": cam, "fingerprint": ac.fingerprint(seq, cam),
            **(public(ac.get(seq, cam, sync)) or {})}


@app.get("/api/sessions/{sid}/calib")
def calib_status(sid: str, sequence: str | None = None, sync: bool = True):
    """一个序列里每台相机的校验结论（同一序列的相机一起判断）。"""
    ds = _session(sid)
    seqs = [sequence] if sequence is not None else list(dict.fromkeys(r.sequence for r in ds.frames))
    ac = for_dataset(ds)
    rows = [_calib_row(ac, seq, cam, sync) for seq in seqs[:20] for cam in ac._cams(seq)]
    return {"cameras": rows}


@app.post("/api/sessions/{sid}/calib/{cam}")
async def calib_decide(sid: str, cam: str, request: Request):
    """记录你对某台相机的决定：confirm（当前显示的投影是对的）、keep_original（不要自动修正，原外参才对）、
    show_anyway（判断为不吻合时仍显示 3D）、clear（撤销）。confirm / keep_original 会进标定库，以后同一套标定自动沿用。"""
    _require_json(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise ValueError("标定决定必须是对象")
    action = str(body.get("action") or "")
    seq = str(body.get("sequence") or "")
    sync = body.get("sync", True)
    if not isinstance(sync, bool):
        raise ValueError("sync 必须是布尔值")
    ds = _session(sid)
    ac = for_dataset(ds)
    if cam not in ac._cams(seq):
        raise HTTPException(404, f"序列 {seq!r} 里没有相机 {cam!r}")
    fp = ac.fingerprint(seq, cam)
    if not fp:
        raise HTTPException(400, f"相机 {cam} 缺少内参或外参，没有可确认的投影")
    if action == "clear":
        ds.decisions.clear(fp)
    elif action in DECISION_ACTIONS:
        fix = ac.get(seq, cam, sync).get("fix") if action == "confirm" else None
        if action == "confirm":
            # 同序列的外参相同，但帧对象不同；用该序列的一帧计算确认后的等价变换。
            confirm_frame = next((ds.get_frame(i) for i, ref in enumerate(ds.frames)
                                  if ref.sequence == seq and cam in ref.cameras), None)
            if confirm_frame is None:
                raise HTTPException(404, f"序列 {seq!r} 没有可确认的帧")
            target = camera_matrix_json(body.get("camera_matrix"))
            if target is not None:
                if manual_delta_json(body.get("manual_delta")) is not None:
                    raise ValueError("camera_matrix 与 manual_delta 不能同时确认")
                fix = confirmed_matrix(confirm_frame, cam, fix, target)
            else:
                fix = confirmed_fix(confirm_frame, cam, fix, manual_delta_json(body.get("manual_delta")))
        ds.decisions.set(fp, cam, action, fix, note=str(body.get("note") or "")[:1000])
    else:
        raise HTTPException(400, f"未知操作 {action!r}")
    return _calib_row(ac, seq, cam, sync)


@app.get("/api/sessions/{sid}/frames/{idx}/diagnosis/{cam}")
def frame_diagnosis(sid: str, idx: int, cam: str, sync: bool = True, manual_delta: str | None = None,
                    camera_matrix: str | None = None):
    from .diagnosis import diagnose
    ds = _session(sid)
    projection = projection_snapshot(ds, idx, cam, sync)
    delta = manual_delta_json(manual_delta)
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    return diagnose(ds, idx, cam, sync, manual_delta=delta, camera_matrix=matrix,
                    fix_override=projection.get("fix") if delta is not None or matrix is not None else None,
                    calibration_status=projection.get("status"))


@app.get("/api/sessions/{sid}/frames/{idx}/correction/pick/{cam}")
def correction_pick(sid: str, idx: int, cam: str, lidar: str, pixel: str, radius_px: float = 8.0,
                    sync: bool = True, manual_delta: str | None = None, camera_matrix: str | None = None):
    from .correction import pick_3d
    ds = _session(sid)
    if manual_delta_json(manual_delta) is not None or camera_matrix_json(camera_matrix) is not None:
        raise ValueError("PnP 选点只接受基准/已确认投影；请先恢复显示再选点")
    try:
        uv = [float(x) for x in pixel.split(",")]
    except ValueError as e:
        raise ValueError("pixel 需要 u,v 两个数字") from e
    projection = projection_snapshot(ds, idx, cam, sync)
    return pick_3d(ds, idx, cam, lidar, uv, radius_px, sync=sync, projection=projection)


@app.post("/api/sessions/{sid}/frames/{idx}/correction/pnp")
async def correction_pnp(sid: str, idx: int, request: Request):
    _require_json(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise ValueError("PnP 请求必须是对象")

    def solve():
        from .correction import matrix_to_delta, overrides_for
        from .pnp import estimate_pnp
        from .render import image_size
        ds = _session(sid)
        frame = ds.get_frame(idx)
        cam = str(body.get("camera") or "")
        rows = body.get("correspondences")
        if cam not in frame.cameras or frame.cameras[cam].camera is None:
            raise ValueError("相机不存在或缺少内参")
        if not isinstance(rows, list) or len(rows) < 6 or len(rows) > 100 or any(not isinstance(r, dict) for r in rows):
            raise ValueError("PnP 需要 6~100 组对应点对象")
        parent = frame.cameras[cam].parent
        if any(r.get("parent") != parent for r in rows):
            raise ValueError(f"所有对应点必须来自相机父坐标系 {parent!r}")
        try:
            raw_P = np.asarray([r["point_parent"] for r in rows])
            raw_q = np.asarray([r["pixel"] for r in rows])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("对应点缺少 point_parent 或 pixel") from e
        if raw_P.dtype.kind not in "iuf" or raw_q.dtype.kind not in "iuf":
            raise ValueError("point_parent 和 pixel 必须是数值数组，不能是字符串或布尔值")
        P = raw_P.astype(np.float64)
        q = raw_q.astype(np.float64)
        if P.shape != (len(rows), 3) or q.shape != (len(rows), 2) or not np.isfinite(P).all() or not np.isfinite(q).all():
            raise ValueError("point_parent 必须为有限 [x,y,z]，pixel 必须为有限 [u,v]")
        if any(isinstance(v, (bool, np.bool_)) for row in rows for key in ("point_parent", "pixel") for v in row[key]):
            raise ValueError("point_parent 和 pixel 必须是数值数组，不能是字符串或布尔值")
        sync = body.get("sync", True)
        if not isinstance(sync, bool):
            raise ValueError("sync 必须是布尔值")
        projection = projection_snapshot(ds, idx, cam, sync)
        if manual_delta_json(body.get("manual_delta")) is not None or camera_matrix_json(body.get("camera_matrix")) is not None:
            raise ValueError("PnP 求解只接受未保存修正的基准投影对应点；请先恢复显示再选点")
        base = overrides_for(frame, cam, projection.get("fix"))
        if not base or cam not in base:
            # 已确认的“原始外参”没有 fix，但它仍是有效的 PnP 基准。
            original = frame.cameras[cam].T_parent_sensor
            base = {cam: original} if original is not None else None
        if not base or cam not in base:
            raise ValueError("当前相机没有可用于 PnP 的基准外参")
        camera = frame.cameras[cam].camera
        if camera.width is None or camera.height is None:
            camera = camera.at_size(*image_size(ds, frame, cam))
        result = estimate_pnp(P, q, camera)
        result["parent"] = parent
        result["total"] = len(rows)
        result["sync"] = sync
        result["delta"] = None
        result["preview_type"] = None
        if result["converged"] and result["inlier_count"] >= 6:
            if np.allclose(result["T_parent_camera"], base[cam], atol=2e-6, rtol=0):
                result["preview_type"] = "none"
                result["message"] += "；PnP 结果与当前外参相同，没有需要应用的修正"
            else:
                try:
                    # 对应点来自当前生效投影；delta 也相对该基准。确认时会保留这次预览的等价目标。
                    result["delta"] = matrix_to_delta(base[cam], result["T_parent_camera"])
                    result["preview_type"] = "delta"
                except ValueError as e:
                    result["preview_type"] = "matrix"
                    result["message"] += f"；{e}"
        if sync:
            result["message"] += "；这是静态外参拟合，同步/去畸变点仅用于选点，确认后请用多帧验证"
        result["T_parent_camera"] = np.round(result["T_parent_camera"], 8).tolist()
        result["inliers"] = result["inliers"].astype(bool).tolist()
        result["residuals_px"] = [float(x) if np.isfinite(x) else None for x in result["residuals_px"]]
        result["rms_px"] = float(result["rms_px"]) if np.isfinite(result["rms_px"]) else None
        result["inlier_count"] = int(result["inlier_count"])
        return result

    # 自动标定快照和 PnP 都可能耗时；整个同步求解过程都放到线程池，避免阻塞其他 HTTP 请求。
    return await run_in_threadpool(solve)


@app.get("/api/sessions/{sid}/frames/{idx}/image/{cam}")
def frame_image(sid: str, idx: int, cam: str):
    ds = _session(sid)
    f = ds.get_frame(idx)
    name = ds.image_name(f, cam)
    ext = name.rsplit(".", 1)[-1].lower()
    media = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "bmp": "image/bmp",
             "webp": "image/webp"}.get(ext, "application/octet-stream")
    # 读的是校验过的图片：磁盘文件损坏但有 zip 副本时返回副本，没有副本时返回 422 和原因
    return Response(ds.read_image(f, cam), media_type=media, headers={"Cache-Control": "max-age=3600"})


def _point_style(point_size: int | None = None, alpha: float | None = None, density: float | None = None,
                 tone: str | None = None, cmap: str | None = None, depth_scale: str | None = None,
                 near: float | None = None, max_depth: float | None = None, ego_filter: bool | None = None,
                 zbuffer: bool | None = None) -> PointStyle:
    """HTTP 参数到 PointStyle；None 表示使用统一默认值，避免各入口各说一套。"""
    kw = {k: v for k, v in dict(point_size=point_size, alpha=alpha, density=density, tone=tone, cmap=cmap,
                                depth_scale=depth_scale, near=near, max_depth=max_depth,
                                ego_filter=ego_filter, zbuffer=zbuffer).items() if v is not None}
    if "point_size" in kw:
        kw["size"] = kw.pop("point_size")
    return PointStyle(**kw).validate()


def _point_style_query(point_size: int | None = Query(None, ge=0, le=8),
                       alpha: float | None = Query(None, ge=0.0, le=1.0),
                       density: float | None = Query(None, ge=0.0, le=1.0),
                       tone: str | None = Query(None, pattern="^(soft|vivid|mono)$"),
                       cmap: str | None = Query(None, pattern="^(turbo|viridis|gray)$"),
                       depth_scale: str | None = Query(None, pattern="^(linear|sqrt|log)$"),
                       near: float | None = Query(None, ge=0.0, le=100.0),
                       max_depth: float | None = Query(None, le=2000.0),
                       ego_filter: bool | None = Query(None), zbuffer: bool | None = Query(None)) -> PointStyle:
    return _point_style(point_size, alpha, density, tone, cmap, depth_scale, near, max_depth, ego_filter, zbuffer)


def _point_layer_size(width: int, height: int, requested: int = 0, requested_height: int = 0) -> tuple[int, int]:
    """限制透明图层尺寸与总像素，避免极端长宽比或损坏元数据触发超大分配。

    前端同时提供实际图像宽高时按两轴独立缩放，保证与导出/标注的像素中心变换一致；
    只提供一个维度时保持投影宽高比。所有结果仍受 8192 单边和 16 Mi 总像素限制。
    """
    max_pixels = 16 * 1024 * 1024

    def fit(tw: float, th: float) -> tuple[int, int]:
        scale = min(1.0, 8192 / tw, 8192 / th, (max_pixels / (tw * th)) ** 0.5)
        ow, oh = max(1, round(tw * scale)), max(1, round(th * scale))
        # 取整可能让总像素多出几十个，按比例退回一侧，确保硬预算始终成立。
        while ow * oh > max_pixels:
            if ow / oh > tw / th:
                ow -= 1
            else:
                oh -= 1
        return ow, oh

    if requested and requested_height:
        return fit(requested, requested_height)
    if requested:
        return fit(requested, height * requested / width)
    if requested_height:
        return fit(width * requested_height / height, requested_height)
    return fit(width, height)


def _point_layer_point_size(style: PointStyle, source: tuple[int, int], requested: int,
                            requested_height: int, output: tuple[int, int]) -> int:
    """把实际图像上的点径换算到预算裁剪后的图层像素。

    自动点径按实际图像分辨率选择；显式点径也按实际图像像素解释。图层因预算缩小时，
    两者都乘同一缩小比例，浏览器把图层映射回原图后才不会把点意外放大。
    """
    sw, sh = source
    if requested and requested_height:
        tw, th = requested, requested_height
    elif requested:
        tw, th = requested, max(1, round(sh * requested / sw))
    elif requested_height:
        tw, th = max(1, round(sw * requested_height / sh)), requested_height
    else:
        tw, th = source
    scale = min(output[0] / tw, output[1] / th)
    size = style.size or auto_point_size(tw, th)
    return max(1, round(size * scale))


def _projection_key(ds, idx: int, cam: str, style: PointStyle, *, camera_matrix=None, **kwargs) -> tuple:
    """委托数据集统一生成几何投影缓存键。"""
    return ds.projection_key(idx, cam, style, camera_matrix=camera_matrix, **kwargs)


def _point_projection(ds, idx: int, frame, cam: str, style: PointStyle, *, color_by: str,
                      max_points: int, sync: bool, manual_delta: dict | None = None, camera_matrix=None):
    """屏幕图层复用同一份几何投影；只缓存点与尺寸，不缓存标注或图片。"""
    style.validate()
    projection = projection_snapshot(ds, idx, cam, sync)
    decision = projection.get("decision")
    key = _projection_key(ds, idx, cam, style, color_by=color_by, max_points=max_points, sync=sync,
                          manual_delta=manual_delta, camera_matrix=camera_matrix,
                          decision_snapshot=decision, projection=projection)
    cached = ds.projection_get(key)
    if cached is not None:
        return cached
    ov = overlay(ds, frame, cam, lidars=True, annotations=False, color_by=color_by, max_points=max_points,
                 sync=sync, categories=_cats(), style=style, manual_delta=manual_delta,
                 camera_matrix=camera_matrix, projection=projection)
    entry = {"points": ov["points"], "width": ov["width"], "height": ov["height"]}
    ds.projection_put(key, entry)
    return entry


@app.get("/api/sessions/{sid}/frames/{idx}/overlay/{cam}")
def frame_overlay(sid: str, idx: int, cam: str, lidar: bool = True, ann: bool = True, sync: bool = True,
                  color_by: str = "depth", max_points: int = Query(150_000, ge=1000, le=1_000_000),
                  include_points: bool = True, manual_delta: str | None = None, camera_matrix: str | None = None,
                  point_style: PointStyle = Depends(_point_style_query)):
    ds = _session(sid)
    f = ds.get_frame(idx)
    delta = manual_delta_json(manual_delta)
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    projection = projection_snapshot(ds, idx, cam, sync)
    decision = projection.get("decision")
    ov = overlay(ds, f, cam, lidars=lidar, annotations=ann, color_by=color_by, max_points=max_points, sync=sync,
                 categories=_cats(), style=point_style, manual_delta=delta, camera_matrix=matrix, projection=projection)
    if lidar:
        key = _projection_key(ds, idx, cam, point_style, color_by=color_by, max_points=max_points, sync=sync,
                              manual_delta=delta, camera_matrix=matrix, decision_snapshot=decision, projection=projection)
        ds.projection_put(key, {"points": ov["points"], "width": ov["width"], "height": ov["height"]})
    return overlay_to_json(ov, include_points=include_points)


@app.get("/api/sessions/{sid}/frames/{idx}/render/{cam}")
def frame_render(sid: str, idx: int, cam: str, lidar: bool = True, ann: bool = True, sync: bool = True,
                 color_by: str = "depth", groups: str | None = None,
                 manual_delta: str | None = None, camera_matrix: str | None = None,
                 point_style: PointStyle = Depends(_point_style_query),
                 max_w: int | None = Query(None, ge=64, le=8192)):
    ds = _session(sid)
    f = ds.get_frame(idx)
    delta = manual_delta_json(manual_delta)
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    projection = projection_snapshot(ds, idx, cam, sync)
    data = render_png(ds, f, cam, lidars=lidar, annotations=ann, color_by=color_by,
                      sync=sync, categories=_cats(), groups=_groups(groups), style=point_style, max_w=max_w,
                      manual_delta=delta, camera_matrix=matrix, projection=projection)
    fname = f"{f.frame_id or idx}_{cam}.jpg"
    return Response(data, media_type="image/jpeg",
                    headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(fname)}"})


@app.get("/api/sessions/{sid}/frames/{idx}/point_layer/{cam}")
def get_point_layer(sid: str, idx: int, cam: str, lidar: bool = True, sync: bool = True,
                    color_by: str = "depth", width: int = Query(0, ge=0, le=1_000_000),
                    height: int = Query(0, ge=0, le=1_000_000),
                    max_points: int = Query(150_000, ge=1000, le=1_000_000),
                    manual_delta: str | None = None, camera_matrix: str | None = None,
                    point_style: PointStyle = Depends(_point_style_query)):
    """只返回当前分辨率下的透明点云 PNG；不传大数组，不在服务端保存快照。"""
    ds = _session(sid)
    f = ds.get_frame(idx)
    delta = manual_delta_json(manual_delta)
    matrix = camera_matrix_json(camera_matrix)
    if delta is not None and matrix is not None:
        raise ValueError("manual_delta 与 camera_matrix 预览不能同时提供")
    if not lidar:
        return Response(status_code=204)
    p = _point_projection(ds, idx, f, cam, point_style, color_by=color_by, max_points=max_points, sync=sync,
                          manual_delta=delta, camera_matrix=matrix)
    style_header = {"X-Point-Style": quote(json.dumps(point_style.public(), ensure_ascii=False))}
    if p["points"] is None or not len(p["points"]["u"]) or point_style.alpha <= 0:
        return Response(status_code=204, headers=style_header)
    ow, oh = _point_layer_size(p["width"], p["height"], width, height)
    points = p["points"]
    render_style = point_style.render_kwargs()
    render_style["point_size"] = _point_layer_point_size(point_style, (p["width"], p["height"]), width, height, (ow, oh))
    layer = pixel_layer(points["u"], points["v"], points["depth"], points["value"], p["width"], p["height"],
                        vmin=points["vmin"], vmax=points["vmax"], color_by=color_by, output_size=(ow, oh),
                        origin_scale=(ow / p["width"], oh / p["height"]), **render_style)
    if layer is None:
        return Response(status_code=204, headers=style_header)
    buf = io.BytesIO()
    layer.save(buf, "PNG", optimize=False, compress_level=3)
    return Response(buf.getvalue(), media_type="image/png",
                    headers={"Cache-Control": "no-store", **style_header})


@app.get("/api/sessions/{sid}/frames/{idx}/calibcheck/{cam}")
def frame_calibcheck(sid: str, idx: int, cam: str, lidar: str | None = None, sync: bool = True):
    ds = _session(sid)
    return check_camera(ds, ds.get_frame(idx), cam, lidar, sync=sync)


@app.post("/api/sessions/{sid}/batch_check")
def batch_check(sid: str, max_frames: int = Query(50, ge=1, le=5000), workers: int = Query(4, ge=1, le=16)):
    ds = _session(sid)
    jobs = [(i, c) for i, r in enumerate(ds.frames[:max_frames]) for c in r.cameras]

    def run(job):
        i, c = job
        try:
            r = check_camera(ds, ds.get_frame(i), c)
            return {"index": i, "frame_id": ds.frames[i].frame_id, "camera": c, "verdict": r["verdict"],
                    "method": r.get("method"), "message": r["message"],
                    "score": (r.get("current") or {}).get("score"), "best_score": (r.get("best") or {}).get("score")}
        except Exception as e:  # noqa: BLE001
            return {"index": i, "frame_id": ds.frames[i].frame_id, "camera": c, "verdict": "error", "message": str(e)}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(run, jobs))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    return {"total": len(rows), "counts": counts, "rows": rows}


def parse_frames(spec: str, n: int) -> list[int]:
    return parse_frame_spec(spec, n, MAX_STITCH_FRAMES)


@app.get("/api/sessions/{sid}/bev")
def bev(sid: str, frames: str = "0", target: str = "ego", range_m: float = 60.0, res: float = 0.1,
        voxel: float = 0.0, color_by: str = "height", ann: bool = True, sync: bool = True,
        groups: str | None = None):
    ds = _session(sid)
    idx = parse_frames(frames, len(ds.frames))
    pts, ref, T_ref, origins, _ = stitch(ds, idx, target=target, voxel=voxel, sync=sync, allow_empty=True)
    center = origins[:, :2].mean(axis=0) if target == "world" or len(idx) > 1 else (0.0, 0.0)
    anns = filter_groups(annotations_in(ref, T_ref, _cats(), ds, sync), _groups(groups)) if ann else None
    png = bev_png(pts, center=tuple(center), range_m=range_m, res=res, color_by=color_by,
                  annotations=anns, origins=origins)
    return Response(png, media_type="image/png", headers={"X-Point-Count": str(len(pts))})


@app.get("/api/sessions/{sid}/stitch.ply")
def stitch_ply(sid: str, frames: str = "0", target: str = "ego", voxel: float = 0.05, sync: bool = True):
    ds = _session(sid)
    idx = parse_frames(frames, len(ds.frames))
    pts, *_ = stitch(ds, idx, target=target, voxel=voxel, sync=sync)
    return Response(write_ply(pts), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="stitch_{target}_{len(idx)}f.ply"'})


@app.get("/api/sessions/{sid}/scene")
def scene(sid: str, frames: str = "0", target: str = "ego", sync: bool = True):
    """3D 视图的标注、轨迹和相机位置（点云另由 cloud.bin 提供）。"""
    ds = _session(sid)
    idx = parse_frames(frames, len(ds.frames))
    fr, ref, T_tw, T_ref, origins, _ = scene_frames(ds, idx, target)
    anns = []
    for a in annotations_in(ref, T_ref, _cats(), ds, sync):
        anns.append({"kind": a["kind"], "label": a["label"], "id": a["id"], "group": a["group"],
                     "color": a["color"], "attrs": a["attrs"], "edges": a["edges"],
                     "points": np.round(a["points"], 3).tolist()})
    g = ref.graph()
    cams = []
    for name, s in ref.cameras.items():
        try:
            T = T_ref @ g.get("ego", name)
        except KeyError:
            continue
        cams.append({"name": name, "position": np.round(T[:3, 3], 3).tolist(),
                     "forward": np.round(T[:3, 2], 4).tolist()})
    return {"frames": idx, "target": target, "annotations": anns, "origins": np.round(origins, 3).tolist(),
            "cameras": cams, "has_lidar": any(f.lidars for f in fr)}


@app.get("/api/sessions/{sid}/cloud.bin")
def cloud(sid: str, frames: str = "0", target: str = "ego", voxel: float = 0.0, sync: bool = True,
          max_points: int = Query(600_000, ge=1000, le=3_000_000)):
    """小端 float32 [x, y, z, intensity] 交错数组。"""
    ds = _session(sid)
    idx = parse_frames(frames, len(ds.frames))
    if not any(ds.frames[i].lidars for i in idx):
        return Response(b"", media_type="application/octet-stream", headers={"X-Point-Count": "0"})
    pts, *_rest, notes = stitch(ds, idx, target=target, voxel=voxel, sync=sync, max_points=max_points)
    return Response(np.ascontiguousarray(pts[:, :4], dtype="<f4").tobytes(), media_type="application/octet-stream",
                    headers={"X-Point-Count": str(len(pts)), "X-Notes": quote(json.dumps(notes, ensure_ascii=False))})


# ---------------- 导出到用户指定的文件夹 ----------------
_jobs: dict[str, ExportJob] = {}


@app.post("/api/sessions/{sid}/export")
async def start_export(sid: str, request: Request):
    """把选定帧的投影图、环视拼图、BEV 和报告写到 out_dir。后台执行，用 GET /api/exports/{id} 查进度。"""
    # 与打开本机目录相同：只接受 application/json，防止别的网页借浏览器往本机写文件
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "需要 application/json")
    body = await request.json()
    if not isinstance(body, dict):
        raise ValueError("导出请求必须是对象")
    if manual_delta_json(body.get("manual_delta")) is not None or camera_matrix_json(body.get("camera_matrix")) is not None:
        raise ValueError("批量导出不支持未保存的手动预览；请先确认修正或恢复显示后再导出")
    sync = body.get("sync", True)
    if not isinstance(sync, bool):
        raise ValueError("sync 必须是布尔值")
    ds = _session(sid)
    out = str(body.get("out_dir") or "").strip().strip('"')
    if not out:
        raise HTTPException(400, "请选择导出文件夹")
    p = Path(os.path.expandvars(os.path.expanduser(out)))
    if not p.is_absolute():
        raise HTTPException(400, "请填写完整的绝对路径（从盘符或 / 开始）")
    if p.exists() and not p.is_dir():
        raise HTTPException(400, f"{p} 是文件，不是文件夹")
    frames = parse_frame_spec(str(body.get("frames") or "0"), len(ds.frames), 100_000)
    kinds = tuple(k for k in (body.get("kinds") or EXPORT_KINDS) if k in EXPORT_KINDS)
    if not kinds:
        raise HTTPException(400, "至少选择一种导出内容")
    cams = [str(c) for c in body.get("cameras") or []] or None
    raw_style = body.get("style")
    st = {} if raw_style is None else raw_style
    if not isinstance(st, dict):
        raise HTTPException(400, "style 必须是对象")
    try:
        style = asdict(_point_style(st.get("point_size", 0), st.get("alpha", PointStyle.alpha),
                                    st.get("density", PointStyle.density), st.get("tone"), st.get("cmap"),
                                    st.get("depth_scale"), st.get("near"), st.get("max_depth"), st.get("ego_filter"),
                                    st.get("zbuffer")))
    except (TypeError, ValueError) as e:
        raise HTTPException(400, f"点云样式无效: {e}") from e
    style["lidars"] = st.get("lidar", True)
    style["annotations"] = st.get("ann", True)
    style["color_by"] = st.get("color_by") if st.get("color_by") in ("depth", "intensity", "height") else "depth"
    if "lidar" in st and not isinstance(st["lidar"], bool):
        raise ValueError("style.lidar 必须是布尔值")
    if "ann" in st and not isinstance(st["ann"], bool):
        raise ValueError("style.ann 必须是布尔值")
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise HTTPException(400, f"无法创建文件夹 {p}：{e}") from e
    job = ExportJob(ds, p.resolve(), frames, cams, kinds, style, sync, _cats(),
                    _groups(body.get("groups")))
    with _lock:
        _jobs[job.id] = job
    threading.Thread(target=job.run, daemon=True, name=f"export-{job.id[:8]}").start()
    return job.describe()


@app.get("/api/exports/{jid}")
def export_status(jid: str):
    job = _jobs.get(jid)
    if job is None:
        raise HTTPException(404, "导出任务不存在")
    return job.describe()


@app.delete("/api/exports/{jid}")
def export_cancel(jid: str):
    job = _jobs.get(jid)
    if job is None:
        raise HTTPException(404, "导出任务不存在")
    job.cancelled = True
    return job.describe()

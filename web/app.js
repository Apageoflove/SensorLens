"use strict";
const $ = (s) => document.querySelector(s);
const S = { sid: null, frames: [], idx: 0, cam: null, ov: null, img: null, pointLayer: null, pointKey: "", ptReqId: 0,
            ptTimer: 0, cats: [], hidden: new Set(), source: null, zoom: 1, panX: 0, panY: 0, reqId: 0, scene: null, v3d: null,
           manualDelta: null, manualMatrix: null, manualPreview: false, picking: false, correspondences: [], pnp: null,
           inferredProfiles: [], selectedProfile: null, profileMode: "inferred", profileNamesReady: false,
           profileCandidateSeq: 0 };
let profilesAvailable = false;
let profileRequestId = 0;
let profileLoadFailed = false;
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function status(msg, cls = "") { const el = $("#status"); el.textContent = msg; el.className = cls || "muted"; }
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = await r.text();
    try { msg = JSON.parse(msg).detail; } catch (_) { /* 非 JSON 错误体 */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return r;
}
function pointSettings() {
  return { point_size: +$("#ptSize").value, alpha: +$("#ptAlpha").value / 100,
           density: +$("#ptDensity").value / 100, tone: $("#ptTone").value, cmap: $("#ptCmap").value,
           depth_scale: $("#depthScale").value, near: +$("#minDepth").value || 0,
           max_depth: +$("#maxDepth").value || 0, ego_filter: $("#egoFilter").checked,
           zbuffer: $("#zbuffer").checked };
}
function applyPreview(q) {
  if (!S.manualPreview) return q;
  if (S.manualDelta) q.set("manual_delta", JSON.stringify(S.manualDelta));
  else if (S.manualMatrix) q.set("camera_matrix", JSON.stringify(S.manualMatrix));
  return q;
}
function renderQuery() {
  const q = new URLSearchParams({ color_by: $("#colorBy").value, lidar: $("#showPts").checked, ann: $("#showAnn").checked,
    sync: $("#sync").checked, ...pointSettings() });
  return applyPreview(q);
}
function schedulePoints() {
  clearTimeout(S.ptTimer);
  S.ptTimer = setTimeout(loadPointLayer, 180);
}
function releasePoints() {
  if (S.pointLayer && S.pointLayer.src) URL.revokeObjectURL(S.pointLayer.src);
  S.pointLayer = null; S.pointKey = "";
}
function pointStyleHeader(response) {
  try { return JSON.parse(decodeURIComponent(response.headers.get("X-Point-Style") || "null")); }
  catch (_) { return null; }
}
function loadPointLayer() {
  if (!S.ov || !S.img || !S.ov.points?.has_points || !$("#showPts").checked) {
    releasePoints(); draw(); return;
  }
  const style = pointSettings();
  const correction = [S.manualPreview && S.manualDelta, S.manualPreview && S.manualMatrix];
  const key = JSON.stringify([S.sid, S.idx, S.cam, S.img.naturalWidth, S.img.naturalHeight,
    S.ov.width, S.ov.height, style, $("#colorBy").value, $("#sync").checked, correction]);
  if (key === S.pointKey && S.pointLayer?.complete) return;
  const id = ++S.ptReqId;
  const q = new URLSearchParams({ ...style, color_by: $("#colorBy").value, sync: $("#sync").checked,
    width: S.img.naturalWidth, height: S.img.naturalHeight });
  applyPreview(q);
  api(`/api/sessions/${S.sid}/frames/${S.idx}/point_layer/${encodeURIComponent(S.cam)}?${q}`)
    .then(async (r) => {
      if (id !== S.ptReqId) return;
      const styleInfo = pointStyleHeader(r);
      if (r.status === 204) { releasePoints(); S.pointKey = key; buildBins(styleInfo); draw(); return; }
      const blob = await r.blob(), url = URL.createObjectURL(blob), im = new Image();
      im.onload = () => {
        if (id !== S.ptReqId) { URL.revokeObjectURL(url); return; }
        releasePoints(); S.pointLayer = im; S.pointKey = key; buildBins(styleInfo); draw();
      };
      im.onerror = () => { URL.revokeObjectURL(url); status("点云图层解码失败", "err"); };
      im.src = url;
    }).catch((e) => { if (id === S.ptReqId) status("点云图层失败: " + e.message, "err"); });
}
const catTitle = (g) => (S.cats.find((c) => c.name === g) || {}).title || g;

// ---------------- 上传 ----------------
async function loadAdapters() {
  try {
    const list = await (await api("/api/adapters")).json();
    for (const a of list) {
      const o = document.createElement("option");
      o.value = a.name; o.textContent = a.name; o.title = a.description;
      $("#adapter").appendChild(o);
    }
  } catch (e) { status("读取适配器失败: " + e.message, "err"); }
}

// 与后端 dataset.py 的过滤规则一致：只上传可能用得上的文件，文件夹里的文档、日志、缓存、隐藏文件都不上传
const KIND = [[/\.(jpe?g|png|bmp|webp)$/i, "image"], [/\.json$/i, "json"], [/\.(bin|pcd|ply|npy)$/i, "points"],
              [/\.(zip|7z|rar|tar|tgz|tbz2?|txz|tzst|tar\.(gz|bz2|xz|zst))$/i, "archive"],
              [/\.(json|pcd|bin|ply|npy)\.(gz|bz2|xz)$/i, "archive"]];
const JUNK_DIR = /(^|\/)(\.[^/]*|__MACOSX|__pycache__|node_modules|venv|\$RECYCLE\.BIN|System Volume Information)\//i;
const MAX_FRAME_JSON = 64 * 1048576;
const BIG_UPLOAD = 2 * 1073741824;
const pick = { files: new Map(), junk: 0, junkBytes: 0, junkExt: {}, bigJson: [] };
const mb = (b) => b >= 1073741824 ? (b / 1073741824).toFixed(1) + " GB" : (b / 1048576).toFixed(1) + " MB";

function kindOf(path) {
  const base = path.split("/").pop();
  if (base.startsWith(".") || /^(thumbs\.db|desktop\.ini)$/i.test(base) || JUNK_DIR.test(path)) return null;
  const k = KIND.find(([re]) => re.test(base));
  return k ? k[1] : null;
}
function addFiles(list) {
  let added = 0;
  for (const { file, path } of list) {
    const p = path.replace(/\\/g, "/").replace(/^\/+/, "");
    const k = kindOf(p);
    if (!k) {
      pick.junk++; pick.junkBytes += file.size;
      const ext = (p.match(/\.[^./]+$/) || ["(无扩展名)"])[0].toLowerCase();
      pick.junkExt[ext] = (pick.junkExt[ext] || 0) + 1;
      continue;
    }
    if (k === "json" && file.size > MAX_FRAME_JSON) { pick.bigJson.push(`${p}（${mb(file.size)}）`); continue; }
    if (!pick.files.has(p)) added++;
    pick.files.set(p, { file, kind: k });
  }
  updatePickInfo();
  return added;
}
function clearPick() {
  pick.files.clear(); pick.junk = 0; pick.junkBytes = 0; pick.junkExt = {}; pick.bigJson = [];
  $("#files").value = ""; $("#folder").value = "";
  updatePickInfo();
}
function updatePickInfo() {
  const n = pick.files.size, cnt = { image: 0, json: 0, points: 0, archive: 0 };
  let bytes = 0;
  for (const { file, kind } of pick.files.values()) { cnt[kind]++; bytes += file.size; }
  $("#drop").classList.toggle("has", n > 0);
  $("#dropText").textContent = n ? `已选 ${n} 个文件，共 ${mb(bytes)}（可继续添加）` : "选择文件，或把文件 / 文件夹拖到窗口";
  $("#btnClear").hidden = !n && !pick.junk;
  const lines = [];
  if (n) lines.push(`图片 ${cnt.image} · JSON ${cnt.json} · 点云 ${cnt.points}` + (cnt.archive ? ` · 压缩包 ${cnt.archive}` : ""));
  if (n && !cnt.json && !cnt.archive) lines.push(`<span class="warn">没有 JSON：只浏览图片；有标定和标注时请一起选上</span>`);
  if (n && cnt.json && !cnt.image && !cnt.archive) lines.push(`<span class="warn">没有图片：可以先上传，再用“追加到当前”补图片</span>`);
  if (pick.junk) {
    const top = Object.entries(pick.junkExt).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${k} ${v}`).join("，");
    lines.push(`已忽略 ${pick.junk} 个无关文件（${mb(pick.junkBytes)}：${esc(top)}）`);
  }
  if (pick.bigJson.length) {
    lines.push(`<span class="warn">已排除 ${pick.bigJson.length} 个超大 JSON（不像单帧标注，如 nuScenes 元数据表，` +
      `请用“打开本机目录”）：${esc(pick.bigJson.slice(0, 2).join("、"))}</span>`);
  }
  if (bytes > BIG_UPLOAD) lines.push(`<span class="warn">超过 ${mb(BIG_UPLOAD)}，上传会把文件复制一份，建议改用“打开本机目录”原地读取</span>`);
  $("#pickInfo").innerHTML = lines.join("<br>");
}

function sendFiles(url, done) {
  if (!pick.files.size) { status(pick.junk ? "选中的都是无关文件，没有可上传的数据" : "请先选择文件", "warn"); return; }
  const fd = new FormData();
  for (const [path, { file }] of pick.files) fd.append("files", file, path);
  fd.append("adapter", $("#adapter").value);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", url);
  setBusy(true);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) $("#progress").textContent = `上传 ${mb(e.loaded)} / ${mb(e.total)}`;
  };
  xhr.upload.onload = () => { $("#progress").textContent = "上传完成，正在建立索引…"; };
  xhr.onloadend = () => {
    setBusy(false);
    let body = null;
    try { body = JSON.parse(xhr.responseText); } catch (_) { /* 非 JSON */ }
    if (xhr.status !== 200) {
      $("#progress").textContent = "";
      status("上传失败: " + (body?.detail || xhr.statusText || "网络错误"), "err");
      return;
    }
    clearPick();
    done(body);
  };
  xhr.send(fd);
}
function setBusy(b) {
  for (const id of ["#btnUpload", "#btnAppend", "#btnLocal"]) $(id).disabled = b || (id === "#btnAppend" && !canAppend());
}
const canAppend = () => !!S.sid && !S.source;
const upload = () => sendFiles("/api/sessions", onSession);
const appendFiles = () => sendFiles(`/api/sessions/${S.sid}/files`, (s) => onSession(s, true));

async function openLocal(path) {
  path = (path ?? $("#localPath").value).trim();
  if (!path) { status("请填写本机路径", "warn"); return; }
  $("#localPath").value = path;
  localStorage.setItem("sensorlens.localPath", path);
  setBusy(true);
  $("#progress").textContent = "正在扫描并建立索引…（nuScenes 完整数据首次约需 1 分钟，之后读缓存）";
  try {
    const r = await api("/api/sessions/local", { method: "POST", headers: { "Content-Type": "application/json" },
                                                 body: JSON.stringify({ path, adapter: $("#adapter").value }) });
    onSession(await r.json());
  } catch (e) { $("#progress").textContent = ""; status("打开失败: " + e.message, "err"); }
  setBusy(false);
}
async function rescan() {
  $("#progress").textContent = "重新扫描…";
  try { onSession(await (await api(`/api/sessions/${S.sid}/rescan`, { method: "POST" })).json(), true); }
  catch (e) { $("#progress").textContent = ""; status("重新扫描失败: " + e.message, "err"); }
}

function sessionInfo(s) {
  const ii = s.index_info || {}, out = [];
  if (s.source) out.push(`本机：<span title="${esc(s.source)}">${esc(s.source.length > 40 ? "…" + s.source.slice(-39) : s.source)}</span>`);
  if (ii.source === "nuscenes") {
    const nu = ii.nuscenes;
    out.push(`nuScenes ${esc(nu.version)}：${nu.frames} 个关键帧有数据（共 ${nu.keyframes_total}）`);
    const pres = Object.entries(nu.present).map(([k, v]) => `${k} ${v}`).join("，");
    if (pres) out.push(`有文件：${esc(pres)}`);
    if (nu.note) out.push(`<span class="warn">${esc(nu.note)}</span>`);
  }
  if (ii.image_only) out.push(`<span class="warn">没有可用的 JSON，按图片浏览（无标定、无标注）</span>`);
  if (ii.ignored_files?.count) out.push(`忽略无关文件 ${ii.ignored_files.count} 个（${mb(ii.ignored_files.bytes)}）`);
  if (ii.scan_warnings?.length) {
    out.push(`<details class="infer"><summary>识别提示 ${ii.scan_warnings.length} 条（已保留相应数据）</summary>` +
      ii.scan_warnings.slice(0, 100).map(([file, note]) => `<div><b>${esc(file)}</b>：${esc(note)}</div>`).join("") +
      (ii.scan_warnings.length > 100 ? `<div class="muted">只列前 100 条，完整信息在会话索引中</div>` : "") + `</details>`);
  }
  if (ii.missing_images) {
    out.push(`<span class="warn">${ii.missing_images.frames} 帧找不到部分相机的图片，例如 ${esc(ii.missing_images.examples.slice(0, 2)
      .map(([f, c]) => `${f}: ${c.join("/")}`).join("；"))}</span>`);
  }
  if (ii.unused_images) out.push(`${ii.unused_images.count} 张图片没有被任何 JSON 引用`);
  if (ii.image_copies) out.push(`图片会与 ${esc(ii.image_copies.map((c) => c.zip).join("、"))} 中的副本比对，损坏的文件自动改用副本`);
  const plan = s.plan || {};
  if (plan.views?.length) {
    out.push(`<span class="plan">自动可视化：${plan.views.map((v) => `<b>${esc(v.title)}</b>（${esc(v.detail)}）`).join("，")}</span>`);
  }
  for (const n of plan.notes || []) out.push(`<span class="muted">${esc(n)}</span>`);
  (ii.inferred_formats || []).forEach((f, i) => {
    const dl = f.adapter ? ` <a href="#" class="lnkAdapter" data-i="${i}">下载为适配器</a>` : "";
    out.push(`<details class="infer"><summary>JSON 格式自动识别${f.role === "calib" ? "（公共标定）" : ""}${dl}</summary>` +
      (f.notes || []).map((n) => `<div>${esc(n)}</div>`).join("") + `</details>`);
  });
  if (s.source) out.push(`<a href="#" id="lnkRescan">重新扫描</a>`);
  return out.join("<br>");
}

function onSession(s, keepView = false) {
  const prevIdx = S.idx, prevCam = S.cam;
  resetCorrection();
  S.sid = s.session_id; S.frames = s.frames; S.cats = s.categories || []; S.source = s.source || null; S.sessionInfo = s;
  fillInferredProfiles();
  history.replaceState(null, "", "?s=" + S.sid);
  S.batchName = s.name || "";
  document.title = s.name ? `${s.name} - SensorLens` : "SensorLens";
  loadBatches();
  document.body.classList.toggle("has-data", s.frames.length > 0);
  setBusy(false);
  const nSeq = new Set(s.frames.map((f) => f.sequence)).size;
  const nCam = new Set(s.frames.flatMap((f) => f.cameras)).size;
  $("#progress").textContent = `${s.frames.length} 帧` + (nSeq > 1 ? `，${nSeq} 个序列` : "") + (nCam ? `，${nCam} 个相机` : "") +
    (s.skipped.length ? `，跳过 ${s.skipped.length} 个 JSON` : "") + (s.index_info?.cached ? "（索引来自缓存）" : "");
  $("#dataInfo").innerHTML = sessionInfo(s);
  $("#sumData").textContent = s.frames.length ? `${s.frames.length} 帧` : "";
  $("#lnkRescan")?.addEventListener("click", (e) => { e.preventDefault(); rescan(); });
  document.querySelectorAll(".lnkAdapter").forEach((el) => el.addEventListener("click", (e) => {
    e.preventDefault(); e.stopPropagation();
    const f = s.index_info.inferred_formats[+el.dataset.i];
    const blob = new Blob([JSON.stringify({ name: "my_format", ...f.adapter }, null, 2)], { type: "application/json" });
    const u = URL.createObjectURL(blob), link = document.createElement("a");
    link.href = u; link.download = "my_format.json"; link.click(); setTimeout(() => URL.revokeObjectURL(u), 1000);
  }));
  const sel = $("#frame");
  const multiSeq = nSeq > 1;
  sel.innerHTML = s.frames.map((f, i) => `<option value="${i}">${i}: ${esc(f.frame_id)}${multiSeq && !String(f.frame_id).includes(f.sequence) ? " · " + esc(f.sequence) : ""}</option>`).join("");
  buildCats(null);
  if (s.skipped.length) {
    const rows = s.skipped.slice(0, 500);
    $("#panel").innerHTML = `<table><tr><th>跳过的文件${s.skipped.length > rows.length ? `（只列前 ${rows.length} 个，共 ${s.skipped.length}）` : ""}</th><th>原因</th></tr>${rows.map((k) =>
      `<tr><td>${esc(k.file)}</td><td class="warn">${esc(k.reason)}</td></tr>`).join("")}</table>`;
  } else $("#panel").innerHTML = "";
  S.plan = s.plan || { views: [], default: "cam" };
  const tabs = new Set((S.plan.views || []).map((v) => v.tab));
  for (const b of document.querySelectorAll("#tabs button[data-tab]")) b.hidden = b.dataset.tab !== "cam" && !tabs.has(b.dataset.tab);
  $("#secBev").classList.toggle("off", !tabs.has("bev"));
  $("#expGrid").closest("label").hidden = !tabs.has("grid");
  $("#expBev").closest("label").hidden = !tabs.has("bev");
  if (s.frames.length) {
    if (keepView && prevIdx < s.frames.length) { S.cam = prevCam; selectFrame(prevIdx); } else {
      S.bevEdited = false;
      selectFrame(0, true);
      showTab(S.plan.default && tabs.has(S.plan.default) ? S.plan.default : "cam");
    }
  } else { clearView(); status("没有可用的帧，请查看下方原因", "warn"); }
}
// ---------------- 帧 / 相机 ----------------
function selectFrame(i, fit = false) {
  if (i < 0 || i >= S.frames.length) return;
  resetCorrection();
  S.idx = i; $("#frame").value = i;
  $("#sumFrame").textContent = `${i + 1} / ${S.frames.length}`;
  const f = S.frames[i];
  const cs = $("#camera"), prev = S.cam;
  cs.innerHTML = "";
  for (const c of f.cameras) { const o = document.createElement("option"); o.value = c; o.textContent = c; cs.appendChild(o); }
  S.cam = f.cameras.includes(prev) ? prev : f.cameras[0] || null;
  if (S.cam) cs.value = S.cam;
  if (!S.bevEdited) $("#bevFrames").value = String(i);
  loadView(fit || S.cam !== prev);
  if (!$("#view3d").hidden) load3D(S.bevEdited ? undefined : String(i));
  if (!$("#viewBev").hidden) loadBev();
  refreshGrid();
}

function groupsParam() {
  if (!S.hidden.size) return "";
  return "&groups=" + encodeURIComponent(S.cats.map((c) => c.name).filter((n) => !S.hidden.has(n)).join(","));
}

function updateRenderLink() {
  if (!S.sid || !S.cam) return;
  const link = $("#lnkRender");
  link.classList.toggle("disabled", S.manualPreview);
  link.setAttribute("aria-disabled", String(S.manualPreview));
  if (S.manualPreview) {
    link.removeAttribute("href");
    link.title = "手动修正尚未保存；请先确认或恢复显示再下载";
    return;
  }
  link.title = "下载当前渲染图";
  const q = renderQuery();
  link.href = `/api/sessions/${S.sid}/frames/${S.idx}/render/${encodeURIComponent(S.cam)}?${q}${groupsParam()}`;
}
function clearCorrectionPreview() {
  S.manualPreview = false; S.manualDelta = null; S.manualMatrix = null; S.picking = false; S.correspondences = []; S.pnp = null;
  S.reqId++; S.ptReqId++; releasePoints(); updateRenderLink();
  canvas.style.cursor = ""; $("#corrInfo").textContent = ""; $("#btnSolvePnp").disabled = true;
  $("#btnPickCorr").textContent = "点选 3D 对应点"; setManualInputs(null);
}
function clearCorrespondences() {
  S.reqId++; S.ptReqId++;
  S.picking = false; S.correspondences = []; S.pnp = null;
  canvas.style.cursor = ""; $("#corrInfo").textContent = ""; $("#btnSolvePnp").disabled = true;
  $("#btnPickCorr").disabled = !S.frames[S.idx]?.lidars?.length || !S.ov;
  $("#btnPickCorr").textContent = "点选 3D 对应点";
}
function resetCorrection() { clearCorrectionPreview(); }
function syncCorrectionLidars() {
  const names = S.frames[S.idx]?.lidars || [], prev = $("#corrLidar").value;
  $("#corrLidar").innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  $("#corrLidar").value = names.includes(prev) ? prev : (names[0] || "");
  $("#corrLidar").closest(".row").hidden = !names.length;
  $("#btnPickCorr").disabled = !names.length || !S.ov;
}
function changeCamera(cam, fit = true) {
  if (!cam || !S.frames[S.idx]?.cameras.includes(cam)) return;
  S.cam = cam; $("#camera").value = cam; resetCorrection(); loadView(fit);
}

function clearView(msg) {
  S.ov = null; S.img = null; releasePoints();
  $("#lnkRender").removeAttribute("href");
  $("#legend").innerHTML = "";
  $("#empty").hidden = false;
  resizeCanvas(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (msg) status(msg, "warn");
}

async function loadView(fit) {
  const id = ++S.reqId;
  $("#btnDiagnose").disabled = false; // 帧/相机/同步变化使旧诊断失效，新视图必须可重新诊断
  if (!S.cam) { clearView("该帧没有相机"); return; }
  S.picking = false; canvas.style.cursor = ""; $("#btnPickCorr").textContent = "点选 3D 对应点";
  S.ptReqId++; releasePoints(); updateRenderLink();
  const base = `/api/sessions/${S.sid}/frames/${S.idx}`;
  const cam = encodeURIComponent(S.cam);
  const q = new URLSearchParams({ color_by: $("#colorBy").value, lidar: true, ann: true, sync: $("#sync").checked,
    include_points: false, ...pointSettings() });
  applyPreview(q);
  status("加载中…");
  try {
    const [ov, img] = await Promise.all([
      api(`${base}/overlay/${cam}?${q}`).then((r) => r.json()),
      new Promise((res, rej) => {
        const im = new Image();
        im.onload = () => res(im);
        im.onerror = () => api(`${base}/image/${cam}`).then(() => rej(new Error("图片无法解码")), rej);
        im.src = `${base}/image/${cam}`;
      }),
    ]);
    if (id !== S.reqId) return;
    S.ov = ov; S.img = img; S.ptReqId++; releasePoints();
    syncCorrectionLidars(); buildCats(ov.groups || []);
    $("#empty").hidden = true;
    // 相机页隐藏时画布尺寸为 0，此时适配会得到极小的缩放；推迟到切回相机页再适配
    if (fit || S.needsFit) { if ($("#viewCam").hidden) S.needsFit = true; else { S.needsFit = false; fitView(); } }
    draw();
    updateRenderLink();
    loadPointLayer();
    buildBins();
    const st = Object.entries(ov.stats || {}).map(([k, v]) => `${k}: ${v.in_view}/${v.total} 点在视野内`).join("，");
    const sizeWarn = (img.naturalWidth !== ov.width || img.naturalHeight !== ov.height)
      ? `；图片 ${img.naturalWidth}x${img.naturalHeight} 与内参 ${ov.width}x${ov.height} 不一致，已按比例缩放` : "";
    const n2 = ov.annotations.filter((a) => a.is2d).length;
    status((ov.calib ? `[${ov.calib.title}] ` : "") + `${S.frames[S.idx].frame_id} / ${S.cam}  ${st}  标注 ${ov.annotations.length} 个（2D ${n2}，3D ${ov.annotations.length - n2}）` +
           (ov.has_intrinsic ? "" : "  [无内参，仅 2D]") + sizeWarn, sizeWarn ? "warn" : "muted");
    const msgs = [];
    const c = ov.calib;
    if (c) msgs.push(`<div class="calib v-${CALIB_CLASS[c.status] || "unknown"}">【${esc(c.title)}】${esc(c.message)}</div>` + decisionButtons(c, S.cam));
    msgs.push(...ov.warnings.filter((w) => !c || w !== c.message).map((w) => `<div class="warn">${esc(w)}</div>`));
    msgs.push(...(ov.notes || []).map((n) => `<div class="muted">· ${esc(n)}</div>`));
    $("#panel").innerHTML = msgs.join("");
    bindDecisions($("#panel"), () => loadView(false));
  } catch (e) {
    if (id === S.reqId) {
      clearView(); status("加载失败: " + e.message, "err");
      $("#panel").innerHTML = `<div class="err">${esc(e.message)}</div>`;
    }
  }
}

const CALIB_CLASS = { verified: "ok", unverified: "uncertain", suspect: "suspect", unchecked: "unknown", confirmed: "ok" };

// ---------------- 人工确认 ----------------
function decisionButtons(c, cam, seq) {
  const d = c.decision, b = (act, txt, tip) => `<button class="mini" data-act="${act}" data-cam="${esc(cam)}" data-seq="${esc(seq ?? S.frames[S.idx].sequence)}" title="${esc(tip)}">${txt}</button>`;
  const out = [];
  if (c.status !== "confirmed" || c.preview) {
    out.push(b("confirm", c.preview ? "确认本次预览" : "投影正确，确认", "记住当前显示的投影（含自动修正）。同一套标定的其他批次自动沿用"));
    if (c.corrected || c.refined) out.push(b("keep_original", "不要自动修正", "原始外参才是对的。同一套标定的其他批次也按原外参显示"));
    if (c.status === "suspect" && !c.show_anyway) out.push(b("show_anyway", "仍然显示 3D", "只在本批次生效，不写入标定库"));
  }
  if (d) out.push(d.origin === "library" ? b("auto", "不沿用", "本批次不沿用其他批次的确认，重新自动判断")
                                          : b("clear", "撤销", "撤销你在本批次的决定"));
  return out.length ? `<div class="decide">${out.join("")}</div>` : "";
}
function currentPreviewBody() {
  if (!S.manualPreview) return {};
  if (S.manualMatrix) return { camera_matrix: S.manualMatrix };
  return S.manualDelta ? { manual_delta: S.manualDelta } : {};
}
function bindDecisions(root, after) {
  for (const btn of root.querySelectorAll(".decide button")) {
    btn.onclick = async () => {
      btn.disabled = true;
      const context = [S.sid, S.idx, S.cam], request = S.reqId;
      try {
        const isPreview = btn.dataset.act === "confirm" && S.manualPreview && (S.manualDelta || S.manualMatrix) &&
          btn.dataset.cam === S.cam && btn.dataset.seq === S.frames[S.idx].sequence;
        await jpost(`/api/sessions/${S.sid}/calib/${encodeURIComponent(btn.dataset.cam)}`, "POST",
                    { action: btn.dataset.act, sequence: btn.dataset.seq, sync: $("#sync").checked,
                      ...(isPreview ? currentPreviewBody() : {}) });
        if (request !== S.reqId || context.join("|") !== [S.sid, S.idx, S.cam].join("|")) return;
        if (isPreview) resetCorrection();
        status({ confirm: "已确认，以后同一套标定自动沿用", keep_original: "已记住：按原始外参显示", show_anyway: "本批次仍显示 3D 投影",
                 clear: "已撤销", auto: "本批次改为自动判断" }[btn.dataset.act] || "已保存", "ok");
        loadBatches();
        after();
      } catch (e) { status("保存失败: " + e.message, "err"); btn.disabled = false; }
    };
  }
}
async function showCalibAll() {
  status("正在判断整批相机，首次需要一些时间…");
  try {
    const seq = S.frames[S.idx].sequence;
    const r = await (await api(`/api/sessions/${S.sid}/calib?sequence=${encodeURIComponent(seq)}&sync=${$("#sync").checked}`)).json();
    const rows = r.cameras.map((c) => `<tr><td><a href="#" class="goCam" data-c="${esc(c.camera)}">${esc(c.camera)}</a></td>
      <td class="v-${CALIB_CLASS[c.status] || "unknown"}">${esc(c.title)}${c.conflict ? "（有分歧）" : ""}${c.overruled ? "（按整批）" : ""}</td>
      <td>${esc(c.message)}</td><td>${decisionButtons(c, c.camera, c.sequence)}</td></tr>`).join("");
    const cnt = {}; r.cameras.forEach((c) => { cnt[c.title] = (cnt[c.title] || 0) + 1; });
    $("#panel").innerHTML = `<p>序列 ${esc(seq || "(默认)")} 共 ${r.cameras.length} 台相机：${Object.entries(cnt).map(([k, v]) => `${esc(k)} ${v}`).join("，")}。
      点相机名查看投影，确认后会记住。</p><table class="calibtbl"><tr><th>相机</th><th>结论</th><th>说明</th><th>操作</th></tr>${rows}</table>`;
    for (const a of document.querySelectorAll("#panel .goCam")) a.onclick = (e) => { e.preventDefault(); changeCamera(a.dataset.c); showTab("cam"); };
    bindDecisions($("#panel"), showCalibAll);
    status("整批相机结论已更新");
  } catch (e) { status("获取失败: " + e.message, "err"); }
}

// ---------------- 投影诊断与手动修正 ----------------
function manualInputs() {
  return { delta_deg: ["#deltaX", "#deltaY", "#deltaZ"].map((s) => +$(s).value),
           delta_m: ["#deltaMX", "#deltaMY", "#deltaMZ"].map((s) => +$(s).value), frame: $("#manualFrame").value };
}
function setManualInputs(d) {
  for (const [i, s] of ["#deltaX", "#deltaY", "#deltaZ"].entries()) $(s).value = d?.delta_deg?.[i] ?? 0;
  for (const [i, s] of ["#deltaMX", "#deltaMY", "#deltaMZ"].entries()) $(s).value = d?.delta_m?.[i] ?? 0;
  $("#manualFrame").value = d?.frame || "camera";
}
function previewCorrection() {
  const d = manualInputs();
  if (!d.delta_deg.some((x) => x !== 0) && !d.delta_m.some((x) => x !== 0)) {
    clearCorrectionPreview(); loadView(false); status("修正量为零，已恢复", "warn"); return;
  }
  clearCorrespondences();
  S.manualDelta = d; S.manualMatrix = null; S.manualPreview = true;
  $("#corrInfo").textContent = `预览：旋转 ${d.delta_deg.join(", ")}°，平移 ${d.delta_m.join(", ")} m（${d.frame}）。尚未保存。`;
  S.ptReqId++; releasePoints(); loadView(false);
}
$("#btnPreview").onclick = previewCorrection;
$("#btnResetPreview").onclick = () => { setManualInputs(null); clearCorrectionPreview(); loadView(false); };
$("#btnPickCorr").onclick = async () => {
  if (!S.ov) return;
  if (!S.picking && S.manualPreview) {
    clearCorrectionPreview();
    status("正在恢复基准投影…", "info");
    await loadView(false);
    if (!S.ov) return;
    status("已恢复基准投影；请在基准投影上选取 PnP 对应点", "info");
  }
  S.picking = !S.picking; canvas.style.cursor = S.picking ? "crosshair" : "";
  $("#btnPickCorr").textContent = S.picking ? "停止选点" : "点选 3D 对应点";
  status(S.picking ? "在图像上点击与 3D 点对应的位置（至少 6 组）" : "已停止选点", S.picking ? "info" : "muted");
};
$("#btnSolvePnp").onclick = async () => {
  const btn = $("#btnSolvePnp"), context = [S.sid, S.idx, S.cam], request = S.reqId;
  const correspondences = S.correspondences.slice();
  btn.disabled = true;
  try {
    const r = await (await jpost(`/api/sessions/${S.sid}/frames/${S.idx}/correction/pnp`, "POST",
      { camera: S.cam, correspondences, sync: $("#sync").checked })).json();
    if (request !== S.reqId || context.join("|") !== [S.sid, S.idx, S.cam].join("|")) return;
    S.pnp = r; S.picking = false; canvas.style.cursor = ""; $("#btnPickCorr").textContent = "点选 3D 对应点";
    const total = Number.isInteger(r.total) ? r.total : correspondences.length;
    const inliers = Number.isInteger(r.inlier_count) ? r.inlier_count : 0;
    const rms = r.rms_px == null || !Number.isFinite(r.rms_px) ? "无有效残差" : `${Number(r.rms_px).toFixed(2)} px`;
    $("#corrInfo").textContent = `PnP：${inliers}/${total} 个内点，RMS ${rms}。${r.message || ""}`;
    if (r.delta) {
      S.manualDelta = r.delta; S.manualMatrix = null; S.manualPreview = true; setManualInputs(r.delta);
      $("#corrInfo").textContent += " 已加载为预览，尚未保存。";
    } else if (r.preview_type === "matrix" && r.converged && r.inlier_count >= 6 && r.T_parent_camera) {
      S.manualMatrix = r.T_parent_camera; S.manualDelta = null; S.manualPreview = true;
      setManualInputs(null);
      $("#corrInfo").textContent += " 修正超出增量范围或无法用欧拉角精确表示，已加载为绝对相机矩阵预览，尚未保存。";
    } else {
      btn.disabled = true;
      status("PnP 未产生可应用的修正；请检查对应点、残差和相机父系", "warn");
      return;
    }
    S.ptReqId++; releasePoints(); loadView(false);
    status("PnP 已求出修正；检查残差后可确认", "ok");
  } catch (e) {
    if (request === S.reqId) {
      status("PnP 失败: " + e.message, "err"); btn.disabled = S.correspondences.length < 6;
    }
  }
};
$("#btnDiagnose").onclick = async () => {
  const btn = $("#btnDiagnose"), context = [S.sid, S.idx, S.cam], request = S.reqId;
  btn.disabled = true; status("诊断中…");
  try {
    const q = new URLSearchParams({ sync: $("#sync").checked });
    applyPreview(q);
    const r = await (await api(`/api/sessions/${S.sid}/frames/${S.idx}/diagnosis/${encodeURIComponent(S.cam)}?${q}`)).json();
    if (request !== S.reqId || context.join("|") !== [S.sid, S.idx, S.cam].join("|")) return;
    const st = { ok: "通过", missing: "缺失", warn: "注意", suspect: "疑似有误", uncertain: "证据不足", unknown: "无法检查" };
    const checks = r.checks.map((c) => `<tr><td>${esc(c.name)}</td><td class="v-${c.status === "ok" ? "ok" : c.status === "suspect" ? "suspect" : "unknown"}">${esc(st[c.status] || c.status)}</td><td>${esc(c.detail)}</td></tr>`).join("");
    const imageCheck = r.checks.find((c) => c.name === "图像证据");
    const hyps = (imageCheck?.evidence?.hypotheses || []).map((h) => `<tr><td>${h.changes.length ? esc(h.changes.join("；")) : "当前约定"}</td><td>${h.score}</td><td>${h.match}</td><td>${h.prior}</td><td>${h.in_view}</td></tr>`).join("");
    const causes = r.likely_causes.map((x) => `<li><b>${esc(x.summary)}</b><br><span class="muted">${esc(x.test)}</span></li>`).join("");
    const tests = r.ordered_tests.map((x, i) => `<li><b>${i + 1}. ${esc(x.title)}</b><br><span class="muted">${esc(x.action)}</span></li>`).join("");
    $("#panel").innerHTML = `<div class="diagnosis"><h3>投影诊断 · ${esc(r.frame_id)} / ${esc(r.camera)}</h3>
      <p class="v-${r.summary.status === "suspect" ? "suspect" : "unknown"}">当前：${esc(r.summary.current?.score ?? "无图像证据")}；最佳假设：${esc(r.summary.best?.score ?? "无")}</p>
      <table><tr><th>检查</th><th>结果</th><th>证据</th></tr>${checks}</table>
      ${hyps ? `<h3>可复核的候选约定</h3><table><tr><th>改动</th><th>总分</th><th>图像匹配</th><th>先验</th><th>视野内点数</th></tr>${hyps}</table>` : ""}
      <div class="diag-cols"><div><h3>可能原因</h3><ul>${causes || "<li>暂无明确反证</li>"}</ul></div><div><h3>建议检查顺序</h3><ol>${tests}</ol></div></div>
      <p class="hint">${r.limitations.map(esc).join("；")}</p></div>`;
    status("诊断完成，未修改任何参数");
  } catch (e) {
    if (request === S.reqId) status("诊断失败: " + e.message, "err");
  }
  if (request === S.reqId) btn.disabled = false;
};

// ---------------- 批次目录 ----------------
const KIND_TXT = { upload: "上传", local: "本机目录", archive: "压缩包", sample: "示例" };
async function loadBatches() {
  try {
    const r = await (await api("/api/batches")).json();
    S.batches = r.batches;
    $("#sumBatches").textContent = r.batches.length ? `${r.batches.length} 批` : "";
    renderBatches();
  } catch (_) { $("#batchList").textContent = ""; }
}
function renderBatches() {
  const q = ($("#batchFilter").value || "").trim().toLowerCase();
  const list = (S.batches || []).filter((b) => !q || b.name.toLowerCase().includes(q));
  if (!list.length) { $("#batchList").innerHTML = `<span class="muted">${q ? "没有匹配的批次" : "还没有批次。上传或打开数据后会出现在这里"}</span>`; return; }
  $("#batchList").innerHTML = list.map((b) => `<div class="batch${b.id === S.sid ? " cur" : ""}${b.available ? "" : " gone"}" data-id="${b.id}">
    <div class="bname" title="${esc(b.location)}">${esc(b.name)}</div>
    <div class="bmeta">${esc(KIND_TXT[b.kind] || b.kind)} · ${b.stats.frames ?? "?"} 帧${b.stats.cameras ? " · " + b.stats.cameras.length + " 相机" : ""}${b.decisions ? " · 已确认 " + b.decisions : ""}${b.available ? "" : " · <b class='err'>数据位置不存在</b>"}</div>
    <div class="bact">${b.id === S.sid ? "<span class='muted'>当前</span>" : `<a href="#" data-a="open">打开</a>`}<a href="#" data-a="rename">改名</a>${b.copied ? "" : `<a href="#" data-a="move">位置</a>`}<a href="#" data-a="reveal">文件夹</a><a href="#" data-a="del">删除</a></div></div>`).join("");
  for (const el of document.querySelectorAll("#batchList .batch")) {
    const b = S.batches.find((x) => x.id === el.dataset.id);
    for (const a of el.querySelectorAll("a[data-a]")) a.onclick = (e) => { e.preventDefault(); batchAction(b, a.dataset.a); };
  }
}
const jpost = (url, method, body) => api(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
async function batchAction(b, act) {
  try {
    if (act === "open") {
      status(`打开批次 ${b.name}…`);
      onSession(await (await api(`/api/sessions/${b.id}`)).json());
    } else if (act === "rename") {
      const name = prompt("批次名称", b.name);
      if (!name || name === b.name) return;
      await jpost(`/api/batches/${b.id}`, "PATCH", { name });
      if (b.id === S.sid) { S.batchName = name; document.title = `${name} - SensorLens`; }
    } else if (act === "move") {
      const loc = prompt("数据被移动后，在这里填新的完整路径", b.location);
      if (!loc || loc === b.location) return;
      await jpost(`/api/batches/${b.id}`, "PATCH", { location: loc });
    } else if (act === "reveal") {
      await jpost(`/api/batches/${b.id}/reveal`, "POST");
    } else if (act === "del") {
      const what = b.copied ? "会删除软件里保存的这批数据副本和确认记录" : "只删除批次记录和确认记录，不会动你本机的原始数据";
      if (!confirm(`删除批次「${b.name}」？${what}。`)) return;
      await api(`/api/sessions/${b.id}`, { method: "DELETE" });
      if (b.id === S.sid) { history.replaceState(null, "", "/"); location.reload(); return; }
    }
    loadBatches();
  } catch (e) { status("操作失败: " + e.message, "err"); }
}
$("#batchFilter").oninput = renderBatches;
$("#btnCalibAll").onclick = showCalibAll;
function buildBins(style = S.ov?.point_style) {
  const p = S.ov?.points;
  if (!p) { $("#legend").innerHTML = ""; return; }
  const unit = { depth: "m", intensity: "", height: "m" }[p.color_by];
  const f = p.filters || {}, title = { depth: "深度", intensity: "强度", height: "高度(自车系)" }[p.color_by];
  const ramp = style?.ramp || [];
  const bits = [["总数", f.total], ["视野内", f.in_view], ["远裁", f.far], ["近裁", f.near], ["自车", f.ego], ["抽样", f.sampled]];
  const detail = f.nonfinite || f.behind || f.outside
    ? `<div class="legend-stats">${[["无效", f.nonfinite], ["相机后", f.behind], ["视野外", f.outside]].filter(([, n]) => n).map(([k, n]) => `${k} ${n}`).join(" · ")}</div>` : "";
  $("#legend").innerHTML = `<div class="legend-title">${esc(title)} <span>${p.vmin.toFixed(1)}${unit} — ${p.vmax.toFixed(1)}${unit}</span></div>` +
    (ramp.length ? `<div class="legend-ramp" style="background:linear-gradient(90deg,${ramp.join(",")})"></div>` : "") +
    `<div class="legend-stats">${bits.filter(([, n]) => n !== undefined).map(([k, n]) => `<span>${k} ${n}</span>`).join(" · ")}</div>${detail}`;
}

// ---------------- 类别筛选 ----------------
function buildCats(groups) {
  const box = $("#cats");
  // 还没拿到叠加数据时先按会话里的类别配置列出来，不必等第一帧加载完
  if (groups === null) groups = S.cats;
  if (!groups.length) { box.innerHTML = '<span class="muted">本帧没有标注</span>'; return; }
  box.innerHTML = groups.map((g) => `<label class="cat" title="${esc(g.name)}">
      <input type="checkbox" data-g="${esc(g.name)}" ${S.hidden.has(g.name) ? "" : "checked"}>
      <i style="background:${esc(g.color)}"></i>${esc(g.title)}
      <span class="muted">${g["3d"] ? "3D " + g["3d"] : ""}${g["3d"] && g["2d"] ? " · " : ""}${g["2d"] ? "2D " + g["2d"] : ""}</span></label>`).join("");
  for (const cb of box.querySelectorAll("input")) {
    cb.onchange = () => {
      if (cb.checked) S.hidden.delete(cb.dataset.g); else S.hidden.add(cb.dataset.g);
      updateRenderLink(); draw(); if (S.scene) build3DLines(); refreshGrid();
    };
  }
}
function visible(a) {
  if (S.hidden.has(a.group)) return false;
  return a.is2d ? $("#show2d").checked : $("#show3d").checked;
}

// ---------------- 绘制 ----------------
function resizeCanvas() {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(r.width * dpr));
  canvas.height = Math.max(1, Math.round(r.height * dpr));
}
function fitView() {
  if (!S.img) return;
  resizeCanvas();
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width / dpr, h = canvas.height / dpr;
  S.zoom = Math.min(w / S.img.naturalWidth, h / S.img.naturalHeight);
  S.panX = (w - S.img.naturalWidth * S.zoom) / 2;
  S.panY = (h - S.img.naturalHeight * S.zoom) / 2;
}
function draw() {
  if (!S.img || !S.ov) return;
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#0e0e0e"; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(dpr * S.zoom, 0, 0, dpr * S.zoom, dpr * S.panX, dpr * S.panY);
  ctx.drawImage(S.img, 0, 0);
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, S.img.naturalWidth, S.img.naturalHeight); ctx.clip();
  const sx = S.img.naturalWidth / S.ov.width, sy = S.img.naturalHeight / S.ov.height;
  const p = S.ov.points;
  if (p && $("#showPts").checked && S.pointLayer) {
    // 点云层与标注/拾取使用同一图像缩放；元数据分辨率不同于实际图片时也必须对齐。
    // 服务端按 16 Mi 像素/8192 边长预算返回等比缩小的图层，drawImage 会映射回实际图像范围。
    const layerWidth = S.pointLayer.naturalWidth || S.pointLayer.width;
    const layerHeight = S.pointLayer.naturalHeight || S.pointLayer.height;
    ctx.drawImage(S.pointLayer, 0, 0, layerWidth, layerHeight, 0, 0, S.img.naturalWidth, S.img.naturalHeight);
  }
  if ($("#showAnn").checked) {
    const fs = 12 / S.zoom;
    ctx.font = `${fs}px "Cascadia Mono", Consolas, "Microsoft YaHei", monospace`;
    ctx.textBaseline = "bottom";
    const labels = [];
    const ids3d = new Set(S.ov.annotations.filter((x) => !x.is2d && x.id && visible(x)).map((x) => x.id));
    for (const a of S.ov.annotations) {
      if (!visible(a)) continue;
      const hot = a === S.hover;
      ctx.lineWidth = (hot ? 4 : 2) / S.zoom;
      ctx.strokeStyle = a.color; ctx.fillStyle = a.color;
      let anchor = null;
      for (const line of a.lines || []) {
        ctx.beginPath();
        line.forEach(([x, y], k) => (k ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
        ctx.stroke();
        for (const q of line) {
          if (q[0] < 0 || q[1] < 0 || q[0] > S.ov.width || q[1] > S.ov.height) continue;
          // 框标签放在顶部；折线标签放在离车最近（图像最下方）的一端，避免远处挤成一堆
          const isLine = a.kind === "polyline" || a.kind === "polyline2d";
          if (!anchor || (isLine ? q[1] > anchor[1] : q[1] < anchor[1])) anchor = q;
        }
      }
      for (const [x, y] of a.points || []) {
        ctx.beginPath(); ctx.arc(x * sx, y * sy, 4 / S.zoom, 0, 2 * Math.PI); ctx.stroke();
        anchor = anchor || [x, y];
      }
      if (anchor && $("#showLabel").checked && a.label && !(a.is2d && a.id && ids3d.has(a.id))) {
        labels.push({ x: anchor[0] * sx, y: anchor[1] * sy, text: a.label, color: a.color, hot });
      }
    }
    // 标签画在最上层：带底色的小标签，按 y 排序后对重叠的往上挪
    const pad = 3 / S.zoom, h = fs + 2 * pad, placed = [];
    labels.sort((p, q) => p.y - q.y);
    for (const L of labels) {
      const w = ctx.measureText(L.text).width + 2 * pad;
      let x = L.x, y = L.y - h - 2 / S.zoom;
      for (let k = 0; k < 6; k++) {
        const hit = placed.find((p) => x < p.x + p.w && x + w > p.x && y < p.y + p.h && y + h > p.y);
        if (!hit) break;
        y = hit.y - h - 1 / S.zoom;
      }
      placed.push({ x, y, w, h });
      ctx.globalAlpha = L.hot ? 1 : 0.88;
      ctx.fillStyle = L.color;
      ctx.beginPath();
      ctx.rect(x, y, w, h);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#111";
      ctx.fillText(L.text, x + pad, y + h - pad + 1 / S.zoom);
    }
  }
  ctx.restore();
}

function segDist2(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, l = dx * dx + dy * dy;
  const t = l ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l)) : 0;
  return (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2;
}
function pickAnnotation(u, v, tol) {
  let best = null, bd = tol * tol;
  for (const a of S.ov.annotations) {
    if (!visible(a)) continue;
    for (const line of a.lines || []) {
      for (let k = 1; k < line.length; k++) {
        const d = segDist2(u, v, line[k - 1][0], line[k - 1][1], line[k][0], line[k][1]);
        if (d < bd) { bd = d; best = a; }
      }
    }
    for (const [x, y] of a.points || []) {
      const d = (x - u) ** 2 + (y - v) ** 2;
      if (d < bd) { bd = d; best = a; }
    }
  }
  return best;
}
function describe(a) {
  const attrs = Object.entries(a.attrs || {}).map(([k, v]) => `${esc(k)}: ${esc(v)}`).join("<br>");
  return `<b style="color:${esc(a.color)}">${esc(a.label || "(无标签)")}</b> <span class="muted">${esc(catTitle(a.group))} · ${esc(a.kind)}</span>` +
    (a.id ? `<br>id: ${esc(a.id)}` : "") + (attrs ? `<br>${attrs}` : "");
}

// ---------------- 交互 ----------------
let drag = null;
canvas.addEventListener("mousedown", (e) => { drag = { x: e.clientX, y: e.clientY, px: S.panX, py: S.panY }; canvas.classList.add("drag"); });
window.addEventListener("mouseup", () => { drag = null; canvas.classList.remove("drag"); });
canvas.addEventListener("mousemove", (e) => {
  if (drag) { S.panX = drag.px + e.clientX - drag.x; S.panY = drag.py + e.clientY - drag.y; draw(); }
  if (!S.ov || !S.img) return;
  const r = canvas.getBoundingClientRect();
  const k = S.ov.width / S.img.naturalWidth;
  const u = (e.clientX - r.left - S.panX) / S.zoom * k;
  const v = (e.clientY - r.top - S.panY) / S.zoom * (S.ov.height / S.img.naturalHeight);
  let txt = `u=${u.toFixed(1)} v=${v.toFixed(1)}  缩放 ${(S.zoom * 100).toFixed(0)}%`;
  const p = S.ov.points;
  if (p?.has_points && $("#showPts").checked) txt += "  点云图层已启用";
  $("#hud").textContent = txt;
  const hit = !drag && $("#showAnn").checked ? pickAnnotation(u, v, 6 / S.zoom * k) : null;
  const tip = $("#tip");
  if (hit) {
    tip.innerHTML = describe(hit); tip.hidden = false;
    tip.style.left = `${e.clientX - r.left + 14}px`; tip.style.top = `${e.clientY - r.top + 14}px`;
  } else tip.hidden = true;
  if (hit !== S.hover) { S.hover = hit; draw(); }
});
canvas.addEventListener("mouseleave", () => { $("#tip").hidden = true; if (S.hover) { S.hover = null; draw(); } });
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const k = Math.exp(-e.deltaY * 0.0015);
  S.panX = mx - (mx - S.panX) * k; S.panY = my - (my - S.panY) * k; S.zoom *= k;
  draw();
}, { passive: false });
canvas.addEventListener("dblclick", () => { fitView(); draw(); });
canvas.addEventListener("click", async (e) => {
  if (!S.picking) return;
  const r = canvas.getBoundingClientRect(), kx = S.ov.width / S.img.naturalWidth, ky = S.ov.height / S.img.naturalHeight;
  const pixel = [(e.clientX - r.left - S.panX) / S.zoom * kx, (e.clientY - r.top - S.panY) / S.zoom * ky];
  const lidar = $("#corrLidar").value;
  if (!lidar) return;
  const context = [S.sid, S.idx, S.cam], request = S.reqId, btn = $("#btnPickCorr"); btn.disabled = true;
  try {
    const q = new URLSearchParams({ lidar, pixel: pixel.join(","), radius_px: 10, sync: $("#sync").checked });
    const p = await (await api(`/api/sessions/${S.sid}/frames/${S.idx}/correction/pick/${encodeURIComponent(S.cam)}?${q}`)).json();
    if (request !== S.reqId || !S.picking || context.join("|") !== [S.sid, S.idx, S.cam].join("|")) return;
    S.correspondences.push(p); S.pnp = null; $("#btnSolvePnp").disabled = S.correspondences.length < 6;
    $("#corrInfo").textContent = `已选 ${S.correspondences.length} 组对应点（至少 6 组）。最近点距点击 ${p.distance_px} px。`;
    status(`已添加对应点 ${S.correspondences.length}`, "ok");
  } catch (err) { if (request === S.reqId) status("选点失败: " + err.message, "err"); }
  if (request === S.reqId) btn.disabled = false;
});
window.addEventListener("resize", () => { resizeCanvas(); draw(); if (S.v3d && !$("#view3d").hidden) { S.v3d.resize(); draw3DLabels(); } });
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.key === "ArrowLeft") selectFrame(S.idx - 1);
  if (e.key === "ArrowRight") selectFrame(S.idx + 1);
});

$("#btnUpload").onclick = upload;
$("#btnAppend").onclick = appendFiles;
$("#frame").onchange = (e) => selectFrame(+e.target.value);
$("#prev").onclick = () => selectFrame(S.idx - 1);
$("#next").onclick = () => selectFrame(S.idx + 1);
$("#camera").onchange = (e) => changeCamera(e.target.value);
$("#colorBy").onchange = () => { S.ptReqId++; releasePoints(); loadView(false); refreshGrid(); };
$("#sync").onchange = async () => {
  clearCorrespondences();
  S.ptReqId++; releasePoints(); await loadView(false); refreshGrid();
  status("时间同步模型已变化，对应点已清空，请重新选点", "warn");
};
for (const id of ["#showPts", "#showAnn", "#show2d", "#show3d"]) $(id).onchange = () => {
  updateRenderLink(); if (id === "#showPts") loadPointLayer(); else draw();
  if (S.scene) build3DLines(); refreshGrid();
};
for (const id of ["#showLabel"]) {
  $(id).oninput = () => { updateRenderLink(); draw(); };
  $(id).addEventListener("change", refreshGrid);
}
for (const id of ["#ptSize", "#ptAlpha", "#ptDensity", "#ptTone", "#ptCmap", "#depthScale"]) {
  $(id).oninput = () => { updateRenderLink(); schedulePoints(); };
  $(id).addEventListener("change", refreshGrid);
}
for (const id of ["#minDepth", "#maxDepth", "#egoFilter", "#zbuffer"]) $(id).onchange = () => {
  S.ptReqId++; releasePoints(); loadView(false);
};

$("#btnPointReset").onclick = () => {
  const defaults = { ptSize: 0, ptAlpha: 68, ptDensity: 30, ptTone: "soft", ptCmap: "turbo", depthScale: "sqrt",
                     minDepth: 0.8, maxDepth: 120, egoFilter: true, zbuffer: true };
  for (const [id, value] of Object.entries(defaults)) {
    const el = $("#" + id);
    if (el.type === "checkbox") el.checked = value; else el.value = String(value);
  }
  for (const r of document.querySelectorAll('input[type="range"]')) paintRange(r);
  S.ptReqId++; releasePoints(); loadView(false); updateRenderLink();
};
function refreshGrid() { if (!$("#viewGrid").hidden) loadGrid(); }
function showTab(name) {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  $("#viewCam").hidden = name !== "cam";
  $("#viewBev").hidden = name !== "bev";
  $("#view3d").hidden = name !== "3d";
  $("#viewGrid").hidden = name !== "grid";
  if (name === "grid") loadGrid();
  if (name === "bev") loadBev();
  if (name === "cam") { if (S.needsFit) { S.needsFit = false; fitView(); } else resizeCanvas(); draw(); if (S.ov) status(`${S.frames[S.idx].frame_id} / ${S.cam}`); }
  if (name === "3d") {
    if (!S.scene || S.scene.key !== sceneKey()) load3D();
    else { S.v3d.resize(); draw3DLabels(); }
  }
}
for (const b of document.querySelectorAll("#tabs button")) b.onclick = () => showTab(b.dataset.tab);

// ---------------- 环视：当前帧所有相机 ----------------
const CAM_ORDER = ["FRONT_LEFT", "FRONT", "FRONT_RIGHT", "LEFT", "RIGHT", "BACK_LEFT", "BACK", "BACK_RIGHT"];
function camRank(c) {
  const k = c.toUpperCase().replace(/^CAM(ERA)?[_-]?/, "").replace(/-/g, "_");
  const i = CAM_ORDER.indexOf(k);
  return i < 0 ? CAM_ORDER.length : i;
}
function loadGrid() {
  if (!S.sid || !S.frames.length) return;
  const f = S.frames[S.idx];
  const cams = [...f.cameras].sort((a, b) => camRank(a) - camRank(b));
  const cols = cams.length <= 1 ? 1 : cams.length <= 4 ? 2 : 3;
  const box = $("#grid");
  box.style.setProperty("--cols", cols);
  const w = Math.min(1600, Math.ceil(($("#viewGrid").clientWidth || 1200) / cols * (window.devicePixelRatio || 1)));
  const q = renderQuery();
  q.set("max_w", String(Math.max(64, w)));
  const key = `${S.sid}|${S.idx}|${q}${groupsParam()}`;
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.innerHTML = cams.length ? "" : '<p class="muted">该帧没有相机</p>';
  for (const c of cams) {
    const cq = new URLSearchParams(q);
    // 相机局部修正不能套到同一帧的其他相机上；当前相机保留预览，其余使用已确认/基准投影。
    if (c !== S.cam) { cq.delete("manual_delta"); cq.delete("camera_matrix"); }
    const fig = document.createElement("figure");
    fig.title = `${c}：点击放大查看`;
    const img = new Image();
    img.alt = c;
    api(`/api/sessions/${S.sid}/frames/${S.idx}/render/${encodeURIComponent(c)}?${cq}${groupsParam()}`)
      .then((r) => r.blob()).then((b) => { if (box.dataset.key === key) img.src = URL.createObjectURL(b); })
      .catch((e) => { if (box.dataset.key === key) fig.innerHTML = `<figcaption>${esc(c)}</figcaption><div class="err">无法显示：${esc(e.message)}</div>`; });
    img.onload = () => URL.revokeObjectURL(img.src);
    fig.append(img);
    fig.insertAdjacentHTML("beforeend", `<figcaption>${esc(c)}</figcaption>`);
    fig.onclick = () => { changeCamera(c); showTab("cam"); };
    box.append(fig);
  }
  status(`${f.frame_id}：${cams.length} 个相机`);
}
// ---------------- 外参检查 ----------------
const VERDICT = { ok: "正常", suspect: "疑似有误", uncertain: "无法确认", unknown: "无法检查", error: "出错" };
const METHOD = { intensity_mi: "图像灰度与点云强度的互信息", depth_edges: "点云深度跳变与图像边缘的对齐度",
                 box_iou: "3D 框投影与同目标 2D 框的 IoU", annotation_edges: "3D 标注投影线与图像边缘的重合度（置信度较低）" };
$("#btnCheck").onclick = async () => {
  const btn = $("#btnCheck"); btn.disabled = true; status("外参检查中…");
  try {
    const r = await (await api(`/api/sessions/${S.sid}/frames/${S.idx}/calibcheck/${encodeURIComponent(S.cam)}?sync=${$("#sync").checked}`)).json();
    const rows = (r.hypotheses || []).slice(0, 8).map((h) => `<tr><td>${h.changes.length ? esc(h.changes.join("；")) : "<b>当前约定</b>"}</td>
      <td>${h.score}</td><td>${h.match}</td><td>${h.prior}</td><td>${h.in_view}</td><td class="warn">${esc(h.notes)}</td></tr>`).join("");
    $("#panel").innerHTML = `<p class="v-${r.verdict}">【${VERDICT[r.verdict]}】${esc(r.message)}</p>` + (r.method ?
      `<p class="muted">方法：${esc(METHOD[r.method] || r.method)} × 物理先验。列出得分前 8 的约定组合。</p>
      <table><tr><th>相对当前约定的改动</th><th>总分</th><th>图像匹配</th><th>先验</th><th>视野内数量</th><th>备注</th></tr>${rows}</table>` : "");
    status("外参检查完成");
  } catch (e) { status("外参检查失败: " + e.message, "err"); }
  btn.disabled = false;
};
$("#btnBatch").onclick = async () => {
  const btn = $("#btnBatch"); btn.disabled = true; status("批量检查中，帧数多时需要一些时间…");
  try {
    const r = await (await api(`/api/sessions/${S.sid}/batch_check?max_frames=${+$("#batchN").value || 50}`, { method: "POST" })).json();
    const sum = Object.entries(r.counts).map(([k, v]) => `<span class="v-${k}">${VERDICT[k] || k} ${v}</span>`).join("，");
    const rows = r.rows.map((x) => `<tr class="clickable" data-i="${x.index}" data-c="${esc(x.camera)}"><td>${x.index}</td><td>${esc(x.frame_id)}</td>
      <td>${esc(x.camera)}</td><td class="v-${x.verdict}">${VERDICT[x.verdict] || x.verdict}</td><td>${x.score ?? ""}</td><td>${esc(x.message)}</td></tr>`).join("");
    $("#panel").innerHTML = `<p>共 ${r.total} 项：${sum}。点击行跳转。</p>
      <table><tr><th>#</th><th>帧</th><th>相机</th><th>结论</th><th>得分</th><th>说明</th></tr>${rows}</table>`;
    for (const tr of document.querySelectorAll("#panel tr.clickable")) {
      tr.onclick = () => { S.cam = tr.dataset.c; $("#camera").value = tr.dataset.c; showTab("cam"); selectFrame(+tr.dataset.i); };
    }
    status("批量检查完成");
  } catch (e) { status("批量检查失败: " + e.message, "err"); }
  btn.disabled = false;
};

// ---------------- BEV ----------------
function bevQuery() {
  const q = new URLSearchParams({ frames: $("#bevFrames").value || "0", target: $("#bevTarget").value,
    range_m: $("#bevRange").value, voxel: $("#bevVoxel").value, sync: $("#sync").checked });
  return q.toString() + groupsParam();
}
async function loadBev(force = false) {
  if (!S.sid) return;
  const q = bevQuery();
  if (!force && S.bevKey === q) return;
  S.bevKey = q;
  const id = S.bevId = (S.bevId || 0) + 1;
  const btn = $("#btnBev"); btn.disabled = true; status("生成 BEV…");
  try {
    const r = await api(`/api/sessions/${S.sid}/bev?${q}`);
    const blob = await r.blob();
    if (id !== S.bevId) return;
    const url = URL.createObjectURL(blob);
    const old = $("#bevImg").src; $("#bevImg").src = url; if (old.startsWith("blob:")) URL.revokeObjectURL(old);
    const n = +r.headers.get("X-Point-Count");
    $("#bevInfo").textContent = (n ? `${n} 个点。` : "没有点云，只画 3D 标注。") + "上方为车头方向（x+），左侧为 y+，圆圈间隔 10 m，白色方块为各帧自车位置。";
    status("BEV 完成");
  } catch (e) { if (id === S.bevId) { S.bevKey = null; status("BEV 失败: " + e.message, "err"); } }
  if (id === S.bevId) btn.disabled = false;
}
$("#btnBev").onclick = () => { showTab("bev"); loadBev(true); };
$("#bevFrames").addEventListener("input", () => { S.bevEdited = true; });
$("#lnkPly").onclick = (e) => { e.preventDefault(); location.href = `/api/sessions/${S.sid}/stitch.ply?${bevQuery()}`; };

// ---------------- 3D 视图 ----------------
const BOX_EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
function sceneKey(frames) {
  return [frames ?? ($("#bevFrames").value || "0"), $("#bevTarget").value, $("#sync").checked, $("#bevVoxel").value].join("|");
}
async function load3D(frames) {
  if (!S.sid) return;
  if (frames !== undefined) $("#bevFrames").value = frames;
  if (!S.v3d) {
    try { S.v3d = new View3D($("#gl")); } catch (e) { status("3D 视图不可用: " + e.message, "err"); return; }
    S.v3d.onchange = draw3DLabels;
  }
  S.v3d.resize();
  const key = sceneKey();
  const id = S.load3dId = (S.load3dId || 0) + 1;
  const q = new URLSearchParams({ frames: $("#bevFrames").value || "0", target: $("#bevTarget").value, sync: $("#sync").checked });
  const qc = new URLSearchParams({ frames: q.get("frames"), target: q.get("target"), sync: $("#sync").checked,
                                   voxel: $("#bevVoxel").value, max_points: 800000 });
  status("加载 3D 场景…");
  try {
    const [scene, cloud] = await Promise.all([
      api(`/api/sessions/${S.sid}/scene?${q}`).then((r) => r.json()),
      api(`/api/sessions/${S.sid}/cloud.bin?${qc}`).then(async (r) => ({ buf: await r.arrayBuffer(), notes: r.headers.get("X-Notes") }))
        .catch((e) => ({ buf: new ArrayBuffer(0), notes: null, err: e.message })),
    ]);
    if (id !== S.load3dId) return;
    scene.key = key;
    S.scene = scene;
    const pts = new Float32Array(cloud.buf);
    S.v3d.setPoints(pts);
    S.v3d.setMode($("#color3d").value === "intensity" ? 1 : 0);
    build3DLines();
    const o = scene.origins;
    const c = o.reduce((s, p) => [s[0] + p[0] / o.length, s[1] + p[1] / o.length, s[2] + p[2] / o.length], [0, 0, 0]);
    const span = Math.max(30, ...o.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1]) * 2));
    S.v3d.cam.yaw = Math.PI;  // 从车后上方看
    S.v3d.frame(c, span);
    draw3DLabels();
    let notes = [];
    try { notes = cloud.notes ? JSON.parse(decodeURIComponent(cloud.notes)) : []; } catch (_) { /* 忽略 */ }
    $("#info3d").textContent = `${pts.length / 4} 个点，${scene.annotations.length} 个 3D 标注，帧 ${scene.frames.length} 个` +
      (scene.has_lidar ? "" : "（无点云，只显示标注）") + (cloud.err ? "  ·  点云加载失败: " + cloud.err : "") +
      (notes.length ? "  ·  " + notes.join("；") : "");
    status("3D 场景已加载。左键旋转，右键或 Shift+左键平移，滚轮缩放");
  } catch (e) { if (id === S.load3dId) status("3D 加载失败: " + e.message, "err"); }
}
function build3DLines() {
  if (!S.scene || !S.v3d) return;
  const segs = [];
  const show = $("#showAnn").checked && $("#show3d").checked;
  for (const a of S.scene.annotations) {
    if (!show || S.hidden.has(a.group)) continue;
    const P = a.points;
    if (a.kind === "box3d") {
      for (const [i, j] of a.edges || BOX_EDGES) segs.push({ a: P[i], b: P[j], color: a.color });
      const f = [(P[0][0] + P[1][0] + P[4][0] + P[5][0]) / 4, (P[0][1] + P[1][1] + P[4][1] + P[5][1]) / 4, (P[0][2] + P[1][2] + P[4][2] + P[5][2]) / 4];
      const ctr = P.reduce((s, p) => [s[0] + p[0] / 8, s[1] + p[1] / 8, s[2] + p[2] / 8], [0, 0, 0]);
      segs.push({ a: ctr, b: f, color: a.color });
    } else if (a.kind === "points") {
      for (const p of P) {
        for (const d of [[0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]]) {
          segs.push({ a: [p[0] - d[0], p[1] - d[1], p[2] - d[2]], b: [p[0] + d[0], p[1] + d[1], p[2] + d[2]], color: a.color });
        }
      }
    } else {
      const seq = a.kind === "polygon" ? [...P, P[0]] : P;
      for (let k = 1; k < seq.length; k++) segs.push({ a: seq[k - 1], b: seq[k], color: a.color });
    }
  }
  const o = S.scene.origins;
  for (let k = 1; k < o.length; k++) segs.push({ a: o[k - 1], b: o[k], color: "#ffffff" });
  for (const p of o) segs.push({ a: [p[0], p[1], 0], b: [p[0], p[1], 2], color: "#ffffff" });
  for (const c of S.scene.cameras) {
    const p = c.position, f = c.forward;
    segs.push({ a: p, b: [p[0] + f[0] * 2, p[1] + f[1] * 2, p[2] + f[2] * 2], color: "#d9a441" });
  }
  S.v3d.setLines(segs);
  draw3DLabels();
}
function draw3DLabels() {
  const cv = $("#gl2d"), g = cv.getContext("2d"), r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, r.width, r.height);
  if (!S.scene || !$("#showLabel").checked || !$("#showAnn").checked || !$("#show3d").checked) return;
  g.font = '11px "Cascadia Mono", Consolas, "Microsoft YaHei", monospace';
  g.textBaseline = "middle";
  const items = [];
  for (const a of S.scene.annotations) {
    if (S.hidden.has(a.group) || a.kind !== "box3d") continue;
    const top = a.points.slice(4).reduce((s, p) => [s[0] + p[0] / 4, s[1] + p[1] / 4, s[2] + p[2] / 4], [0, 0, 0]);
    const q = S.v3d.project(top);
    if (q && q[0] >= 0 && q[1] >= 0 && q[0] <= r.width && q[1] <= r.height) items.push({ q, text: a.label, color: a.color });
  }
  for (const c of S.scene.cameras) {
    const q = S.v3d.project(c.position);
    if (q) items.push({ q: [q[0], q[1] + 22], text: c.name, color: "#d9a441" });
  }
  // 近处（屏幕靠下）的优先放，重叠的往上挪
  items.sort((p, q) => q.q[1] - p.q[1]);
  const placed = [], h = 17;
  for (const it of items) {
    const w = g.measureText(it.text).width + 10;
    const x = it.q[0] - w / 2;
    let y = it.q[1] - h - 4;
    for (let k = 0; k < 6; k++) {
      const hit = placed.find((p) => x < p.x + p.w && x + w > p.x && y < p.y + h && y + h > p.y);
      if (!hit) break;
      y = hit.y - h - 2;
    }
    placed.push({ x, y, w });
    g.globalAlpha = 0.9; g.fillStyle = it.color;
    g.fillRect(x, y, w, h);
    g.globalAlpha = 1; g.fillStyle = "#111"; g.fillText(it.text, x + 5, y + h / 2 + 0.5);
  }
}
$("#btn3d").onclick = () => { showTab("3d"); load3D(); };
$("#color3d").onchange = () => { if (S.v3d) S.v3d.setMode($("#color3d").value === "intensity" ? 1 : 0); };
$("#size3d").oninput = () => { if (S.v3d) { S.v3d.opts.size = +$("#size3d").value; S.v3d.draw(); } };

// ---------------- 上传区：选择、拖放（支持拖入文件夹） ----------------
const fromInput = (inp) => [...inp.files].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
$("#files").onchange = () => { addFiles(fromInput($("#files"))); $("#files").value = ""; };
$("#folder").onchange = () => { addFiles(fromInput($("#folder"))); $("#folder").value = ""; };
$("#btnClear").onclick = (e) => { e.preventDefault(); clearPick(); };
async function readEntry(entry, out) {
  if (entry.isFile) {
    await new Promise((res) => entry.file((file) => { out.push({ file, path: entry.fullPath.replace(/^\//, "") }); res(); }, res));
  } else if (entry.isDirectory) {
    if (JUNK_DIR.test(entry.fullPath.replace(/^\//, "") + "/")) return;
    const reader = entry.createReader();
    // readEntries 每次最多返回 100 个左右，要循环读到空
    for (;;) {
      const batch = await new Promise((res) => reader.readEntries(res, () => res([])));
      if (!batch.length) break;
      for (const e of batch) await readEntry(e, out);
    }
  }
}
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
  dragDepth++; document.body.classList.add("dragging"); $("#drop").classList.add("over");
});
window.addEventListener("dragleave", () => {
  if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dragging"); $("#drop").classList.remove("over"); }
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0; document.body.classList.remove("dragging"); $("#drop").classList.remove("over");
  const entries = [...(e.dataTransfer?.items || [])].map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
  let list = [];
  if (entries.length) {
    status("读取拖入的文件…");
    for (const en of entries) await readEntry(en, list);
  } else {
    list = [...(e.dataTransfer?.files || [])].map((file) => ({ file, path: file.name }));
  }
  if (!list.length) { status("没有读到文件", "warn"); return; }
  showSrc("upload");
  const n = addFiles(list);
  status(`添加了 ${n} 个文件，点击“上传并新建”或“追加到当前”`);
});
function showSrc(name) {
  for (const b of document.querySelectorAll("#srcTabs button")) b.classList.toggle("active", b.dataset.src === name);
  $("#srcUpload").hidden = name !== "upload"; $("#uploadBtns").hidden = name !== "upload";
  $("#srcLocal").hidden = name !== "local"; $("#btnLocal").hidden = name !== "local";
}
for (const b of document.querySelectorAll("#srcTabs button")) b.onclick = () => showSrc(b.dataset.src);
$("#localPath").value = localStorage.getItem("sensorlens.localPath") || "";
$("#localPath").addEventListener("keydown", (e) => { if (e.key === "Enter") openLocal(); });
$("#btnLocal").onclick = () => openLocal();
// ---------------- 小组件 ----------------
for (const o of document.querySelectorAll("output[for]")) {
  const inp = document.getElementById(o.htmlFor.value || o.getAttribute("for"));
  const sync = () => { o.textContent = inp.value; };
  inp.addEventListener("input", sync); sync();
}
// 侧栏分区可折叠，折叠状态记在本机
{
  const KEY = "sensorlens.collapsed";
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (_) { /* 忽略损坏的设置 */ }
  if (!localStorage.getItem(KEY)) saved = ["secTools", "secExport", "secBev"];
  for (const sec of document.querySelectorAll("#side section")) {
    const h = sec.querySelector(":scope > h2");
    if (!h) continue;
    if (!sec.id) sec.id = "secData";
    sec.classList.toggle("collapsed", saved.includes(sec.id));
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "sec-toggle";
    btn.setAttribute("aria-expanded", String(!sec.classList.contains("collapsed")));
    while (h.firstChild) btn.appendChild(h.firstChild);
    h.appendChild(btn);
    const flip = () => {
      sec.classList.toggle("collapsed");
      btn.setAttribute("aria-expanded", String(!sec.classList.contains("collapsed")));
      localStorage.setItem(KEY, JSON.stringify([...document.querySelectorAll("#side section.collapsed")].map((x) => x.id)));
    };
    btn.addEventListener("click", flip);
  }
}
// 滑块左侧填充强调色
function paintRange(el) {
  const p = ((+el.value - +el.min) / ((+el.max - +el.min) || 1)) * 100;
  el.style.setProperty("--fill", p + "%");
}
for (const r of document.querySelectorAll('input[type=range]')) {
  paintRange(r);
  r.addEventListener("input", () => paintRange(r));
}

// 拖动侧栏右边缘调整宽度；双击恢复默认；键盘左右方向键微调
{
  const MIN = 220, KEY = "sensorlens.sideWidth", bar = $("#sideResizer"), side = $("#side");
  const max = () => Math.max(MIN, Math.min(640, window.innerWidth - 420));
  let raf = 0;
  const notify = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => window.dispatchEvent(new Event("resize"))); };
  const syncAria = () => {
    const width = Math.round(side.getBoundingClientRect().width);
    bar.setAttribute("aria-valuemin", String(MIN));
    bar.setAttribute("aria-valuemax", String(max()));
    bar.setAttribute("aria-valuenow", String(width));
    bar.setAttribute("aria-valuetext", `侧栏宽度 ${width} 像素`);
  };
  const apply = (w, save = true) => {
    if (w == null) document.documentElement.style.removeProperty("--side-w");
    else document.documentElement.style.setProperty("--side-w", Math.round(Math.min(max(), Math.max(MIN, w))) + "px");
    syncAria();
    if (save) {
      if (w == null) localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, String(side.getBoundingClientRect().width));
    }
    notify();
  };
  const saved = +localStorage.getItem(KEY);
  apply(saved || side.getBoundingClientRect().width, false);
  bar.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    bar.setPointerCapture(e.pointerId);
    const x0 = e.clientX, w0 = side.getBoundingClientRect().width;
    bar.classList.add("drag"); document.body.classList.add("side-resizing");
    const move = (ev) => apply(w0 + ev.clientX - x0, false);
    const up = () => {
      bar.removeEventListener("pointermove", move);
      bar.classList.remove("drag"); document.body.classList.remove("side-resizing");
      apply(side.getBoundingClientRect().width);
    };
    bar.addEventListener("pointermove", move);
    bar.addEventListener("pointerup", up, { once: true });
    bar.addEventListener("pointercancel", up, { once: true });
  });
  bar.addEventListener("dblclick", () => apply(null));
  bar.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: -16, ArrowRight: 16 }[e.key];
    if (d) { e.preventDefault(); apply(side.getBoundingClientRect().width + d); }
  });
  // 窗口变小时侧栏不能把主区挤没
  window.addEventListener("resize", () => {
    if (side.getBoundingClientRect().width > max() + 1) document.documentElement.style.setProperty("--side-w", max() + "px");
    syncAria();
  });
}

$("#sideToggle").onclick = () => {
  document.body.classList.toggle("side-collapsed");
  localStorage.setItem("sensorlens.side", document.body.classList.contains("side-collapsed") ? "0" : "1");
  window.dispatchEvent(new Event("resize"));
  if (S.img) { fitView(); draw(); }
};
if (localStorage.getItem("sensorlens.side") === "0" || (localStorage.getItem("sensorlens.side") === null && innerWidth < 820)) {
  document.body.classList.add("side-collapsed");
}
$("#drawerToggle").onclick = () => $("#drawer").classList.toggle("collapsed");
new MutationObserver(() => $("#drawer").classList.remove("collapsed")).observe($("#panel"), { childList: true });
// ---------------- 示例 ----------------
async function loadSamples() {
  try {
    const names = await (await api("/api/samples")).json();
    if (!names.length) return;
    $("#sampleList").innerHTML = names.map((n) => `<a href="#" data-n="${esc(n)}">${esc(n)}</a>`).join("");
    for (const a of $("#sampleList").querySelectorAll("a")) {
      a.onclick = async (e) => {
        e.preventDefault(); status(`打开示例 ${a.dataset.n}…`);
        try { onSession(await (await api(`/api/samples/${a.dataset.n}`, { method: "POST" })).json()); }
        catch (err) { status("打开示例失败: " + err.message, "err"); }
      };
    }
  } catch (_) { /* 旧后端没有该接口 */ }
}

// ---------------- 格式转换配置 ----------------
async function loadConversionProfiles(preserveInferred = false) {
  const preserveNames = preserveInferred && S.profileNamesReady && profilesAvailable;
  const form = profileFormState();
  S.profileNamesReady = false;
  profileLoadFailed = false;
  profilesAvailable = false;
  $("#btnSaveInferred").disabled = true;
  if (S.sessionInfo && !preserveNames) {
    fillInferredProfiles();
    const message = $("#profileInfo").textContent;
    restoreProfileForm(form);
    $("#profileInfo").textContent = message;
  } else if (S.sessionInfo) $("#profileInfo").textContent = "正在重新读取已保存配置…";
  const id = ++profileRequestId;
  let currentForm = form;
  return (async () => {
    try {
      const r = await (await api("/api/conversion/profiles")).json();
      if (id !== profileRequestId) return;
      const profiles = r.profiles;
      if (!Array.isArray(profiles)) throw new Error("配置列表响应无效");
      const currentForm = profileFormState();
      $("#profileList").innerHTML = profiles.length ? profiles.map((p, i) => {
        const s = p.profile.adapter || {}, count = [s.cameras, s.lidars, s.annotations].filter(Boolean).length;
        return `<div class="profile-row" data-i="${i}"><b>${esc(p.name)}</b>${p.description ? `<span class="muted"> · ${esc(p.description)}</span>` : ""}
          <span class="muted"> · ${count} 类映射</span><span class="profile-actions">
          <a href="#" data-a="script">下载脚本</a><a href="#" data-a="json">配置 JSON</a><a href="#" data-a="del">删除</a></span></div>`;
      }).join("") : '<span class="muted">还没有保存的配置。可下载自动识别结果为适配器，包装成配置后导入。</span>';
      for (const row of $("#profileList").querySelectorAll(".profile-row")) {
        const p = r.profiles[+row.dataset.i];
        for (const a of row.querySelectorAll("a")) a.onclick = async (e) => {
          e.preventDefault();
          if (a.dataset.a === "script") {
            try {
              const resp = await api(`/api/conversion/profiles/${encodeURIComponent(p.name)}/script`);
              downloadBlob(await resp.blob(), `${p.name}_convert.py`); status("转换脚本已下载；运行需安装 SensorLens", "ok");
            } catch (err) { status("下载脚本失败: " + err.message, "err"); }
          } else if (a.dataset.a === "json") {
            downloadBlob(new Blob([JSON.stringify(p.profile, null, 2)], { type: "application/json" }), `${p.name}.json`);
          } else if (confirm(`删除转换配置「${p.name}」？源数据不会受影响。`)) {
            try { await api(`/api/conversion/profiles/${encodeURIComponent(p.name)}`, { method: "DELETE" }); await loadConversionProfiles(); }
            catch (err) { status("删除失败: " + err.message, "err"); }
          }
        };
      }
      profilesAvailable = true;
      S.profiles = profiles;
      S.profileNamesReady = true;
      if (S.sessionInfo) fillInferredProfiles(preserveNames);
      restoreProfileForm(currentForm);
      if (!S.profileNamesReady) {
        $("#profileInfo").textContent = profileLoadFailed
          ? "读取已保存配置失败，已停用识别候选；请重新加载页面或保存一个完整配置后重试。"
          : "正在读取已保存配置，完成后生成不重名的识别结果…";
      }
    } catch (e) {
      if (id !== profileRequestId) return;
      profilesAvailable = false;
      S.profileNamesReady = false;
      profileLoadFailed = true;
      $("#profileList").textContent = "读取转换配置失败: " + e.message;
      if (S.sessionInfo) fillInferredProfiles();
      restoreProfileForm(currentForm);
    }
  })();
}
function downloadBlob(blob, name) {
  const u = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = u; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000);
}
function inferredProfileName(role, used) {
  const base = role === "calib" ? "calibration_mapping" : "frame_mapping";
  if (!used.has(base)) return base;
  let i = 2;
  while (used.has(`${base}_${i}`)) i++;
  return `${base}_${i}`;
}
function refreshProfileForm() {
  const index = +$("#profileInferred").value;
  const inferred = S.profileMode === "inferred" && !!S.inferredProfiles[index];
  const selected = S.profileMode === "selected" && !!S.selectedProfile;
  const source = inferred ? S.inferredProfiles[index] : (selected ? S.selectedProfile : null);
  $("#profileName").value = source?.name || "";
  $("#profileDescription").value = source?.description || "";
  $("#btnSaveInferred").disabled = !inferred;
  $("#btnSaveProfile").disabled = !selected;
  $("#profileInfo").textContent = inferred ? "当前编辑自动识别结果；名称已区分，可在保存前修改。"
    : selected ? "当前编辑导入的配置；可在保存前修改名称和说明。" : "请选择识别结果或导入完整配置。";
}
function profileFormState() {
  const index = +$("#profileInferred").value;
  return { mode: S.profileMode, selectedProfile: S.selectedProfile,
    token: S.profileMode === "inferred" ? S.inferredProfiles[index]?.token : null };
}
function restoreProfileForm(state) {
  if (!state) return;
  if (state.mode === "selected" && state.selectedProfile) {
    S.profileMode = "selected";
    S.selectedProfile = state.selectedProfile;
  } else {
    const index = S.inferredProfiles.findIndex((p) => p?.token === state.token);
    if (index < 0) return;
    S.profileMode = "inferred";
    $("#profileInferred").value = String(index);
  }
  refreshProfileForm();
}
function fillInferredProfiles(preserveNames = false) {
  if (!S.profileNamesReady) {
    S.profileMode = "inferred";
    S.inferredProfiles = [];
    const list = $("#profileInferred"); list.innerHTML = "";
    $("#profileInferredRow").hidden = true;
    $("#btnSaveInferred").disabled = true;
    refreshProfileForm();
    $("#profileInfo").textContent = profileLoadFailed
      ? "读取已保存配置失败，已停用识别候选；请重新加载页面或保存一个完整配置后重试。"
      : "正在读取已保存配置，完成后生成不重名的识别结果…";
    return;
  }
  const formats = (S.sessionInfo?.index_info?.inferred_formats || []).filter((f) => f.adapter);
  const previous = preserveNames ? S.inferredProfiles : [];
  S.profileMode = "inferred";
  S.inferredProfiles = [];
  const list = $("#profileInferred"); list.innerHTML = "";
  const used = new Set((S.profiles || []).map((p) => p.name));
  for (const [i, f] of formats.entries()) {
    const old = previous[i];
    let name = old?.name || inferredProfileName(f.role, used);
    // 只有当前候选自己保存过的名称才能复用；兄弟候选不能借此覆盖已保存配置。
    if (used.has(name) && old?.savedName !== name) name = inferredProfileName(f.role, used);
    used.add(name);
    const profile = { token: old?.token || ++S.profileCandidateSeq, name, savedName: old?.savedName,
      description: old?.description || "由当前会话自动识别结果保存", adapter: f.adapter };
    const n = S.inferredProfiles.push(profile) - 1;
    const o = document.createElement("option");
    o.value = n;
    o.textContent = old?.savedName ? `${name} · 已保存` : `${name} · ${(f.notes || []).length} 条依据`;
    list.appendChild(o);
  }
  $("#profileInferredRow").hidden = !S.inferredProfiles.length;
  $("#btnSaveInferred").disabled = !S.inferredProfiles.length;
  refreshProfileForm();
}
async function saveSelectedProfile(profile, inferred = false) {
  const sessionId = S.sid, sessionInfo = S.sessionInfo;
  const inferredIndex = inferred ? S.inferredProfiles.indexOf(profile) : -1;
  const candidate = inferred ? S.inferredProfiles[inferredIndex] : null;
  if (candidate) profile = candidate;
  if (inferred && !S.profileNamesReady) {
    status(profileLoadFailed ? "已保存配置读取失败，无法确认名称；请重试读取后再保存" : "正在读取已保存配置，请稍候再保存", "warn");
    return;
  }
  if (inferred && !profilesAvailable) {
    status("无法确认已有配置名称，已阻止推断配置保存；请重试读取配置列表", "warn");
    return;
  }
  if (!profile || typeof profile !== "object" || Array.isArray(profile)) {
    status("请先读取完整的转换配置 JSON（含 name 和 adapter）", "warn");
    return;
  }
  const updated = { ...profile, name: $("#profileName").value.trim() || profile.name,
    description: $("#profileDescription").value };
  const priorSavedName = inferred ? profile.savedName : null;
  const siblingCollision = inferred && S.inferredProfiles.some((p, i) => i !== inferredIndex && p.name === updated.name);
  if (inferred && (siblingCollision || S.profiles.some((p) => p.name === updated.name && p.name !== priorSavedName))) {
    status("配置名称已存在，请更换名称后重试", "warn");
    return;
  }
  if (S.selectedProfile === profile) S.selectedProfile = updated;
  const sameSession = () => S.sid === sessionId && S.sessionInfo === sessionInfo;
  const currentCandidate = () => inferred && candidate && sameSession()
    ? S.inferredProfiles.find((p) => p?.token === candidate.token) : null;
  try {
    const r = await (await api("/api/conversion/profiles", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...updated, create_if_missing: inferred && !priorSavedName }) })).json();
    const active = currentCandidate();
    if (active) active.savedName = r.name;
    // 保存会改变全局名称集合。即使调用期间切换了会话，也必须重新读取，
    // 否则新会话可能沿用刚被占用的名称并覆盖刚保存的配置。
    await loadConversionProfiles(true);
    if (!S.profileNamesReady) {
      status(`转换配置「${r.name}」已保存，但重新读取配置失败；识别候选已停用`, "warn");
      return r;
    }
    if (!sameSession()) {
      status(`转换配置「${r.name}」已保存`, "ok");
      return r;
    }
    const savedCandidate = currentCandidate();
    if (savedCandidate) {
      const index = S.inferredProfiles.indexOf(savedCandidate);
      S.inferredProfiles[index] = { ...savedCandidate, ...updated, token: candidate.token, savedName: r.name };
      $("#profileInferred").selectedIndex = index;
      $("#profileInferred").options[index].textContent = `${r.name} · 已保存`;
    }
    S.profileMode = inferred ? "inferred" : "selected";
    refreshProfileForm();
    status(`转换配置「${r.name}」已保存`, "ok");
    return r;
  } catch (e) { status("保存失败: " + e.message, "err"); }
}
$("#btnSaveInferred").onclick = async () => {
  S.profileMode = "inferred";
  refreshProfileForm();
  const p = S.inferredProfiles[+$("#profileInferred").value];
  if (p) await saveSelectedProfile(p, true);
};
$("#btnSaveProfile").onclick = () => {
  S.profileMode = "selected";
  refreshProfileForm();
  return saveSelectedProfile(S.selectedProfile);
};
$("#profileInferred").onchange = () => { S.profileMode = "inferred"; refreshProfileForm(); };
$("#profileName").maxLength = 120;
$("#profileName").oninput = () => {
  const index = +$("#profileInferred").value;
  const inferred = S.profileMode === "inferred" && S.inferredProfiles[index];
  if (inferred) inferred.name = $("#profileName").value;
  if (S.profileMode === "selected" && S.selectedProfile) {
    S.selectedProfile.name = $("#profileName").value;
    $("#btnSaveProfile").disabled = false;
  }
};
$("#profileDescription").oninput = () => {
  const index = +$("#profileInferred").value;
  const inferred = S.profileMode === "inferred" && S.inferredProfiles[index];
  if (inferred) inferred.description = $("#profileDescription").value;
  if (S.profileMode === "selected" && S.selectedProfile) {
    S.selectedProfile.description = $("#profileDescription").value;
    $("#btnSaveProfile").disabled = false;
  }
};
$("#profileFile").onchange = async () => {
  const file = $("#profileFile").files[0]; if (!file) return;
  try {
    const p = JSON.parse(await file.text());
    if (!p || typeof p !== "object" || Array.isArray(p) || !p.adapter || typeof p.adapter !== "object") {
      throw new Error("这不是完整转换配置；需要 { name, adapter, ... } 对象");
    }
    S.selectedProfile = p;
    S.profileMode = "selected";
    $("#btnSaveProfile").disabled = false;
    refreshProfileForm();
    $("#profileInfo").textContent = `已读取 ${file.name}，点击“保存所选配置”校验并保存。`;
  } catch (e) { $("#profileInfo").textContent = "读取失败: " + e.message; $("#btnSaveProfile").disabled = true; }
};

// ---------------- 导出到文件夹 ----------------
function rangesOf(idx) {
  const out = [];
  for (let k = 0; k < idx.length;) {
    let j = k;
    while (j + 1 < idx.length && idx[j + 1] === idx[j] + 1) j++;
    out.push(j > k ? `${idx[k]}-${idx[j]}` : String(idx[k]));
    k = j + 1;
  }
  return out.join(",");
}
function exportFrames() {
  const scope = $("#exportScope").value;
  if (scope === "frame") return String(S.idx);
  if (scope === "all") return `0-${S.frames.length - 1}`;
  if (scope === "seq") {
    const seq = S.frames[S.idx].sequence;
    return rangesOf(S.frames.map((f, i) => (f.sequence === seq ? i : -1)).filter((i) => i >= 0));
  }
  return $("#exportFrames").value.trim() || String(S.idx);
}
$("#exportScope").onchange = () => { $("#exportCustomRow").hidden = $("#exportScope").value !== "custom"; };
$("#exportDir").value = localStorage.getItem("sensorlens.exportDir") || "";
const EXPORT_STATUS = { skipped: "跳过", failed: "失败", partial: "仅 2D" };
function showExport(j) {
  const c = j.counts;
  const head = j.state === "running" ? `导出中 ${j.done}/${j.total} 帧…` :
    j.state === "done" ? `导出完成：${j.total} 帧，写出 ${c.written} 个文件` :
    j.state === "cancelled" ? `已取消：完成 ${j.done}/${j.total} 帧，写出 ${c.written} 个文件` : `导出失败：${esc(j.error)}`;
  const extra = (c.skipped ? `，跳过 ${c.skipped}` : "") + (c.failed ? `，失败 ${c.failed}` : "");
  $("#exportInfo").innerHTML = `${head}${extra}<br><span title="${esc(j.out_dir)}">${esc(j.out_dir)}</span>` +
    (j.state !== "running" && tauri ? ` <a href="#" id="lnkOpenOut">打开文件夹</a>` : "");
  $("#lnkOpenOut")?.addEventListener("click", (e) => { e.preventDefault(); tauri.invoke("open_folder", { path: j.out_dir }).catch((err) => status("打开失败: " + err, "err")); });
  if (j.state !== "running" && j.problems.length) {
    $("#panel").innerHTML = `<p>导出时有 ${j.problems.length} 项需要注意（完整列表见 report.csv）：</p><table><tr><th>帧</th><th>相机</th><th>处理</th><th>原因</th></tr>${j.problems.map((r) =>
      `<tr><td>${esc(r.frame_id)}</td><td>${esc(r.camera)}</td><td class="warn">${EXPORT_STATUS[r.status] || r.status}</td><td>${esc(r.message)}</td></tr>`).join("")}</table>`;
  }
}
$("#btnExport").onclick = async () => {
  if (S.manualPreview) {
    status("手动修正尚未保存；请先确认修正或恢复显示后再导出", "warn");
    $("#exportInfo").textContent = "批量导出使用已确认的投影，不包含临时预览。";
    return;
  }
  const dir = $("#exportDir").value.trim();
  if (!dir) { status("请先填写或选择导出文件夹", "warn"); $("#exportDir").focus(); return; }
  const kinds = [["#expCam", "camera"], ["#expGrid", "surround"], ["#expBev", "bev"]]
    .filter(([id]) => $(id).checked && !$(id).closest("label").hidden).map(([, k]) => k);
  if (!kinds.length) { status("至少选择一种导出内容", "warn"); return; }
  localStorage.setItem("sensorlens.exportDir", dir);
  const body = { out_dir: dir, frames: exportFrames(), kinds, sync: $("#sync").checked,
    style: { color_by: $("#colorBy").value, ...pointSettings(), lidar: $("#showPts").checked, ann: $("#showAnn").checked } };
  if (S.hidden.size) body.groups = S.cats.map((c) => c.name).filter((n) => !S.hidden.has(n)).join(",");
  $("#btnExport").disabled = true;
  try {
    let j = await (await api(`/api/sessions/${S.sid}/export`, { method: "POST", headers: { "Content-Type": "application/json" },
                                                            body: JSON.stringify(body) })).json();
    S.exportId = j.id; $("#btnExportCancel").disabled = false;
    while (j.state === "running") {
      showExport(j);
      await new Promise((r) => setTimeout(r, 700));
      j = await (await api(`/api/exports/${j.id}`)).json();
    }
    showExport(j);
    status(j.state === "done" ? "导出完成：" + j.out_dir : "导出" + (j.state === "cancelled" ? "已取消" : "失败"), j.state === "done" ? "muted" : "warn");
  } catch (e) { status("导出失败: " + e.message, "err"); $("#exportInfo").textContent = e.message; }
  $("#btnExport").disabled = false; $("#btnExportCancel").disabled = true; S.exportId = null;
};
$("#btnExportCancel").onclick = () => { if (S.exportId) api(`/api/exports/${S.exportId}`, { method: "DELETE" }).catch(() => {}); };

// ---------------- 桌面版：版本、更新、数据目录 ----------------
const tauri = window.__TAURI__?.core;
async function initDesktop() {
  if (!tauri) return;
  let info;
  try { info = await tauri.invoke("app_info"); } catch (_) { return; }
  $("#appInfo").hidden = false;
  $("#appVer").textContent = "v" + info.version;
  $("#btnDataDir").title = info.data_dir;
  const btn = $("#btnUpdate");
  let pending = null;
  async function check(quiet) {
    try {
      const u = await tauri.invoke("check_update");
      if (u.available) {
        pending = u; btn.textContent = `更新到 v${u.version}`; btn.classList.add("has");
        btn.title = u.notes || "";
        if (!quiet) status(`有新版本 v${u.version}，点击右下角“更新到 v${u.version}”安装`);
      } else if (!quiet) status(u.message || "已是最新版本");
    } catch (e) { if (!quiet) status("检查更新失败: " + e, "err"); }
  }
  btn.onclick = async (e) => {
    e.preventDefault();
    if (!pending) { btn.textContent = "检查中…"; await check(false); if (!pending) btn.textContent = "检查更新"; return; }
    if (!confirm(`下载并安装 v${pending.version}？\n安装时程序会关闭并自动重启，数据目录里的会话和缓存不受影响。`)) return;
    status("正在下载更新…");
    try { await tauri.invoke("install_update"); } catch (err) { status("更新失败: " + err, "err"); }
  };
  $("#btnBrowse").hidden = false;
  $("#btnBrowse").onclick = async () => {
    try {
      const p = await tauri.invoke("pick_folder", { title: "选择数据目录（原地读取，不复制）" });
      if (p) openLocal(p);
    } catch (err) { status("选择目录失败: " + err, "err"); }
  };
  $("#btnExportBrowse").hidden = false;
  $("#btnExportBrowse").onclick = async () => {
    try {
      const p = await tauri.invoke("pick_folder", { title: "选择导出文件夹" });
      if (p) { $("#exportDir").value = p; localStorage.setItem("sensorlens.exportDir", p); }
    } catch (err) { status("选择文件夹失败: " + err, "err"); }
  };
  $("#btnDataDir").onclick = async (e) => {
    e.preventDefault();
    try {
      const r = await tauri.invoke("change_data_dir");
      if (r) status("数据目录已切换到 " + r + "，正在重启后端…");
    } catch (err) { status("切换数据目录失败: " + err, "err"); }
  };
  // 桌面窗口里没有浏览器的“新标签页/下载”，改为弹出保存对话框写到本地
  async function saveAs(url, name) {
    const path = await tauri.invoke("pick_save_path", { name });
    if (!path) return;
    status("导出中…");
    try {
      const buf = await (await api(url)).arrayBuffer();
      await tauri.invoke("save_file", new Uint8Array(buf));
      status("已保存 " + path);
    } catch (err) { status("导出失败: " + (err.message || err), "err"); }
  }
  $("#lnkRender").addEventListener("click", (e) => {
    e.preventDefault(); e.stopImmediatePropagation();
    const href = $("#lnkRender").getAttribute("href");
    if (href) saveAs(href, `${S.frames[S.idx].frame_id || S.idx}_${S.cam}.jpg`.replace(/[\\/:*?"<>|]/g, "_"));
  }, true);
  $("#lnkPly").addEventListener("click", (e) => {
    e.preventDefault(); e.stopImmediatePropagation();
    saveAs(`/api/sessions/${S.sid}/stitch.ply?${bevQuery()}`, "stitch.ply");
  }, true);
  window.__TAURI__.event?.listen("update-progress", (ev) => {
    const { done, total } = ev.payload || {};
    status(total ? `下载更新 ${(done / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB` : "下载更新…");
  });
  setTimeout(() => check(true), 3000);
}

// ---------------- 启动 ----------------
loadAdapters();
loadSamples();
loadBatches();
loadConversionProfiles();
initDesktop();
const sid = new URLSearchParams(location.search).get("s");
if (sid) {
  status("恢复上次的会话…");
  $("#progress").textContent = "恢复会话…";
  api(`/api/sessions/${sid}`).then((r) => r.json()).then((s) => onSession(s))
    .catch((e) => { $("#progress").textContent = ""; status("上次的会话无法恢复: " + e.message, "warn"); history.replaceState(null, "", "/"); });
}

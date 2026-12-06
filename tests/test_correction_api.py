"""HTTP-level regressions for correction, PnP, export guards and conversion profiles."""
import importlib
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sensorlens.autocalib import for_dataset, rot_deg
from sensorlens.correction import camera_matrix, compose_fix, manual_delta, matrix_to_delta, overrides_for
from sensorlens.geometry import inv_T, make_T, transform_points
from sensorlens.pointcloud import write_pcd


@pytest.fixture
def api(tmp_path, monkeypatch):
    data = tmp_path / "server-data"
    data.mkdir()
    monkeypatch.setenv("SENSORLENS_DATA", str(data))
    import sensorlens.server as server
    importlib.reload(server)
    with TestClient(server.app) as client:
        yield client, server, data


def _make_dataset(root, *, cloud_count=1):
    root.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (90, 100, 110)).save(root / "front.png")
    K = [[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]
    doc = {
        "frame_id": "f0",
        "sequence": "seq",
        "conventions": {"euler_degrees": True},
        "cameras": {"C": {"image": "front.png", "width": 64, "height": 48, "intrinsic": K,
                          "extrinsic": {"matrix": make_T(np.eye(3), [1.0, 0.0, 0.0]).tolist()}}},
        "annotations": [{"type": "points", "frame": "ego", "label": "point", "points": [[0, 0, 10]]}],
    }
    if cloud_count:
        cloud = np.tile(np.array([[0.0, 0.0, 10.0, 1.0]], dtype=np.float32), (cloud_count, 1))
        (root / "top.pcd").write_bytes(write_pcd(cloud))
        doc["lidars"] = {"top": {"file": "top.pcd", "extrinsic": {"matrix": np.eye(4).tolist()}}}
    (root / "frame.json").write_text(json.dumps(doc), encoding="utf-8")
    return root


def _open(client, server, root, fix=None):
    response = client.post("/api/sessions/local", json={"path": str(root)})
    assert response.status_code == 200, response.text
    sid = response.json()["session_id"]
    ds = server._session(sid)
    seq = ds.frames[0].sequence
    fp = for_dataset(ds).fingerprint(seq, "C")
    ds.decisions.set(fp, "C", "confirm", fix)
    return sid, ds, seq, fp


def _overlay(client, sid, delta=None, matrix=None):
    params = {"sync": False, "include_points": False, "density": 1.0}
    if delta is not None:
        params["manual_delta"] = json.dumps(delta)
    if matrix is not None:
        params["camera_matrix"] = json.dumps(np.asarray(matrix).tolist())
    response = client.get(f"/api/sessions/{sid}/frames/0/overlay/C", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _correspondences(ds, target):
    frame = ds.get_frame(0)
    rng = np.random.default_rng(12)
    points_camera = np.column_stack([
        rng.uniform(-1.5, 1.5, 14),
        rng.uniform(-1.0, 1.0, 14),
        rng.uniform(5.0, 12.0, 14),
    ])
    points_camera[:6] = [[-1, -0.5, 6], [1, -0.5, 6], [0, 1, 6],
                         [-1, 0.5, 10], [1, 0.5, 10], [0, -1, 12]]
    points_parent = transform_points(target, points_camera)
    pixels, _, valid = frame.cameras["C"].camera.project(points_camera)
    assert valid.all()
    return [{"parent": "ego", "point_parent": p.tolist(), "pixel": q.tolist()}
            for p, q in zip(points_parent, pixels)]


def test_preview_confirm_is_equivalent_and_invalidates_point_cache(api, tmp_path):
    client, server, _ = api
    sid, ds, seq, fp = _open(client, server, _make_dataset(tmp_path / "data"))
    delta = manual_delta([1.0, -0.5, 0.25], [0.1, 0.0, -0.05], "parent")
    base = _overlay(client, sid)
    preview = _overlay(client, sid, delta)
    assert base["calib"]["preview"] is False and preview["calib"]["preview"] is True
    assert preview["annotations"][0]["points"] != base["annotations"][0]["points"]
    assert ds._projection_cache._d

    response = client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": False, "manual_delta": delta,
    })
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "confirmed"
    assert ds.decisions.get(fp)["fix"]["manual_delta"] == delta
    confirmed = _overlay(client, sid)
    assert confirmed["annotations"][0]["points"] == preview["annotations"][0]["points"]
    assert len(ds._projection_cache._d) >= 2

    assert _overlay(client, sid, {})["calib"]["preview"] is False
    assert client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": "false",
    }).status_code == 400
    assert client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "manual_delta": {"unknown": 1},
    }).status_code == 400


def test_confirming_relative_preview_preserves_existing_manual_correction(api, tmp_path):
    client, server, _ = api
    old = manual_delta([2.0, 0.0, 0.0], [0.0, 0.0, 0.0], "camera")
    sid, ds, seq, _ = _open(client, server, _make_dataset(tmp_path / "data"), {"manual_delta": old})
    frame = ds.get_frame(0)
    delta = manual_delta([0.0, 1.0, 0.0], [0.1, 0.0, 0.0], "parent")
    expected = overrides_for(frame, "C", compose_fix({"manual_delta": old}, delta))["C"]
    _overlay(client, sid, delta)
    response = client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": False, "manual_delta": delta,
    })
    assert response.status_code == 200, response.text
    saved = ds.decisions.get(for_dataset(ds).fingerprint(seq, "C"))["fix"]
    assert "preview_delta" not in saved
    assert np.allclose(overrides_for(frame, "C", saved)["C"], expected, atol=2e-5, rtol=0)


def test_pnp_success_returns_total_and_confirm_matches_target(api, tmp_path):
    client, server, _ = api
    old = manual_delta([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], "camera")
    sid, ds, seq, _ = _open(client, server, _make_dataset(tmp_path / "data"), {"manual_delta": old})
    frame = ds.get_frame(0)
    base = overrides_for(frame, "C", {"manual_delta": old})["C"]
    target = base @ make_T(rot_deg([0.5, -0.25, 0.75]), [0.05, 0.1, -0.02])
    rows = _correspondences(ds, target)
    response = client.post(f"/api/sessions/{sid}/frames/0/correction/pnp", json={
        "camera": "C", "correspondences": rows, "sync": False,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["total"] == len(rows) and result["converged"] is True
    assert result["inlier_count"] == len(rows) and result["rms_px"] < 0.01
    assert result["delta"] is not None and result["preview_type"] == "delta" and result["parent"] == "ego"
    assert result["delta"] == matrix_to_delta(base, target)
    assert result["sync"] is False

    response = client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": False, "manual_delta": result["delta"],
    })
    assert response.status_code == 200, response.text
    saved = ds.decisions.get(for_dataset(ds).fingerprint(seq, "C"))["fix"]
    assert np.allclose(overrides_for(frame, "C", saved)["C"], target, atol=2e-5, rtol=0)


def test_absolute_matrix_preview_render_point_cache_and_confirm_are_equivalent(api, tmp_path):
    client, server, _ = api
    old = manual_delta([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], "camera")
    sid, ds, seq, _ = _open(client, server, _make_dataset(tmp_path / "data"), {"manual_delta": old})
    frame = ds.get_frame(0)
    base = overrides_for(frame, "C", {"manual_delta": old})["C"]
    target = base @ make_T(rot_deg([5.0, 0.0, 0.0]), [0.2, 0.0, 0.05])
    matrix = target.tolist()

    preview = _overlay(client, sid, matrix=matrix)
    assert preview["calib"]["preview"] is True and preview["calib"]["camera_matrix"] == matrix
    # Absolute preview replaces, rather than composes with, the earlier manual correction.
    expected = overrides_for(frame, "C", {"camera_matrix": matrix})["C"]
    point_camera = transform_points(inv_T(expected), frame.annotations[0].points)[0]
    uv, _, valid = frame.cameras["C"].camera.project(point_camera[None])
    assert valid.all() and np.allclose(preview["annotations"][0]["points"][0], uv[0], atol=0.11)

    base_render = client.get(f"/api/sessions/{sid}/frames/0/render/C?sync=false")
    preview_render = client.get(f"/api/sessions/{sid}/frames/0/render/C?sync=false&camera_matrix={json.dumps(matrix)}")
    assert base_render.status_code == preview_render.status_code == 200
    assert base_render.content != preview_render.content
    layer_url = f"/api/sessions/{sid}/frames/0/point_layer/C?sync=false&width=64&density=1"
    base_layer = client.get(layer_url)
    matrix_layer = client.get(layer_url, params={"camera_matrix": json.dumps(matrix)})
    assert base_layer.status_code == matrix_layer.status_code == 200
    assert base_layer.content != matrix_layer.content
    assert len(ds._projection_cache._d) >= 2

    response = client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": False, "camera_matrix": matrix,
    })
    assert response.status_code == 200, response.text
    saved = ds.decisions.get(for_dataset(ds).fingerprint(seq, "C"))["fix"]
    assert "preview_delta" not in saved and "manual_delta" not in saved
    assert np.allclose(camera_matrix(saved["camera_matrix"]), target, atol=1e-6, rtol=0)
    confirmed = _overlay(client, sid)
    assert confirmed["annotations"][0]["points"] == preview["annotations"][0]["points"]

    both = client.get(f"/api/sessions/{sid}/frames/0/overlay/C", params={
        "sync": False, "manual_delta": json.dumps(manual_delta([1, 0, 0])),
        "camera_matrix": json.dumps(matrix),
    })
    assert both.status_code == 400


def test_pick_and_pnp_reject_either_preview_type(api, tmp_path):
    client, server, _ = api
    sid, ds, _, _ = _open(client, server, _make_dataset(tmp_path / "data"))
    rows = _correspondences(ds, ds.get_frame(0).cameras["C"].T_parent_sensor)
    matrix = np.eye(4).tolist()
    pick_url = f"/api/sessions/{sid}/frames/0/correction/pick/C"
    picked = client.get(pick_url, params={"lidar": "top", "pixel": "22,24", "sync": False,
                                         "manual_delta": json.dumps(manual_delta([1, 0, 0]))})
    assert picked.status_code == 400, picked.text
    picked = client.get(pick_url, params={"lidar": "top", "pixel": "22,24", "sync": False,
                                         "camera_matrix": json.dumps(matrix)})
    assert picked.status_code == 400, picked.text
    pnp_url = f"/api/sessions/{sid}/frames/0/correction/pnp"
    assert client.post(pnp_url, json={"camera": "C", "correspondences": rows, "sync": False,
                                      "manual_delta": manual_delta([1, 0, 0])}).status_code == 400
    assert client.post(pnp_url, json={"camera": "C", "correspondences": rows, "sync": False,
                                      "camera_matrix": matrix}).status_code == 400


def test_pnp_large_target_returns_absolute_matrix_path(api, tmp_path):
    client, server, _ = api
    sid, ds, seq, _ = _open(client, server, _make_dataset(tmp_path / "data"))
    frame = ds.get_frame(0)
    base = frame.cameras["C"].T_parent_sensor
    target = base @ make_T(rot_deg([25.0, 0.0, 0.0]), [0.0, 0.0, 0.2])
    rows = _correspondences(ds, target)
    response = client.post(f"/api/sessions/{sid}/frames/0/correction/pnp", json={
        "camera": "C", "correspondences": rows, "sync": False,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["converged"] is True and result["inlier_count"] == len(rows)
    assert result["delta"] is None and result["preview_type"] == "matrix" and result["T_parent_camera"]
    assert np.allclose(result["T_parent_camera"], target, atol=2e-5, rtol=0)

    response = client.post(f"/api/sessions/{sid}/calib/C", json={
        "action": "confirm", "sequence": seq, "sync": False,
        "camera_matrix": result["T_parent_camera"],
    })
    assert response.status_code == 200, response.text
    saved = ds.decisions.get(for_dataset(ds).fingerprint(seq, "C"))["fix"]
    assert "manual_delta" not in saved and "preview_delta" not in saved
    assert np.allclose(camera_matrix(saved["camera_matrix"]), target, atol=2e-5, rtol=0)


def test_pnp_unchanged_target_does_not_become_matrix_preview(api, tmp_path):
    client, server, _ = api
    sid, ds, _, _ = _open(client, server, _make_dataset(tmp_path / "data"))
    target = ds.get_frame(0).cameras["C"].T_parent_sensor
    rows = _correspondences(ds, target)
    response = client.post(f"/api/sessions/{sid}/frames/0/correction/pnp", json={
        "camera": "C", "correspondences": rows, "sync": False,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["converged"] is True and result["inlier_count"] == len(rows)
    assert result["delta"] is None and result["preview_type"] == "none"
    assert "没有需要应用" in result["message"]


def test_pnp_failure_is_json_safe_and_validation_is_strict(api, tmp_path):
    client, server, _ = api
    sid, ds, _, _ = _open(client, server, _make_dataset(tmp_path / "data"))
    frame = ds.get_frame(0)
    base = frame.cameras["C"].T_parent_sensor
    planar_camera = np.array([[x, y, 8.0] for x in (-1.0, 0.0, 1.0) for y in (-0.7, 0.0, 0.7)])
    pixels, _, valid = frame.cameras["C"].camera.project(planar_camera)
    assert valid.all()
    planar_parent = transform_points(base, planar_camera)
    rows = [{"parent": "ego", "point_parent": p.tolist(), "pixel": q.tolist()}
            for p, q in zip(planar_parent, pixels)]
    response = client.post(f"/api/sessions/{sid}/frames/0/correction/pnp", json={
        "camera": "C", "correspondences": rows, "sync": False,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["total"] == len(rows) and result["converged"] is False
    assert result["delta"] is None and result["inlier_count"] == 0
    assert result["rms_px"] is None and result["residuals_px"] == [None] * len(rows)
    json.dumps(result, allow_nan=False)

    url = f"/api/sessions/{sid}/frames/0/correction/pnp"
    assert client.post(url, json={"camera": "C", "correspondences": rows[:5]}).status_code == 400
    assert client.post(url, json={"camera": "C", "correspondences": rows, "sync": "false"}).status_code == 400
    assert client.post(url, json={"camera": "C", "correspondences": rows,
                                  "manual_delta": manual_delta([1, 0, 0])}).status_code == 400
    bad = json.loads(json.dumps(rows))
    bad[0]["point_parent"][0] = True
    assert client.post(url, json={"camera": "C", "correspondences": bad}).status_code == 400
    bad = json.loads(json.dumps(rows))
    bad[0]["pixel"][0] = "32"
    assert client.post(url, json={"camera": "C", "correspondences": bad}).status_code == 400
    bad = json.loads(json.dumps(rows))
    bad[0]["parent"] = "other"
    assert client.post(url, json={"camera": "C", "correspondences": bad}).status_code == 400


def test_export_rejects_preview_and_malformed_style(api, tmp_path):
    client, server, _ = api
    sid, _, _, _ = _open(client, server, _make_dataset(tmp_path / "data"))
    out = tmp_path / "out"
    url = f"/api/sessions/{sid}/export"
    response = client.post(url, json={"out_dir": str(out), "manual_delta": manual_delta([1, 0, 0])})
    assert response.status_code == 400 and not out.exists()
    assert client.post(url, json={"out_dir": str(out), "camera_matrix": np.eye(4).tolist()}).status_code == 400
    assert not out.exists()
    assert client.post(url, json={"out_dir": str(out), "style": []}).status_code == 400
    assert client.post(url, json={"out_dir": str(out), "style": {"alpha": "nan"}}).status_code == 400
    assert client.post(url, json={"out_dir": str(out), "sync": "false"}).status_code == 400
    assert client.post(url, json={"out_dir": str(out), "style": {"lidar": "false"}}).status_code == 400


def test_conversion_profile_crud_script_and_adapter_separation(api):
    client, server, data = api
    profile = {
        "name": "vendor_mapping",
        "description": "test mapping",
        "adapter": {"frames": "clips[*]", "fields": {"frame_id": "id"}},
    }
    response = client.post("/api/conversion/profiles", json=profile)
    assert response.status_code == 200, response.text
    assert response.json()["saved"] is True
    listed = client.get("/api/conversion/profiles").json()
    assert [p["name"] for p in listed["profiles"]] == ["vendor_mapping"]
    assert listed["profiles"][0]["profile"] == profile
    assert "vendor_mapping" not in {a["name"] for a in client.get("/api/adapters").json()}

    script = client.get("/api/conversion/profiles/vendor_mapping/script")
    assert script.status_code == 200 and script.text.startswith("#!/usr/bin/env python3")
    assert "vendor_mapping" in script.text and "sensorlens.adapter" in script.text
    compile(script.text, "<downloaded-converter>", "exec")
    assert client.post("/api/conversion/profiles", json={"adapter": profile["adapter"]}).status_code == 400
    assert client.post("/api/conversion/profiles", json=dict(profile, name="../escape")).status_code == 400
    # Unsaved inferred candidates use atomic create-only writes: a second
    # session cannot overwrite a profile created while its POST was in flight.
    other = dict(profile, name="new_mapping", adapter={"frames": "other[*]"})
    created = client.post("/api/conversion/profiles", json=dict(other, create_if_missing=True))
    assert created.status_code == 200, created.text
    listed = client.get("/api/conversion/profiles").json()["profiles"]
    assert next(p["profile"] for p in listed if p["name"] == "new_mapping") == other
    assert not list(server.CONVERSION_DIR.glob("*.tmp"))
    conflict = client.post("/api/conversion/profiles", json=dict(other, adapter={"frames": "changed[*]"}, create_if_missing=True))
    assert conflict.status_code == 409, conflict.text
    listed = client.get("/api/conversion/profiles").json()["profiles"]
    assert next(p["profile"] for p in listed if p["name"] == "new_mapping") == other
    assert next(p["profile"] for p in listed if p["name"] == "vendor_mapping") == profile
    assert not list(server.CONVERSION_DIR.glob("*.tmp"))
    assert client.delete("/api/conversion/profiles/new_mapping").status_code == 200
    replacement = dict(profile, description="explicit replacement")
    assert client.post("/api/conversion/profiles", json=replacement).status_code == 200
    assert client.get("/api/conversion/profiles").json()["profiles"][0]["profile"] == replacement
    assert client.get("/api/conversion/profiles/missing/script").status_code == 404
    assert client.delete("/api/conversion/profiles/vendor_mapping").json()["deleted"] == "vendor_mapping"
    assert client.get("/api/conversion/profiles").json()["profiles"] == []
    assert client.delete("/api/conversion/profiles/vendor_mapping").status_code == 404
    assert server.CONVERSION_DIR.parent == data

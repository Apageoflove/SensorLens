import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sensorlens.adapter import apply_adapter
from sensorlens.automap import infer
from sensorlens.conversion import (
    convert_document,
    generate_script,
    profile_summary,
    validate_profile,
)


def _profile():
    return {
        "name": "  demo_format  ",
        "description": "Small vendor format",
        "adapter": {
            "inferred": True,
            "notes": ["inferred from two samples"],
            "frames": "clips[*]",
            "fields": {"frame_id": "id", "timestamp": "stamp"},
            "cameras": {
                "items": "cameras[*]",
                "fields": {"name": "name", "image": "image", "intrinsic": "K"},
            },
            "annotations": [{"items": "boxes[*]", "fields": {"type": "=box3d", "label": "class", "center": "xyz"}}],
            "conventions": {"time_unit": "ms"},
        },
    }


def _document():
    return {
        "clips": [{
            "id": "frame-1",
            "stamp": 1234,
            "cameras": [{"name": "front", "image": "front.jpg", "K": [100, 100, 50, 40]}],
            "boxes": [{"class": "car", "xyz": [1, 2, 3]}],
        }],
    }


def test_validate_profile_normalizes_and_preserves_adapter_metadata():
    profile = _profile()
    normalized = validate_profile(profile)

    assert normalized == {
        "name": "demo_format",
        "description": "Small vendor format",
        "adapter": profile["adapter"],
    }
    assert normalized["adapter"] is not profile["adapter"]

    normalized["adapter"]["notes"].append("changed")
    assert profile["adapter"]["notes"] == ["inferred from two samples"]


def test_profile_level_conventions_merge_with_adapter_without_mutating_input():
    profile = _profile()
    profile["adapter"]["conventions"]["quat_order"] = "xyzw"
    profile["conventions"] = {"time_unit": "us"}
    normalized = validate_profile(profile)

    assert normalized["adapter"]["conventions"] == {"time_unit": "us", "quat_order": "xyzw"}
    assert normalized["conventions"] == {"time_unit": "us"}
    assert profile["adapter"]["conventions"] == {"time_unit": "ms", "quat_order": "xyzw"}
    assert profile["conventions"] == {"time_unit": "us"}


@pytest.mark.parametrize("changes, message", [
    ({"name": ""}, "name"),
    ({"name": "   "}, "name"),
    ({"name": "x" * 121}, "name"),
    ({"name": 3}, "name"),
    ({"description": None}, "description"),
    ({"adapter": None}, "adapter"),
    ({"adapter": {}}, "at least one mapping"),
    ({"adapter": {"fields": []}}, "adapter.fields"),
    ({"adapter": {"fields": {"": "x"}}}, "adapter.fields"),
    ({"adapter": {"frames": []}}, "adapter.frames"),
    ({"adapter": {"cameras": []}}, "adapter.cameras"),
    ({"adapter": {"cameras": {"fields": {}}}}, "cameras.items"),
    ({"adapter": {"lidars": {"items": "lidars[*]", "fields": []}}}, "lidars.fields"),
    ({"adapter": {"annotations": [{"items": "objects[*]", "where": {"x": 3}}]}}, r"annotations\[0\]\.where"),
    ({"adapter": {"fields": {"frame_id": "id"}, "detect": "meta.token"}}, "adapter.detect"),
    ({"adapter": {"fields": {"frame_id": "id"}, "detect": ["meta.token", 2]}}, "adapter.detect"),
    ({"adapter": {"fields": {"frame_id": "id"}, "detect": [""]}}, "adapter.detect"),
    ({"adapter": {"fields": {"frame_id": "id"}, "conventions": []}}, "adapter.conventions"),
    ({"adapter": {"fields": {"frame_id": {"$array": "id"}}}}, r"\$array"),
    ({"adapter": {"fields": {"frame_id": object()}}}, "JSON-compatible"),
    ({"adapter": {"inferred": True, "notes": ["metadata only"]}}, "at least one mapping"),
    ({"conventions": []}, "profile.conventions"),
])
def test_invalid_profiles_raise_clear_value_errors(changes, message):
    profile = _profile()
    profile.update(changes)
    with pytest.raises(ValueError, match=message):
        validate_profile(profile)


def test_validation_rejects_non_json_data_and_handles_metadata_only_adapter():
    with pytest.raises(ValueError, match="JSON-compatible"):
        validate_profile({"name": "bad", "adapter": {"fields": {"value": object()}}})
    with pytest.raises(ValueError, match="NaN or Infinity"):
        validate_profile({"name": "bad", "adapter": {"fields": {"value": float("nan")}}})
    with pytest.raises(ValueError, match="non-string object key"):
        validate_profile({"name": "bad", "adapter": {"fields": {"value": {1: "x"}}}})
    with pytest.raises(ValueError, match="at least one mapping"):
        validate_profile({"name": "metadata", "adapter": {"inferred": True, "notes": []}})


def test_missing_adapter_and_non_object_profile():
    with pytest.raises(ValueError, match="adapter is required"):
        validate_profile({"name": "missing"})
    with pytest.raises(ValueError, match="profile must be an object"):
        validate_profile([])
    with pytest.raises(ValueError, match="adapter must be an object"):
        validate_profile({"name": "bad", "adapter": "not-an-object"})


def test_inferred_adapter_round_trip():
    docs = [
        {"meta": {"token": "a"}, "cameras": [{"id": "front", "file": "a.jpg", "K": [100, 100, 50, 40], "w": 100, "h": 80}],
         "objects": [{"cls": "car", "pos": [1, 2, 3], "dim_wlh": [4, 2, 1.5], "heading": 0.1}]},
        {"meta": {"token": "b"}, "cameras": [{"id": "front", "file": "b.jpg", "K": [100, 100, 50, 40], "w": 100, "h": 80}],
         "objects": [{"cls": "pedestrian", "pos": [5, 6, 7], "dim_wlh": [0.6, 0.5, 1.7], "heading": 1.2}]},
    ]
    adapter = infer(docs)
    assert adapter is not None and adapter.get("inferred") is True

    profile = {"name": "inferred_format", "description": "inferred", "adapter": adapter}
    normalized = validate_profile(profile)
    assert normalized["adapter"]["inferred"] is True
    assert normalized["adapter"]["notes"]
    assert convert_document(docs[0], profile) == apply_adapter(docs[0], normalized["adapter"])

    # A JSON serialization round trip must remain usable as a profile.
    restored = json.loads(json.dumps(normalized))
    assert convert_document(docs[1], restored) == apply_adapter(docs[1], adapter)


def test_conversion_of_simple_mapped_document():
    profile = _profile()
    doc = _document()
    original = json.loads(json.dumps(doc))

    frames = convert_document(doc, profile, source="sample.json")

    assert frames == [{
        "conventions": {"time_unit": "ms"},
        "frame_id": "frame-1",
        "timestamp": 1234,
        "cameras": [{"name": "front", "image": "front.jpg", "intrinsic": [100, 100, 50, 40]}],
        "annotations": [{"type": "box3d", "label": "car", "center": [1, 2, 3]}],
    }]
    assert doc == original


def test_conversion_errors_include_source_and_validate_profile_first():
    bad_profile = {"name": "", "adapter": {}}
    with pytest.raises(ValueError, match="profile.name"):
        convert_document({}, bad_profile, source="bad.json")

    profile = {"name": "bad-path", "adapter": {"frames": "frames[", "fields": {"id": "id"}}}
    with pytest.raises(ValueError, match="bad.json"):
        convert_document({"frames": [{"id": "one"}]}, profile, source="bad.json")

    invalid_regex_profile = {"name": "bad-regex", "adapter": {"fields": {}, "annotations": {
        "items": "objects[*]", "where": {"kind": "["},
    }}}
    with pytest.raises(ValueError, match="bad.json"):
        convert_document({"objects": [{"kind": "car"}]}, invalid_regex_profile, source="bad.json")


def test_generated_script_compiles_and_embeds_only_adapter_data():
    profile = _profile()
    script = generate_script(profile)

    compile(script, "<generated-converter>", "exec")
    namespace = {"__name__": "generated_converter_test"}
    exec(compile(script, "<generated-converter>", "exec"), namespace)
    assert json.loads(namespace["ADAPTER_JSON"]) == validate_profile(profile)["adapter"]
    assert namespace["PROFILE_NAME"] == "demo_format"
    assert namespace["MODULE_NAME"] == "sensorlens.adapter"
    assert "subprocess" not in script
    assert "os.system" not in script
    with pytest.raises(ValueError, match="module"):
        generate_script(profile, module="not a module")
    with pytest.raises(ValueError, match="profile.name"):
        generate_script({"name": "", "adapter": {"fields": {}}})


def test_generated_script_handles_json_scalar_constants_and_string_data(tmp_path):
    profile = {"name": "constants", "adapter": {"fields": {
        "enabled": "=true", "disabled": "=false", "optional": "=null", "angle": "=0.5",
        "text": "=true false null",
    }}}
    script_path = tmp_path / "convert.py"
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    script_path.write_text(generate_script(profile), encoding="utf-8")
    input_path.write_text("{}", encoding="utf-8")

    result = _run_script(script_path, input_path, output_path, cwd=tmp_path, env=_script_env())
    assert result.returncode == 0, result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == [{
        "conventions": {}, "enabled": True, "disabled": False, "optional": None,
        "angle": 0.5, "text": "true false null",
    }]


def test_generated_script_does_not_recursively_substitute_profile_data(tmp_path):
    marker = "__PROFILE_DESCRIPTION_LITERAL__"
    description = "x'); raise RuntimeError('INJECTED'); # " + marker
    profile = {"name": "literal_data", "description": description, "adapter": {
        "fields": {"frame_id": "=id", "text": "=" + marker},
        "notes": [description, "__PROFILE_NAME_LITERAL__", "__MODULE_NAME_LITERAL__"],
    }}
    script_path = tmp_path / "convert.py"
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    script = generate_script(profile)
    compile(script, "<generated-converter>", "exec")
    namespace = {"__name__": "generated_converter_test"}
    exec(compile(script, "<generated-converter>", "exec"), namespace)
    assert namespace["PROFILE_DESCRIPTION"] == description
    assert json.loads(namespace["ADAPTER_JSON"]) == validate_profile(profile)["adapter"]

    script_path.write_text(script, encoding="utf-8")
    input_path.write_text("{}", encoding="utf-8")
    result = _run_script(script_path, input_path, output_path, cwd=tmp_path, env=_script_env())
    assert result.returncode == 0, result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == [{
        "conventions": {}, "frame_id": "id", "text": marker,
    }]


def test_profile_summary_counts_multiple_section_specs():
    profile = {"name": "multi", "adapter": {
        "cameras": [{"items": "a[*]"}, {"items": "b[*]"}],
        "lidars": [{"items": "c[*]"}, {"items": "d[*]"}, {"items": "e[*]"}],
        "annotations": [{"items": "boxes[*]"}, {"items": "lanes[*]"}],
        "detect": ["meta"],
    }}
    summary = profile_summary(profile)
    assert summary["camera_count"] == 2
    assert summary["lidar_count"] == 3
    assert summary["annotation_specs"] == 2
    assert summary["has_detect"] is True


def test_profile_summary_is_ui_friendly_and_validates():
    summary = profile_summary(_profile())

    assert summary == {
        "name": "demo_format",
        "description": "Small vendor format",
        "inferred": True,
        "sections": ["frames", "fields", "cameras", "annotations"],
        "camera_count": 1,
        "lidar_count": 0,
        "annotation_specs": 1,
        "has_detect": False,
        "conventions": {"time_unit": "ms"},
        "notes": ["inferred from two samples"],
    }
    with pytest.raises(ValueError, match="name"):
        profile_summary({"name": "", "adapter": {"fields": {}}})


def _script_env(root=None):
    env = dict(os.environ)
    root = str(root or Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH", "")]))
    return env


def _run_script(script_path, input_path, output_path, *, cwd, env=None):
    return subprocess.run(
        [sys.executable, str(script_path), str(input_path), str(output_path)],
        cwd=cwd, capture_output=True, text=True, timeout=30, check=False, env=env,
    )


def test_generated_script_executes_in_temp_directory(tmp_path):
    profile = _profile()
    script_path = tmp_path / "convert.py"
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "nested" / "output.json"
    script_path.write_text(generate_script(profile), encoding="utf-8")
    input_path.write_text(json.dumps(_document()), encoding="utf-8")

    result = _run_script(script_path, input_path, output_path, cwd=tmp_path, env=_script_env())

    assert result.returncode == 0, result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == convert_document(_document(), profile)
    assert "wrote 1 frame(s)" in result.stdout
    assert not list(output_path.parent.glob("*.tmp"))


def test_generated_script_handles_invalid_input_and_same_path(tmp_path):
    profile = _profile()
    script_path = tmp_path / "convert.py"
    input_path = tmp_path / "input.json"
    script_path.write_text(generate_script(profile), encoding="utf-8")
    input_path.write_text("{not json", encoding="utf-8")
    output_path = tmp_path / "output.json"

    result = _run_script(script_path, input_path, output_path, cwd=tmp_path)
    assert result.returncode != 0
    assert result.stderr.startswith("error:")
    assert "Traceback" not in result.stderr
    assert not output_path.exists()

    same_path = _run_script(script_path, input_path, input_path, cwd=tmp_path)
    assert same_path.returncode != 0
    assert "must differ" in same_path.stderr
    assert input_path.read_text(encoding="utf-8") == "{not json"


def test_generated_script_imports_selected_adapter_module(tmp_path):
    script_path = tmp_path / "convert.py"
    input_path = tmp_path / "input.json"
    output_path = tmp_path / "output.json"
    script_path.write_text(generate_script(_profile(), module="custom.adapter"), encoding="utf-8")
    input_path.write_text(json.dumps(_document()), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    result = _run_script(script_path, input_path, output_path, cwd=tmp_path, env=env)
    assert result.returncode == 1
    assert "No module named 'custom'" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output_path.exists()

    package = tmp_path / "custom"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "adapter.py").write_text("def apply_adapter(doc, adapter):\n    return [{'source': 'custom'}]\n", encoding="utf-8")
    result = _run_script(script_path, input_path, output_path, cwd=tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8")) == [{"source": "custom"}]

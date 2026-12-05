"""Reusable, data-only conversion profiles for SensorLens.

A profile contains a display ``name``, an optional ``description`` and an
``adapter`` (the same mapping understood by :mod:`sensorlens.adapter`).  The
adapter may also carry an optional ``conventions`` mapping.  Profile data is
never evaluated as Python code; adapter constants keep the adapter's ``=``
JSON-or-bare-string syntax.

The command-line script returned by :func:`generate_script` is a single-file
Python 3 program.  It embeds the validated adapter as JSON and delegates the
mapping to ``apply_adapter`` from the requested module (SensorLens by
default), so the conversion semantics stay in one place.
"""
from __future__ import annotations

import json
import keyword
import math
import re
from typing import Any

from .adapter import apply_adapter

_NAME_MAX = 120
_MODULE_MAX = 200
_MAPPING_KEYS = ("frames", "fields", "cameras", "lidars", "annotations")


def _json_clone(value: Any, label: str, *, depth: int = 0) -> Any:
    """Validate and copy plain JSON data without invoking user objects."""
    if depth > 100:
        raise ValueError(f"{label} is nested too deeply")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} must not contain NaN or Infinity")
        return value
    if type(value) is list:
        return [_json_clone(child, f"{label}[{index}]", depth=depth + 1)
                for index, child in enumerate(value)]
    if type(value) is dict:
        out = {}
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError(f"{label} contains a non-string object key")
            out[key] = _json_clone(child, f"{label}.{key}", depth=depth + 1)
        return out
    raise ValueError(f"{label} must contain only JSON-compatible values")


def _json_text(value: Any, label: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{label} must contain only JSON-compatible values: {exc}") from exc


def _valid_module_part(value: str) -> bool:
    return value.isidentifier() and not keyword.iskeyword(value)


def _validate_module(module: Any) -> str:
    if not isinstance(module, str) or not module.strip():
        raise ValueError("module must be a nonempty dotted Python module name")
    module = module.strip()
    if len(module) > _MODULE_MAX or any(not _valid_module_part(part) for part in module.split(".")):
        raise ValueError("module must be a dotted Python module name using valid identifiers")
    return module


def _validate_fields(value: Any, label: str) -> None:
    if not isinstance(value, dict) or any(not key for key in value):
        raise ValueError(f"{label} must be an object with nonempty string targets")


def _validate_section(value: Any, label: str, *, annotation: bool = False) -> None:
    """Validate the structural keys consumed by adapter.apply_adapter."""
    if label == "frames":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("adapter.frames must be a nonempty path string")
        return
    if label == "fields":
        _validate_fields(value, "adapter.fields")
        return

    specs = value if isinstance(value, list) else [value]
    if not specs:
        # An empty annotation list is valid and simply produces no annotations.
        if annotation:
            return
        raise ValueError(f"adapter.{label} must be an object or a nonempty list of objects")
    for index, spec in enumerate(specs):
        where = f"adapter.{label}[{index}]" if isinstance(value, list) else f"adapter.{label}"
        if not isinstance(spec, dict):
            raise ValueError(f"{where} must be an object")
        items = spec.get("items")
        if not isinstance(items, str) or not items.strip():
            raise ValueError(f"{where}.items must be a nonempty path string")
        _validate_fields(spec.get("fields", {}), f"{where}.fields")
        group = spec.get("group")
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError(f"{where}.group must be a nonempty path string when present")
        where_filters = spec.get("where")
        if where_filters is not None:
            if not isinstance(where_filters, dict) or any(
                not key or (pattern is not None and not isinstance(pattern, str))
                for key, pattern in where_filters.items()
            ):
                raise ValueError(f"{where}.where must map path strings to regex strings or null")


def _validate_adapter(adapter: Any) -> dict:
    adapter = _json_clone(adapter, "adapter")
    if not isinstance(adapter, dict):
        raise ValueError("adapter must be an object")
    if not any(key in adapter for key in _MAPPING_KEYS):
        raise ValueError("adapter must define at least one mapping (frames, fields, cameras, lidars, or annotations)")

    if "frames" in adapter:
        _validate_section(adapter["frames"], "frames")
    for section in _MAPPING_KEYS[1:]:
        if section in adapter:
            _validate_section(adapter[section], section, annotation=section == "annotations")

    if "detect" in adapter and (
        not isinstance(adapter["detect"], list)
        or any(not isinstance(path, str) or not path.strip() for path in adapter["detect"])
    ):
        raise ValueError("adapter.detect must be a list of nonempty path strings")
    if "conventions" in adapter and not isinstance(adapter["conventions"], dict):
        raise ValueError("adapter.conventions must be an object")

    # Paths and regular expressions are interpreted by apply_adapter at
    # conversion time.  Validate the reserved JSON mapping forms here.
    def check_mapping(value: Any, label: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if set(value) == {"$array"}:
                    if not isinstance(child, list):
                        raise ValueError(f"{label}.$array must be a list")
                    for index, entry in enumerate(child):
                        check_mapping(entry, f"{label}.$array[{index}]")
                    return
                check_mapping(child, f"{label}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_mapping(child, f"{label}[{index}]")

    check_mapping(adapter.get("fields", {}), "adapter.fields")
    for section in ("cameras", "lidars", "annotations"):
        specs = adapter.get(section, {})
        if isinstance(specs, dict):
            specs = [specs]
        for index, spec in enumerate(specs):
            check_mapping(spec.get("fields", {}), f"adapter.{section}[{index}].fields")
    return adapter


def validate_profile(profile: dict) -> dict:
    """Return a validated, independent profile with normalized metadata.

    ``name`` is trimmed and must contain 1..120 characters.  ``description``
    is an optional string.  Adapter conventions may be supplied in the
    adapter (as in SensorLens's inferred adapters) or at profile level;
    profile-level values override adapter values for conversion.  Extra
    adapter metadata such as ``inferred`` and ``notes`` is preserved.
    """
    profile = _json_clone(profile, "profile")
    if not isinstance(profile, dict):
        raise ValueError("profile must be an object")

    name = profile.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("profile.name must be a nonempty string")
    name = name.strip()
    if len(name) > _NAME_MAX:
        raise ValueError(f"profile.name must be at most {_NAME_MAX} characters")

    description = profile.get("description", "")
    if not isinstance(description, str):
        raise ValueError("profile.description must be a string")
    if "conventions" in profile and not isinstance(profile["conventions"], dict):
        raise ValueError("profile.conventions must be an object")
    if "adapter" not in profile:
        raise ValueError("profile.adapter is required")

    adapter = _validate_adapter(profile["adapter"])
    normalized = {"name": name, "description": description, "adapter": adapter}
    if "conventions" in profile:
        conventions = _json_clone(profile["conventions"], "profile.conventions")
        merged = dict(adapter.get("conventions", {}))
        merged.update(conventions)
        adapter["conventions"] = merged
        normalized["conventions"] = conventions
    return normalized


def convert_document(doc: dict, profile: dict, *, source: str = "") -> list[dict]:
    """Validate a profile and convert one document to canonical frame dicts.

    ``doc`` is normally a JSON object; the underlying adapter also supports a
    top-level list when the profile's ``frames`` path addresses its elements.
    ``source`` is optional diagnostic context included in errors, is not added
    to output, and no file is read.  The input is not mutated.  Mapping errors,
    including invalid paths and regular expressions, are reported as
    ``ValueError`` with the source context.
    """
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    normalized = validate_profile(profile)
    context = f" for {source!r}" if source else ""
    try:
        return apply_adapter(doc, normalized["adapter"])
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, re.error) as exc:
        raise ValueError(f"could not convert{context}: {exc}") from exc


def profile_summary(profile: dict) -> dict:
    """Return a small JSON-compatible description suitable for a UI."""
    normalized = validate_profile(profile)
    adapter = normalized["adapter"]
    annotations = adapter.get("annotations", [])
    sections = [key for key in _MAPPING_KEYS if key in adapter and adapter[key]]
    cameras = adapter.get("cameras")
    lidars = adapter.get("lidars")
    return {
        "name": normalized["name"],
        "description": normalized["description"],
        "inferred": bool(adapter.get("inferred", False)),
        "sections": sections,
        "camera_count": len(cameras) if isinstance(cameras, list) else (1 if cameras else 0),
        "lidar_count": len(lidars) if isinstance(lidars, list) else (1 if lidars else 0),
        "annotation_specs": len(annotations) if isinstance(annotations, list) else 1,
        "has_detect": bool(adapter.get("detect")),
        "conventions": _json_clone(adapter.get("conventions", {}), "adapter.conventions"),
        "notes": _json_clone(adapter.get("notes", []), "adapter.notes"),
    }


# The generated program is standard-library-only apart from the explicitly
# selected adapter module.  ADAPTER_JSON is a JSON string literal, not code.
_SCRIPT_TEMPLATE = r'''#!/usr/bin/env python3
"""Standalone SensorLens conversion script generated by sensorlens.conversion.

Usage:
    python convert.py INPUT.json OUTPUT.json

The adapter is embedded as JSON data.  Mapping is delegated to apply_adapter
from MODULE_NAME; no profile text is evaluated and no shell is invoked.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

ADAPTER_JSON = __ADAPTER_JSON_LITERAL__
PROFILE_NAME = __PROFILE_NAME_LITERAL__
PROFILE_DESCRIPTION = __PROFILE_DESCRIPTION_LITERAL__
MODULE_NAME = __MODULE_NAME_LITERAL__
MAX_JSON_BYTES = 256 * 1024 * 1024


def _read_json(path):
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"input exceeds {MAX_JSON_BYTES} bytes")
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=f"Convert JSON with SensorLens profile {PROFILE_NAME!r}.")
    parser.add_argument("input", type=Path, help="input JSON document")
    parser.add_argument("output", type=Path, help="output JSON list of canonical frames")
    args = parser.parse_args(argv)
    temporary_output = None
    try:
        if args.input.resolve() == args.output.resolve():
            print("error: input and output paths must differ", file=sys.stderr)
            return 2
        adapter = json.loads(ADAPTER_JSON)
        if not isinstance(adapter, dict):
            raise ValueError("embedded adapter must be a JSON object")
        module = importlib.import_module(MODULE_NAME)
        apply_adapter = getattr(module, "apply_adapter", None)
        if not callable(apply_adapter):
            raise ValueError(f"module {MODULE_NAME!r} does not provide callable apply_adapter")
        document = _read_json(args.input)
        frames = apply_adapter(document, adapter)
        if not isinstance(frames, list) or any(not isinstance(frame, dict) for frame in frames):
            raise ValueError("apply_adapter must return a list of frame objects")
        payload = json.dumps(frames, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", delete=False,
            dir=args.output.parent, prefix=args.output.name + ".", suffix=".tmp",
        ) as stream:
            temporary_output = Path(stream.name)
            stream.write(payload)
        temporary_output.replace(args.output)
        temporary_output = None
    except Exception as exc:
        if temporary_output is not None:
            try:
                temporary_output.unlink(missing_ok=True)
            except OSError:
                pass
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(frames)} frame(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def generate_script(profile: dict, *, module: str = "sensorlens.adapter") -> str:
    """Return a single-file Python 3 converter embedding the validated adapter.

    The script imports ``apply_adapter`` from ``module``.  Consequently the
    selected module must be importable when the script runs; the default is
    the installed SensorLens package.  ``module`` is validated as a dotted
    Python module name and is never taken from profile data.
    """
    normalized = validate_profile(profile)
    module = _validate_module(module)
    replacements = {
        "__ADAPTER_JSON_LITERAL__": repr(_json_text(normalized["adapter"], "adapter")),
        "__PROFILE_NAME_LITERAL__": repr(normalized["name"]),
        "__PROFILE_DESCRIPTION_LITERAL__": repr(normalized["description"]),
        "__MODULE_NAME_LITERAL__": repr(module),
    }
    script = re.sub(r"__(?:ADAPTER_JSON|PROFILE_NAME|PROFILE_DESCRIPTION|MODULE_NAME)_LITERAL__",
                    lambda match: replacements[match.group(0)], _SCRIPT_TEMPLATE)
    compile(script, "<sensorlens-conversion>", "exec")
    return script

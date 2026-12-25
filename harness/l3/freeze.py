"""SHA-256 frozen-zone lock for the L3 evolution harness.

The verifier, SQL parser, dataset generator, knowledge dictionaries and (when
supplied) the evaluation split manifest are hashed with SHA-256.  Any change to
a frozen file is detected before every L3 evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

FROZEN_FILES = [
    "harness/verifier/__init__.py",
    "harness/verifier/v0.py",
    "harness/verifier/v1.py",
    "harness/verifier/v2.py",
    "harness/sqlparse/__init__.py",
    "harness/sqlparse/lexer.py",
    "harness/sqlparse/nodes.py",
    "harness/sqlparse/parser.py",
    "harness/dataset.py",
    "knowledge/seer_vars.json",
    "knowledge/seer_overrides.json",
    "knowledge/data_dict.json",
]

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def _relative_key(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def compute_freeze_manifest(root: Path, manifest_path: Path = None,
                            extra_files: list = None) -> dict:
    """Compute SHA-256 hashes of all frozen files.

    ``manifest_path`` (typically the L3 ``split_manifest.json``) and any
    ``extra_files`` are included in the lock when present so the evaluation
    manifest itself cannot be altered during an L3 run.
    """
    root = Path(root) if root is not None else DEFAULT_ROOT
    files: dict = {}
    required = set(FROZEN_FILES)
    for folder in ("harness/verifier", "harness/sqlparse", "knowledge"):
        for path in (root / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                required.add(path.relative_to(root).as_posix())
    for rel in sorted(required):
        files[rel] = _sha256_file(root / rel)
    extra_paths = []
    if manifest_path is not None:
        extra_paths.append(Path(manifest_path))
    if extra_files:
        extra_paths.extend(Path(item) for item in extra_files)
    for path in extra_paths:
        key = _relative_key(root, path)
        files[key] = _sha256_file(path)
    canonical = json.dumps(
        files, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical).hexdigest()
    return {"files": files, "manifest_sha256": manifest_sha256}


def verify_freeze_manifest(root: Path, expected: dict,
                           manifest_path: Path = None,
                           extra_files: list = None) -> tuple:
    """Recompute hashes and return ``(ok, mismatched_files)``."""
    root = Path(root) if root is not None else DEFAULT_ROOT
    if isinstance(expected, dict) and isinstance(expected.get("files"), dict):
        expected_files = expected.get("files") or {}
    elif isinstance(expected, dict):
        expected_files = expected
    else:
        expected_files = {}
    computed = compute_freeze_manifest(
        root, manifest_path=manifest_path, extra_files=extra_files)
    computed_files = computed.get("files") or {}
    mismatched = list(computed_files.keys() - expected_files.keys())
    for rel, wanted in expected_files.items():
        actual = computed_files.get(rel, "")
        if not actual or actual != wanted:
            mismatched.append(rel)
    if not mismatched:
        wanted_manifest = None
        if isinstance(expected, dict):
            wanted_manifest = expected.get("manifest_sha256")
        if wanted_manifest and computed.get("manifest_sha256") != wanted_manifest:
            mismatched.append("manifest_sha256")
    return (len(mismatched) == 0, sorted(mismatched))

"""Test registry and runner (stdlib only)."""
from __future__ import annotations

import importlib
import pkgutil
import sys
import traceback

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def main() -> int:
    package = importlib.import_module("tests")
    for info in pkgutil.iter_modules(package.__path__):
        if info.name.startswith("test_"):
            importlib.import_module(f"tests.{info.name}")
    failures = 0
    for fn in TESTS:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception:
            failures += 1
            print(f"ERR  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failures}/{len(TESTS)} passed")
    return 1 if failures else 0

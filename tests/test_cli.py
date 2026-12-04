import subprocess
import sys

from .helpers import ROOT
from .registry import test


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "harness", *args],
                          cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=120)


@test
def cli_probe_reports_backend():
    result = _run("probe")
    assert result.returncode == 0, result.stderr
    assert '"backend": "scripted"' in result.stdout, result.stdout


@test
def cli_dict_review_lists_low_confidence():
    result = _run("dict", "review")
    assert result.returncode == 0, result.stderr
    assert "variables=168" in result.stdout, result.stdout

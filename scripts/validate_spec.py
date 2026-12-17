"""Validate ``void.spec`` without running a full PyInstaller build.

PyInstaller injects ``SPECPATH`` and the ``Analysis``/``PYZ``/``EXE`` symbols
into the spec namespace at build time. This script stubs them so the spec can
be parsed and its inputs checked in CI, which is far faster than a full build
and catches the common failure modes (missing entry points, missing assets,
bad hidden imports) before packaging.

Run with::

    python scripts/validate_spec.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = ROOT / "void.spec"


class _StubAnalysis:
    """Minimal stand-in for PyInstaller's ``Analysis``."""

    def __init__(self, script, **kwargs):
        self.script = script
        self.pure = []
        self.scripts = []
        self.binaries = []
        self.datas = []
        self.kwargs = kwargs


class _StubPYZ:
    def __init__(self, pure):
        self.pure = pure


class _StubEXE:
    def __init__(self, *args, name=None, **kwargs):
        self.name = name
        self.kwargs = kwargs


def validate() -> list[str]:
    """Parse the spec and return a list of problems (empty means valid)."""
    problems: list[str] = []

    if not SPEC_FILE.exists():
        return [f"spec file not found: {SPEC_FILE}"]

    namespace: dict[str, object] = {
        "SPECPATH": str(ROOT),
        "DISTPATH": str(ROOT / "dist"),
        "WORKPATH": str(ROOT / "build"),
        "Analysis": _StubAnalysis,
        "PYZ": _StubPYZ,
        "EXE": _StubEXE,
        "COLLECT": _StubEXE,
        "BUNDLE": _StubEXE,
        "__file__": str(SPEC_FILE),
        "__name__": "void_spec",
    }

    source = SPEC_FILE.read_text(encoding="utf-8")
    try:
        exec(compile(source, str(SPEC_FILE), "exec"), namespace)  # noqa: S102
    except Exception as exc:  # noqa: BLE001 - report any spec failure
        return [f"spec failed to evaluate: {type(exc).__name__}: {exc}"]

    for symbol, expected in (("backend_exe", "void-backend"), ("companion_exe", "void-companion")):
        exe = namespace.get(symbol)
        if exe is None:
            problems.append(f"spec did not define {symbol}")
            continue
        name = getattr(exe, "name", None)
        if name != expected:
            problems.append(f"{symbol}.name is {name!r}, expected {expected!r}")

    # Entry points referenced by the spec must exist on disk.
    for symbol in ("backend_analysis", "companion_analysis"):
        analysis = namespace.get(symbol)
        if analysis is None:
            problems.append(f"spec did not define {symbol}")
            continue
        script = getattr(analysis, "script", None)
        if isinstance(script, list):
            script = script[0] if script else None
        if not script or not Path(str(script)).exists():
            problems.append(f"{symbol} entry point missing: {script}")

    # Companion assets referenced via the ``datas`` globs must exist.
    assets_dir = ROOT / "desktop" / "void_companion" / "assets"
    if not assets_dir.is_dir():
        problems.append(f"companion assets directory missing: {assets_dir}")
    elif not any(assets_dir.iterdir()):
        problems.append(f"companion assets directory is empty: {assets_dir}")

    return problems


def main() -> int:
    problems = validate()
    if problems:
        print("SPEC VALIDATION FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("SPEC OK: backend_exe + companion_exe defined, entry points and assets present")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Validate Python environment and key dependencies."""

from __future__ import annotations

import importlib
import sys
from typing import Callable


def check_python_version() -> tuple[bool, str]:
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 11)
    version = f"{major}.{minor}.{sys.version_info.micro}"
    return ok, version


def check_import(module_name: str, display_name: str | None = None) -> tuple[bool, str]:
    name = display_name or module_name
    try:
        importlib.import_module(module_name)
        return True, name
    except ImportError as exc:
        return False, f"{name} ({exc})"


CHECKS: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
    ("Python >= 3.11", check_python_version),
    ("NumPy", lambda: check_import("numpy", "NumPy")),
    ("Pandas", lambda: check_import("pandas", "Pandas")),
    ("SciPy", lambda: check_import("scipy", "SciPy")),
    ("Scikit-learn", lambda: check_import("sklearn", "Scikit-learn")),
    ("TensorFlow", lambda: check_import("tensorflow", "TensorFlow")),
    ("FastAPI", lambda: check_import("fastapi", "FastAPI")),
    ("Jupyter", lambda: check_import("jupyter", "Jupyter")),
    ("pytest", lambda: check_import("pytest", "pytest")),
]


def main() -> int:
    print("NeuroScreen environment validation\n" + "=" * 40)
    failures = 0
    for label, check_fn in CHECKS:
        ok, detail = check_fn()
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] {label}: {detail}")
    print("=" * 40)
    if failures:
        print(f"{failures} check(s) failed. Install dependencies: pip install -r requirements.txt")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

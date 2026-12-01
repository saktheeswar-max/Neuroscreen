#!/usr/bin/env python3
"""Create a consistent online backup of the local SQLite database."""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "backend" / "neuroscreen.db"
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "backend" / "database_backups"


def backup_sqlite(source_path: Path, backup_dir: Path) -> Path:
    if not source_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {source_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    dest = backup_dir / f"{source_path.stem}_{stamp}.db"

    with sqlite3.connect(source_path) as src, sqlite3.connect(dest) as dst:
        src.backup(dst)

    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Back up NeuroScreen SQLite DB.")
    parser.add_argument("--source", type=Path, default=DEFAULT_DB)
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    args = parser.parse_args()

    out = backup_sqlite(args.source, args.dest_dir)
    print(f"Backup created: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

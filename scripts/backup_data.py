"""
backup_data.py
==============
Creates a full disaster-recovery backup on the host disk:
  1. Requests an official Qdrant collection snapshot for 'resumes' and downloads it
     into jd-matcher/backups/qdrant/.
  2. Copies jd-matcher/data/audit_logs.db and ats_parser/data/parser_audit_logs.db
     into jd-matcher/backups/sqlite/.

Run anytime manually or via daily cron:
  /home/intileo/Desktop/jd-matcher/venv/bin/python /home/intileo/Desktop/jd-matcher/scripts/backup_data.py
"""

import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "resumes")
BACKUP_ROOT = BASE_DIR / "backups"
QDRANT_BACKUP_DIR = BACKUP_ROOT / "qdrant"
SQLITE_BACKUP_DIR = BACKUP_ROOT / "sqlite"

ATS_PARSER_DB = Path("/home/intileo/Desktop/python-based-parser/ats_parser/data/parser_audit_logs.db")
JD_MATCHER_DB = BASE_DIR / "data" / "audit_logs.db"


def backup_qdrant_snapshot(stamp: str) -> Path:
    QDRANT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    resp = requests.post(f"{QDRANT_URL}/collections/{COLLECTION_NAME}/snapshots", timeout=120)
    resp.raise_for_status()
    snap_name = resp.json()["result"]["name"]

    dl = requests.get(f"{QDRANT_URL}/collections/{COLLECTION_NAME}/snapshots/{snap_name}", stream=True, timeout=300)
    dl.raise_for_status()
    dest = QDRANT_BACKUP_DIR / f"{stamp}_{snap_name}"
    with open(dest, "wb") as f:
        for chunk in dl.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    return dest


def backup_sqlite_db(src: Path, label: str, stamp: str) -> Path | None:
    if not src.exists():
        return None
    SQLITE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dest = SQLITE_BACKUP_DIR / f"{stamp}_{label}.db"
    src_conn = sqlite3.connect(str(src), timeout=30.0)
    dst_conn = sqlite3.connect(str(dest))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dest


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    qdrant_file = backup_qdrant_snapshot(stamp)
    print(f"✓ Qdrant snapshot saved: {qdrant_file} ({qdrant_file.stat().st_size / (1024*1024):.2f} MB)")

    for src, label in ((JD_MATCHER_DB, "audit_logs"), (ATS_PARSER_DB, "parser_audit_logs")):
        out = backup_sqlite_db(src, label, stamp)
        if out:
            print(f"✓ SQLite backup saved: {out} ({out.stat().st_size / 1024:.1f} KB)")
        else:
            print(f"- Skipped (not created yet): {src}")


if __name__ == "__main__":
    main()

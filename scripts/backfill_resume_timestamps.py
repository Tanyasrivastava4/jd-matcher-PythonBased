"""
backfill_resume_timestamps.py
=============================
Idempotently stamps existing Qdrant resume points (and flat_json backups)
with current UTC arrival/update timestamps and creates the numeric payload
index on `resume_updated_ts` for fast freshness filtering.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http import models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "resumes"
FLAT_JSON_DIRS = [
    Path("/home/intileo/Desktop/jd-matcher/flat_json"),
    Path("/home/intileo/Desktop/python-based-parser/ats_parser/flat_json"),
]


def backfill_timestamps(force: bool = False):
    client = QdrantClient(url=QDRANT_URL)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    now_ts = round(now_dt.timestamp(), 3)

    # Ensure FLOAT payload index exists for fast range filtering
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="resume_updated_ts",
        field_schema=models.PayloadSchemaType.FLOAT,
        wait=True,
    )

    updated_count = 0
    skipped_count = 0
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break

        for pt in points:
            p = pt.payload or {}
            if not force and p.get("resume_updated_ts") is not None and p.get("resume_updated_at"):
                skipped_count += 1
                continue

            ts_payload = {
                "resume_arrived_at": p.get("resume_arrived_at") or now_iso,
                "resume_updated_at": p.get("resume_updated_at") or now_iso,
                "resume_updated_ts": p.get("resume_updated_ts") if p.get("resume_updated_ts") is not None else now_ts,
            }
            client.set_payload(
                collection_name=COLLECTION_NAME,
                payload=ts_payload,
                points=[pt.id],
            )
            for flat_dir in FLAT_JSON_DIRS:
                if flat_dir.exists():
                    for jf in flat_dir.glob(f"{pt.id}_*_flat.json"):
                        try:
                            data = json.loads(jf.read_text(encoding="utf-8"))
                            if isinstance(data, dict):
                                data.update(ts_payload)
                                jf.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
                        except Exception:
                            pass
            updated_count += 1

        if next_offset is None:
            break
        offset = next_offset

    print(f"Timestamp backfill complete: updated={updated_count}, skipped={skipped_count}, stamp={now_iso} (ts={now_ts})")


if __name__ == "__main__":
    backfill_timestamps()

"""
assign_client_ids.py
====================
Creates KEYWORD payload indexes on `creator_id` (Admin) and `client_id` (Recruiter)
in Qdrant (`resumes` collection) and splits existing resume points 50/50 across
`creator_1` (recruiters `client_1`, `client_2`) and `creator_2` (recruiters
`client_3`, `client_4`) for end-to-end testing.
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List
from qdrant_client import QdrantClient
from qdrant_client.http import models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "resumes")
FLAT_JSON_DIRS = [
    Path("/home/intileo/Desktop/jd-matcher/flat_json"),
    Path("/home/intileo/Desktop/python-based-parser/ats_parser/flat_json"),
]


def assign_tenant_ids(creators: List[str], force: bool = True) -> None:
    if len(creators) < 2:
        raise ValueError("Provide at least 2 creator IDs for splitting")

    client = QdrantClient(url=QDRANT_URL)
    for field in ("creator_id", "client_id"):
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )

    all_points = []
    offset = None
    while True:
        pts, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not pts:
            break
        all_points.extend(pts)
        if next_offset is None:
            break
        offset = next_offset

    all_points.sort(key=lambda p: int(p.id) if isinstance(p.id, int) else str(p.id))
    total = len(all_points)
    chunk = math.ceil(total / len(creators))

    # Map each admin bucket to 2 sample recruiters for multi-recruiter testing
    recruiter_map: Dict[str, List[str]] = {
        creators[0]: ["client_1", "client_2"],
        creators[1]: ["client_3", "client_4"],
    }
    for extra_idx in range(2, len(creators)):
        recruiter_map[creators[extra_idx]] = [f"client_{extra_idx * 2 + 1}", f"client_{extra_idx * 2 + 2}"]

    summary: Dict[str, Dict[str, int]] = {}
    skipped = 0

    for idx, pt in enumerate(all_points):
        payload = pt.payload or {}
        if not force and payload.get("creator_id") and payload.get("client_id"):
            skipped += 1
            continue

        bucket = min(idx // chunk, len(creators) - 1)
        target_creator = creators[bucket]
        pos_in_bucket = idx - (bucket * chunk)
        recs = recruiter_map[target_creator]
        target_client = recs[pos_in_bucket % len(recs)]

        client.set_payload(
            collection_name=COLLECTION_NAME,
            payload={"creator_id": target_creator, "client_id": target_client},
            points=[pt.id],
        )
        for flat_dir in FLAT_JSON_DIRS:
            if flat_dir.exists():
                for jf in flat_dir.glob(f"{pt.id}_*_flat.json"):
                    try:
                        data = json.loads(jf.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            data["creator_id"] = target_creator
                            data["client_id"] = target_client
                            jf.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass

        summary.setdefault(target_creator, {})
        summary[target_creator][target_client] = summary[target_creator].get(target_client, 0) + 1

    print(f"Tenant ID assignment complete across {total} Qdrant points: {summary} (skipped={skipped})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign creator_id & client_id evenly across existing Qdrant resumes")
    parser.add_argument("--creators", nargs="+", default=["creator_1", "creator_2"], help="Creator (Admin) IDs to split resumes across")
    parser.add_argument("--no-force", action="store_true", help="Skip points that already have creator_id and client_id")
    args = parser.parse_args()
    assign_tenant_ids(args.creators, force=not args.no_force)

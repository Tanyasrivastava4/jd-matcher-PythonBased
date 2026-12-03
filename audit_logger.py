"""
audit_logger.py
===============
Lightweight, permanent Search & Resume Ingestion Audit Logger using SQLite (WAL mode)
and disk archiving for uploaded JD documents.

Designed for early-production observability (3-6+ months retention with no auto-purge)
so teams can inspect real recruiter searches, parsed filters, matched candidates,
empty/irrelevant queries, and resume ingestion errors.
"""

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def _safe_filename(filename: Optional[str]) -> str:
    """Strips directory components to prevent path traversal."""
    if not filename:
        return "jd_document"
    clean = Path(filename).name.strip()
    return clean or "jd_document"


class AuditLogger:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / "data"
        self.logs_dir = self.base_dir / "logs"
        self.jd_archive_dir = self.logs_dir / "jds"
        self.db_path = self.data_dir / "audit_logs.db"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jd_archive_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS search_logs (
                    search_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    client_ip TEXT,
                    source_file TEXT,
                    saved_jd_path TEXT,
                    jd_sha256 TEXT,
                    extraction_method TEXT,
                    jd_text TEXT,
                    jd_title TEXT,
                    role_source TEXT,
                    target_role_input TEXT,
                    experience_input TEXT,
                    additional_info_input TEXT,
                    exclude_keywords_input TEXT,
                    mandatory_skills_input TEXT,
                    limit_requested INTEGER,
                    enable_rerank INTEGER,
                    experience_filter_json TEXT,
                    demographics_filter_json TEXT,
                    exclusions_json TEXT,
                    jd_qualifications_json TEXT,
                    total_matches INTEGER,
                    relevant_matches INTEGER,
                    all_irrelevant INTEGER,
                    candidates_json TEXT,
                    total_time_ms REAL,
                    embed_time_ms REAL,
                    search_time_ms REAL,
                    rerank_time_ms REAL,
                    error_detail TEXT,
                    match_mode TEXT DEFAULT 'db_search',
                    freshness_filter_json TEXT,
                    client_id TEXT,
                    creator_id TEXT
                );
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(search_logs)").fetchall()}
            if "match_mode" not in cols:
                conn.execute("ALTER TABLE search_logs ADD COLUMN match_mode TEXT DEFAULT 'db_search';")
            if "freshness_filter_json" not in cols:
                conn.execute("ALTER TABLE search_logs ADD COLUMN freshness_filter_json TEXT;")
            if "client_id" not in cols:
                conn.execute("ALTER TABLE search_logs ADD COLUMN client_id TEXT;")
            if "creator_id" not in cols:
                conn.execute("ALTER TABLE search_logs ADD COLUMN creator_id TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_search_logs_created_at ON search_logs (created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_search_logs_client_id ON search_logs (client_id, created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_search_logs_creator_id ON search_logs (creator_id, created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_search_logs_irrelevant ON search_logs (all_irrelevant, created_at DESC);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS resume_upload_logs (
                    upload_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    client_ip TEXT,
                    file_name TEXT,
                    point_id INTEGER,
                    resolved_name TEXT,
                    total_experience REAL,
                    designations_json TEXT,
                    skills_count INTEGER,
                    email TEXT,
                    mobile_number TEXT,
                    update_reasons_json TEXT,
                    parsing_time_seconds REAL,
                    status TEXT NOT NULL,
                    error_detail TEXT,
                    client_id TEXT,
                    creator_id TEXT,
                    resume_id TEXT
                );
                """
            )
            u_cols = {r[1] for r in conn.execute("PRAGMA table_info(resume_upload_logs)").fetchall()}
            if "client_id" not in u_cols:
                conn.execute("ALTER TABLE resume_upload_logs ADD COLUMN client_id TEXT;")
            if "creator_id" not in u_cols:
                conn.execute("ALTER TABLE resume_upload_logs ADD COLUMN creator_id TEXT;")
            if "resume_id" not in u_cols:
                conn.execute("ALTER TABLE resume_upload_logs ADD COLUMN resume_id TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_resume_upload_created_at ON resume_upload_logs (created_at DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_resume_upload_resume_id ON resume_upload_logs (resume_id, created_at DESC);"
            )
            conn.commit()

    def archive_jd_file(
        self, search_id: str, filename: Optional[str], content: Optional[bytes]
    ) -> tuple[Optional[str], Optional[str]]:
        """Saves uploaded JD bytes permanently under logs/jds/YYYY-MM-DD/."""
        if not content:
            return None, None
        now = datetime.now(timezone.utc)
        date_dir = self.jd_archive_dir / now.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)

        safe_name = _safe_filename(filename)
        dest_path = date_dir / f"{search_id}_{safe_name}"
        dest_path.write_bytes(content)

        sha256 = hashlib.sha256(content).hexdigest()
        rel_path = str(dest_path.relative_to(self.base_dir))
        return rel_path, sha256

    def log_search(
        self,
        *,
        search_id: Optional[str] = None,
        client_ip: Optional[str] = None,
        source_file: Optional[str] = None,
        jd_file_bytes: Optional[bytes] = None,
        extraction_method: Optional[str] = None,
        jd_text: str = "",
        jd_title: Optional[str] = None,
        role_source: Optional[str] = None,
        target_role_input: str = "",
        experience_input: str = "",
        additional_info_input: str = "",
        exclude_keywords_input: str = "",
        mandatory_skills_input: str = "",
        limit_requested: int = 10,
        enable_rerank: bool = True,
        experience_filter: Optional[Dict[str, Any]] = None,
        demographics_filter: Optional[Dict[str, Any]] = None,
        exclusions: Optional[Dict[str, Any]] = None,
        jd_qualifications: Optional[List[str]] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
        total_time_ms: float = 0.0,
        embed_time_ms: float = 0.0,
        search_time_ms: float = 0.0,
        rerank_time_ms: float = 0.0,
        error_detail: Optional[str] = None,
        match_mode: str = "db_search",
        freshness_filter: Optional[Dict[str, Any]] = None,
        client_id: Optional[str] = None,
        creator_id: Optional[str] = None,
    ) -> str:
        sid = search_id or str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        saved_jd_path, jd_sha256 = self.archive_jd_file(sid, source_file, jd_file_bytes)

        cand_list = candidates or []
        relevant_cands = [
            c
            for c in cand_list
            if (c.get("match_score", 0) or 0) >= 35
            and (c.get("score_breakdown") or {}).get("tier") != "Irrelevant Domain"
        ]
        all_irrelevant = 1 if (len(cand_list) > 0 and len(relevant_cands) == 0) or (len(cand_list) == 0 and not error_detail) else 0

        compact_candidates = [
            {
                "rank": c.get("rank"),
                "id": c.get("id"),
                "resume_id": c.get("resume_id"),
                "name": c.get("name"),
                "file_name": c.get("file_name"),
                "total_experience": c.get("total_experience"),
                "match_score": c.get("match_score"),
                "raw_score": c.get("raw_score"),
                "cross_encoder_score": c.get("cross_encoder_score"),
                "score_breakdown": c.get("score_breakdown"),
                "matched_skills": c.get("matched_skills"),
                "designations": (c.get("designations") or [])[:4],
            }
            for c in cand_list
        ]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO search_logs (
                    search_id, created_at, client_ip, source_file, saved_jd_path, jd_sha256,
                    extraction_method, jd_text, jd_title, role_source,
                    target_role_input, experience_input, additional_info_input,
                    exclude_keywords_input, mandatory_skills_input,
                    limit_requested, enable_rerank,
                    experience_filter_json, demographics_filter_json,
                    exclusions_json, jd_qualifications_json,
                    total_matches, relevant_matches, all_irrelevant,
                    candidates_json, total_time_ms, embed_time_ms,
                    search_time_ms, rerank_time_ms, error_detail, match_mode, freshness_filter_json, client_id, creator_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    created_at,
                    client_ip,
                    source_file,
                    saved_jd_path,
                    jd_sha256,
                    extraction_method,
                    jd_text,
                    jd_title,
                    role_source,
                    target_role_input,
                    experience_input,
                    additional_info_input,
                    exclude_keywords_input,
                    mandatory_skills_input,
                    int(limit_requested),
                    1 if enable_rerank else 0,
                    json.dumps(experience_filter) if experience_filter is not None else None,
                    json.dumps(demographics_filter) if demographics_filter is not None else None,
                    json.dumps(exclusions) if exclusions is not None else None,
                    json.dumps(jd_qualifications) if jd_qualifications is not None else None,
                    len(cand_list),
                    len(relevant_cands),
                    all_irrelevant,
                    json.dumps(compact_candidates),
                    total_time_ms,
                    embed_time_ms,
                    search_time_ms,
                    rerank_time_ms,
                    error_detail,
                    match_mode,
                    json.dumps(freshness_filter) if freshness_filter is not None else None,
                    client_id,
                    creator_id,
                ),
            )
            conn.commit()
        return sid

    def log_resume_upload(
        self,
        *,
        client_ip: Optional[str] = None,
        file_name: Optional[str] = None,
        point_id: Optional[int] = None,
        resolved_name: Optional[str] = None,
        total_experience: Optional[float] = None,
        designations: Optional[List[str]] = None,
        skills_count: Optional[int] = None,
        email: Optional[str] = None,
        mobile_number: Optional[str] = None,
        update_reasons: Optional[List[str]] = None,
        parsing_time_seconds: Optional[float] = None,
        status: str = "success",
        error_detail: Optional[str] = None,
        client_id: Optional[str] = None,
        creator_id: Optional[str] = None,
        resume_id: Optional[str] = None,
    ) -> str:
        uid = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resume_upload_logs (
                    upload_id, created_at, client_ip, file_name, point_id, resolved_name,
                    total_experience, designations_json, skills_count, email, mobile_number,
                    update_reasons_json, parsing_time_seconds, status, error_detail, client_id, creator_id, resume_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    created_at,
                    client_ip,
                    file_name,
                    point_id,
                    resolved_name,
                    total_experience,
                    json.dumps(designations or []),
                    skills_count,
                    email,
                    mobile_number,
                    json.dumps(update_reasons or []),
                    parsing_time_seconds,
                    status,
                    error_detail,
                    client_id,
                    creator_id,
                    resume_id,
                ),
            )
            conn.commit()
        return uid

    def list_searches(
        self,
        limit: int = 50,
        offset: int = 0,
        only_irrelevant: bool = False,
        client_id: Optional[str] = None,
        creator_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clauses = []
        params: List[Any] = []
        if only_irrelevant:
            clauses.append("all_irrelevant = 1")
        if client_id:
            clauses.append("client_id = ?")
            params.append(client_id)
        if creator_id:
            clauses.append("creator_id = ?")
            params.append(creator_id)
        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM search_logs {where_clause}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT search_id, created_at, client_ip, source_file, saved_jd_path,
                       extraction_method, jd_title, role_source,
                       target_role_input, experience_input, additional_info_input,
                       exclude_keywords_input, mandatory_skills_input,
                       experience_filter_json, demographics_filter_json,
                       exclusions_json, total_matches, relevant_matches, all_irrelevant,
                       candidates_json, total_time_ms, error_detail, match_mode,
                       freshness_filter_json, client_id, creator_id
                FROM search_logs
                {where_clause}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()

        items = []
        for r in rows:
            cands = json.loads(r["candidates_json"]) if r["candidates_json"] else []
            items.append(
                {
                    "search_id": r["search_id"],
                    "created_at": r["created_at"],
                    "client_ip": r["client_ip"],
                    "source_file": r["source_file"],
                    "saved_jd_path": r["saved_jd_path"],
                    "extraction_method": r["extraction_method"],
                    "jd_title": r["jd_title"],
                    "role_source": r["role_source"],
                    "inputs": {
                        "target_role": r["target_role_input"],
                        "experience": r["experience_input"],
                        "additional_info": r["additional_info_input"],
                        "exclude_keywords": r["exclude_keywords_input"],
                        "mandatory_skills": r["mandatory_skills_input"],
                    },
                    "experience_filter": json.loads(r["experience_filter_json"]) if r["experience_filter_json"] else None,
                    "demographics_filter": json.loads(r["demographics_filter_json"]) if r["demographics_filter_json"] else None,
                    "exclusions": json.loads(r["exclusions_json"]) if r["exclusions_json"] else None,
                    "total_matches": r["total_matches"],
                    "relevant_matches": r["relevant_matches"],
                    "all_irrelevant": bool(r["all_irrelevant"]),
                    "top_candidates": [
                        {
                            "rank": c.get("rank"),
                            "id": c.get("id"),
                            "resume_id": c.get("resume_id"),
                            "name": c.get("name"),
                            "match_score": c.get("match_score"),
                            "total_experience": c.get("total_experience"),
                            "tier": (c.get("score_breakdown") or {}).get("tier"),
                        }
                        for c in cands[:5]
                    ],
                    "total_time_ms": r["total_time_ms"],
                    "error_detail": r["error_detail"],
                    "match_mode": r["match_mode"] or "db_search",
                    "freshness_filter": json.loads(r["freshness_filter_json"]) if r["freshness_filter_json"] else None,
                    "client_id": r["client_id"],
                    "creator_id": r["creator_id"],
                }
            )
        return {"total": total, "limit": limit, "offset": offset, "searches": items}

    def get_search(self, search_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM search_logs WHERE search_id = ?", (search_id,)
            ).fetchone()
        if not r:
            return None
        return {
            "search_id": r["search_id"],
            "created_at": r["created_at"],
            "client_ip": r["client_ip"],
            "source_file": r["source_file"],
            "saved_jd_path": r["saved_jd_path"],
            "jd_sha256": r["jd_sha256"],
            "extraction_method": r["extraction_method"],
            "jd_text": r["jd_text"],
            "jd_title": r["jd_title"],
            "role_source": r["role_source"],
            "inputs": {
                "target_role": r["target_role_input"],
                "experience": r["experience_input"],
                "additional_info": r["additional_info_input"],
                "exclude_keywords": r["exclude_keywords_input"],
                "mandatory_skills": r["mandatory_skills_input"],
                "limit_requested": r["limit_requested"],
                "enable_rerank": bool(r["enable_rerank"]),
            },
            "experience_filter": json.loads(r["experience_filter_json"]) if r["experience_filter_json"] else None,
            "demographics_filter": json.loads(r["demographics_filter_json"]) if r["demographics_filter_json"] else None,
            "exclusions": json.loads(r["exclusions_json"]) if r["exclusions_json"] else None,
            "jd_qualifications": json.loads(r["jd_qualifications_json"]) if r["jd_qualifications_json"] else [],
            "total_matches": r["total_matches"],
            "relevant_matches": r["relevant_matches"],
            "all_irrelevant": bool(r["all_irrelevant"]),
            "candidates": json.loads(r["candidates_json"]) if r["candidates_json"] else [],
            "timings": {
                "total_time_ms": r["total_time_ms"],
                "embed_time_ms": r["embed_time_ms"],
                "search_time_ms": r["search_time_ms"],
                "rerank_time_ms": r["rerank_time_ms"],
            },
            "error_detail": r["error_detail"],
            "match_mode": r["match_mode"] or "db_search",
            "freshness_filter": json.loads(r["freshness_filter_json"]) if r["freshness_filter_json"] else None,
            "client_id": r["client_id"],
            "creator_id": r["creator_id"],
        }

    def list_uploads(
        self,
        limit: int = 50,
        offset: int = 0,
        only_errors: bool = False,
        client_id: Optional[str] = None,
        creator_id: Optional[str] = None,
        resume_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clauses = []
        params: List[Any] = []
        if only_errors:
            clauses.append("status = 'error'")
        if client_id:
            clauses.append("client_id = ?")
            params.append(client_id)
        if creator_id:
            clauses.append("creator_id = ?")
            params.append(creator_id)
        if resume_id:
            clauses.append("resume_id = ?")
            params.append(resume_id)
        where_clause = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM resume_upload_logs {where_clause}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT * FROM resume_upload_logs
                {where_clause}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "uploads": [
                {
                    "upload_id": r["upload_id"],
                    "created_at": r["created_at"],
                    "client_ip": r["client_ip"],
                    "creator_id": r["creator_id"],
                    "client_id": r["client_id"],
                    "resume_id": r["resume_id"],
                    "file_name": r["file_name"],
                    "point_id": r["point_id"],
                    "resolved_name": r["resolved_name"],
                    "total_experience": r["total_experience"],
                    "designations": json.loads(r["designations_json"]) if r["designations_json"] else [],
                    "skills_count": r["skills_count"],
                    "email": r["email"],
                    "mobile_number": r["mobile_number"],
                    "update_reasons": json.loads(r["update_reasons_json"]) if r["update_reasons_json"] else [],
                    "parsing_time_seconds": r["parsing_time_seconds"],
                    "status": r["status"],
                    "error_detail": r["error_detail"],
                }
                for r in rows
            ],
        }

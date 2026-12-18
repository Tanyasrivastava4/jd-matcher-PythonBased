"""
main.py
=======
FastAPI Application for ATS Job Description (JD) to Resume Matching.
Powered by Qdrant Vector Database, FastEmbed (BAAI/bge-small-en-v1.5, ONNX Runtime),
and pure Python ATS extraction engine.
"""

import os
import sys
import io
import re
import time
import json
import math
import uuid
import secrets
import tempfile
import httpx
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any, Set

import numpy as np
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

from qdrant_client import QdrantClient
from qdrant_client.http import models
from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv(override=True)

# Import ATS Resume Parser & Real-Time Qdrant Sync Engine
sys.path.insert(0, "/home/intileo/Desktop/python-based-parser/ats_parser")
from run_pipeline import process_resume
from qdrant_sync import (
    build_candidate_search_text,
    ensure_creator_id_index,
    normalize_client_id,
    sanitize_client_dir,
)
from audit_logger import AuditLogger
from jd_structured_extractor import extract_structured_jd

def parse_demographic_criteria(text: Optional[str]) -> Dict[str, Any]:
    """
    Parses recruiter notes or JD text for explicit gender and age filtering requirements.
    Avoids false positives from Equal Opportunity Employer (EEO) disclaimers.
    Handles multi-line recruiter instructions with arbitrary natural phrasings.
    E.g.:
      - 'female candidates only, age below 35' -> {'gender': 'female', 'max_age': 35.0}
      - 'Candidate should be female, age 25-30, 4-7 yrs experience' -> {'gender': 'female', 'min_age': 25.0, 'max_age': 30.0}
      - 'Looking for a male candidate, age max 38 years' -> {'gender': 'male', 'max_age': 38.0}
      - 'Gender: Female, Age: 24-28 yrs' -> {'gender': 'female', 'min_age': 24.0, 'max_age': 28.0}
    """
    if not text or not text.strip():
        return {}
    res = {}

    # Strip EEO disclaimers to prevent false triggers on statements like 'equal opportunity employer welcoming women...'
    cleaned = re.sub(r"equal\s+opportunity\s+employer.*?(\n\n|$)", "", text, flags=re.I | re.DOTALL)
    cleaned = re.sub(r"affirmative\s+action.*?(\n\n|$)", "", cleaned, flags=re.I | re.DOTALL)

    # 1. Gender detection (Robust natural language across sentences and lines)
    g_match = re.search(
        r"\b(?:(?:gender|sex)\s*[:\-–—]\s*(female|male|women|men)|"
        r"(?:prefer|preferably|preference\s+for|seeking|looking\s+for|need|want|hiring)\s+(?:a\s+)?(female|male|women|men)|"
        r"(?:candidate|applicant|person|individual)?\s*(?:must|should|needs?\s+to)\s+be\s+(?:a\s+)?(female|male|women|men)|"
        r"\b(female|male)\s+(?:candidates?|applicants?|profile|professionals?)|"
        r"\b(female|women|male|men)\s+(?:only|preferred)\b|"
        r"\b(?:only)\s+(female|women|male|men)\b)",
        cleaned, re.I
    )
    if g_match:
        matched_str = next(g for g in g_match.groups() if g is not None).lower()
        res["gender"] = "female" if ("fem" in matched_str or "wom" in matched_str) else "male"

    # 2. Age Range: e.g. 'age: 25-35', 'age 25 to 35', 'age between 25 and 35', '25-30 years of age'
    m_range = re.search(
        r"\b(?:age\s*(?:criteria|limit|requirement)?\s*[:\-–—]?\s*|age\s+between\s+|between\s+)(\d{2})\s*(?:-|to|and)\s*(\d{2})(?:\s*(?:years?\s*(?:of\s+age|old)?|yrs?\s*(?:old)?|age))?\b",
        cleaned, re.I
    )
    if not m_range:
        m_range = re.search(
            r"\b(\d{2})\s*(?:-|to|and)\s*(\d{2})\s*(?:years?\s*(?:of\s+age|old)|yrs?\s*old|years?\s*age)\b",
            cleaned, re.I
        )
    if m_range:
        v1, v2 = float(m_range.group(1)), float(m_range.group(2))
        if 18 <= v1 <= 75 and 18 <= v2 <= 75:
            res["min_age"] = min(v1, v2)
            res["max_age"] = max(v1, v2)

    # 3. Age bounds (below / above / max / up to / should not exceed / not more than)
    if "min_age" not in res and "max_age" not in res:
        m_below = re.search(
            r"\b(?:age\s*(?:limit|criteria)?\s*[:\-–—]?\s*(?:is\s+)?(?:not\s+exceeding|should\s+not\s+exceed|not\s+more\s+than|below|<|under|less\s+than|<=|max|maximum|up\s+to|upto)\s*|max\s*age\s*[:\-–—]?\s*)(\d{2})\b",
            cleaned, re.I
        )
        if m_below:
            v = float(m_below.group(1))
            if 18 <= v <= 75:
                res["max_age"] = v

        m_above = re.search(
            r"\b(?:age\s*(?:limit|criteria)?\s*[:\-–—]?\s*(?:is\s+)?(?:above|>|greater\s+than|>=|min|minimum|at\s*least|more\s+than)\s*|min\s*age\s*[:\-–—]?\s*)(\d{2})\b",
            cleaned, re.I
        )
        if m_above:
            v = float(m_above.group(1))
            if 18 <= v <= 75:
                res["min_age"] = v

    return res


def clean_out_age_expressions(text: str) -> str:
    """
    Strips or masks out age-related phrasing before extracting experience to prevent
    age expressions like 'Age: 24-28 yrs' or 'max age 35' from colliding with experience ranges.
    Requires explicit age markers ('age', 'of age', 'old') so experience ranges like
    '12-15 years' or '10-12 yrs' are never stripped.
    """
    if not text:
        return ""
    t = text
    # 1. Age range with mandatory 'age' prefix: 'age 24-28', 'age: 24-28 yrs', 'age between 25 and 35 years'
    t = re.sub(
        r"\bage\s*(?:(?:criteria|limit|requirement|range)\s*)?(?:[:\-–—]\s*|\bbetween\s+|\bis\s+|\s+)\d{2}\s*(?:[\-–—]|to|and)\s*\d{2}(?:\s*(?:years?|yrs?)(?:\s*(?:of\s+age|old))?|\s*age)?\b",
        " ", t, flags=re.I
    )
    # 2. Age range/value with mandatory 'of age' / 'old' / 'age' suffix: '25-30 years of age', '28 yrs of age', '25 to 30 years old'
    t = re.sub(
        r"\b(?:between\s+)?\d{2}(?:\s*(?:[\-–—]|to|and)\s*\d{2})?\s*(?:years?|yrs?)\s*(?:of\s+age|old|age)\b",
        " ", t, flags=re.I
    )
    # 3. Single age bounds with mandatory 'age' prefix: 'max age 35', 'age limit 30', 'age below 35', 'age not exceeding 32', 'age up to 30', 'age 28 yrs', 'age: 30'
    t = re.sub(
        r"\b(?:age\s*(?:limit|criteria|range)?\s*[:\-–—]?\s*(?:is\s+)?(?:not\s+exceeding|should\s+not\s+exceed|not\s+more\s+than|below|<|under|less\s+than|<=|max|maximum|up\s+to|upto|above|>|greater\s+than|>=|min|minimum|at\s*least|more\s+than)?\s*|max\s*age\s*[:\-–—]?\s*|min\s*age\s*[:\-–—]?\s*)\d{2}\s*(?:years?\s*(?:of\s+age|old)?|yrs?\s*(?:old)?)?\b",
        " ", t, flags=re.I
    )
    return t


def parse_exclusion_terms(exclude_keywords: Optional[str], additional_info: Optional[str]) -> List[str]:
    """
    Extracts negative / exclusion terms from the dedicated 'exclude_keywords' input field
    and/or natural language exclusion phrases in 'additional_info'.
    Examples:
      - 'Nepal, PHP, Accenture' -> ['Nepal', 'PHP', 'Accenture']
      - 'Candidate should not be from Nepal or worked in Nepal' -> ['Nepal']
      - 'Exclude: TCS, Infosys' -> ['TCS', 'Infosys']
    """
    terms = set()
    # 1. Dedicated input field
    if exclude_keywords and exclude_keywords.strip():
        parts = re.split(r"[,;\n|]+", exclude_keywords.strip())
        for p in parts:
            clean = p.strip()
            if clean and len(clean) >= 2:
                terms.add(clean)

    # 2. Extract from additional_info if present
    if additional_info and additional_info.strip():
        text = additional_info.strip()
        # Pattern 1: 'exclude: Nepal, PHP' or 'excluding TCS, Wipro' or 'do not include Contractor'
        for m in re.finditer(r"\b(?:exclude|excluding|exclusion|do\s+not\s+include)\s*[:\-–—]?\s*([^.\n;]+)", text, re.I):
            matched = m.group(1).strip()
            for part in re.split(r"[,;/]+|(?:\s+and\s+)", matched):
                clean = re.sub(r"\b(candidates?|profiles?|resumes?)\b", "", part, flags=re.I).strip()
                if clean and len(clean) >= 2 and clean.lower() not in ["candidates", "resumes", "profiles"]:
                    terms.add(clean)

        # Pattern 2: 'should not be from Nepal or worked in Nepal' / 'not from Nepal'
        for m in re.finditer(r"\b(?:should\s+not\s+be\s+from|must\s+not\s+be\s+from|not\s+from|not\s+worked\s+in|should\s+not\s+have\s+worked\s+in)\s+([^.\n;]+)", text, re.I):
            matched = m.group(1).strip()
            for part in re.split(r"\b(?:or\s+worked\s+in|or|and|nor)\b", matched, flags=re.I):
                clean = part.strip()
                if clean and len(clean) >= 2:
                    terms.add(clean)

    # Filter out stopwords
    stopwords = {"a", "an", "the", "any", "all", "of", "in", "at", "from", "to", "for", "with", "candidate", "candidates"}
    final_terms = []
    for t in sorted(terms):
        cleaned_term = " ".join([w for w in t.split() if w.lower() not in stopwords])
        if cleaned_term and len(cleaned_term) >= 2:
            final_terms.append(cleaned_term)
    return list(dict.fromkeys(final_terms))


def check_candidate_excluded(payload: dict, exclusion_terms: List[str]) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Checks if a candidate's profile matches any exclusion term.
    Returns: (is_excluded, matched_term, matched_detail)
    """
    if not exclusion_terms or not payload:
        return False, None, None

    for term in exclusion_terms:
        # Special support for country demonyms like Nepal -> Nepali, Nepalese, Kathmandu
        if term.lower() == "nepal":
            pat = re.compile(r"\b(?:nepal|nepali|nepalese|kathmandu)\b", re.IGNORECASE)
        else:
            pat = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)

        # 1. Nationality / Citizenship / Location
        for f in ["nationality", "citizenship", "location"]:
            v = payload.get(f)
            if v and isinstance(v, str) and pat.search(v):
                return True, term, f"{f.capitalize()}: {v}"

        # 2. Work Experience (Role, Company, Responsibilities)
        we_list = payload.get("work_experience") or []
        for we in we_list:
            if isinstance(we, dict):
                c = we.get("company") or ""
                r = we.get("role") or ""
                if pat.search(c) or pat.search(r):
                    return True, term, f"Company/Role: {r} @ {c}"
                for resp in (we.get("responsibilities") or []):
                    if pat.search(str(resp)):
                        return True, term, f"Work: {str(resp)[:50]}..."

        # 3. Company details list
        for line in (payload.get("company_details") or []):
            if pat.search(str(line)):
                return True, term, f"Company History: {str(line)[:50]}..."

        # 4. Education & Degrees
        for edu in (payload.get("EDUCATION") or []) + (payload.get("degree") or []):
            if pat.search(str(edu)):
                return True, term, f"Education: {str(edu)[:50]}..."

        # 5. Skills
        for s in (payload.get("skills") or []):
            if pat.search(str(s)):
                return True, term, f"Skill: {s}"

        # 6. Designations
        for d in (payload.get("designation") or []):
            if pat.search(str(d)):
                return True, term, f"Designation: {d}"

        # 7. Summary
        summary = payload.get("summary") or ""
        if summary and pat.search(summary):
            return True, term, f"Summary mentioning '{term}'"

        # 8. Languages & Achievements
        for lang in (payload.get("languages") or []):
            if pat.search(str(lang)):
                return True, term, f"Language: {lang}"
        for ach in (payload.get("Achievements") or []):
            if pat.search(str(ach)):
                return True, term, f"Profile note: {str(ach)[:50]}..."

        # 9. Fallback raw text
        raw_text = payload.get("raw_text") or payload.get("text") or ""
        if raw_text and pat.search(raw_text):
            return True, term, f"Content mentioning '{term}'"

    return False, None, None


BAD_NAME_KEYWORDS = {
    'marital', 'status', 'ctc', 'present', 'overview', 'tech', 'skills', 'certification', 
    'salesforce', 'curriculum', 'vitae', 'resume', 'profile', 'summary', 'experience',
    'education', 'declaration', 'personal', 'details', 'objective', 'candidate', 'none', 
    'null', 'technically', 'family', 'white belt', 'six sigma', 'employement', 'employment',
    'contact', 'job overview', 'job description', 'description', 'email', 'email-', 'reference', 
    'proficient', 'bfsi', 'docker', 'chatbot', 'vmionit', 's hr p', 'recently', 'joined', 'working',
    # Job duties, action tasks, verbs
    'automate', 'tasks', 'task', 'administration', 'systems', 'system', 'management',
    'operations', 'architecture', 'engineering', 'development', 'maintenance', 'implementation',
    'implementing', 'designing', 'monitoring', 'administering', 'consultant', 'specialist',
    'developer', 'engineer', 'architect', 'analyst', 'lead', 'executive', 'manager', 'head',
    'director', 'officer', 'trainer', 'trainee', 'intern', 'associate', 'practitioner',
    # Tech acronyms & frameworks
    'bi mobile', 'power bi', 'bi', 'mobile', 'cloud', 'azure', 'aws', 'sql', 'dax', 'figma', 'tableau',
    'devops', 'react', 'full stack', 'frontend', 'backend', 'telecom', 'network', 'security',
    'cyber', 'soc', 'audit', 'delivery', 'financial', 'banking', 'refinery', 'equipment',
    'failure', 'prediction', 'solutions', 'services', 'technology', 'technologies',
    'limited', 'ltd', 'pvt', 'inc', 'corp', 'corporation', 'bank', 'company', 'indusind',
    # Non-name headers & locations
    'doc wa', 'wa', 'doc', 'pragati ki nayi pehchaan', 'nayi pehchaan', 'muzaffarpur bihar',
    'buxar bihar', 'bihar', 'address sagwar', 'address', 'personal details', 'family details',
    'ii family details', 'letter of engagement', 'fixed term', 'signature', 'refinery equipment failure prediction',
    'permanent address', 'talent acquisition', 'procurement and supply', 'statutory audit', 'information security',
    'mtandt limited', 'nangloi delhi', 'delhi', 'mumbai', 'pune', 'in international', 'mba in'
}

COMMON_SURNAMES_REGEX = (
    r"^(.*)(shaikh|singh|sharma|kumar|verma|gupta|patel|shah|jain|tiwari|pandey|mishra|"
    r"yadav|agarwal|agrawal|khandelwal|singhal|bisht|rawat|joshi|bhatia|shukla|tripathi|"
    r"mandal|kumari|kaur|ali|khan|ahmed|ansari|giri|dwivedi|dubey|nandwadekar|sarode|kumawat|"
    r"choudhary|chowdhury|das|sen|ghosh|mukherjee|banerjee|nair|pillai|reddy|rao|naidu)$"
)


def clean_extracted_name(name: str) -> str:
    if not name:
        return ""
    words = [w.capitalize() for w in name.strip().split() if w]
    return " ".join(words)


def is_bad_candidate_name(name: str) -> bool:
    if not name:
        return True
    low = name.strip().lower()
    if low in ["none", "null", "candidate", ""]:
        return True
    toks = low.split()
    if len(toks) > 4 or len(toks) < 1:
        return True
    if len(toks) >= 4 and all(len(t) == 1 for t in toks):
        return True
    if any(t in ["hr", "hrp"] for t in toks):
        return True
    if bool(re.search(r"[^a-zA-Z\s.\'-]", name)):
        return True
    if len(low) < 3:
        return True

    for k in BAD_NAME_KEYWORDS:
        if " " in k:
            if k in low:
                return True
        else:
            if re.search(r"\b" + re.escape(k) + r"\b", low):
                return True
    return False


def extract_name_from_filename(filename: str) -> str:
    if not filename:
        return ""
    stem = filename.rsplit(".", 1)[0]

    # Skip generic camera, WhatsApp, scanner, screenshot, placeholder, or numeric document names
    if re.match(r"^(?:DOC|IMG|VID|WA|WP|SCAN|SCANNER|SCREENSHOT|CAMSCANNER|DOCUMENT|NEW|TEMP|IMAGE|FILE|DESKTOP|UNTITLED|PROJECT|AREA)[\d\-_.]", stem, re.I):
        return ""
    if re.match(r"^(?:PROJECT|RESUME|CV|BIODATA|DOCUMENT|FILE|AREA[-_ ]SALES[-_ ]MANAGER)[\d\-_.]*$", stem, re.I):
        return ""
    if re.match(r"^[\d\-_.]+$", stem):
        return ""

    m_proj = re.search(r"Project Details[- ]+([A-Za-z ]+)", stem, re.I)
    if m_proj:
        return clean_extracted_name(m_proj.group(1))

    # Strip known document prefixes & parentheticals
    stem = re.sub(r"^(?:CV|Resume|Biodata)[\s_–—|-]+", "", stem, flags=re.I).strip()
    stem = re.sub(r"^(?:CS|CA|Dr|Mr|Mrs|Ms|Officer)\s*[-:]?\s*", "", stem, flags=re.I).strip()
    stem = re.sub(r"\(.*?\)", "", stem).strip()

    # 1. Pattern: Naukri_FirstNameLastName[... or Naukri_FirstName_LastName...
    m_naukri = re.match(r"Naukri_([A-Za-z]+)(?:\[.*)?$", stem)
    if m_naukri:
        raw = m_naukri.group(1)
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
        return clean_extracted_name(spaced)
        
    if "__" in stem:
        stem = stem.split("__")[0]

    parts = re.split(r"[_–—|]+", stem)
    stop_words = {
        "resume", "cv", "intileo", "technologies", "technology", "llp", "pvt", "ltd", 
        "stonex", "stonelam", "gia", "gt", "rbm", "pune", "smfg", "mis", "updated", 
        "latest", "final", "gad", "uk", "aud", "am1", "am2", "am", "ludhiana", "data", 
        "engineer", "full", "stack", "developer", "architect", "manager", "solution", 
        "no", "contact", "opex", "jd", "desktop", "associate", "operations", "senior", 
        "lead", "executive", "hr", "hrbp", "gm", "audit", "finance", "project", "salesforce", 
        "dev", "consultant", "specialist", "analyst", "vp", "avp", "officer", "trainee",
        "power", "bi", "react", "reactnative", "native", "vice", "president", "cmo", "ui", "ux",
        "seo", "sr", "jr", "bm", "hamirpur", "appsec", "doc", "docx", "pdf", "cvs", "cvv",
        "learning", "development", "ta", "mishr", "young", "newer", "addedskills", "word"
    }

    cand_words = []
    for part in parts:
        p_clean = re.sub(r"^(?:JD|CA|CS|Dr|Mr|Mrs|Ms)\s*[-:]?\s*", "", part.strip(), flags=re.I).strip()
        if not p_clean:
            continue
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", p_clean)
        words = re.split(r"[\s\-]+", spaced)
        
        has_stop = False
        part_valid = []
        for w in words:
            w_clean = re.sub(r"[^a-zA-Z]", "", w)
            if not w_clean or w_clean.lower() in stop_words:
                has_stop = True
                break
            part_valid.append(w_clean)
            
        if has_stop:
            if not cand_words and part_valid:
                cand_words.extend(part_valid)
            break
        cand_words.extend(part_valid)
        if len(cand_words) >= 4:
            break
            
    if 1 <= len(cand_words) <= 4:
        return clean_extracted_name(" ".join(cand_words[:4]))
        
    all_words = stem.replace("_", " ").replace("-", " ").split()
    cand_words = []
    for w in all_words:
        w_clean = re.sub(r"[^a-zA-Z]", "", w)
        if not w_clean or w_clean.lower() in stop_words:
            if len(cand_words) >= 2:
                break
            else:
                continue
        cand_words.append(w_clean)
        if len(cand_words) == 3:
            break
    if 1 <= len(cand_words) <= 3:
        return clean_extracted_name(" ".join(cand_words))
        
    return ""


def extract_name_from_email(email: Optional[str]) -> str:
    if not email:
        return ""
    candidates = []
    for em in email.split("/"):
        em = em.strip().split(",")[0].strip()
        if "@" not in em:
            continue
        user_part, domain_part = em.split("@", 1)
        user_clean = re.sub(r"\d+", "", user_part)
        
        # Check separated by dots/hyphens/underscores
        parts = re.split(r"[\._\-]+", user_clean)
        valid_parts = [p.capitalize() for p in parts if len(p) >= 2 and p.isalpha() and p.lower() not in {"gmail", "yahoo", "mail", "resume", "outlook"}]
        if 2 <= len(valid_parts) <= 3:
            prio = 2 if any(d in domain_part.lower() for d in ["gmail", "yahoo", "hotmail", "outlook"]) else 1
            candidates.append((prio, " ".join(valid_parts)))
            continue
            
        # Check joined first+last name using common surnames
        m_sur = re.match(COMMON_SURNAMES_REGEX, user_clean, re.I)
        if m_sur:
            f, s = m_sur.group(1), m_sur.group(2)
            if len(f) >= 3 and len(s) >= 3 and f.isalpha() and s.isalpha():
                prio = 2 if any(d in domain_part.lower() for d in ["gmail", "yahoo", "hotmail", "outlook"]) else 1
                candidates.append((prio, f"{f.capitalize()} {s.capitalize()}"))
                
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return ""


def resolve_candidate_display_name(raw_name: Optional[str], file_name: Optional[str], email: Optional[str], text: str = "") -> str:
    clean_raw = str(raw_name or "").strip()
    clean_raw = re.sub(r"^(?:[A-Za-z]\s+)?(?:CA|CS|Dr|Mr|Mrs|Ms)\.?\s+", "", clean_raw, flags=re.I).strip()
    
    bad = is_bad_candidate_name(clean_raw)
    fn_name = extract_name_from_filename(file_name or "")
    em_name = extract_name_from_email(email or "")
    
    # If raw_name is bad, try fn_name, then text, then em_name
    if bad:
        if fn_name and not is_bad_candidate_name(fn_name):
            return fn_name
        if text:
            m = re.search(r"\bDear\s+([A-Z][a-z]+)\b", text)
            dear_name = m.group(1) if m else ""
            for line in text.splitlines()[:20]:
                line = line.strip()
                if re.match(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}$", line):
                    if not is_bad_candidate_name(line):
                        if dear_name and dear_name.lower() in line.lower():
                            return line
                        if not dear_name:
                            return line
            if dear_name and not is_bad_candidate_name(dear_name):
                return dear_name
        if em_name and not is_bad_candidate_name(em_name):
            return em_name
        return clean_raw if clean_raw and clean_raw.lower() != "none" else "Candidate"
        
    # If raw_name is single word (e.g. "Pallavi" or "Alok"), expand if fn_name or em_name matches
    toks = clean_raw.split()
    if len(toks) == 1:
        if fn_name and len(fn_name.split()) >= 2 and not is_bad_candidate_name(fn_name):
            return fn_name
        if em_name and len(em_name.split()) >= 2 and not is_bad_candidate_name(em_name):
            return em_name
            
    return clean_raw

# Directories
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
RESUMES_DIR = BASE_DIR / "resumes"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
audit_logger = AuditLogger(BASE_DIR)
ADMIN_LOG_KEY = os.getenv("ADMIN_LOG_KEY", "").strip()


def verify_admin_log_access(request: Request) -> None:
    """
    Restricts internal audit log endpoints strictly to the server admin:
      - If ADMIN_LOG_KEY is configured in .env: requires matching X-Admin-Key header or ?admin_key= query param.
      - Otherwise: allows ONLY direct localhost connections (127.0.0.1 / ::1) with no reverse-proxy headers.
    """
    if ADMIN_LOG_KEY:
        provided = (request.headers.get("x-admin-key") or request.query_params.get("admin_key") or "").strip()
        if not provided or not secrets.compare_digest(provided, ADMIN_LOG_KEY):
            raise HTTPException(status_code=403, detail="Audit logs are restricted to admin only.")
        return

    client_ip = request.client.host if request.client else ""
    has_proxy_hdr = bool(request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip"))
    if client_ip not in ("127.0.0.1", "::1") or has_proxy_hdr:
        raise HTTPException(
            status_code=403,
            detail="Audit logs are restricted to localhost/admin only. Set ADMIN_LOG_KEY in .env for remote admin access."
        )


def _extract_param(request: Request, explicit_val: Optional[str], header_name: str, *query_keys: str) -> Optional[str]:
    for candidate in ([explicit_val] + [request.query_params.get(k) for k in query_keys] + [request.headers.get(header_name)]):
        clean = normalize_client_id(candidate)
        if clean:
            return clean
    return None


def resolve_tenant_creator_id(
    request: Request,
    raw_creator_id: Optional[str] = None,
) -> str:
    """
    Resolves and enforces strict Admin creatorId / creator_id tenant isolation.
    - Reads raw_creator_id, ?creatorId=, ?creator_id=, or X-Creator-Id header.
    - Raises 400 when missing or wildcarded so cross-admin leakage is impossible.
    """
    clean = _extract_param(request, raw_creator_id, "x-creator-id", "creatorId", "creator_id")
    if not clean or clean.lower() in ("__all__", "all"):
        raise HTTPException(
            status_code=400,
            detail="creatorId (Admin ID) is required for strict tenant isolation."
        )
    return clean


def resolve_required_upload_tenants(
    request: Request,
    raw_creator_id: Optional[str] = None,
    raw_client_id: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Enforces creatorId (Admin) on uploads and extracts optional clientId (Recruiter)."""
    eff_creator = resolve_tenant_creator_id(request, raw_creator_id)
    clean_client = _extract_param(request, raw_client_id, "x-client-id", "clientId", "client_id")
    if clean_client and clean_client.lower() in ("__all__", "all"):
        clean_client = None
    return eff_creator, clean_client


def _clean_optional_id(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def resolve_optional_resume_id(
    request: Request,
    *explicit_vals: Optional[str],
) -> Optional[str]:
    """Extracts optional CRM resumeid (accepts resumeid, resumeId, resume_id, or X-Resume-Id)."""
    for v in explicit_vals:
        cleaned = _clean_optional_id(v)
        if cleaned is not None:
            return cleaned
    for qk in ("resumeid", "resumeId", "resume_id"):
        cleaned = _clean_optional_id(request.query_params.get(qk))
        if cleaned is not None:
            return cleaned
    return _clean_optional_id(request.headers.get("x-resume-id"))


def _parse_resume_id_sequence(raw_items: List[str]) -> List[Optional[str]]:
    parsed: List[Optional[str]] = []
    for raw in raw_items:
        s = (raw or "").strip()
        if not s:
            continue
        if s.startswith("["):
            try:
                arr = json.loads(s)
                if isinstance(arr, list):
                    for x in arr:
                        parsed.append(_clean_optional_id(x))
                    continue
            except Exception:
                pass
        if "," in s:
            for part in s.split(","):
                parsed.append(_clean_optional_id(part))
        else:
            parsed.append(_clean_optional_id(s))
    return parsed


def _extract_batch_resume_ids(
    request: Request,
    form_data: Any,
    count: int,
    scalar_fallback: Optional[str] = None,
    explicit_list_fallback: Optional[str] = None,
) -> List[Optional[str]]:
    """Extracts per-file CRM resumeids for multi-file upload / direct-match endpoints."""
    raw_list: List[str] = []
    for key in ("resumeids", "resumeIds", "resume_ids", "resumeid", "resumeId", "resume_id"):
        vals = form_data.getlist(key) if (form_data is not None and hasattr(form_data, "getlist")) else []
        if vals:
            raw_list = [str(v) for v in vals if v is not None]
            break
    if not raw_list and explicit_list_fallback:
        raw_list = [explicit_list_fallback]
    if not raw_list:
        for key in ("resumeids", "resumeIds", "resume_ids"):
            qv = request.query_params.get(key)
            if qv:
                raw_list = [qv]
                break

    seq = _parse_resume_id_sequence(raw_list) if raw_list else []
    if len(seq) == 1 and count == 1:
        return [seq[0]]
    if seq:
        return [seq[i] if i < len(seq) else None for i in range(count)]
    if count == 1 and scalar_fallback:
        return [scalar_fallback]
    return [None] * count


def get_client_points_count(creator_id: Optional[str] = None, client_id: Optional[str] = None) -> int:
    """Returns Qdrant point count scoped by creator_id (Admin) and optionally client_id (Recruiter)."""
    if not qdrant_client:
        return 0
    try:
        must = []
        if creator_id:
            must.append(models.FieldCondition(key="creator_id", match=models.MatchValue(value=creator_id)))
        if client_id:
            must.append(models.FieldCondition(key="client_id", match=models.MatchValue(value=client_id)))
        if must:
            res = qdrant_client.count(
                collection_name=COLLECTION_NAME,
                count_filter=models.Filter(must=must),
                exact=True,
            )
            return int(res.count or 0)
        col_info = qdrant_client.get_collection(COLLECTION_NAME)
        return int(col_info.points_count or 0)
    except Exception:
        return 0

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
ATS_PARSER_URL = os.getenv("ATS_PARSER_URL", "http://localhost:8000").rstrip("/")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "resumes")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "jinaai/jina-embeddings-v2-small-en")
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "ms-marco-TinyBERT-L-2-v2")


async def _delegate_resumes_to_ats_parser(
    file_entries: List[Tuple[str, bytes, Optional[str]]],
    creator_id: str,
    client_id: Optional[str] = None,
    resume_ids: Optional[List[Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Option A Single-Writer Delegation: forwards Qdrant resume ingestion exclusively to
    ats_parser (/api/v1/parse-batch) so only one service allocates Point IDs and writes to Qdrant.
    """
    multipart_files = [
        ("files", (fname, content, ctype or "application/octet-stream"))
        for fname, content, ctype in file_entries
    ]
    form_data: Dict[str, Any] = {"creatorId": creator_id}
    if client_id:
        form_data["clientId"] = client_id
    if resume_ids and any(r is not None for r in resume_ids):
        form_data["resumeids"] = json.dumps([r if r else "" for r in resume_ids])

    target_url = f"{ATS_PARSER_URL}/api/v1/parse-batch"
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(
                target_url,
                params={"wait": "true", "duplicate_policy": "smart_sync"},
                files=multipart_files,
                data=form_data,
            )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Option A single-writer mode is active: ats_parser service is not reachable at {ATS_PARSER_URL}. "
                f"Start ats_parser or upload resumes directly to {ATS_PARSER_URL}/api/v1/parse-resume or /api/v1/parse-batch. ({exc})"
            ),
        )

    if resp.status_code >= 400:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except Exception:
            pass
        raise HTTPException(status_code=resp.status_code, detail=detail)

    data = resp.json()
    raw_cands = data.get("candidates") or []
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for c in raw_cands:
        key = str(c.get("source_file") or c.get("file_name") or "")
        by_name.setdefault(key, []).append(c)

    ordered: List[Dict[str, Any]] = []
    for fname, _, _ in file_entries:
        bucket = by_name.get(fname)
        if bucket:
            ordered.append(bucket.pop(0))
        else:
            ordered.append({"source_file": fname, "batch_status": "failed", "error": "Missing candidate result from ats_parser"})
    return ordered

# Generic soft skills & buzzwords excluded from technical scoring and matched-skill highlights
GENERIC_SOFT_SKILLS = {
    # Communication
    "communication", "verbal communication", "written communication", "communication skills",
    "effective communication", "interpersonal skills", "presentation skills", "public speaking",
    "active listening", "storytelling",

    # Leadership & Teamwork
    "leadership", "team leadership", "leadership skills", "teamwork", "team collaboration",
    "cross-functional collaboration", "collaboration", "collaborative", "team player",
    "team building", "team management", "people management", "mentoring", "coaching",
    "supervision", "delegation",

    # General Attributes & Work Traits
    "problem solving", "analytical thinking", "critical thinking", "creative problem solving",
    "adaptability", "flexibility", "agility", "resilience", "time management", "multitasking",
    "prioritization", "work ethic", "fast learner", "quick learner", "self motivated",
    "detail oriented", "attention to detail", "decision making", "conflict resolution",
    "stress management", "emotional intelligence", "hardworking", "punctuality",
    "organizational skills", "interpersonal", "positive attitude", "negotiation skills",
    "relationship building"
}

app = FastAPI(
    title="AI Job Description & Resume Matcher",
    description="Production-grade ATS Matcher using Qdrant Vector DB, FastEmbed & FlashRank (ONNX Runtime CPU)",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Global models initialized on startup
qdrant_client: Optional[QdrantClient] = None
embed_model: Optional[TextEmbedding] = None
ranker: Optional[Ranker] = None


@app.on_event("startup")
def startup_event():
    global qdrant_client, embed_model, ranker
    print("Connecting to Qdrant at", QDRANT_URL)
    qdrant_client = QdrantClient(url=QDRANT_URL)
    try:
        ensure_creator_id_index(qdrant_client)
    except Exception as idx_err:
        print(f"⚠️ Warning ensuring Qdrant payload indexes: {idx_err}")

    print(f"Loading FastEmbed model '{EMBED_MODEL_NAME}' (ONNX Runtime CPU)...")
    t0 = time.perf_counter()
    embed_model = TextEmbedding(model_name=EMBED_MODEL_NAME, max_length=2048)
    embed_model.model.tokenizer.enable_truncation(max_length=2048)
    print(f"✓ Embed model loaded in {time.perf_counter() - t0:.2f}s")

    print(f"Loading FlashRank Cross-Encoder '{RERANK_MODEL_NAME}' (ONNX Runtime CPU)...")
    t1 = time.perf_counter()
    ranker = Ranker(model_name=RERANK_MODEL_NAME, cache_dir=str(MODELS_DIR))
    print(f"✓ Cross-Encoder Re-ranker loaded in {time.perf_counter() - t1:.2f}s")


def extract_text_from_upload(filename: str, content: bytes) -> Tuple[str, str]:
    """
    Extracts raw text from an uploaded JD file.
    Supports:
      - Digital PDF (PyMuPDF native text extraction)
      - Scanned / Image PDF (PyMuPDF rendering + Tesseract OCR fallback)
      - Direct images (.png, .jpg, .jpeg, .jfif, .webp, .tiff) via Tesseract OCR
      - Word documents (.docx, .doc via python-docx / LibreOffice)
      - Plain text (.txt, .md)
    Returns:
      (extracted_text, extraction_method)
    """
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        import fitz
        from PIL import Image
        import pytesseract

        doc = fitz.open(stream=content, filetype="pdf")
        text_parts = []

        # 1. Try digital text extraction first
        for page in doc:
            t = page.get_text().strip()
            if t:
                text_parts.append(t)

        full_text = "\n\n".join(text_parts).strip()

        # 2. If scanned / image PDF (less than 40 chars digital text), run OCR on all pages
        if len(full_text) < 40 and len(doc) > 0:
            ocr_parts = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = pytesseract.image_to_string(img).strip()
                if ocr_text:
                    ocr_parts.append(ocr_text)
            full_text = "\n\n".join(ocr_parts).strip()
            return full_text, "Scanned PDF (Tesseract OCR Engine)"

        return full_text, "Digital PDF (Native Vector Text)"

    elif ext in [".png", ".jpg", ".jpeg", ".jfif", ".webp", ".tiff"]:
        from PIL import Image
        import pytesseract

        img = Image.open(io.BytesIO(content))
        text = pytesseract.image_to_string(img).strip()
        return text, "Image Document (Tesseract OCR Engine)"

    elif ext in [".docx"]:
        import docx
        doc = docx.Document(io.BytesIO(content))
        text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        return text.strip(), "Word Document (.docx)"

    elif ext in [".doc"]:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_doc = Path(tmpdir) / "temp.doc"
            tmp_doc.write_bytes(content)
            try:
                subprocess.run(
                    ["soffice", "--headless", "--convert-to", "docx", str(tmp_doc), "--outdir", tmpdir],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15
                )
                converted_docx = Path(tmpdir) / "temp.docx"
                if converted_docx.exists():
                    import docx
                    d = docx.Document(str(converted_docx))
                    text = "\n".join([p.text for p in d.paragraphs if p.text.strip()])
                    return text.strip(), "Word Document (.doc Converted)"
            except Exception:
                pass
        return content.decode("utf-8", errors="ignore").strip(), "Word Document (.doc Raw)"

    elif ext in [".txt", ".md"]:
        return content.decode("utf-8", errors="ignore").strip(), "Plain Text Document"

    else:
        raise ValueError(
            f"Unsupported JD file format: {ext}. "
            "Supported formats: PDF (Digital & Scanned), DOCX, DOC, TXT, PNG, JPG, JPEG, JFIF, WEBP."
        )


def extract_experience_from_text(text: str) -> Tuple[Optional[float], Optional[float], str]:
    """
    Parses natural language experience strings typed by recruiters:
    e.g. '0-1', '2+', '5-10yr', '2-6', '3 yrs', 'min 4 years', 'freshers', 'up to 5 yrs'.
    Handles standard hyphens (-), en-dashes (–), em-dashes (—), and 'to'.
    """
    if not text:
        return None, None, ""
    s = text.strip().lower()

    if s in ["any", "all", "none", "na", "n/a", "no filter"]:
        return None, None, "Any Experience"

    # Fresher check
    if re.search(r"\b(freshers?|entry\s*level|trainee|intern)\b", s):
        return 0.0, 1.0, "0-1 years (Fresher/Entry)"

    dash_re = r"(?:[\-–—‒―−]|to)"

    # Range: '0-1', '2-5', '2–6', '5-10yr', '5-10 yrs', '5 to 10 years', '(4-6) years'
    for m in re.finditer(r"[\(\[]?\s*(\d+(?:\.\d+)?)\s*" + dash_re + r"\s*(\d+(?:\.\d+)?)\s*[\)\]]?\s*(?:years?|yrs?)?", s):
        mn, mx = float(m.group(1)), float(m.group(2))
        # Guard against calendar years (e.g. 2015-16, 2021-2024)
        if mn <= 35.0 and mx <= 35.0 and mn <= mx:
            return mn, mx, f"{mn} - {mx} years"

    # Plus: '2+', '2 +', '3+ yr', '5+ yrs'
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)?", s)
    if m:
        mn = float(m.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    # Min / At least: 'min 3', 'at least 4 yrs'
    m = re.search(r"(?:min|minimum|at\s*least|more\s*than|over|>=|>)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?", s)
    if m:
        mn = float(m.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    # Max / Up to: 'max 4', 'up to 3 yrs', '<=5', '<5'
    m = re.search(r"(?:max|maximum|up\s*to|upto|<=|<)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?", s)
    if m:
        mx = float(m.group(1))
        if mx <= 35.0:
            return 0.0, mx, f"Up to {mx} years"

    # Single number: '3', '3yr', '3 yrs', '3 years'
    m = re.search(r"^(\d+(?:\.\d+)?)\s*(?:years?|yrs?)?$", s)
    if m:
        mn = float(m.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    return None, None, ""


def extract_experience_from_jd(jd_text: str) -> Tuple[Optional[float], Optional[float], str]:
    """
    Auto-detects experience requirements from full Job Description text.
    Handles ranges ('3-5 years', '2–6 Years', '(4 – 6) years'), plus ('2+ years'), min ('at least 4 years'), and freshers.
    Supports all Unicode dash variations (hyphen, en-dash, em-dash) and multi-line headers ('Experience \n 2–6 Years').
    Avoids false positives from calendar years (2015-16), version numbers (Python 3.10), or shift hours (24/7).
    """
    if not jd_text:
        return None, None, ""
    text = jd_text.lower()
    dash_re = r"(?:[\-–—‒―−]|to)"

    # Priority 1: Explicit total/overall/relevant experience
    for p1 in re.finditer(r"(?:total|overall|relevant)\s+experience\s*(?:of|is|:|-)?\s*[\(\[]?\s*(\d+(?:\.\d+)?)\s*" + dash_re + r"\s*(\d+(?:\.\d+)?)\s*[\)\]]?\s*(?:years?|yrs?)?", text):
        mn, mx = float(p1.group(1)), float(p1.group(2))
        if mn <= 35.0 and mx <= 35.0 and mn <= mx:
            return mn, mx, f"{mn} - {mx} years"

    for p1_plus in re.finditer(r"(?:total|overall|relevant)\s+experience\s*(?:of|is|:|-)?\s*(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)?", text):
        mn = float(p1_plus.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    # Priority 2: Experience field: 'experience: 3-5 yrs', 'Experience \n 2–6 Years', 'Experience - 2 to 4'
    for p2 in re.finditer(r"\bexperience\s*(?:[:\-–—\n]|\s+)\s*[\(\[]?\s*(\d+(?:\.\d+)?)\s*" + dash_re + r"\s*(\d+(?:\.\d+)?)\s*[\)\]]?\s*(?:years?|yrs?)?", text):
        mn, mx = float(p2.group(1)), float(p2.group(2))
        if mn <= 35.0 and mx <= 35.0 and mn <= mx:
            return mn, mx, f"{mn} - {mx} years"

    for p2_plus in re.finditer(r"\bexperience\s*(?:[:\-–—\n]|\s+)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)?", text):
        mn = float(p2_plus.group(1))
        if 0 < mn <= 35.0:
            return mn, None, f"{mn}+ years"

    # Priority 3: 'X to Y years of experience' or 'X-Y years experience' or 'X-Y years of post-qualification experience'
    for p3 in re.finditer(r"[\(\[]?\s*(\d+(?:\.\d+)?)\s*" + dash_re + r"\s*(\d+(?:\.\d+)?)\s*[\)\]]?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:relevant|hands-on|industry|work|post[\-\s]?qualification|total|overall)?\s*experience", text):
        mn, mx = float(p3.group(1)), float(p3.group(2))
        if mn <= 35.0 and mx <= 35.0 and mn <= mx:
            return mn, mx, f"{mn} - {mx} years"

    # Priority 4: 'X+ years of experience' or 'at least X years of experience'
    for p4 in re.finditer(r"(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)\s*(?:of)?\s*(?:relevant|hands-on|industry|work|post[\-\s]?qualification|total|overall)?\s*experience", text):
        mn = float(p4.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    for p4_min in re.finditer(r"(?:minimum|min|at\s*least)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:of)?\s*(?:relevant|hands-on|industry|work|post[\-\s]?qualification|total|overall)?\s*experience", text):
        mn = float(p4_min.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    # Priority 5: Fresher
    if re.search(r"\b(freshers?\s*(?:welcome|can\s*apply|only)?|entry\s*level(?:\s*role|\s*position|\s*candidate)?)\b", text):
        return 0.0, 1.0, "0 - 1 years (Fresher/Entry)"

    # Priority 6: Fallback pattern: 'X-Y years' or 'X+ years'
    for p6 in re.finditer(r"\b(\d+(?:\.\d+)?)\s*" + dash_re + r"\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b", text):
        mn, mx = float(p6.group(1)), float(p6.group(2))
        if mn <= 35.0 and mx <= 35.0 and mn <= mx:
            return mn, mx, f"{mn} - {mx} years"

    for p6_plus in re.finditer(r"\b(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)\b", text):
        mn = float(p6_plus.group(1))
        if mn <= 35.0:
            return mn, None, f"{mn}+ years"

    return None, None, ""


def clean_jd_text(text: str) -> str:
    """
    Production Pre-Processor / Boilerplate Stripper:
    Strips leading corporate 'About Us', awards, and brand marketing boilerplate from the JD,
    preserving the job title, profile header, responsibilities, and desired skills.
    Ensures embeddings and cross-encoders evaluate actual job requirements rather than brand marketing.
    """
    if not text or len(text) < 150:
        return text

    # Check for title/profile line at the very top (e.g. '(Profile: Sales & Services)', 'Position: Consultant')
    top_header = ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines[:10]:
        if re.search(r"^\(?(?:profile|position|job\s*title|designation|role)\s*[:\-–—]\s*(.+)\)?$", l, re.I):
            top_header += l + "\n"
        elif re.search(r"\b(?:consultant|analyst|engineer|manager|developer|executive|specialist|officer|lead|director)\b", l, re.I) and len(l.split()) <= 8:
            top_header += l + "\n"

    # Search for job start anchors that indicate the actual job specification begins
    job_anchor = re.search(
        r"(?:^|\n)\s*(?:(?:job\s+description|designation|position|role|about\s+the\s+role|role\s+overview|job\s+summary|responsibilities|key\s+responsibilities|what\s+you(?:'\''|’)?ll\s+do|desired\s+skills?|desired\s+skill\s+set|required\s+skills?|key\s+requirements|qualifications?)\s*[:\-–—\n])",
        text,
        re.IGNORECASE
    )
    if job_anchor and job_anchor.start() > 100:
        clean_body = text[job_anchor.start():].strip()
        if top_header and not clean_body.lower().startswith(top_header.lower().strip()):
            return f"{top_header.strip()}\n\n{clean_body}"
        return clean_body

    return text


def clean_role_candidate(t: str) -> str:
    """
    Cleans raw extracted role text by stripping conversational prefixes,
    adjectival buzzwords, parenthetical locations, and trailing punctuation.
    """
    if not t:
        return ""
    t = t.strip()
    # Strip leading prefixes
    t = re.sub(r"^(?:for\s+the\s+(?:position|post|role)\s+of\s+|the\s+(?:position|role|post)\s+of\s+|post\s+of\s+|role\s+of\s+)", "", t, flags=re.I).strip()
    # Strip conversational buzzwords at start
    buzzwords = r"\b(?:a|an|the|and|passionate|highly\s+motivated|energetic|dynamic|seasoned|experienced|talented|results?[-–\s]+driven|results?[-–\s]+oriented|motivated|proven|exceptional|driven)\b"
    prev = None
    while prev != t:
        prev = t
        t = re.sub(rf"^{buzzwords}\s*", "", t, flags=re.I).strip()
    # Strip trailing location or details in parentheses like (Delhi NCR), (Remote)
    t = re.sub(r"\s*\([^\)]*\)", "", t).strip()
    # Strip trailing participle/adjective descriptors like 'proficient in...', 'experienced in...'
    t = re.sub(r"\s+(?:proficient|experienced|skilled|specializing|responsible|expert)\b.*$", "", t, flags=re.I).strip()
    # Strip trailing punctuation, colons, hyphens
    t = re.sub(r"\s*[:\-–—]\s*$", "", t).strip()
    t = re.sub(r"^[^\w]+|[^\w\s\-\&]+$", "", t).strip()
    return t


# ==============================================================================
# STANDARD INDUSTRY ROLE CATALOG (150+ Canonical Market Titles & Executive Archetypes)
# ==============================================================================
INDUSTRY_ROLE_CATALOG_PATTERNS = [
    # C-Level & Executives
    r"Chief Executive Officer|CEO",
    r"Chief Technology Officer|CTO",
    r"Chief Operating Officer|COO",
    r"Chief Financial Officer|CFO",
    r"Chief Product Officer|CPO",
    r"Chief Revenue Officer|CRO",
    r"Chief Commercial Officer|CCO",
    r"Chief Information Officer|CIO",
    r"Chief Information Security Officer|CISO",
    r"Chief Legal Officer|CLO|General Counsel",
    r"Chief People Officer|Chief Human Resources Officer|CHRO",
    r"Chief Data Officer|CDO",

    # Sales, Business Development & Partnerships
    r"Vice President[-–\s]+Business Development|VP[-–\s]+Business Development|VP[-–\s]+BD|AVP[-–\s]+Business Development",
    r"Vice President[-–\s]+Sales|VP[-–\s]+Sales|AVP[-–\s]+Sales|President[-–\s]+Sales",
    r"Head[-–\s]+Business Development|Director[-–\s]+Business Development|Business Development Director",
    r"Head[-–\s]+Sales|Director[-–\s]+Sales|Sales Director|Commercial Director",
    r"General Manager[-–\s]+Sales|General Manager[-–\s]+Business Development|GM[-–\s]+Sales",
    r"Business Development Manager|BD Manager|Business Development Lead|Lead Business Development",
    r"Regional Sales Manager|Regional Sales Director|Area Sales Manager|Zonal Sales Manager|Territory Sales Manager",
    r"National Sales Manager|Country Sales Manager|Corporate Sales Manager",
    r"Enterprise Sales Manager|Enterprise Account Executive|Senior Account Executive|Account Executive",
    r"Strategic Account Manager|Key Account Manager|Global Account Manager|Account Manager",
    r"Client Relationship Manager|Client Acquisition Manager|Client Success Manager",
    r"Channel Sales Manager|Partner Sales Manager|Alliance Manager|Partnership Manager",
    r"B2B Sales Manager|Direct Sales Manager|Institutional Sales Manager",
    r"Sales Operations Manager|Revenue Operations Manager|RevOps Manager",
    r"Inside Sales Manager|Inside Sales Representative|Sales Development Representative|SDR|BDR",
    r"Sales Manager|Senior Sales Executive|Sales Executive|Sales Specialist",

    # Data, Analytics & AI
    r"Head of Data|Director of Data Science|Director of Analytics|Director of Data Engineering",
    r"Chief Data Scientist|Staff Data Scientist|Principal Data Scientist",
    r"Lead Data Scientist|Senior Data Scientist|Data Scientist",
    r"Staff Machine Learning Engineer|Principal Machine Learning Engineer",
    r"Lead Machine Learning Engineer|Senior Machine Learning Engineer|Machine Learning Engineer|ML Engineer",
    r"MLOps Engineer|AI Engineer|Artificial Intelligence Engineer|Deep Learning Engineer|NLP Engineer|Computer Vision Engineer",
    r"Data Architect|Big Data Architect|Enterprise Data Architect",
    r"Lead Data Engineer|Senior Data Engineer|Data Engineer|Big Data Engineer|Data Platform Engineer",
    r"Analytics Engineer|Lead Analytics Engineer|Senior Analytics Engineer",
    r"Lead Data Analyst|Senior Data Analyst|Data Analyst",
    r"Lead BI Analyst|Senior BI Analyst|BI Analyst|Business Intelligence Analyst",
    r"Lead BI Developer|Senior BI Developer|BI Developer|Business Intelligence Developer",
    r"Power BI Developer|Power BI Specialist|Tableau Developer|Tableau Specialist",
    r"Quantitative Analyst|Quant Analyst|Data Governance Specialist|Data Steward",

    # Software Engineering, Cloud & DevOps
    r"Vice President[-–\s]+Engineering|VP[-–\s]+Engineering|AVP[-–\s]+Engineering",
    r"Head of Engineering|Director of Engineering|Engineering Director",
    r"Software Engineering Manager|Engineering Manager|Lead Engineering Manager",
    r"Enterprise Architect|Solutions Architect|Cloud Solutions Architect|Principal Solutions Architect",
    r"Software Architect|Principal Software Architect|Chief Software Architect",
    r"Technical Architect|Principal Architect|Lead Architect",
    r"Principal Software Engineer|Staff Software Engineer|Lead Software Engineer",
    r"Senior Software Engineer|Software Engineer|Senior Software Developer|Software Developer",
    r"Lead Full Stack Developer|Senior Full Stack Developer|Full Stack Developer",
    r"Lead Full Stack Engineer|Senior Full Stack Engineer|Full Stack Engineer",
    r"Lead Backend Developer|Senior Backend Developer|Backend Developer",
    r"Lead Backend Engineer|Senior Backend Engineer|Backend Engineer",
    r"Lead Frontend Developer|Senior Frontend Developer|Frontend Developer",
    r"Lead Frontend Engineer|Senior Frontend Engineer|Frontend Engineer",
    r"Python Developer|Senior Python Developer|Lead Python Developer",
    r"Java Developer|Senior Java Developer|Lead Java Developer",
    r"React Developer|Angular Developer|Node\.js Developer|Go Developer|Golang Developer",
    r"Lead Mobile Engineer|Senior Mobile Engineer|iOS Developer|Android Developer|Mobile App Developer",
    r"Lead DevOps Engineer|Senior DevOps Engineer|DevOps Engineer|DevOps Specialist",
    r"Site Reliability Engineer|SRE|Lead SRE|Senior SRE|Platform Engineer|Cloud Platform Engineer",
    r"Cloud Engineer|Cloud Infrastructure Engineer|Infrastructure Engineer|Systems Engineer",
    r"Cyber Security Engineer|Information Security Specialist|Security Engineer|SOC Analyst",
    r"Lead QA Engineer|Senior QA Engineer|QA Engineer|Quality Assurance Engineer",
    r"Software Development Engineer in Test|SDET|Lead SDET|Automation Test Engineer",

    # Legal, Secretarial & Corporate Governance
    r"General Manager[-–\s]+Legal and Company Secretary|GM[-–\s]+Legal and Company Secretary",
    r"Company Secretary and Legal Head|Legal Head and Company Secretary",
    r"Company Secretary|Qualified Company Secretary|Associate Company Secretary|CS",
    r"Head Legal|Head of Legal|Director Legal|VP Legal",
    r"General Legal Counsel|Legal Counsel|Senior Legal Counsel|Corporate Legal Counsel",
    r"Legal and Secretarial|Secretarial Officer|Secretarial Executive",
    r"Chief Compliance Officer|Compliance Officer|Head of Compliance|Compliance Manager",
    r"Legal Manager|Senior Legal Manager|Senior Legal Associate|Legal Associate|Corporate Lawyer|Advocate",

    # Finance, Accounting & Audit
    r"VP Finance|Director Finance|Head of Finance|Finance Director",
    r"Finance Manager|Senior Finance Manager|Financial Controller",
    r"Chartered Accountant|Qualified Chartered Accountant|CA",
    r"Senior Internal Auditor|Lead Internal Auditor|Internal Audit Manager|Head of Internal Audit",
    r"Internal Auditor|Audit Manager|Senior Audit Manager|Senior Auditor|Statutory Auditor",
    r"Tax Manager|Senior Tax Specialist|Treasury Manager|Accounts Manager",
    r"Senior Financial Analyst|Financial Analyst|FP&A Manager|FP&A Analyst",

    # Product & Program Management
    r"VP Product Management|VP Product|Director of Product Management|Director of Product",
    r"Principal Product Manager|Staff Product Manager|Lead Product Manager",
    r"Senior Product Manager|Product Manager|Associate Product Manager|Technical Product Manager",
    r"Director of Program Management|Program Manager|Lead Program Manager|Technical Program Manager",
    r"Senior Project Manager|Project Manager|IT Project Manager|Technical Project Manager",
    r"Scrum Master|Agile Coach|Delivery Manager|Release Manager",

    # Human Resources & Talent Acquisition
    r"VP Human Resources|VP HR|Director Human Resources|Head of HR|HR Director",
    r"Senior HR Business Partner|HR Business Partner|HRBP|Corporate HRBP",
    r"Talent Acquisition Lead|Head of Talent Acquisition|Director of Talent Acquisition",
    r"Talent Acquisition Specialist|Senior Technical Recruiter|Technical Recruiter|Recruiter",
    r"HR Manager|Senior HR Manager|Assistant Manager HR|HR Generalist|HR Operations Manager",
    r"People Operations Manager|Compensation and Benefits Manager|Learning and Development Manager|L&D Manager",

    # Supply Chain, Operations & Marketing
    r"VP Operations|Director of Operations|Operations Director|Head of Operations|Operations Manager",
    r"Supply Chain Director|Supply Chain Manager|Head of Supply Chain|Logistics Manager",
    r"Procurement Manager|Head of Procurement|Purchasing Manager|Vendor Manager",
    r"VP Marketing|Chief Marketing Officer|CMO|Head of Marketing|Marketing Director",
    r"Digital Marketing Manager|Brand Manager|Growth Marketing Manager|Performance Marketing Manager"
]
INDUSTRY_ROLE_CATALOG_RE = re.compile(r"\b(" + "|".join(INDUSTRY_ROLE_CATALOG_PATTERNS) + r")\b", re.I)


def extract_jd_title(text: str) -> str:
    """
    Production Multi-Strategy Target Role Extraction:
    1. Explicit Metadata Labels (Job Title, Position, Role, Target Role, Profile, Designation, Vacancy, Opening)
    2. Natural Language Intent Sentences ('Looking for', 'Hiring', 'Seeking', 'Recruiting for', 'Urgent opening for')
    3. Contextual Role Introductions ('As a(n) [Role], you will...')
    4. Standard Industry Role Catalog (150+ Market Titles via compiled regex)
    5. Document Layout / Header Lines (Top 15 lines with role nouns)
    """
    if not text:
        return "Target Role"

    # Strategy 1: Explicit metadata labels
    m_lbl = re.search(
        r"(?:job\s*(?:title|profile|role|name)|position(?:\s*title)?|role(?:\s*(?:title|purpose|name))?|"
        r"target(?:\s*role)?|designation|profile(?:\s*name)?|vacancy(?:\s*for)?|opening(?:\s*for)?|"
        r"requisition(?:\s*title)?|post)\s*[:\-–—]\s*([^\n\r]+)", text, re.I
    )
    if m_lbl:
        cand = clean_role_candidate(m_lbl.group(1))
        # If header captured a sentence like 'As a Senior Product Manager, you will...', extract role
        m_as_inside = re.search(r"as\s+(?:a|an)?\s*([^\n\r,\.;]{3,50}?)(?:,\s*you\b|$)", cand, re.I)
        if m_as_inside:
            cand = clean_role_candidate(m_as_inside.group(1))
        if 3 < len(cand) < 65:
            return cand

    # Strategy 2: Intent / Action Sentence Matcher
    intent_verbs = r"(?:we\s+are\s+|company\s+is\s+|is\s+)?(?:looking\s+(?:to\s+hire|for)|hiring|seeking|recruiting\s+(?:for)?|urgent\s+opening\s+for|inviting\s+applications\s+for|need|searching\s+for)"
    m_intent = re.search(
        rf"{intent_verbs}\s+([^\n\r,\.;]{{3,80}}?)(?:\s+(?:to\s+(?:join|lead|drive|manage|build|oversee|be)|with\b|in\b|who\b|at\b|\([^\)]*\)|$))",
        text, re.I
    )
    if m_intent:
        cand = clean_role_candidate(m_intent.group(1))
        if 3 < len(cand) < 65 and not any(k in cand.lower() for k in ["candidate", "individual", "professional", "person", "someone", "team"]):
            return cand

    # Strategy 3: Contextual Role Opening (e.g. 'As a(n) [Role], you will...')
    m_as = re.search(r"\bAs\s+(?:a|an|our)?\s*([^\n\r,\.;:\(]{3,50}?)(?:\s*\([^\)]*\))?,\s*you\s+will\b", text, re.I)
    if m_as:
        cand = clean_role_candidate(m_as.group(1))
        if 3 < len(cand) < 50:
            return cand

    # Strategy 4: Standard Industry Role Catalog (150+ Market Titles)
    m_phrase = INDUSTRY_ROLE_CATALOG_RE.search(text)
    if m_phrase:
        return m_phrase.group(0).strip()

    # Strategy 5: Scanning top lines / header banner
    for line in text.splitlines()[:15]:
        l = line.strip()
        if 4 < len(l) < 75 and not any(k in l.lower() for k in ["about us", "http", "www", "confidential", "page ", "overview", "stonex", "awards", "location"]):
            if any(k in l.lower() for k in ["manager", "lead", "head", "engineer", "secretary", "counsel", "specialist", "executive", "director", "architect", "developer", "consultant", "analyst", "president", "officer"]):
                cand = re.sub(r"^(?:WE ARE\s+HIRING|WE\'RE HIRING|HIRING NOW|NOW HIRING|URGENT OPENING|INVITING APPLICATIONS FOR THE POST OF)\s*[:\-–]?\s*", "", l, flags=re.I).strip()
                cand = clean_role_candidate(cand)
                if 3 < len(cand) < 65:
                    return cand

    return "Target Role"


def extract_jd_qualifications(jd_text: str) -> Set[str]:
    """
    Extracts required degree / professional credential archetypes from JD text.
    """
    text_u = jd_text.upper()
    reqs = set()
    if re.search(r"\b(?:LLB|LLM|LAW|LEGAL DEGREE|BACHELOR OF LAWS?)\b", text_u):
        reqs.add("LAW")
    if re.search(r"\b(?:COMPANY SECRETARY|QUALIFIED CS|CS|ICSI|SECRETARIAL PRACTICE)\b", text_u):
        reqs.add("CS")
    if re.search(r"\b(?:CA|CHARTERED ACCOUNTANT|ICAI)\b", text_u):
        reqs.add("CA")
    if re.search(r"\b(?:B\.TECH|BTECH|B\.E\.|BE|M\.TECH|MTECH|MCA|BCA|COMPUTER SCIENCE)\b", text_u):
        reqs.add("TECH")
    if re.search(r"\b(?:MBA|PGDM)\b", text_u):
        reqs.add("MGMT")
    if re.search(r"\b(?:MBBS|MD|MS)\b", text_u):
        reqs.add("MED")
    return reqs


def extract_rerank_query(jd_text: str, max_chars: int = 1500) -> str:
    """
    Extracts a high-signal search query from the JD for the Cross-Encoder.
    Prioritizes Role, Technical Skills, Key Responsibilities, and Qualifications,
    bypassing repetitive corporate 'About Us' boilerplate if present.
    """
    if not jd_text:
        return ""
    
    # Pre-clean boilerplate if present
    cleaned = clean_jd_text(jd_text)
    jd_title = extract_jd_title(jd_text)
    jd_reqs = extract_jd_qualifications(jd_text)
    reqs_str = f" Required Qualifications: {', '.join(sorted(jd_reqs))}." if jd_reqs else ""

    header_line = f"Target Role: {jd_title}.{reqs_str}"
    if len(cleaned) <= max_chars:
        return f"{header_line}\n\n{cleaned}"

    # Priority 1: Key Responsibilities / Required Technical Skills / Job Description
    match = re.search(
        r"\b(?:Job\s+Description|Designation|Desired\s+Skills?|Desired\s+Skill\s+Set|Key\s+Responsibilities|Responsibilities|What\s+We\s+Are\s+Looking\s+For|Required\s+Technical\s+Skills|Must\s+Have\s+Skills|Technical\s+Skills|Key\s+Requirements|Required\s+Experience)\b",
        cleaned,
        re.IGNORECASE
    )
    if not match:
        match = re.search(
            r"\b(?:Job\s+Summary|Role\s+Summary|Role\s+overview|About\s+the\s+role)\b",
            cleaned,
            re.IGNORECASE
        )

    if match:
        start_pos = match.start()
        tech_chunk = cleaned[start_pos:start_pos + (max_chars - len(header_line) - 10)].strip()
        return f"{header_line}\n\n{tech_chunk}"

    return f"{header_line}\n\n{cleaned[:max_chars]}"


def resolve_experience_filter(
    experience_text: Optional[str] = None,
    additional_info: Optional[str] = None,
    jd_text: Optional[str] = None,
    legacy_min_exp: Optional[float] = None
) -> Dict[str, Any]:
    """
    Resolves the active experience filter with strict precedence:
      1. Explicit recruiter experience text input (e.g. '0-1', '2+', '5-10yr')
      2. Experience criteria in additional_info (e.g. 'experience: 4-8 years', '4-8 yrs')
      3. Auto-detection from JD text/file
      4. Legacy min_experience parameter
      5. None (open to all candidates)
    """
    # 1. Check explicit experience_text
    if experience_text and experience_text.strip():
        s = experience_text.strip().lower()
        if s in ["any", "all", "none", "no filter"]:
            return {
                "source": "manual_override",
                "raw_input": experience_text,
                "min_experience": None,
                "max_experience": None,
                "label": "Any Experience (All candidates)"
            }
        cleaned_exp = clean_out_age_expressions(experience_text.strip())
        mn, mx, lbl = extract_experience_from_text(cleaned_exp)
        if mn is None and mx is None:
            mn, mx, lbl = extract_experience_from_jd(cleaned_exp)
        if mn is not None or mx is not None:
            return {
                "source": "text_input",
                "raw_input": experience_text,
                "min_experience": mn,
                "max_experience": mx,
                "label": lbl
            }

    # 2. Check additional_info for an experience override
    if additional_info and additional_info.strip():
        cleaned_info = clean_out_age_expressions(additional_info.strip())
        mn, mx, lbl = extract_experience_from_jd(cleaned_info)
        if mn is None and mx is None:
            mn, mx, lbl = extract_experience_from_text(cleaned_info)
        if mn is not None or mx is not None:
            return {
                "source": "additional_info_override",
                "raw_input": additional_info.strip(),
                "min_experience": mn,
                "max_experience": mx,
                "label": f"{lbl} (Recruiter Override)"
            }

    # 3. Check JD auto-detect
    if jd_text:
        cleaned_jd = clean_out_age_expressions(jd_text)
        mn, mx, lbl = extract_experience_from_jd(cleaned_jd)
        if mn is not None or mx is not None:
            return {
                "source": "jd_auto_detected",
                "raw_input": lbl,
                "min_experience": mn,
                "max_experience": mx,
                "label": lbl
            }

    # 4. Check legacy min_experience
    if legacy_min_exp is not None and legacy_min_exp > 0.0:
        return {
            "source": "legacy_param",
            "raw_input": str(legacy_min_exp),
            "min_experience": float(legacy_min_exp),
            "max_experience": None,
            "label": f"{legacy_min_exp}+ years"
        }

    return {
        "source": "none",
        "raw_input": "",
        "min_experience": None,
        "max_experience": None,
        "label": "Any Experience"
    }


AMBIGUOUS_PROSE_SKILLS = {
    "make", "go", "act", "aim", "ace", "can", "box", "rest", "fast", "air", "chef", "base", "flow"
}


def skill_matches_jd_text(skill: str, jd_text: str, jd_lower: str) -> bool:
    """
    Matches a skill against the JD text while preventing common English prose words
    (e.g. 'What will make this journey...') from matching tool names like 'Make' or 'Go'.
    """
    s_clean = skill.strip()
    if not s_clean:
        return False
    s_low = s_clean.lower()
    if s_low in AMBIGUOUS_PROSE_SKILLS:
        # Require uppercase/TitleCase tool mention or explicit programming/tool context, not lowercase prose
        return bool(re.search(r"(?<![a-zA-Z])" + re.escape(s_clean) + r"(?![a-zA-Z])", jd_text))
    return bool(re.search(r"\b" + re.escape(s_low) + r"\b", jd_lower))


ROLE_FAMILY_MAP = {
    "analyst": ["analyst", "analysts", "analytics", "analysis", "bi developer", "power bi", "business intelligence"],
    "analytics": ["analyst", "analysts", "analytics", "analysis", "data science", "data scientist"],
    "auditor": ["auditor", "auditors", "audit", "auditing"],
    "audit": ["auditor", "auditors", "audit", "auditing"],
    "secretary": ["secretary", "secretaries", "secretarial", "company secretary", "company secretaries", "cs"],
    "counsel": ["counsel", "legal", "advocate", "lawyer", "law"],
    "developer": ["developer", "developers", "engineer", "engineers", "programmer", "programmers"],
    "engineer": ["engineer", "engineers", "developer", "developers", "architect", "architects"],
    "sales": ["sales", "business development", "bd", "selling", "account director", "account manager", "client acquisition", "client relationship", "commercial", "revenue", "regional sales", "zonal sales", "sales manager", "sales leader", "channel sales"],
    "development": ["business development", "bd", "client acquisition", "partnerships", "sales development", "strategic partnerships"],
    "bd": ["business development", "bd", "sales", "client acquisition", "partnerships"],
    "product": ["product manager", "product management", "technical product manager", "program manager", "scrum master"],
    "hr": ["hr", "human resources", "talent acquisition", "recruiter", "hrbp", "people operations", "talent"],
    "finance": ["finance", "financial", "accounting", "accountant", "chartered accountant", "ca", "taxation"],
    "marketing": ["marketing", "brand", "growth", "digital marketing", "seo", "content"],
    "operations": ["operations", "supply chain", "procurement", "logistics"]
}


def eval_role_alignment(jd_title: str, cand_desigs: List[str], cand_summary: str = "") -> float:
    """
    Evaluates complete role & designation alignment (out of 25.0 points).
    Prioritizes actual candidate designations over freeform summary text,
    strips false compound phrases (e.g. 'Sales Cloud', 'Commercial Vehicle'),
    and enforces cross-domain clash rules BEFORE positive role scoring.
    """
    if not jd_title or jd_title == "Target Role":
        return 18.0

    desig_str = " ".join([str(d) for d in cand_desigs if d]).lower()
    recent_desig_str = " ".join([str(d) for d in cand_desigs[:2] if d]).lower()
    sum_str = (cand_summary or "").lower()
    full_str = f"{desig_str} {sum_str}"
    jd_lower = jd_title.lower()

    # Pre-clean false compound phrases so tech/finance product terms never masquerade as role titles
    false_compounds = [
        "data structure", "data structures", "data centre", "data center",
        "audit trail", "audit log",
        "sales cloud", "salesforce.com", "salesforce", "sales force",
        "commercial vehicle", "commercial vehicles", "commercial banking",
        "commercial loan", "commercial lending",
        "revenue cycle", "revenue assurance", "revenue accounting"
    ]
    cleaned_desig = desig_str
    cleaned_recent = recent_desig_str
    cleaned_sum = sum_str
    for fc in false_compounds:
        cleaned_desig = cleaned_desig.replace(fc, " ")
        cleaned_recent = cleaned_recent.replace(fc, " ")
        cleaned_sum = cleaned_sum.replace(fc, " ")
    cleaned_full = f"{cleaned_desig} {cleaned_sum}"

    # Check for cross-domain clashes
    is_clashing = False
    if any(k in jd_lower for k in ["legal", "secretary", "counsel"]):
        if any(w in cleaned_full for w in ["sales specialist", "sales manager", "it auditor", "boomi developer", "oracle financial", "architect"]):
            is_clashing = True
    elif "audit" in jd_lower:
        if any(w in cleaned_full for w in ["sales specialist", "boomi developer", "software developer", "legal counsel"]):
            is_clashing = True
    elif any(k in jd_lower for k in ["engineer", "developer", "data scientist"]):
        if any(w in cleaned_full for w in ["sales specialist", "company secretary", "legal head"]):
            is_clashing = True
    elif any(k in jd_lower for k in ["pilot", "captain", "aviation", "flight"]):
        if any(w in cleaned_full for w in ["developer", "programmer", "secretary", "accountant", "auditor", "sales"]):
            is_clashing = True
    elif "analyst" in jd_lower:
        if any(w in cleaned_full for w in ["audit manager", "article assistant", "company secretary", "legal head", "legal manager", "radar system"]):
            is_clashing = True

    if is_clashing:
        return 3.5

    # High-precision evaluation for Business Development & Sales roles
    if any(k in jd_lower for k in ["business development", "sales", "vp bd", "commercial director", "revenue officer", "client acquisition"]):
        # Complete Sales/BD role phrases (avoiding ambiguous single words like bare 'commercial' or 'expansion')
        sales_role_kw = [
            "sales", "business development", "bd", "account manager", "account director", "key account",
            "client relationship", "client acquisition",
            "commercial director", "commercial head", "commercial manager", "commercial sales",
            "revenue officer", "revenue head", "revenue growth",
            "channel management", "channel sales", "zonal sales", "regional sales", "area sales",
            "territory manager", "store operations", "retail operations",
            "national expansion", "expansion head", "business expansion"
        ]
        cand_has_sales_desig = any(
            bool(re.search(r"\b" + re.escape(w) + r"\b", cleaned_desig))
            for w in sales_role_kw
        )
        cand_has_recent_sales = any(
            bool(re.search(r"\b" + re.escape(w) + r"\b", cleaned_recent))
            for w in sales_role_kw
        )
        cand_has_sales_sum = any(
            bool(re.search(r"\b" + re.escape(w) + r"\b", cleaned_sum))
            for w in ["sales", "business development", "b2b sales", "revenue growth", "client acquisition", "luxury sales", "channel sales", "sales leader", "retail professional"]
        )
        clash_terms = [
            "software", "developer", "architect", "engineer", "devops", "cloud", "data analyst", "bi developer",
            "cto", "cio", "chief digital and information officer", "chief information officer", "chief technology officer",
            "head it", "it head", "it manager", "application support", "project lead", "digital lending",
            "hr business partner", "human resources", "talent acquisition", "recruiter", "hr manager", "hr head", "agm hr",
            "legal counsel", "company secretary", "advocate", "lawyer",
            "internal audit", "audit manager", "auditor", "article assistant"
        ]
        # Enforce clash check if recent/primary roles belong to IT/Engineering/HR/Legal/Audit without an explicit recent Sales/BD role
        recent_has_clash = any(bool(re.search(r"\b" + re.escape(w) + r"\b", cleaned_recent)) for w in clash_terms)
        if recent_has_clash and not cand_has_recent_sales:
            return 3.5

        if not cand_has_sales_desig and not cand_has_sales_sum:
            if any(bool(re.search(r"\b" + re.escape(w) + r"\b", cleaned_desig)) for w in clash_terms):
                return 3.5
            return 4.0
        if cand_has_sales_desig:
            has_lead = any(k in desig_str for k in ["vice president", "vp", "director", "head", "general manager", "lead", "manager", "regional", "zonal"])
            return 24.0 if has_lead else 21.0
        if cand_has_sales_sum:
            return 12.0

    # Core title phrase check (e.g. "data analyst" directly in designations)
    core_title = re.sub(r"\b(senior|sr|lead|head|junior|jr|associate|assistant|deputy|asst|vice|president|manager|director|general|chief|officer|executive)\b", "", jd_lower).strip()
    core_title = re.sub(r"\s+", " ", core_title)
    if core_title and len(core_title) >= 4 and core_title in cleaned_desig:
        base = 24.0 if any(k in desig_str for k in ["head", "manager", "senior", "sr.", "sr ", "lead", "director", "vice president", "vp"]) else 21.0
        return round(base, 1)

    # Exclude non-role words and generic seniority descriptors so generic words alone never match a role
    non_role_words = {
        "general", "manager", "senior", "lead", "head", "associate", "officer",
        "executive", "vice", "president", "chief", "deputy", "asst",
        "role", "title", "and", "the", "for", "with", "target",
        "commercial", "international", "national", "global", "corporate", "business",
        "specialist", "assistant", "junior", "level", "group", "team", "services",
        "system", "systems", "solutions", "operations", "practice", "center"
    }
    jd_words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", jd_lower) if w not in non_role_words]
    if not jd_words:
        seniority_only = {
            "general", "manager", "senior", "lead", "head", "associate", "officer",
            "executive", "vice", "president", "chief", "deputy", "asst", "assistant",
            "junior", "specialist", "role", "title", "and", "the", "for", "with", "target", "level"
        }
        jd_words = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", jd_lower) if w not in seniority_only]
    if not jd_words:
        return 16.0

    # Expand JD words with role family synonyms
    expanded_target_terms = set(jd_words)
    for w in jd_words:
        if w in ROLE_FAMILY_MAP:
            expanded_target_terms.update(ROLE_FAMILY_MAP[w])

    desig_family_match = any(bool(re.search(r"\b" + re.escape(term) + r"\b", cleaned_desig)) for term in expanded_target_terms)
    sum_family_match = any(bool(re.search(r"\b" + re.escape(term) + r"\b", sum_str)) for term in expanded_target_terms)

    # Check match ratio on raw words
    desig_matches = [w for w in jd_words if re.search(r"\b" + re.escape(w) + r"\b", cleaned_desig)]
    desig_ratio = len(desig_matches) / len(jd_words)

    # Discipline noun enforcement (e.g., if JD specifies 'analyst', an engineer or developer cannot get top role score)
    discipline_nouns = {"analyst", "analytics", "auditor", "audit", "secretary", "counsel", "lawyer", "developer", "engineer", "scientist", "architect"}
    target_disciplines = [w for w in jd_words if w in discipline_nouns]
    if target_disciplines:
        holds_in_desig = any(
            any(bool(re.search(r"\b" + re.escape(term) + r"\b", cleaned_desig)) for term in ROLE_FAMILY_MAP.get(disc, [disc]))
            for disc in target_disciplines
        )
        holds_in_sum = any(
            any(bool(re.search(r"\b" + re.escape(term) + r"\b", sum_str)) for term in ROLE_FAMILY_MAP.get(disc, [disc]))
            for disc in target_disciplines
        )
        if not holds_in_desig:
            if holds_in_sum:
                return 18.0  # Certified or held role mentioned in summary/headline
            elif desig_ratio > 0 or desig_family_match or sum_family_match:
                return 10.0
            return 4.0

    if desig_ratio >= 0.5 or (len(jd_words) == 2 and desig_family_match and any(w in cleaned_desig for w in ["data", "senior", "lead", "bi", "business"])):
        base = 24.0 if any(k in desig_str for k in ["head", "manager", "senior", "sr.", "lead", "director"]) else 21.0
        return round(base, 1)
    elif desig_family_match:
        return 20.0
    elif desig_ratio > 0:
        return 16.0
    elif sum_family_match:
        return 12.0
    else:
        return 4.0


def eval_work_alignment(norm_ce: float) -> float:
    """
    Evaluates cross-encoder work experience & responsibilities alignment (out of 25.0 points).
    """
    norm_val = max(0.0, min(1.0, norm_ce))
    return round(4.0 + (norm_val * 21.0), 1)


def eval_skills_alignment(matched_domain_skills_count: int) -> float:
    """
    Evaluates technical & domain skills matched (out of 20.0 points).
    """
    if matched_domain_skills_count >= 4:
        return 20.0
    elif matched_domain_skills_count == 3:
        return 17.0
    elif matched_domain_skills_count == 2:
        return 14.0
    elif matched_domain_skills_count == 1:
        return 10.0
    else:
        return 3.0


def eval_education_alignment(jd_reqs: Set[str], cand_degrees: List[str], cand_edu: List[Any]) -> float:
    """
    Evaluates education & professional credentials (out of 15.0 points).
    """
    if not jd_reqs:
        return 13.5

    cand_str = " ".join([str(d).upper() for d in cand_degrees] + [str(e).upper() for e in cand_edu])
    cand_has = set()
    if re.search(r"\b(?:LLB|LLM|LAW|ADVOCATE|BAR COUNCIL)\b", cand_str): cand_has.add("LAW")
    if re.search(r"\b(?:CS|COMPANY SECRETARY|ICSI|ACS|FCS)\b", cand_str): cand_has.add("CS")
    if re.search(r"\b(?:CA|CHARTERED ACCOUNTANT|ICAI|ACA|FCA)\b", cand_str): cand_has.add("CA")
    if re.search(r"\b(?:B\.TECH|BTECH|B\.E\.|BE|M\.TECH|MTECH|MCA|BCA|COMPUTER SCIENCE)\b", cand_str): cand_has.add("TECH")
    if re.search(r"\b(?:MBA|M\.B\.A\.|PGDM|PGDBM|PGP|MMS)\b", cand_str): cand_has.add("MGMT")
    if re.search(r"\b(?:MBBS|MD|MS)\b", cand_str): cand_has.add("MED")

    matched = cand_has.intersection(jd_reqs)
    if len(matched) == len(jd_reqs):
        return 15.0
    elif len(matched) > 0:
        return 12.0
    elif cand_has:
        return 4.0
    else:
        return 2.0


def eval_experience_fit(cand_exp: float, min_exp: Optional[float], max_exp: Optional[float]) -> float:
    """
    Evaluates experience range fit additively (out of 15.0 points).
    """
    if min_exp is None and max_exp is None:
        return 15.0

    cand_exp = float(cand_exp or 0.0)
    lower_bound = float(min_exp) if min_exp is not None else 0.0
    upper_bound = float(max_exp) if max_exp is not None else 999.0

    if lower_bound <= cand_exp <= upper_bound:
        return 15.0
    elif cand_exp > upper_bound:
        gap = cand_exp - upper_bound
        return round(max(8.0, 15.0 - (0.40 * gap)), 1)
    else:
        gap = lower_bound - cand_exp
        return round(max(3.0, 14.0 - (1.0 * gap)), 1)


def compute_composite_match_score(
    payload: dict,
    norm_ce: float,
    jd_title: str,
    jd_reqs: Set[str],
    query_text: str,
    min_exp: Optional[float],
    max_exp: Optional[float],
    demo_criteria: Optional[Dict[str, Any]] = None
) -> Tuple[float, Dict[str, Any]]:
    """
    Production Tiered Multi-Factor Scoring Engine:
    1. Evaluates Domain Qualifications (Role 25% + Work 25% + Skills 20% + Education 15% = 85%).
    2. Implements Two-Tier Production Experience Separation:
       - Tier 1: Matching Background + In-Range Experience -> Ranks at Top (82% - 98%).
       - Tier 2A: Matching Background + Senior Over-Target Experience -> Ranks right below Tier 1 (65% - 78%).
       - Tier 2B: Matching Background + Junior Under-Target Experience -> Ranks below Senior (42% - 64%).
       - Irrelevant Domain: Disqualified from Top (score < 35%).
    """
    cand_desigs = payload.get("designation", []) or []
    cand_summary = payload.get("summary") or ""
    cand_degrees = payload.get("degree", []) or []
    cand_edu = payload.get("EDUCATION", []) or []
    cand_exp = float(payload.get("total_experience", 0.0))
    all_skills = payload.get("skills", []) or []
    dom_skills = [s for s in all_skills if s.strip().lower() not in GENERIC_SOFT_SKILLS]
    query_lower = query_text.lower()
    matched_domain_skills = [
        s for s in dom_skills 
        if skill_matches_jd_text(s, query_text, query_lower)
    ]

    role_pts = eval_role_alignment(jd_title, cand_desigs, cand_summary)
    work_pts = eval_work_alignment(norm_ce)
    skills_pts = eval_skills_alignment(len(matched_domain_skills))
    edu_pts = eval_education_alignment(jd_reqs, cand_degrees, cand_edu)

    domain_raw = role_pts + work_pts + skills_pts + edu_pts  # out of 85
    domain_pct = (domain_raw / 85.0) * 100.0

    lower_bound = float(min_exp) if min_exp is not None else 0.0
    upper_bound = float(max_exp) if max_exp is not None else 999.0

    # Demographic criteria evaluation
    has_demo_criteria = bool(
        demo_criteria and (demo_criteria.get("gender") or demo_criteria.get("min_age") is not None or demo_criteria.get("max_age") is not None)
    )
    is_pure_demographic_query = bool(
        has_demo_criteria
        and (not jd_title or jd_title in ["Target Role", "Job Description"])
        and not jd_reqs
        and len(matched_domain_skills) == 0
    )

    # Determine domain relevance
    has_degree_match = bool(jd_reqs and edu_pts >= 12.0)
    has_skills_match = bool(len(matched_domain_skills) >= 2)
    has_role_match = bool(role_pts >= 20.0)

    is_domain_match = has_role_match or (role_pts >= 15.0 and (has_skills_match or has_degree_match))

    demo_status = "N/A"
    is_demo_verified = False

    if is_pure_demographic_query:
        # PURE DEMOGRAPHIC QUERY: Recruiter specified only age and/or gender (no specific role or skill constraint)
        cand_gender = (payload.get("gender") or "").strip().lower()
        cand_age = payload.get("age")

        req_gender = (demo_criteria.get("gender") or "").strip().lower()
        req_min_age = demo_criteria.get("min_age")
        req_max_age = demo_criteria.get("max_age")

        is_gender_verified = (cand_gender == req_gender) if req_gender else True
        is_age_verified = True
        if req_min_age is not None or req_max_age is not None:
            if cand_age is not None:
                try:
                    c_age = float(cand_age)
                    if req_min_age is not None and c_age < float(req_min_age):
                        is_age_verified = False
                    if req_max_age is not None and c_age > float(req_max_age):
                        is_age_verified = False
                except (ValueError, TypeError):
                    is_age_verified = False
            else:
                is_age_verified = False

        if is_gender_verified and is_age_verified:
            demo_status = "Verified Match"
            # TIER 1: Resumes with verified demographic match rank at TOP (88% - 97%)
            final_score = round(min(97.0, max(88.0, 88.0 + (norm_ce * 9.0))), 1)
            exp_pts = 15.0
            tier_label = "Tier 1: Verified Demographics"
        else:
            demo_status = "Unspecified on Resume"
            # TIER 2: Resumes without demographic data on CV rank right BELOW Tier 1 (70% - 78%)
            final_score = round(min(78.0, max(70.0, 70.0 + (norm_ce * 8.0))), 1)
            exp_pts = 10.0
            tier_label = "Tier 2: Demographics Unspecified on CV"
    elif not is_domain_match:
        # Irrelevant Domain (Sales, IT, Audit for Legal role, or vice-versa)
        final_score = round(min(35.0, domain_pct * 0.38), 1)
        exp_pts = 0.0
        tier_label = "Irrelevant Domain"
    elif min_exp is None and max_exp is None:
        # Open experience range
        final_score = round(max(35.0, min(98.0, 15.0 + (domain_pct * 0.83))), 1)
        exp_pts = 15.0
        tier_label = "Open Range"
    elif lower_bound <= cand_exp <= upper_bound:
        is_exact_fit = (role_pts >= 20.0) and (work_pts >= 8.0 or has_skills_match)
        if is_exact_fit:
            # TIER 1: Exact Background + Exact In-Range Experience -> GUARANTEED TOP LIST (82% - 98%)
            s = 82.0 + ((domain_pct - 50.0) / 50.0) * 16.0
            final_score = round(min(98.0, max(82.0, s)), 1)
            exp_pts = 15.0
            tier_label = "Tier 1: Exact Match (In-Range)"
        else:
            # TIER 2C: Adjacent Background (In-Range Exp, but different role discipline or low work match) -> (48% - 64%)
            s = 48.0 + ((domain_pct - 35.0) / 50.0) * 16.0
            final_score = round(min(64.0, max(45.0, s)), 1)
            exp_pts = 10.0
            tier_label = "Tier 2C: Adjacent Role / Partial Fit"
    elif cand_exp > upper_bound:
        # TIER 2A: Exact Background + Senior Over-Range -> Guaranteed BELOW Tier 1 (65% - 78%)
        gap = cand_exp - upper_bound
        exp_factor = max(0.85, 1.0 - (0.012 * gap))
        s = (66.0 + ((domain_pct - 50.0) / 50.0) * 12.0) * exp_factor
        final_score = round(min(78.0, max(64.0, s)), 1)
        exp_pts = round(max(6.0, 15.0 - (0.8 * gap)), 1)
        tier_label = f"Tier 2A: Senior Over-Range (+{round(gap, 1)}y)"
    else:
        # TIER 2B: Exact Background + Junior Under-Range -> Guaranteed BELOW Senior (42% - 64%)
        gap = lower_bound - cand_exp
        exp_factor = max(0.70, 1.0 - (0.03 * gap))
        s = (48.0 + ((domain_pct - 50.0) / 50.0) * 16.0) * exp_factor
        final_score = round(min(64.0, max(42.0, s)), 1)
        exp_pts = round(max(2.0, 14.0 - (1.2 * gap)), 1)
        tier_label = f"Tier 2B: Junior Under-Range (-{round(gap, 1)}y)"

    # Demographic adjustment for role/domain queries
    if has_demo_criteria and not is_pure_demographic_query:
        cand_gender = (payload.get("gender") or "").strip().lower()
        cand_age = payload.get("age")

        req_gender = (demo_criteria.get("gender") or "").strip().lower()
        req_min_age = demo_criteria.get("min_age")
        req_max_age = demo_criteria.get("max_age")

        is_gender_verified = (cand_gender == req_gender) if req_gender else True
        is_age_verified = True
        if req_min_age is not None or req_max_age is not None:
            if cand_age is not None:
                try:
                    c_age = float(cand_age)
                    if req_min_age is not None and c_age < float(req_min_age):
                        is_age_verified = False
                    if req_max_age is not None and c_age > float(req_max_age):
                        is_age_verified = False
                except (ValueError, TypeError):
                    is_age_verified = False
            else:
                is_age_verified = False

        if is_gender_verified and is_age_verified:
            demo_status = "Verified Match"
        else:
            demo_status = "Unspecified on Resume"
            # Soft demographic ranking: resumes that match qualifications but omit demographics
            # are ranked directly below verified profiles rather than being discarded
            if is_domain_match:
                final_score = round(max(35.0, final_score - 15.0), 1)
            tier_label = f"{tier_label} (Demographics Unspecified)"

    breakdown = {
        "role": role_pts,
        "work": work_pts,
        "skills": skills_pts,
        "education": edu_pts,
        "experience": exp_pts,
        "tier": tier_label,
        "demographics": demo_status
    }
    return final_score, breakdown


def build_cross_encoder_passage(payload: dict) -> str:
    """Builds the structured cross-encoder evaluation passage from a candidate payload."""
    p = payload or {}
    desigs = ", ".join((p.get("designation") or [])[:5])
    all_skills = p.get("skills", []) or []
    # Exclude generic soft skills from cross-encoder passage to evaluate domain competencies only
    domain_skills = [s for s in all_skills if s.strip().lower() not in GENERIC_SOFT_SKILLS]
    skills_str = ", ".join(domain_skills[:25])
    exp = p.get("total_experience", 0.0)
    summary = p.get("summary") or ""

    we_list = p.get("work_experience") or []
    exp_resp = []
    if we_list:
        for idx, we in enumerate(we_list[:5]):
            r = we.get("role") or ""
            c = we.get("company") or ""
            resp = we.get("responsibilities") or []
            if idx == 0:
                sel = resp[:3]
            elif idx == 1:
                sel = resp[:2]
            else:
                sel = resp[:1]
            b_text = " ".join([b.strip() for b in sel])
            if b_text:
                exp_resp.append(f"{r} @ {c}: {b_text}")
            elif r or c:
                exp_resp.append(f"{r} @ {c}")
    elif p.get("company_details"):
        comp_lines = [c for c in p.get("company_details", []) if not c.startswith("EXPERIENCE") and not c.startswith("Total experience")]
        exp_resp = comp_lines[:5]

    exp_block = " | ".join(exp_resp)
    proj_list = p.get("projects") or []
    proj_str = f" Projects: {'; '.join([str(x).strip() for x in proj_list[:3]])}" if proj_list else ""
    deg_str = ", ".join((p.get("degree") or [])[:4])
    return f"Role: {desigs}. Degrees: {deg_str}. Experience: {exp} years. Work: {exp_block}. Domain Skills: {skills_str}. Summary: {summary}.{proj_str}"


def calibrate_direct_norm_ce(cross_score: Optional[float], raw_cosine: float) -> float:
    """
    Absolute calibration for 1-to-1 or small-batch direct matching so a single uploaded
    resume does not collapse under min-max batch normalization (min == max).
    """
    norm_cos = min(1.0, max(0.0, (float(raw_cosine) - 0.74) / 0.18))
    if cross_score is not None:
        lce = math.log(1.0 + max(0.0, float(cross_score)) * 500.0)
        norm_lce = min(1.0, max(0.0, lce / 2.2))
        return round(0.55 * norm_lce + 0.45 * norm_cos, 4)
    return round(max(0.0, min(1.0, (float(raw_cosine) - 0.70) / 0.25)), 4)


def _parse_iso_or_date_utc(raw_val: str, is_end_bound: bool = False) -> datetime:
    """Parses YYYY-MM-DD or ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    val = str(raw_val or "").strip()
    if not val:
        raise ValueError("Empty date value")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
        dt = datetime.strptime(val, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if is_end_bound:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt
    normalized = val[:-1] + "+00:00" if val.endswith("Z") else val
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def resolve_freshness_filter(
    freshness: Optional[str] = None,
    freshness_days: Optional[float] = None,
    arrived_after: Optional[str] = None,
    arrived_before: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolves resume arrival/update freshness constraints from presets
    ('1m', '3m', '3-4_months', '6m', '1y', '2y', '10y', 'last_month', etc.),
    numeric days (`freshness_days`), or explicit ISO/YYYY-MM-DD dates.
    """
    now_dt = datetime.now(timezone.utc)
    after_str = (arrived_after or "").strip() or None
    before_str = (arrived_before or "").strip() or None
    preset_raw = (freshness or "").strip()

    # 1. Explicit date bounds take priority if supplied
    if after_str or before_str:
        try:
            after_dt = _parse_iso_or_date_utc(after_str, is_end_bound=False) if after_str else None
            before_dt = _parse_iso_or_date_utc(before_str, is_end_bound=True) if before_str else None
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid freshness date format: {e}")

        if after_dt and before_dt and after_dt > before_dt:
            raise HTTPException(status_code=400, detail="arrived_after must be earlier than or equal to arrived_before")

        if after_dt and before_dt:
            label = f"{after_dt.strftime('%Y-%m-%d')} to {before_dt.strftime('%Y-%m-%d')}"
        elif after_dt:
            label = f"Since {after_dt.strftime('%Y-%m-%d')}"
        else:
            label = f"Until {before_dt.strftime('%Y-%m-%d')}"

        return {
            "active": True,
            "source": "date_range",
            "preset": "custom",
            "days": None,
            "label": label,
            "arrived_after": after_dt.isoformat() if after_dt else None,
            "arrived_before": before_dt.isoformat() if before_dt else None,
            "min_ts": round(after_dt.timestamp(), 3) if after_dt else None,
            "max_ts": round(before_dt.timestamp(), 3) if before_dt else None,
        }

    # 2. Numeric days parameter
    days_val: Optional[float] = None
    source = "none"
    label = "All Time"
    preset_norm = re.sub(r"[\s\-]+", "_", preset_raw.lower()).strip("_")

    if freshness_days is not None:
        try:
            d_num = float(freshness_days)
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="freshness_days must be numeric")
        if d_num > 0:
            days_val = d_num
            source = "days"
            clean_d = int(d_num) if d_num.is_integer() else round(d_num, 1)
            label = f"Last {clean_d} Day{'s' if clean_d != 1 else ''}"

    # 3. Preset or natural-language string
    elif preset_norm and preset_norm not in ("all", "all_time", "any", "none"):
        preset_map = {
            "7d": (7, "Last 7 Days"),
            "last_7_days": (7, "Last 7 Days"),
            "1w": (7, "Last 7 Days"),
            "last_week": (7, "Last 7 Days"),
            "1m": (30, "Last 1 Month"),
            "30d": (30, "Last 1 Month"),
            "last_month": (30, "Last 1 Month"),
            "last_1_month": (30, "Last 1 Month"),
            "3m": (90, "Last 3 Months"),
            "90d": (90, "Last 3 Months"),
            "last_3_months": (90, "Last 3 Months"),
            "4m": (120, "Last 3–4 Months"),
            "120d": (120, "Last 3–4 Months"),
            "last_4_months": (120, "Last 4 Months"),
            "3_4_months": (120, "Last 3–4 Months"),
            "last_3_4_months": (120, "Last 3–4 Months"),
            "6m": (180, "Last 6 Months"),
            "180d": (180, "Last 6 Months"),
            "last_6_months": (180, "Last 6 Months"),
            "1y": (365, "Last 1 Year"),
            "365d": (365, "Last 1 Year"),
            "last_year": (365, "Last 1 Year"),
            "last_1_year": (365, "Last 1 Year"),
            "2y": (730, "Last 2 Years"),
            "last_2_years": (730, "Last 2 Years"),
            "5y": (1825, "Last 5 Years"),
            "last_5_years": (1825, "Last 5 Years"),
            "10y": (3650, "Last 10 Years"),
            "last_10_years": (3650, "Last 10 Years"),
        }
        if preset_norm in preset_map:
            days_val, label = preset_map[preset_norm]
            source = "preset"
        else:
            m = re.search(
                r"(?:(\d+(?:\.\d+)?)\s*(?:-|to)\s*)?(\d+(?:\.\d+)?)\s*(d|day|days|w|wk|week|weeks|m|mo|month|months|y|yr|yrs|year|years)\b",
                preset_raw.lower(),
            )
            if not m:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported freshness value '{preset_raw}'. Use presets like 7d, 1m, 3m, 4m, 6m, 1y, 2y, 10y, freshness_days, or arrived_after/arrived_before."
                )
            qty = float(m.group(2))
            unit = m.group(3)
            if unit.startswith("d"):
                days_val = qty
            elif unit.startswith("w"):
                days_val = qty * 7
            elif unit.startswith("m"):
                days_val = qty * 30
            else:
                days_val = qty * 365
            source = "preset"
            label = f"Last {preset_raw}"

    if not days_val or days_val <= 0:
        return {
            "active": False,
            "source": "none",
            "preset": "all",
            "days": None,
            "label": "All Time",
            "arrived_after": None,
            "arrived_before": None,
            "min_ts": None,
            "max_ts": None,
        }

    cutoff_dt = now_dt - timedelta(days=days_val)
    return {
        "active": True,
        "source": source,
        "preset": preset_norm or f"{int(days_val)}d",
        "days": days_val,
        "label": label,
        "arrived_after": cutoff_dt.isoformat(),
        "arrived_before": now_dt.isoformat(),
        "min_ts": round(cutoff_dt.timestamp(), 3),
        "max_ts": None,
    }


def format_candidate_card_result(
    rank: int,
    pt_id: Any,
    payload: dict,
    raw_cosine: float,
    cross_score: Optional[float],
    match_percentage: float,
    score_bd: Dict[str, Any],
    query_text: str,
    jd_lower: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Formats a scored candidate payload into the standard frontend/API card dictionary."""
    p = payload or {}
    candidate_skills = p.get("skills", []) or []
    matched_skills = [
        s for s in candidate_skills
        if skill_matches_jd_text(s, query_text, jd_lower)
    ]
    other_skills = [s for s in candidate_skills if s not in matched_skills]

    card = {
        "rank": rank,
        "id": pt_id,
        "creator_id": p.get("creator_id"),
        "client_id": p.get("client_id"),
        "resume_id": p.get("resume_id"),
        "resumeid": p.get("resume_id"),
        "match_score": match_percentage,
        "score_breakdown": score_bd,
        "raw_score": round(float(raw_cosine), 4),
        "cross_encoder_score": round(cross_score, 4) if cross_score is not None else None,
        "name": resolve_candidate_display_name(p.get("name"), p.get("file_name", ""), p.get("email"), text=p.get("raw_text") or p.get("text") or ""),
        "file_name": p.get("file_name", ""),
        "email": p.get("email"),
        "mobile_number": p.get("mobile_number"),
        "linkedin": p.get("linkedin"),
        "github": p.get("github"),
        "total_experience": p.get("total_experience", 0.0),
        "designations": p.get("designation", []) or [],
        "company_details": p.get("company_details", []) or [],
        "work_experience": p.get("work_experience", []) or [],
        "education": p.get("EDUCATION", []) or [],
        "degrees": p.get("degree", []) or [],
        "matched_skills": matched_skills,
        "other_skills": other_skills[:15],
        "total_skills_count": len(candidate_skills),
        "summary": p.get("summary", ""),
        "gender": p.get("gender"),
        "age": p.get("age"),
        "dob": p.get("dob"),
        "projects": p.get("projects", []) or [],
        "certification": p.get("certification", []) or [],
        "resume_arrived_at": p.get("resume_arrived_at"),
        "resume_updated_at": p.get("resume_updated_at"),
        "resume_updated_ts": p.get("resume_updated_ts"),
    }
    if extra:
        card.update(extra)
    return card


@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    """Serves the main interactive recruiter dashboard."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/api/stats")
async def get_stats(request: Request):
    """Returns database telemetry scoped by Admin creatorId (no recruiter clientId filtering)."""
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Database not ready")

    raw_crid = _extract_param(request, None, "x-creator-id", "creatorId", "creator_id")
    eff_crid = None if (raw_crid and raw_crid.lower() in ("__all__", "all")) else raw_crid

    raw_cid = _extract_param(request, None, "x-client-id", "clientId", "client_id")
    eff_cid = None if (raw_cid and raw_cid.lower() in ("__all__", "all")) else raw_cid

    try:
        col_info = qdrant_client.get_collection(COLLECTION_NAME)
        points_count = get_client_points_count(eff_crid, None) if eff_crid else col_info.points_count
        status = col_info.status.value if hasattr(col_info.status, "value") else str(col_info.status)
    except Exception as e:
        points_count = 0
        status = f"Error: {e}"

    scope_mode = "creator_all_clients" if eff_crid else "unscoped"

    return {
        "collection": COLLECTION_NAME,
        "creator_id": eff_crid,
        "client_id": eff_cid,
        "filter_by_client": False,
        "scope_mode": scope_mode,
        "points_count": points_count,
        "status": status,
        "embedding_model": EMBED_MODEL_NAME,
        "embedding_dim": 512,
        "distance": "Cosine",
        "engine": "FastEmbed + ONNX Runtime (CPU)",
        "reranker_model": RERANK_MODEL_NAME if ranker else None,
        "pipeline": "Two-Stage Retrieval (Qdrant Bi-Encoder + FlashRank Cross-Encoder)"
    }


@app.post("/api/match")
async def match_jd(
    request: Request,
    background_tasks: BackgroundTasks,
    jd_text: Optional[str] = Form(None),
    jd_file: Optional[UploadFile] = File(None),
    additional_info: Optional[str] = Form(None),
    target_role: Optional[str] = Form(None),
    role: Optional[str] = Form(None),
    limit: Optional[int] = Form(None),
    min_experience: Optional[float] = Form(None),
    experience: Optional[str] = Form(None),
    experience_text: Optional[str] = Form(None),
    mandatory_skills: Optional[str] = Form(None),
    exclude_keywords: Optional[str] = Form(None),
    enable_rerank: Optional[bool] = Form(True),
    freshness: Optional[str] = Form(None),
    freshness_days: Optional[float] = Form(None),
    arrived_after: Optional[str] = Form(None),
    arrived_before: Optional[str] = Form(None),
    creatorId: Optional[str] = Form(None),
    creator_id: Optional[str] = Form(None),
    clientId: Optional[str] = Form(None),
    client_id: Optional[str] = Form(None),
    resumeid: Optional[str] = Form(None),
    resumeId: Optional[str] = Form(None),
    resume_id: Optional[str] = Form(None),
    filter_by_client: Optional[bool] = Form(False),
):
    """
    Main endpoint for matching a Job Description against the 590 resumes.
    Two-Stage Architecture:
      Stage 1: Filtered Dense Vector Search via Qdrant (Sub-10ms)
      Stage 2: Cross-Encoder Re-Ranking via FlashRank ONNX (Sub-20ms)

    Supports BOTH:
      1. multipart/form-data (File upload or Form fields)
      2. application/json (Raw JSON body)
    """
    t_start = time.perf_counter()
    search_id = str(uuid.uuid4())
    client_ip = request.client.host if request.client else None

    content_type = request.headers.get("content-type", "").lower()
    eff_limit = 10
    raw_exp_text = ""
    legacy_min_exp = None
    eff_mandatory_skills = ""
    eff_exclude_keywords = ""
    eff_additional_info = ""
    eff_target_role = ""
    query_text = ""
    source_filename = None
    jd_file_bytes = None
    extraction_method = "Pasted Text / JSON Body"
    eff_enable_rerank = True
    eff_freshness = ""
    eff_freshness_days = None
    eff_arrived_after = ""
    eff_arrived_before = ""
    raw_creator_id = ""
    raw_client_id = ""
    raw_resume_id = ""

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            body = {}
        query_text = (body.get("jd_text") or "").strip()
        eff_limit = int(body.get("limit", 10))
        raw_exp_text = str(body.get("experience") or body.get("experience_text") or "").strip()
        eff_additional_info = str(body.get("additional_info") or "").strip()
        eff_exclude_keywords = str(body.get("exclude_keywords") or body.get("negative_keywords") or body.get("exclude") or "").strip()
        eff_target_role = str(body.get("target_role") or body.get("role") or "").strip()
        if body.get("min_experience") is not None:
            try:
                legacy_min_exp = float(body.get("min_experience"))
            except (ValueError, TypeError):
                legacy_min_exp = None
        eff_mandatory_skills = str(body.get("mandatory_skills", "") or "")
        eff_enable_rerank = bool(body.get("enable_rerank", True))
        eff_freshness = str(body.get("freshness") or "").strip()
        if body.get("freshness_days") is not None:
            eff_freshness_days = body.get("freshness_days")
        eff_arrived_after = str(body.get("arrived_after") or "").strip()
        eff_arrived_before = str(body.get("arrived_before") or "").strip()
        raw_creator_id = str(body.get("creatorId") or body.get("creator_id") or "").strip()
        raw_client_id = str(body.get("clientId") or body.get("client_id") or "").strip()
        raw_resume_id = str(body.get("resumeid") or body.get("resumeId") or body.get("resume_id") or "").strip()
    else:
        eff_limit = int(limit) if limit is not None else 10
        raw_exp_text = (experience_text or experience or "").strip()
        eff_additional_info = str(additional_info or "").strip()
        eff_exclude_keywords = str(exclude_keywords or "").strip()
        eff_target_role = str(target_role or role or "").strip()
        if min_experience is not None:
            try:
                legacy_min_exp = float(min_experience)
            except (ValueError, TypeError):
                legacy_min_exp = None
        eff_mandatory_skills = mandatory_skills or ""
        eff_enable_rerank = bool(enable_rerank) if enable_rerank is not None else True
        eff_freshness = str(freshness or "").strip()
        eff_freshness_days = freshness_days
        eff_arrived_after = str(arrived_after or "").strip()
        eff_arrived_before = str(arrived_before or "").strip()
        raw_creator_id = str(creatorId or creator_id or "").strip()
        raw_client_id = str(clientId or client_id or "").strip()
        raw_resume_id = str(resumeid or resumeId or resume_id or "").strip()

        if jd_file and jd_file.filename:
            source_filename = Path(jd_file.filename).name
            jd_file_bytes = await jd_file.read()
            try:
                query_text, extraction_method = extract_text_from_upload(source_filename, jd_file_bytes)
            except Exception as e:
                background_tasks.add_task(
                    audit_logger.log_search,
                    search_id=search_id,
                    client_ip=client_ip,
                    source_file=source_filename,
                    jd_file_bytes=jd_file_bytes,
                    extraction_method="Failed Upload Extraction",
                    target_role_input=eff_target_role,
                    experience_input=raw_exp_text,
                    additional_info_input=eff_additional_info,
                    exclude_keywords_input=eff_exclude_keywords,
                    mandatory_skills_input=eff_mandatory_skills,
                    limit_requested=eff_limit,
                    enable_rerank=eff_enable_rerank,
                    error_detail=str(e),
                    client_id=_extract_param(request, raw_client_id, "x-client-id", "clientId", "client_id"),
                    creator_id=_extract_param(request, raw_creator_id, "x-creator-id", "creatorId", "creator_id"),
                )
                raise HTTPException(status_code=400, detail=f"Failed to read uploaded JD: {e}")
        elif jd_text:
            query_text = jd_text.strip()
            extraction_method = "Pasted Text"

    eff_creator_id = resolve_tenant_creator_id(request, raw_creator_id)
    raw_opt_cid = _extract_param(request, raw_client_id, "x-client-id", "clientId", "client_id")
    eff_client_id = None if (raw_opt_cid and raw_opt_cid.lower() in ("__all__", "all")) else raw_opt_cid
    eff_resume_id = resolve_optional_resume_id(request, raw_resume_id)

    if not query_text or len(query_text) < 15:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid Job Description with at least 15 characters, or upload a JD document."
        )

    # 1. Resolve experience requirement (user text input vs additional_info vs JD auto-detection)
    exp_filter = resolve_experience_filter(
        experience_text=raw_exp_text,
        additional_info=eff_additional_info,
        jd_text=query_text,
        legacy_min_exp=legacy_min_exp
    )

    # 1b. Parse exclusion terms (from dedicated exclude_keywords or recruiter notes)
    exclusion_terms = parse_exclusion_terms(eff_exclude_keywords, eff_additional_info)

    # 2. Extract keywords from JD to highlight matching skills
    jd_lower = query_text.lower()

    # 3. Embed JD via FastEmbed ONNX (pre-processed to isolate job specification from marketing boilerplate)
    t_embed_start = time.perf_counter()
    clean_job_query = clean_jd_text(query_text)
    query_vector = list(embed_model.embed([clean_job_query]))[0].tolist()
    t_embed = time.perf_counter() - t_embed_start

    # 4. Build Qdrant Filters
    filter_conditions = []

    # Soft Experience Scoring: do NOT hard-discard candidates at Stage 1.
    # In-range profiles get prioritized, while out-of-range candidates with matching backgrounds
    # are gracefully penalized in Stage 2 rather than rejected.
    min_exp = exp_filter.get("min_experience")
    max_exp = exp_filter.get("max_experience")
    exp_filter["mode"] = "soft_experience_scoring"
    exp_filter["applied_search_range"] = {
        "min": min_exp,
        "max": max_exp,
        "strategy": "Soft Experience Scoring (in-range prioritized, near-range scored right below)"
    }

    # Mandatory skills filter
    req_skills_list = [s.strip() for s in eff_mandatory_skills.split(",") if s.strip()]
    for skill in req_skills_list:
        filter_conditions.append(
            models.FieldCondition(
                key="skills",
                match=models.MatchValue(value=skill)
            )
        )

    # Demographic filters (Gender, Age) parsed from recruiter notes OR JD text
    demo_criteria = parse_demographic_criteria(eff_additional_info)
    if not demo_criteria:
        demo_criteria = parse_demographic_criteria(query_text)

    # Resume freshness (arrival/update timestamp) filter
    freshness_filter = resolve_freshness_filter(
        freshness=eff_freshness,
        freshness_days=eff_freshness_days,
        arrived_after=eff_arrived_after,
        arrived_before=eff_arrived_before,
    )

    must_conditions = list(filter_conditions)
    must_not_conditions = []

    if eff_creator_id is not None:
        must_conditions.append(
            models.FieldCondition(
                key="creator_id",
                match=models.MatchValue(value=eff_creator_id),
            )
        )
    if eff_resume_id is not None:
        must_conditions.append(
            models.FieldCondition(
                key="resume_id",
                match=models.MatchValue(value=eff_resume_id),
            )
        )

    if freshness_filter.get("active"):
        ts_range_kwargs = {}
        if freshness_filter.get("min_ts") is not None:
            ts_range_kwargs["gte"] = float(freshness_filter["min_ts"])
        if freshness_filter.get("max_ts") is not None:
            ts_range_kwargs["lte"] = float(freshness_filter["max_ts"])
        if ts_range_kwargs:
            must_conditions.append(
                models.FieldCondition(
                    key="resume_updated_ts",
                    range=models.Range(**ts_range_kwargs),
                )
            )

    if demo_criteria.get("gender"):
        req_g = demo_criteria["gender"].lower()
        opp_gender = "male" if req_g == "female" else ("female" if req_g == "male" else None)
        if opp_gender:
            must_not_conditions.append(
                models.FieldCondition(
                    key="gender",
                    match=models.MatchValue(value=opp_gender)
                )
            )

    if demo_criteria.get("min_age") is not None:
        must_not_conditions.append(
            models.FieldCondition(
                key="age",
                range=models.Range(lt=float(demo_criteria["min_age"]))
            )
        )

    if demo_criteria.get("max_age") is not None:
        must_not_conditions.append(
            models.FieldCondition(
                key="age",
                range=models.Range(gt=float(demo_criteria["max_age"]))
            )
        )

    query_filter = None
    if must_conditions or must_not_conditions:
        query_filter = models.Filter(
            must=must_conditions if must_conditions else None,
            must_not=must_not_conditions if must_not_conditions else None
        )

    # 5. Stage 1: Fast Candidate Retrieval via Qdrant Bi-Encoder
    t_search_start = time.perf_counter()
    # Broaden Stage 1 pool so FlashRank has access to in-range, near-range, and demographic-tiered talent
    base_pool = 120 if (demo_criteria or exclusion_terms or freshness_filter.get("active")) else 60
    initial_fetch_limit = max(eff_limit * 8, base_pool) if (eff_enable_rerank and ranker) else max(eff_limit * 4, 30)
    search_response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=initial_fetch_limit
    )
    t_search = time.perf_counter() - t_search_start

    # Exclusion Filtering (Drop candidates matching negative/exclusion terms)
    excluded_candidates_info = []
    filtered_points = []
    if exclusion_terms:
        for pt in search_response.points:
            p = pt.payload or {}
            is_excl, matched_term, matched_detail = check_candidate_excluded(p, exclusion_terms)
            if is_excl:
                resolved_name = resolve_candidate_display_name(p.get("name"), p.get("file_name", ""), p.get("email"))
                excluded_candidates_info.append({
                    "id": pt.id,
                    "name": resolved_name,
                    "file_name": p.get("file_name", ""),
                    "term": matched_term,
                    "reason": matched_detail
                })
            else:
                filtered_points.append(pt)
    else:
        filtered_points = list(search_response.points)

    # 6. Stage 2: Cross-Encoder Re-Ranking (FlashRank CPU)
    t_rerank = 0.0
    candidate_items = []

    if eff_enable_rerank and ranker and filtered_points:
        passages = [
            {"id": pt.id, "text": build_cross_encoder_passage(pt.payload or {}), "pt": pt}
            for pt in filtered_points
        ]

        t_rerank_start = time.perf_counter()
        jd_title = eff_target_role if eff_target_role else extract_jd_title(query_text)
        jd_reqs = extract_jd_qualifications(query_text)
        reqs_str = f" Required Qualifications: {', '.join(sorted(jd_reqs))}." if jd_reqs else ""
        rerank_query = f"Target Role: {jd_title}.{reqs_str} {extract_rerank_query(query_text, max_chars=1200)}"
        if eff_additional_info:
            rerank_query = f"{rerank_query}\n\nAdditional Recruiter Requirements & Notes:\n{eff_additional_info}"
        req = RerankRequest(query=rerank_query, passages=passages)
        reranked_results = ranker.rerank(req)
        t_rerank = time.perf_counter() - t_rerank_start

        # Stage 2: Multi-Factor Composite Scoring
        ce_scores = [float(r["score"]) for r in reranked_results]
        log_ces = [math.log(1.0 + max(0.0, s) * 500.0) for s in ce_scores]
        min_lce, max_lce = min(log_ces), max(log_ces)
        spread_lce = max_lce - min_lce if max_lce > min_lce else 1.0

        # Deduplicate candidates by identity (email/phone/name) so duplicate uploads never repeat
        seen_identities = set()
        deduped_results = []
        for r, lce in zip(reranked_results, log_ces):
            p = r["pt"].payload or {}
            c_name = (p.get("name") or "").strip().lower()
            c_email = (p.get("email") or "").strip().lower()
            c_phone = (p.get("mobile_number") or "").strip()
            ident = c_email if (c_email and c_email not in ["none", "null"]) else (c_phone if len(c_phone) >= 8 else c_name)
            if ident and ident in seen_identities:
                continue
            seen_identities.add(ident)
            r["log_ce"] = lce
            deduped_results.append(r)

        # Compute Production Multi-Factor Composite Match Percentage
        # Evaluates Role (25%), Work Responsibilities (25%), Domain Skills (20%), Education (15%), and Experience Range (15%)
        evaluated_items = []
        for r in deduped_results:
            pt = r["pt"]
            p = pt.payload or {}
            lce = r["log_ce"]
            norm_ce = (lce - min_lce) / spread_lce
            cs = float(r["score"])

            composite_score, score_bd = compute_composite_match_score(
                payload=p,
                norm_ce=norm_ce,
                jd_title=jd_title,
                jd_reqs=jd_reqs,
                query_text=query_text,
                min_exp=min_exp,
                max_exp=max_exp,
                demo_criteria=demo_criteria
            )
            evaluated_items.append((pt, cs, composite_score, score_bd))

        evaluated_items.sort(key=lambda x: x[2], reverse=True)
        candidate_items = evaluated_items[:eff_limit]
    else:
        jd_title = eff_target_role if eff_target_role else extract_jd_title(query_text)
        jd_reqs = extract_jd_qualifications(query_text)

        seen_identities = set()
        deduped_pts = []
        for pt in filtered_points:
            p = pt.payload or {}
            c_name = (p.get("name") or "").strip().lower()
            c_email = (p.get("email") or "").strip().lower()
            c_phone = (p.get("mobile_number") or "").strip()
            ident = c_email if (c_email and c_email not in ["none", "null"]) else (c_phone if len(c_phone) >= 8 else c_name)
            if ident and ident in seen_identities:
                continue
            seen_identities.add(ident)
            deduped_pts.append(pt)

        scored_pts = []
        for pt in deduped_pts:
            p = pt.payload or {}
            cos = float(pt.score)
            norm_cos = max(0.0, min(1.0, (cos - 0.70) / 0.25))
            composite_score, score_bd = compute_composite_match_score(
                payload=p,
                norm_ce=norm_cos,
                jd_title=jd_title,
                jd_reqs=jd_reqs,
                query_text=query_text,
                min_exp=min_exp,
                max_exp=max_exp,
                demo_criteria=demo_criteria
            )
            scored_pts.append((pt, None, composite_score, score_bd))
        scored_pts.sort(key=lambda x: x[2], reverse=True)

        candidate_items = scored_pts[:eff_limit]

    # 7. Format Candidate Cards with Multi-Factor Metrics
    candidates = [
        format_candidate_card_result(
            rank=rank,
            pt_id=pt.id,
            payload=pt.payload or {},
            raw_cosine=float(pt.score),
            cross_score=cross_score,
            match_percentage=match_percentage,
            score_bd=score_bd,
            query_text=query_text,
            jd_lower=jd_lower,
        )
        for rank, (pt, cross_score, match_percentage, score_bd) in enumerate(candidate_items, 1)
    ]

    total_time_ms = round((time.perf_counter() - t_start) * 1000, 1)

    total_db_points = get_client_points_count(eff_creator_id, None)

    role_source = "manual_override" if eff_target_role else ("auto_detected" if (jd_title and jd_title != "Target Role") else "none")
    jd_quals_list = sorted(list(jd_reqs)) if jd_reqs else []
    exclusions_payload = {
        "applied_terms": exclusion_terms,
        "excluded_count": len(excluded_candidates_info),
        "excluded_candidates": excluded_candidates_info
    }

    background_tasks.add_task(
        audit_logger.log_search,
        search_id=search_id,
        client_ip=client_ip,
        source_file=source_filename,
        jd_file_bytes=jd_file_bytes,
        extraction_method=extraction_method,
        jd_text=query_text,
        jd_title=jd_title,
        role_source=role_source,
        target_role_input=eff_target_role,
        experience_input=raw_exp_text,
        additional_info_input=eff_additional_info,
        exclude_keywords_input=eff_exclude_keywords,
        mandatory_skills_input=eff_mandatory_skills,
        limit_requested=eff_limit,
        enable_rerank=eff_enable_rerank,
        experience_filter=exp_filter,
        demographics_filter=demo_criteria if demo_criteria else None,
        exclusions=exclusions_payload,
        jd_qualifications=jd_quals_list,
        candidates=candidates,
        total_time_ms=total_time_ms,
        embed_time_ms=round(t_embed * 1000, 1),
        search_time_ms=round(t_search * 1000, 1),
        rerank_time_ms=round(t_rerank * 1000, 1),
        freshness_filter=freshness_filter if freshness_filter.get("active") else None,
        client_id=eff_client_id,
        creator_id=eff_creator_id,
    )

    return {
        "success": True,
        "search_id": search_id,
        "creator_id": eff_creator_id,
        "creatorId": eff_creator_id,
        "client_id": eff_client_id,
        "clientId": eff_client_id,
        "resume_id": eff_resume_id,
        "resumeid": eff_resume_id,
        "filter_by_client": False,
        "scope_mode": "creator_all_clients",
        "total_database_points": total_db_points,
        "total_matches": len(candidates),
        "jd_title": jd_title,
        "role_source": role_source,
        "jd_qualifications": jd_quals_list,
        "experience_filter": exp_filter,
        "demographics_filter": demo_criteria if demo_criteria else None,
        "freshness_filter": freshness_filter if freshness_filter.get("active") else None,
        "additional_info": eff_additional_info if eff_additional_info else None,
        "exclusions": exclusions_payload,
        "total_time_ms": total_time_ms,
        "embed_time_ms": round(t_embed * 1000, 1),
        "search_time_ms": round(t_search * 1000, 1),
        "rerank_time_ms": round(t_rerank * 1000, 1),
        "two_stage_rerank": bool(eff_enable_rerank and ranker),
        "reranker_model": RERANK_MODEL_NAME if (eff_enable_rerank and ranker) else None,
        "source_file": source_filename,
        "extraction_method": extraction_method,
        "char_count": len(query_text),
        "word_count": len(query_text.split()),
        "query_preview": query_text[:200] + ("..." if len(query_text) > 200 else ""),
        "extracted_text": query_text,
        "candidates": candidates
    }


@app.post("/api/match-direct")
async def match_jd_direct(
    request: Request,
    background_tasks: BackgroundTasks,
    jd_text: Optional[str] = Form(None),
    jd_file: Optional[UploadFile] = File(None),
    resume_files: Optional[List[UploadFile]] = File(None),
    resume_file: Optional[UploadFile] = File(None),
    additional_info: Optional[str] = Form(None),
    target_role: Optional[str] = Form(None),
    role: Optional[str] = Form(None),
    min_experience: Optional[float] = Form(None),
    experience: Optional[str] = Form(None),
    experience_text: Optional[str] = Form(None),
    mandatory_skills: Optional[str] = Form(None),
    exclude_keywords: Optional[str] = Form(None),
    enable_rerank: Optional[bool] = Form(True),
    save_to_db: Optional[bool] = Form(False),
    creatorId: Optional[str] = Form(None),
    creator_id: Optional[str] = Form(None),
    clientId: Optional[str] = Form(None),
    client_id: Optional[str] = Form(None),
    resumeid: Optional[str] = Form(None),
    resumeId: Optional[str] = Form(None),
    resume_id: Optional[str] = Form(None),
    resumeids: Optional[str] = Form(None),
    resumeIds: Optional[str] = Form(None),
    resume_ids: Optional[str] = Form(None),
):
    """
    Direct 1-to-1 or 1-to-N comparison: matches one Job Description (text or file)
    directly against one or more uploaded resume files without searching the entire DB.
    Option A default: save_to_db=False (compare-only in RAM). When save_to_db=True is explicitly
    requested, resume ingestion is delegated to ats_parser (/api/v1/parse-batch) so only one service writes to Qdrant.
    Always returns exact percentage scores for every uploaded resume, including < 35% scores.
    """
    t_start = time.perf_counter()
    search_id = str(uuid.uuid4())
    client_ip = request.client.host if request.client else None

    uploaded_resumes = [
        uf for uf in ((resume_files or []) + ([resume_file] if resume_file else []))
        if uf and uf.filename
    ]
    if not uploaded_resumes:
        raise HTTPException(status_code=400, detail="Please upload at least one resume file to compare.")

    eff_save_to_db = bool(save_to_db) if save_to_db is not None else False
    raw_crid = creatorId or creator_id
    raw_cid = clientId or client_id
    if eff_save_to_db:
        eff_creator_id, eff_client_id = resolve_required_upload_tenants(request, raw_crid, raw_cid)
    else:
        opt_crid = _extract_param(request, raw_crid, "x-creator-id", "creatorId", "creator_id")
        opt_cid = _extract_param(request, raw_cid, "x-client-id", "clientId", "client_id")
        eff_creator_id = None if (opt_crid and opt_crid.lower() in ("__all__", "all")) else opt_crid
        eff_client_id = None if (opt_cid and opt_cid.lower() in ("__all__", "all")) else opt_cid

    scalar_resume_id = resolve_optional_resume_id(request, resumeid, resumeId, resume_id)
    try:
        direct_form_data = await request.form()
    except Exception:
        direct_form_data = None
    batch_resume_ids = _extract_batch_resume_ids(
        request,
        direct_form_data,
        len(uploaded_resumes),
        scalar_fallback=scalar_resume_id,
        explicit_list_fallback=resumeids or resumeIds or resume_ids,
    )

    eff_enable_rerank = True if enable_rerank is None else bool(enable_rerank)
    raw_exp_text = (experience_text or experience or "").strip()
    eff_additional_info = str(additional_info or "").strip()
    eff_exclude_keywords = str(exclude_keywords or "").strip()
    eff_target_role = str(target_role or role or "").strip()
    eff_mandatory_skills = mandatory_skills or ""

    legacy_min_exp = None
    if min_experience is not None:
        try:
            legacy_min_exp = float(min_experience)
        except (ValueError, TypeError):
            legacy_min_exp = None

    query_text = ""
    source_filename = None
    jd_file_bytes = None
    extraction_method = "Pasted Text"

    if jd_file and jd_file.filename:
        source_filename = Path(jd_file.filename).name
        jd_file_bytes = await jd_file.read()
        try:
            query_text, extraction_method = extract_text_from_upload(source_filename, jd_file_bytes)
        except Exception as e:
            background_tasks.add_task(
                audit_logger.log_search,
                search_id=search_id,
                client_ip=client_ip,
                source_file=source_filename,
                jd_file_bytes=jd_file_bytes,
                extraction_method="Failed Upload Extraction",
                target_role_input=eff_target_role,
                experience_input=raw_exp_text,
                additional_info_input=eff_additional_info,
                exclude_keywords_input=eff_exclude_keywords,
                mandatory_skills_input=eff_mandatory_skills,
                limit_requested=len(uploaded_resumes),
                enable_rerank=eff_enable_rerank,
                error_detail=str(e),
                match_mode="direct_match",
                client_id=eff_client_id,
                creator_id=eff_creator_id,
            )
            raise HTTPException(status_code=400, detail=f"Failed to read uploaded JD: {e}")
    elif jd_text:
        query_text = jd_text.strip()

    if not query_text or len(query_text) < 15:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid Job Description with at least 15 characters, or upload a JD document."
        )

    exp_filter = resolve_experience_filter(
        experience_text=raw_exp_text,
        additional_info=eff_additional_info,
        jd_text=query_text,
        legacy_min_exp=legacy_min_exp
    )
    min_exp = exp_filter.get("min_experience")
    max_exp = exp_filter.get("max_experience")
    exp_filter["mode"] = "direct_comparison"
    exp_filter["applied_search_range"] = {
        "min": min_exp,
        "max": max_exp,
        "strategy": "Direct Resume Comparison (all uploaded resumes scored)"
    }

    exclusion_terms = parse_exclusion_terms(eff_exclude_keywords, eff_additional_info)
    demo_criteria = parse_demographic_criteria(eff_additional_info)
    if not demo_criteria:
        demo_criteria = parse_demographic_criteria(query_text)

    jd_lower = query_text.lower()
    jd_title = eff_target_role if eff_target_role else extract_jd_title(query_text)
    jd_reqs = extract_jd_qualifications(query_text)
    req_skills_list = [s.strip() for s in eff_mandatory_skills.split(",") if s.strip()]

    t_embed_start = time.perf_counter()
    clean_job_query = clean_jd_text(query_text)
    jd_vec = np.array(list(embed_model.embed([clean_job_query]))[0], dtype=np.float32)
    jd_norm = float(np.linalg.norm(jd_vec))
    t_embed = time.perf_counter() - t_embed_start

    # Parse (and optionally delegate Qdrant persistence to ats_parser) every uploaded resume
    t_parse_start = time.perf_counter()
    processed_items = []
    parse_errors = []

    if eff_save_to_db:
        staged_entries: List[Tuple[int, str, Optional[str], bytes, Optional[str]]] = []
        for idx, upload_file in enumerate(uploaded_resumes):
            safe_filename = Path(upload_file.filename).name
            item_resume_id = batch_resume_ids[idx] if idx < len(batch_resume_ids) else None
            content = await upload_file.read()
            if not content:
                parse_errors.append({"file_name": safe_filename, "error": "Uploaded file is empty"})
                background_tasks.add_task(
                    audit_logger.log_resume_upload,
                    client_ip=client_ip,
                    file_name=safe_filename,
                    parsing_time_seconds=0.0,
                    status="error",
                    error_detail="Uploaded file is empty",
                    client_id=eff_client_id,
                    creator_id=eff_creator_id,
                    resume_id=item_resume_id,
                )
                continue
            staged_entries.append((idx, safe_filename, item_resume_id, content, upload_file.content_type))

        if staged_entries:
            delegated_results = await _delegate_resumes_to_ats_parser(
                [(fn, b, ct) for _, fn, _, b, ct in staged_entries],
                creator_id=eff_creator_id,
                client_id=eff_client_id,
                resume_ids=[rid for _, _, rid, _, _ in staged_entries],
            )
            for (idx, safe_filename, item_resume_id, _, _), flat_record in zip(staged_entries, delegated_results):
                if flat_record.get("batch_status") == "failed":
                    err_msg = flat_record.get("error") or "ats_parser failed to parse resume"
                    parse_errors.append({"file_name": safe_filename, "error": err_msg})
                    background_tasks.add_task(
                        audit_logger.log_resume_upload,
                        client_ip=client_ip,
                        file_name=safe_filename,
                        parsing_time_seconds=0.0,
                        status="error",
                        error_detail=err_msg,
                        client_id=eff_client_id,
                        creator_id=eff_creator_id,
                        resume_id=item_resume_id,
                    )
                    continue

                point_id = flat_record.get("id") if isinstance(flat_record.get("id"), int) else None
                saved_flag = point_id is not None
                update_reasons = flat_record.get("update_reasons", []) or []
                payload = None
                res_vec = None

                if qdrant_client and point_id is not None:
                    try:
                        retrieved = qdrant_client.retrieve(
                            collection_name=COLLECTION_NAME,
                            ids=[point_id],
                            with_payload=True,
                            with_vectors=True
                        )
                        if retrieved:
                            pt_rec = retrieved[0]
                            if pt_rec.payload:
                                payload = pt_rec.payload
                            vec_data = pt_rec.vector
                            if isinstance(vec_data, dict):
                                vec_data = next(iter(vec_data.values()), None)
                            if vec_data is not None:
                                res_vec = np.array(vec_data, dtype=np.float32)
                    except Exception:
                        pass

                if payload is None:
                    payload = dict(flat_record)
                    payload.setdefault("file_name", safe_filename)
                if eff_creator_id and not payload.get("creator_id"):
                    payload["creator_id"] = eff_creator_id
                if eff_client_id and not payload.get("client_id"):
                    payload["client_id"] = eff_client_id
                if item_resume_id and not payload.get("resume_id"):
                    payload["resume_id"] = item_resume_id

                parse_sec = round(float(flat_record.get("parsing_time_seconds") or 0.0), 2)
                resolved_name = resolve_candidate_display_name(
                    payload.get("name"),
                    safe_filename,
                    payload.get("email"),
                    text=payload.get("raw_text") or payload.get("text") or ""
                )
                background_tasks.add_task(
                    audit_logger.log_resume_upload,
                    client_ip=client_ip,
                    file_name=safe_filename,
                    point_id=point_id,
                    resolved_name=resolved_name,
                    total_experience=payload.get("total_experience", 0.0),
                    designations=payload.get("designation", []) or [],
                    skills_count=len(payload.get("skills", []) or []),
                    email=payload.get("email"),
                    mobile_number=payload.get("mobile_number"),
                    update_reasons=update_reasons,
                    parsing_time_seconds=parse_sec,
                    status="success",
                    client_id=eff_client_id,
                    creator_id=eff_creator_id,
                    resume_id=payload.get("resume_id"),
                )

                if res_vec is None:
                    cand_text = build_candidate_search_text(payload) or safe_filename
                    res_vec = np.array(list(embed_model.embed([cand_text]))[0], dtype=np.float32)

                res_norm = float(np.linalg.norm(res_vec))
                raw_cosine = float(np.dot(jd_vec, res_vec) / (jd_norm * res_norm)) if (jd_norm > 0 and res_norm > 0) else 0.0

                processed_items.append({
                    "temp_idx": idx,
                    "point_id": point_id,
                    "file_name": safe_filename,
                    "payload": payload,
                    "raw_cosine": raw_cosine,
                    "saved_to_db": saved_flag,
                    "update_reasons": update_reasons,
                    "parsing_time_seconds": parse_sec,
                })
    else:
        for idx, upload_file in enumerate(uploaded_resumes):
            safe_filename = Path(upload_file.filename).name
            item_resume_id = batch_resume_ids[idx] if idx < len(batch_resume_ids) else None
            t_file_start = time.perf_counter()
            try:
                content = await upload_file.read()
                if not content:
                    raise ValueError("Uploaded file is empty")

                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / safe_filename
                    with open(tmp_path, "wb") as f:
                        f.write(content)
                    flat_record = process_resume(
                        file_path=str(tmp_path),
                        resume_id=0,
                        output_dir=tmp_dir,
                        verbose=False
                    )
                if not flat_record or not isinstance(flat_record, dict):
                    raise ValueError("ATS parser returned empty record")
                payload = dict(flat_record)
                payload.setdefault("file_name", safe_filename)
                if eff_creator_id:
                    payload["creator_id"] = eff_creator_id
                if eff_client_id:
                    payload["client_id"] = eff_client_id
                if item_resume_id:
                    payload["resume_id"] = item_resume_id
                parse_sec = round(time.perf_counter() - t_file_start, 2)

                cand_text = build_candidate_search_text(payload)
                if not cand_text.strip():
                    cand_text = safe_filename
                res_vec = np.array(list(embed_model.embed([cand_text]))[0], dtype=np.float32)
                res_norm = float(np.linalg.norm(res_vec))
                raw_cosine = float(np.dot(jd_vec, res_vec) / (jd_norm * res_norm)) if (jd_norm > 0 and res_norm > 0) else 0.0

                processed_items.append({
                    "temp_idx": idx,
                    "point_id": None,
                    "file_name": safe_filename,
                    "payload": payload,
                    "raw_cosine": raw_cosine,
                    "saved_to_db": False,
                    "update_reasons": [],
                    "parsing_time_seconds": parse_sec,
                })
            except Exception as e:
                parse_errors.append({"file_name": safe_filename, "error": str(e)})

    t_search = time.perf_counter() - t_parse_start

    if not processed_items:
        err_msg = "; ".join([f"{err['file_name']}: {err['error']}" for err in parse_errors]) or "No valid resumes parsed."
        background_tasks.add_task(
            audit_logger.log_search,
            search_id=search_id,
            client_ip=client_ip,
            source_file=source_filename,
            jd_file_bytes=jd_file_bytes,
            extraction_method=extraction_method,
            jd_text=query_text,
            jd_title=jd_title,
            target_role_input=eff_target_role,
            experience_input=raw_exp_text,
            additional_info_input=eff_additional_info,
            exclude_keywords_input=eff_exclude_keywords,
            mandatory_skills_input=eff_mandatory_skills,
            limit_requested=len(uploaded_resumes),
            enable_rerank=eff_enable_rerank,
            error_detail=err_msg,
            match_mode="direct_match",
            client_id=eff_client_id,
            creator_id=eff_creator_id,
        )
        raise HTTPException(status_code=400, detail=f"Failed to parse uploaded resume(s): {err_msg}")

    # Stage 2: Cross-Encoder Evaluation (with calibrated absolute normalization for 1-to-1 / small batches)
    t_rerank = 0.0
    cross_scores_map: Dict[int, float] = {}
    if eff_enable_rerank and ranker:
        t_rerank_start = time.perf_counter()
        passages = [
            {"id": item["temp_idx"], "text": build_cross_encoder_passage(item["payload"])}
            for item in processed_items
        ]
        reqs_str = f" Required Qualifications: {', '.join(sorted(jd_reqs))}." if jd_reqs else ""
        rerank_query = f"Target Role: {jd_title}.{reqs_str} {extract_rerank_query(query_text, max_chars=1200)}"
        if eff_additional_info:
            rerank_query = f"{rerank_query}\n\nAdditional Recruiter Requirements & Notes:\n{eff_additional_info}"
        reranked = ranker.rerank(RerankRequest(query=rerank_query, passages=passages))
        for r in reranked:
            cross_scores_map[int(r["id"])] = float(r["score"])
        t_rerank = time.perf_counter() - t_rerank_start

    excluded_candidates_info = []
    scored_entries = []

    for item in processed_items:
        p = item["payload"]
        cs = cross_scores_map.get(item["temp_idx"])
        norm_ce = calibrate_direct_norm_ce(cs, item["raw_cosine"])

        composite_score, score_bd = compute_composite_match_score(
            payload=p,
            norm_ce=norm_ce,
            jd_title=jd_title,
            jd_reqs=jd_reqs,
            query_text=query_text,
            min_exp=min_exp,
            max_exp=max_exp,
            demo_criteria=demo_criteria
        )

        # Evaluate exclusions without dropping so direct uploads always display their exact %
        is_excl = False
        excl_reason = None
        if exclusion_terms:
            is_excl, matched_term, matched_detail = check_candidate_excluded(p, exclusion_terms)
            if is_excl:
                excl_reason = f"Matches excluded term '{matched_term}' ({matched_detail})"
                resolved_name = resolve_candidate_display_name(p.get("name"), item["file_name"], p.get("email"))
                excluded_candidates_info.append({
                    "id": item["point_id"],
                    "name": resolved_name,
                    "file_name": item["file_name"],
                    "term": matched_term,
                    "reason": matched_detail
                })

        # Flag missing mandatory skills without hiding the uploaded resume
        cand_skills_lower = {str(s).strip().lower() for s in (p.get("skills", []) or [])}
        missing_mandatory = [
            req_s for req_s in req_skills_list
            if req_s.lower() not in cand_skills_lower and req_s.lower() not in str(p.get("raw_text") or p.get("text") or "").lower()
        ]

        scored_entries.append((item, cs, composite_score, score_bd, is_excl, excl_reason, missing_mandatory))

    scored_entries.sort(key=lambda x: (x[2], x[0]["raw_cosine"]), reverse=True)

    candidates = []
    for rank, (item, cs, composite_score, score_bd, is_excl, excl_reason, missing_mandatory) in enumerate(scored_entries, 1):
        candidates.append(
            format_candidate_card_result(
                rank=rank,
                pt_id=item["point_id"],
                payload=item["payload"],
                raw_cosine=item["raw_cosine"],
                cross_score=cs,
                match_percentage=composite_score,
                score_bd=score_bd,
                query_text=query_text,
                jd_lower=jd_lower,
                extra={
                    "saved_to_db": item["saved_to_db"],
                    "update_reasons": item["update_reasons"],
                    "excluded": is_excl,
                    "exclusion_reason": excl_reason,
                    "missing_mandatory_skills": missing_mandatory,
                    "parsing_time_seconds": item["parsing_time_seconds"],
                }
            )
        )

    total_time_ms = round((time.perf_counter() - t_start) * 1000, 1)

    total_db_points = get_client_points_count(eff_creator_id, None)

    role_source = "manual_override" if eff_target_role else ("auto_detected" if (jd_title and jd_title != "Target Role") else "none")
    jd_quals_list = sorted(list(jd_reqs)) if jd_reqs else []
    exclusions_payload = {
        "applied_terms": exclusion_terms,
        "excluded_count": len(excluded_candidates_info),
        "excluded_candidates": excluded_candidates_info
    }

    background_tasks.add_task(
        audit_logger.log_search,
        search_id=search_id,
        client_ip=client_ip,
        source_file=source_filename,
        jd_file_bytes=jd_file_bytes,
        extraction_method=extraction_method,
        jd_text=query_text,
        jd_title=jd_title,
        role_source=role_source,
        target_role_input=eff_target_role,
        experience_input=raw_exp_text,
        additional_info_input=eff_additional_info,
        exclude_keywords_input=eff_exclude_keywords,
        mandatory_skills_input=eff_mandatory_skills,
        limit_requested=len(uploaded_resumes),
        enable_rerank=eff_enable_rerank,
        experience_filter=exp_filter,
        demographics_filter=demo_criteria if demo_criteria else None,
        exclusions=exclusions_payload,
        jd_qualifications=jd_quals_list,
        candidates=candidates,
        total_time_ms=total_time_ms,
        embed_time_ms=round(t_embed * 1000, 1),
        search_time_ms=round(t_search * 1000, 1),
        rerank_time_ms=round(t_rerank * 1000, 1),
        match_mode="direct_match",
        client_id=eff_client_id,
        creator_id=eff_creator_id,
    )

    return {
        "success": True,
        "match_mode": "direct_match",
        "search_id": search_id,
        "creator_id": eff_creator_id,
        "creatorId": eff_creator_id,
        "client_id": eff_client_id,
        "clientId": eff_client_id,
        "save_to_db": eff_save_to_db,
        "total_database_points": total_db_points,
        "total_uploaded": len(uploaded_resumes),
        "total_matches": len(candidates),
        "errors": parse_errors,
        "jd_title": jd_title,
        "role_source": role_source,
        "jd_qualifications": jd_quals_list,
        "experience_filter": exp_filter,
        "demographics_filter": demo_criteria if demo_criteria else None,
        "additional_info": eff_additional_info if eff_additional_info else None,
        "exclusions": exclusions_payload,
        "total_time_ms": total_time_ms,
        "embed_time_ms": round(t_embed * 1000, 1),
        "search_time_ms": round(t_search * 1000, 1),
        "rerank_time_ms": round(t_rerank * 1000, 1),
        "two_stage_rerank": bool(eff_enable_rerank and ranker),
        "reranker_model": RERANK_MODEL_NAME if (eff_enable_rerank and ranker) else None,
        "source_file": source_filename,
        "extraction_method": extraction_method,
        "char_count": len(query_text),
        "word_count": len(query_text.split()),
        "query_preview": query_text[:200] + ("..." if len(query_text) > 200 else ""),
        "extracted_text": query_text,
        "candidates": candidates
    }


@app.post("/api/extract-jd")
async def extract_jd_preview(jd_file: UploadFile = File(...)):
    """
    Extracts text and auto-detects experience requirements from any uploaded JD
    document or image (Digital PDF, Scanned PDF via OCR, PNG, JPG, DOCX, TXT)
    WITHOUT executing a candidate search. Allows users to inspect and evaluate the extracted data.
    """
    if not jd_file or not jd_file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    content = await jd_file.read()
    try:
        extracted_text, method = extract_text_from_upload(jd_file.filename, content)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to extract text: {e}")

    exp_info = resolve_experience_filter(jd_text=extracted_text)
    detected_role = extract_jd_title(extracted_text)
    detected_quals = extract_jd_qualifications(extracted_text)
    detected_demo = parse_demographic_criteria(extracted_text)

    return {
        "success": True,
        "filename": jd_file.filename,
        "extraction_method": method,
        "char_count": len(extracted_text),
        "word_count": len(extracted_text.split()),
        "detected_role": detected_role,
        "detected_qualifications": sorted(list(detected_quals)),
        "detected_experience": exp_info,
        "detected_demographics": detected_demo if detected_demo else None,
        "extracted_text": extracted_text
    }


@app.post("/api/extract-jd-structured")
async def extract_jd_structured_endpoint(
    request: Request,
    jd_file: Optional[UploadFile] = File(None),
    jd_text: Optional[str] = Form(None),
):
    """
    Pure Python structured JD extractor for CRM auto-fill.
    Accepts either an uploaded JD file (PDF/Scanned PDF/Image/DOCX/TXT) or raw jd_text
    (via multipart/form-data or application/json) and returns 11 structured fields,
    strictly returning null for any field not present in the JD.
    """
    t0 = time.perf_counter()
    source_filename = None
    extraction_method = "Pasted Text"
    raw_text = ""

    content_type = request.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            body = {}
        raw_text = str(body.get("jd_text") or "").strip()
        extraction_method = "JSON Body Text"
    else:
        if jd_file and jd_file.filename:
            source_filename = Path(jd_file.filename).name
            content = await jd_file.read()
            try:
                raw_text, extraction_method = extract_text_from_upload(source_filename, content)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to extract text: {e}")
        elif jd_text:
            raw_text = jd_text.strip()

    if not raw_text or len(raw_text) < 15:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid JD document (jd_file) or provide jd_text (min 15 chars).",
        )

    structured = extract_structured_jd(
        jd_text=raw_text,
        extract_title_fn=extract_jd_title,
        resolve_exp_fn=resolve_experience_filter,
        clean_jd_fn=clean_jd_text,
        soft_skills=GENERIC_SOFT_SKILLS,
        skill_match_fn=skill_matches_jd_text,
    )

    return {
        "success": True,
        "filename": source_filename,
        "extraction_method": extraction_method,
        "extract_time_ms": round((time.perf_counter() - t0) * 1000, 1),
        **structured,
    }


@app.get("/api/candidate/{candidate_id}")
async def get_candidate_details(request: Request, candidate_id: int):
    """Retrieves full candidate payload by Point ID scoped by Admin creatorId (no recruiter clientId filtering)."""
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Database not ready")

    eff_creator_id = resolve_tenant_creator_id(request)

    records = qdrant_client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[candidate_id],
        with_payload=True
    )
    if not records:
        raise HTTPException(status_code=404, detail="Candidate not found")

    payload = dict(records[0].payload or {})
    if str(payload.get("creator_id") or "") != eff_creator_id:
        raise HTTPException(status_code=404, detail="Candidate not found for this creatorId")

    payload["resumeid"] = payload.get("resume_id")
    payload["name"] = resolve_candidate_display_name(payload.get("name"), payload.get("file_name", ""), payload.get("email"), text=payload.get("raw_text") or payload.get("text") or "")
    return payload


@app.get("/api/resume/{file_name}")
async def download_original_resume(request: Request, file_name: str):
    """Serves the original resume file (PDF/DOCX/DOC) scoped by Admin creatorId across all its recruiters."""
    eff_creator_id = resolve_tenant_creator_id(request)
    eff_client_id = _extract_param(request, None, "x-client-id", "clientId", "client_id")
    if eff_client_id and eff_client_id.lower() in ("__all__", "all"):
        eff_client_id = None
    safe_file_name = Path(file_name).name

    resume_path = None
    safe_crdir = sanitize_client_dir(eff_creator_id)
    safe_cdir = sanitize_client_dir(eff_client_id) if eff_client_id else ""

    # Check Qdrant record under creator_id for exact stored_rel_path or ownership
    matched_payload = None
    if qdrant_client:
        try:
            must_conds = [
                models.FieldCondition(key="creator_id", match=models.MatchValue(value=eff_creator_id)),
                models.FieldCondition(key="file_name", match=models.MatchValue(value=safe_file_name)),
            ]
            hits, _ = qdrant_client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=models.Filter(must=must_conds),
                limit=10,
                with_payload=True,
            )
            if hits:
                if eff_client_id:
                    preferred = [h for h in hits if (h.payload or {}).get("client_id") == eff_client_id]
                    matched_payload = (preferred[0] if preferred else hits[0]).payload or {}
                else:
                    matched_payload = hits[0].payload or {}
        except Exception:
            matched_payload = None

    candidates_paths = []
    if matched_payload and matched_payload.get("stored_rel_path"):
        rel_candidate = (RESUMES_DIR / matched_payload["stored_rel_path"]).resolve()
        if RESUMES_DIR.resolve() in rel_candidate.parents:
            candidates_paths.append(rel_candidate)
    if safe_crdir and safe_cdir:
        candidates_paths.append(RESUMES_DIR / safe_crdir / safe_cdir / safe_file_name)
    if safe_crdir:
        candidates_paths.append(RESUMES_DIR / safe_crdir / safe_file_name)
        candidates_paths.extend(RESUMES_DIR.glob(f"{safe_crdir}/*/{safe_file_name}"))
    if matched_payload:
        candidates_paths.append(RESUMES_DIR / safe_file_name)

    for cp in candidates_paths:
        if cp.is_file():
            resume_path = cp
            break

    if not resume_path or not resume_path.exists():
        raise HTTPException(status_code=404, detail=f"Resume file not found: {safe_file_name}")

    # Determine media type
    ext = resume_path.suffix.lower()
    media_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".jfif": "image/jpeg",
    }
    media_type = media_types.get(ext, "application/octet-stream")
    return FileResponse(
        path=str(resume_path),
        filename=safe_file_name,
        media_type=media_type
    )


@app.post("/api/resumes/upload")
async def upload_and_ingest_resumes(
    request: Request,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    creatorId: Optional[str] = Form(None),
    creator_id: Optional[str] = Form(None),
    clientId: Optional[str] = Form(None),
    client_id: Optional[str] = Form(None),
    resumeid: Optional[str] = Form(None),
    resumeId: Optional[str] = Form(None),
    resume_id: Optional[str] = Form(None),
    resumeids: Optional[str] = Form(None),
    resumeIds: Optional[str] = Form(None),
    resume_ids: Optional[str] = Form(None),
):
    """
    Option A Single-Writer Proxy:
    Delegates resume parsing, duplicate/resumeid checks, and Qdrant writes exclusively to
    ats_parser (/api/v1/parse-batch) so only one process assigns Point IDs and writes to Qdrant.
    """
    if not qdrant_client:
        raise HTTPException(status_code=503, detail="Vector database not ready")
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    eff_creator_id, eff_client_id = resolve_required_upload_tenants(
        request, creatorId or creator_id, clientId or client_id
    )
    scalar_resume_id = resolve_optional_resume_id(request, resumeid, resumeId, resume_id)
    try:
        upload_form_data = await request.form()
    except Exception:
        upload_form_data = None
    batch_resume_ids = _extract_batch_resume_ids(
        request,
        upload_form_data,
        len(files),
        scalar_fallback=scalar_resume_id,
        explicit_list_fallback=resumeids or resumeIds or resume_ids,
    )

    client_ip = request.client.host if request.client else None
    ingested_resumes = []
    errors = []
    staged_files: List[Tuple[str, Optional[str], bytes, Optional[str], float]] = []

    for idx, upload_file in enumerate(files):
        if not upload_file.filename:
            continue

        filename = Path(upload_file.filename).name
        item_resume_id = batch_resume_ids[idx] if idx < len(batch_resume_ids) else None
        t_start = time.perf_counter()
        content = await upload_file.read()
        if not content:
            err_msg = "Uploaded file is empty"
            errors.append({"file_name": filename, "error": err_msg})
            background_tasks.add_task(
                audit_logger.log_resume_upload,
                client_ip=client_ip,
                file_name=filename,
                parsing_time_seconds=0.0,
                status="error",
                error_detail=err_msg,
                client_id=eff_client_id,
                creator_id=eff_creator_id,
                resume_id=item_resume_id,
            )
            continue
        staged_files.append((filename, item_resume_id, content, upload_file.content_type, t_start))

    if staged_files:
        delegated_results = await _delegate_resumes_to_ats_parser(
            [(fn, b, ct) for fn, _, b, ct, _ in staged_files],
            creator_id=eff_creator_id,
            client_id=eff_client_id,
            resume_ids=[rid for _, rid, _, _, _ in staged_files],
        )

        for (filename, item_resume_id, _, _, t_start), flat_record in zip(staged_files, delegated_results):
            if flat_record.get("batch_status") == "failed":
                err_msg = flat_record.get("error") or "ats_parser failed to parse resume"
                errors.append({"file_name": filename, "error": err_msg})
                background_tasks.add_task(
                    audit_logger.log_resume_upload,
                    client_ip=client_ip,
                    file_name=filename,
                    parsing_time_seconds=round(time.perf_counter() - t_start, 2),
                    status="error",
                    error_detail=err_msg,
                    client_id=eff_client_id,
                    creator_id=eff_creator_id,
                    resume_id=item_resume_id,
                )
                continue

            point_id = flat_record.get("id")
            t_total = time.perf_counter() - t_start
            name = resolve_candidate_display_name(
                flat_record.get("name"),
                filename,
                flat_record.get("email"),
                text=flat_record.get("raw_text") or flat_record.get("text") or "",
            )
            exp = flat_record.get("total_experience", 0.0)
            skills = flat_record.get("skills", []) or []
            desigs = flat_record.get("designation", []) or []
            update_reasons = flat_record.get("update_reasons", []) or []
            resolved_resume_id = flat_record.get("resume_id") or item_resume_id

            ingested_resumes.append({
                "id": point_id,
                "creator_id": eff_creator_id,
                "client_id": eff_client_id,
                "resume_id": resolved_resume_id,
                "resumeid": resolved_resume_id,
                "name": name,
                "file_name": filename,
                "total_experience": exp,
                "designations": desigs,
                "skills_count": len(skills),
                "skills_sample": skills[:8],
                "email": flat_record.get("email"),
                "mobile_number": flat_record.get("mobile_number"),
                "update_reasons": update_reasons,
                "parsing_time_seconds": round(t_total, 2),
            })
            background_tasks.add_task(
                audit_logger.log_resume_upload,
                client_ip=client_ip,
                file_name=filename,
                point_id=point_id,
                resolved_name=name,
                total_experience=exp,
                designations=desigs,
                skills_count=len(skills),
                email=flat_record.get("email"),
                mobile_number=flat_record.get("mobile_number"),
                update_reasons=update_reasons,
                parsing_time_seconds=round(t_total, 2),
                status="success",
                client_id=eff_client_id,
                creator_id=eff_creator_id,
                resume_id=resolved_resume_id,
            )

    total_count = get_client_points_count(eff_creator_id, None)

    return {
        "success": len(ingested_resumes) > 0,
        "creator_id": eff_creator_id,
        "creatorId": eff_creator_id,
        "client_id": eff_client_id,
        "clientId": eff_client_id,
        "ingested_count": len(ingested_resumes),
        "total_database_points": total_count,
        "ingested_resumes": ingested_resumes,
        "errors": errors
    }


@app.get("/api/logs/searches", dependencies=[Depends(verify_admin_log_access)])
async def get_search_audit_logs(
    limit: int = 50,
    offset: int = 0,
    only_irrelevant: bool = False,
    creatorId: Optional[str] = None,
    creator_id: Optional[str] = None,
    clientId: Optional[str] = None,
    client_id: Optional[str] = None,
):
    """Returns paginated search audit logs for tracking JDs, parsed filters, and matched results."""
    crid = normalize_client_id(creatorId or creator_id)
    cid = normalize_client_id(clientId or client_id)
    return audit_logger.list_searches(limit=max(1, min(limit, 200)), offset=max(0, offset), only_irrelevant=only_irrelevant, client_id=cid, creator_id=crid)


@app.get("/api/logs/searches/{search_id}", dependencies=[Depends(verify_admin_log_access)])
async def get_search_audit_detail(search_id: str):
    """Returns full stored JD text, filters, archived file path, and matched candidate snapshots for a search_id."""
    record = audit_logger.get_search(search_id)
    if not record:
        raise HTTPException(status_code=404, detail="Search log not found")
    return record


@app.get("/api/logs/uploads", dependencies=[Depends(verify_admin_log_access)])
async def get_upload_audit_logs(
    limit: int = 50,
    offset: int = 0,
    only_errors: bool = False,
    creatorId: Optional[str] = None,
    creator_id: Optional[str] = None,
    clientId: Optional[str] = None,
    client_id: Optional[str] = None,
):
    """Returns paginated resume upload & parsing audit logs."""
    crid = normalize_client_id(creatorId or creator_id)
    cid = normalize_client_id(clientId or client_id)
    return audit_logger.list_uploads(limit=max(1, min(limit, 200)), offset=max(0, offset), only_errors=only_errors, client_id=cid, creator_id=crid)


if __name__ == "__main__":
    import uvicorn
    print(f"Starting server on http://{HOST}:{PORT}")
    uvicorn.run("main:app", host=HOST, port=PORT, reload=True)

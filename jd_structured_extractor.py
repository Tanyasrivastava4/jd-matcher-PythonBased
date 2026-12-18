"""
Pure Python Structured Job Description (JD) Extractor.
Extracts 11 structured fields for CRM auto-fill without external LLM calls,
strictly returning None (null in JSON) whenever a field is not present in the JD.
"""

import re
import sys
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

ATS_PARSER_DIR = "/home/intileo/Desktop/python-based-parser/ats_parser"
if ATS_PARSER_DIR not in sys.path:
    sys.path.insert(0, ATS_PARSER_DIR)

from extractors.education import match_degree  # noqa: E402
from extractors.skills import _KP as SKILL_KP  # noqa: E402

KNOWN_LOCATIONS: Tuple[str, ...] = (
    "Delhi NCR", "New Delhi", "Navi Mumbai", "Greater Noida", "Noida", "Gurugram", "Gurgaon",
    "Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Thane", "Chennai",
    "Kolkata", "Ahmedabad", "Chandigarh", "Mohali", "Panchkula", "Jaipur", "Indore", "Kochi",
    "Cochin", "Thiruvananthapuram", "Trivandrum", "Coimbatore", "Bhubaneswar", "Nagpur",
    "Lucknow", "Surat", "Vadodara", "Faridabad", "Ghaziabad", "Bhopal", "Visakhapatnam",
    "Vizag", "Nashik", "Rajkot", "Dehradun", "Mysuru", "Mysore", "Mangaluru", "Mangalore",
    "PAN India", "Pan India", "Dubai", "Singapore", "London", "New York", "San Francisco",
    "Remote USA",
)

WORK_MODE_VALUES = {"Remote", "Hybrid", "Work From Office"}
NON_LOCATION_TOKENS = {
    "remote", "wfh", "work from home", "hybrid", "wfo", "work from office",
    "on-site", "onsite", "flexible", "anywhere", "work from anywhere", "na", "n/a",
}

VAGUE_SALARY_RE = re.compile(
    r"\b(?:best\s+in\s+(?:the\s+)?industry|competitive|negotiable|as\s+per\s+(?:market|industry|company)\s*(?:norms|standards)?|"
    r"commensurate\s+with\s+experience|not\s+disclosed|undisclosed|disclosed\s+later|to\s+be\s+discussed|tbd)\b",
    re.IGNORECASE,
)

RESP_HEADING_RE = re.compile(
    r"^\s*(?:key\s+responsibilities|roles?\s*(?:&|and)\s*responsibilities|job\s+responsibilities|"
    r"primary\s+responsibilities|core\s+responsibilities|responsibilities|duties\s*(?:&|and)\s*responsibilities|"
    r"what\s+you(?:'|’)?ll\s+do|what\s+you\s+will\s+do|day[\-\s]+to[\-\s]+day\s+responsibilities|"
    r"key\s+deliverables|job\s+duties)\s*[:\-–—]?\s*(.*)$",
    re.IGNORECASE,
)

SECTION_STOP_RE = re.compile(
    r"^\s*(?:required\s+(?:technical\s+)?skills?|desired\s+(?:skill\s*set|skills?|profile)|technical\s+skills?|"
    r"must[\-\s]+have\s+skills?|good[\-\s]+to[\-\s]+have|nice[\-\s]+to[\-\s]+have|core\s+competencies|"
    r"skills?\s*(?:&|and)\s*qualifications?|qualifications?|educational?\s+qualifications?|"
    r"education|eligibility|requirements?|key\s+requirements?|experience\s+required|"
    r"minimum\s+qualifications?|preferred\s+qualifications?|compensation|salary|budget|ctc|package|"
    r"benefits|perks|what\s+we\s+offer|about\s+(?:us|the\s+company)|company\s+overview|how\s+to\s+apply)\s*[:\-–—]?\s*$",
    re.IGNORECASE,
)

BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•●○◦▪▫■□▸►‣➤✓✔➢❖✦★✪\-\*]\s+|(?:\d{1,2}[.)]\s*))")
NUMBERED_ITEM_RE = re.compile(r"^\s*(\d{1,2})[.)]\s*(?=[A-Za-z])")
EDU_CUE_RE = re.compile(
    r"\b(?:education|qualification|qualifications|degree|graduate|graduation|post\s*graduate|"
    r"bachelor|master|doctorate|diploma|academic|eligibility|pursuing)\b",
    re.IGNORECASE,
)
CASE_SENSITIVE_EDU_RE = re.compile(
    r"\b(?:B\.?\s?Tech|B\.?\s?E\.?|M\.?\s?Tech|M\.?\s?E\.?|BCA|MCA|BBA|MBA|PGDM|"
    r"B\.?\s?Com|M\.?\s?Com|B\.?\s?Sc|M\.?\s?Sc|B\.?\s?A\.?|M\.?\s?A\.?|LLB|LLM|MBBS|Ph\.?D|CA|ICAI|ICSI|CS)\b"
)


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out: List[str] = []
    blank_run = 0
    for ln in lines:
        if not ln:
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(ln)
    return "\n".join(out).strip()


def extract_work_mode(text: str) -> Optional[str]:
    """Return 'Remote', 'Hybrid', 'Work From Office', or None if not explicitly present."""
    if not text:
        return None

    def _classify(chunk: str) -> Optional[str]:
        low = chunk.lower()
        if re.search(r"\bhybrid\b", low) or (
            re.search(r"\b(?:wfo|office)\b", low) and re.search(r"\b(?:wfh|home|remote)\b", low)
        ):
            return "Hybrid"
        if re.search(r"\b(?:work\s*from\s*office|wfo|on[\s-]?site|in[\s-]?office)\b", low):
            return "Work From Office"
        if re.search(r"\b(?:work\s*from\s*home|wfh|fully\s*remote|100%\s*remote|remote\s*work)\b", low):
            return "Remote"
        if re.search(r"(?:^|[:\-–—(\[/\s])remote(?:\s*position|\s*role|\s*only)?(?:$|[)\]/,\s])", low):
            if not re.search(r"\bremote\s+(?:support|desktop|access|server|team|teams|monitoring|troubleshooting)\b", low):
                return "Remote"
        return None

    # Priority 1: Explicit Work Mode label
    m = re.search(
        r"\b(?:work\s*mode|mode\s*of\s*work|workplace(?:\s*type)?|working\s*mode|work\s*type)\s*[:\-–—]\s*([^\n\r]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        hit = _classify(m.group(1))
        if hit:
            return hit

    # Priority 2: Location label containing '(Hybrid)' / '(Remote)' / '(On-site)'
    m_loc = re.search(
        r"\b(?:job\s*location|work\s*location|location)\s*[:\-–—]\s*([^\n\r]+)",
        text,
        re.IGNORECASE,
    )
    if m_loc:
        hit = _classify(m_loc.group(1))
        if hit:
            return hit

    # Priority 3: Whole document safe patterns
    if re.search(r"\bhybrid\b", text, re.IGNORECASE) or re.search(
        r"\b\d\s*days?\s*(?:in\s*)?(?:wfo|office)\b", text, re.IGNORECASE
    ):
        return "Hybrid"
    if re.search(r"\b(?:fully\s*remote|100%\s*remote|work\s*from\s*home|\bwfh\b)\b", text, re.IGNORECASE):
        return "Remote"
    if re.search(r"\b(?:work\s*from\s*office|\bwfo\b|\bon[\s-]?site\b|\bin[\s-]?office\b)\b", text, re.IGNORECASE):
        return "Work From Office"
    if re.search(r"\(\s*remote\s*\)", text, re.IGNORECASE):
        return "Remote"
    return None


def extract_location(text: str) -> Optional[str]:
    """Extract job location cleanly, returning None if only work mode or absent."""
    if not text:
        return None

    # Priority 1: Explicit Location header
    m = re.search(
        r"(?:^|\n)\s*(?:job\s*location|work\s*location|base\s*location|office\s*location|location|place\s*of\s*posting|city)\s*[:\-–—]\s*([^\n\r]+)",
        text,
        re.IGNORECASE,
    )
    if m:
        raw = m.group(1).strip()
        # Strip trailing tags like "(Hybrid)", "| Full-time"
        raw = re.sub(r"\s*\([^)]*\)", "", raw).strip()
        raw = raw.split("|", 1)[0].strip()
        raw = re.sub(r"\b(?:hybrid|remote|on[\s-]?site|wfo|wfh)\b", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"[\s,/\-–—]+$", "", re.sub(r"^[\s,/\-–—]+", "", raw)).strip()
        if raw and raw.lower() not in NON_LOCATION_TOKENS and len(raw) <= 80:
            return raw

    # Priority 2: Explicit parenthetical location on Role/Position/VP line (e.g., "Vice President Business Development (Delhi NCR)")
    for line in text.splitlines()[:25]:
        for m_paren in re.finditer(r"\(([^()\n]{2,40})\)", line):
            inner = m_paren.group(1).strip()
            for city in KNOWN_LOCATIONS:
                if city.lower() == inner.lower() or re.search(rf"\b{re.escape(city)}\b", inner, re.IGNORECASE):
                    return city

    # Priority 3: Explicit phrasing ("based in Noida", "Location - Pune") or known cities in top 25 lines
    top_lines = "\n".join(text.splitlines()[:25])
    m_based = re.search(
        r"\b(?:based\s+(?:in|out\s+of)|hiring\s+in|openings?\s+in|posted\s+in)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
        top_lines,
    )
    if m_based:
        cand = m_based.group(1).strip()
        if cand.lower() not in NON_LOCATION_TOKENS:
            for city in KNOWN_LOCATIONS:
                if city.lower() == cand.lower():
                    return city

    found_cities: List[str] = []
    for line in text.splitlines()[:25]:
        low = line.lower()
        if any(skip in low for skip in ("headquarter", "clients across", "offices in", "presence in", "international standards across", "standards across")):
            continue
        for city in KNOWN_LOCATIONS:
            if re.search(rf"\b{re.escape(city)}\b", line, re.IGNORECASE):
                if city not in found_cities:
                    found_cities.append(city)
        if found_cities:
            break

    if found_cities:
        return ", ".join(found_cities[:3])
    return None


def extract_number_of_positions(text: str) -> Optional[int]:
    """Extract explicit vacancy / opening count, returning None if omitted."""
    if not text:
        return None

    patterns = (
        r"\b(?:no\.?\s*of\s*(?:positions?|openings?|vacanc(?:y|ies))|number\s*of\s*(?:positions?|openings?|vacanc(?:y|ies))|"
        r"total\s*(?:positions?|openings?|vacancies)|openings?|vacanc(?:y|ies)|headcount)\s*[:\-–—]?\s*(\d{1,3})\b",
        r"\bpositions?\s*(?:available|open)?\s*[:\-–—]\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:open\s+)?(?:openings?|vacancies|positions?)\b",
        r"\b(?:hiring|looking\s+for|urgent\s+requirement\s+for)\s+(\d{1,2})\s+(?!(?:years?|yrs?|months?|days?|lpa|lakhs?|hours?|members?|people)\b)[A-Za-z]",
    )
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 500:
                return val
    return None


def extract_budget(text: str) -> Optional[str]:
    """
    Extract compensation / salary budget cleanly.
    Strictly returns None if unspecified or vague ('Best in Industry', 'Competitive', etc.).
    """
    if not text:
        return None

    dash = r"(?:-|–|—|to)"

    # 1. Explicit LPA / Lakhs range anywhere in text
    m_lpa = re.search(
        rf"(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d+)?)\s*(?:L|Lac|Lakh|Lakhs|LPA)?\s*{dash}\s*(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d+)?)\s*(?:L|Lac|Lakh|Lakhs|LPA)\b",
        text,
        re.IGNORECASE,
    )
    if m_lpa:
        mn, mx = float(m_lpa.group(1)), float(m_lpa.group(2))
        if 0 < mn <= mx <= 300:
            mn_s = int(mn) if mn.is_integer() else mn
            mx_s = int(mx) if mx.is_integer() else mx
            return f"{mn_s} - {mx_s} LPA"

    # 2. Up to X LPA
    m_upto = re.search(
        r"\b(?:up\s*to|upto|max(?:imum)?)\s*(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d+)?)\s*(?:L|Lac|Lakh|Lakhs|LPA)\b",
        text,
        re.IGNORECASE,
    )
    if m_upto:
        mx = float(m_upto.group(1))
        if 0 < mx <= 300:
            mx_s = int(mx) if mx.is_integer() else mx
            return f"Up to {mx_s} LPA"

    # 3. Single X LPA paired with compensation label
    m_single_lpa = re.search(
        r"\b(?:budget|ctc|salary|package|compensation|remuneration|pay)\b[^\n\r]{0,35}?(?:₹|Rs\.?|INR)?\s*(\d+(?:\.\d+)?)\s*(?:L|Lac|Lakh|Lakhs|LPA)\b",
        text,
        re.IGNORECASE,
    )
    if m_single_lpa:
        val = float(m_single_lpa.group(1))
        if 0 < val <= 300:
            v_s = int(val) if val.is_integer() else val
            return f"{v_s} LPA"

    # 4. Monthly INR range (e.g. "25,000 - 35,000 per month")
    m_monthly = re.search(
        rf"(?:₹|Rs\.?|INR)\s*([\d,]+)\s*{dash}\s*(?:₹|Rs\.?|INR)?\s*([\d,]+)\s*(?:/\s*month|per\s*month|p\.?m\.?)\b",
        text,
        re.IGNORECASE,
    )
    if m_monthly:
        return f"₹{m_monthly.group(1)} - ₹{m_monthly.group(2)} / month"

    # 5. Annual INR in raw rupee format (e.g. "₹12,00,000 - ₹18,00,000" or "INR 8,00,000 - 12,00,000")
    m_inr = re.search(
        rf"(?:₹|Rs\.?|INR)\s*([\d,]{{5,12}})\s*{dash}\s*(?:₹|Rs\.?|INR)?\s*([\d,]{{5,12}})(?:\s*(?:p\.?a\.?|per\s*annum|annum))?",
        text,
        re.IGNORECASE,
    )
    if m_inr:
        raw_mn = int(m_inr.group(1).replace(",", ""))
        raw_mx = int(m_inr.group(2).replace(",", ""))
        if 100000 <= raw_mn <= raw_mx <= 50000000:
            mn_lpa = round(raw_mn / 100000, 1)
            mx_lpa = round(raw_mx / 100000, 1)
            mn_s = int(mn_lpa) if mn_lpa.is_integer() else mn_lpa
            mx_s = int(mx_lpa) if mx_lpa.is_integer() else mx_lpa
            return f"{mn_s} - {mx_s} LPA"

    # 6. USD / EUR range (e.g. "$80k - $120k", "$90,000 - $120,000")
    m_usd = re.search(
        rf"\$\s*([\d,]+(?:\.\d+)?[kKmM]?)\s*{dash}\s*\$?\s*([\d,]+(?:\.\d+)?[kKmM]?)",
        text,
    )
    if m_usd:
        return f"${m_usd.group(1)} - ${m_usd.group(2)}"

    # 7. Check explicit Salary / Budget line (reject vague phrases cleanly -> None)
    m_line = re.search(
        r"\b(?:budget|ctc|salary|compensation|package|pay\s*range)\s*[:\-–—]\s*([^\n\r]+)",
        text,
        re.IGNORECASE,
    )
    if m_line:
        val_line = m_line.group(1).strip()
        if VAGUE_SALARY_RE.search(val_line):
            return None
        m_bare_lpa = re.search(rf"^\s*(\d+(?:\.\d+)?)\s*{dash}\s*(\d+(?:\.\d+)?)\s*$", val_line, re.IGNORECASE)
        if m_bare_lpa:
            mn, mx = float(m_bare_lpa.group(1)), float(m_bare_lpa.group(2))
            if 0 < mn <= mx <= 150:
                mn_s = int(mn) if mn.is_integer() else mn
                mx_s = int(mx) if mx.is_integer() else mx
                return f"{mn_s} - {mx_s} LPA"

    return None


def _strip_bullet(line: str) -> str:
    if BULLET_PREFIX_RE.match(line):
        return BULLET_PREFIX_RE.sub("", line).strip()
    if NUMBERED_ITEM_RE.match(line):
        return NUMBERED_ITEM_RE.sub("", line).strip()
    return line.strip()


def _is_bullet_line(line: str) -> bool:
    return bool(BULLET_PREFIX_RE.match(line) or NUMBERED_ITEM_RE.match(line))


def extract_key_responsibilities(text: str) -> Optional[List[str]]:
    """Extract clean responsibility bullet items from JD sections, or None if absent."""
    if not text:
        return None

    lines = text.splitlines()
    capturing = False
    bullets: List[str] = []

    for raw_ln in lines:
        ln = raw_ln.strip()
        if not capturing:
            m_head = RESP_HEADING_RE.match(ln)
            if m_head:
                capturing = True
                inline_rest = m_head.group(1).strip()
                if inline_rest:
                    clean_item = _strip_bullet(inline_rest)
                    if len(clean_item) > 5:
                        bullets.append(clean_item)
            continue

        if not ln:
            continue
        if SECTION_STOP_RE.match(ln):
            break

        if _is_bullet_line(ln):
            item = _strip_bullet(ln)
            if len(item) > 3:
                bullets.append(item)
        elif bullets and not ln.endswith(":"):
            bullets[-1] = f"{bullets[-1]} {ln}".strip()
        elif len(ln) > 15 and not ln.endswith(":"):
            bullets.append(ln)

    if bullets:
        return bullets

    # Fallback: numbered/bulleted items appearing inside 'Job Description' / responsibility intro before 'Key Requirements'
    in_jd_intro = False
    for raw_ln in lines:
        ln = raw_ln.strip()
        if not in_jd_intro:
            if re.match(r"^(?:job\s+description|about\s+the\s+role|role\s+overview)\s*[:\-–—]?\s*$", ln, re.IGNORECASE) or re.search(
                r"\byour\s+(?:main\s+)?responsibilit(?:y|ies)\s+will\s+be\b", ln, re.IGNORECASE
            ):
                in_jd_intro = True
            continue
        if not ln:
            continue
        if SECTION_STOP_RE.match(ln):
            break
        if _is_bullet_line(ln):
            item = _strip_bullet(ln)
            if len(item) > 8:
                bullets.append(item)
        elif bullets and not re.match(r"^(?:website|linkedin)\s*:", ln, re.IGNORECASE):
            bullets[-1] = f"{bullets[-1]} {ln}".strip()

    return bullets if bullets else None


def extract_jd_skills(
    text: str,
    soft_skills: Set[str],
    skill_match_fn: Callable[[str, str, str], bool],
) -> Optional[List[str]]:
    """Extract canonical hard/domain skills using ats_parser's FlashText taxonomy."""
    if not text:
        return None

    cleaned = re.sub(r"(?:https?://\S+|www\.\S+)", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?im)^\s*(?:website|linkedin|contact|email)\s*[:\-–—].*$", " ", cleaned)
    raw_hits = SKILL_KP.extract_keywords(cleaned)
    if not raw_hits:
        return None

    text_lower = cleaned.lower()
    seen: Set[str] = set()
    skills_out: List[str] = []

    for sk in raw_hits:
        sk_clean = str(sk).strip()
        sk_low = sk_clean.lower()
        if not sk_clean or sk_low in seen:
            continue
        if sk_low in soft_skills:
            continue
        if not skill_match_fn(sk_clean, cleaned, text_lower):
            continue
        if sk_low == "excel" and not re.search(r"\b(?:MS\s+Excel|Microsoft\s+Excel|Excel)\b", cleaned):
            continue
        seen.add(sk_low)
        skills_out.append(sk_clean)

    return skills_out if skills_out else None


def extract_jd_education(text: str) -> Optional[List[str]]:
    """Extract explicit degree/education requirements from JD text, or None if not stated."""
    if not text:
        return None

    found: List[str] = []
    seen: Set[str] = set()

    def _add(item: str) -> None:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            found.append(item)

    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        has_cue = bool(EDU_CUE_RE.search(ln))
        has_abbrev = bool(CASE_SENSITIVE_EDU_RE.search(ln))
        if not (has_cue or has_abbrev):
            continue

        if re.search(r"\bany\s+graduate\b", ln, re.IGNORECASE):
            _add("Any Graduate")
        if re.search(r"\bany\s+post\s*graduate\b", ln, re.IGNORECASE):
            _add("Any Post Graduate")

        canonical, _, _, _ = match_degree(ln)
        if canonical:
            if canonical == "CS" and re.search(r"\bComputer\s+Science\b", ln, re.IGNORECASE) and not re.search(r"\bCompany\s+Secretary\b", ln, re.IGNORECASE):
                _add("Computer Science")
            elif canonical == "BE" and not re.search(r"\bB\.?\s?E\.?\b", ln):
                pass
            else:
                _add(canonical)

        # Capture multiple degrees listed on a single line (e.g., "B.Tech / M.Tech / MCA / MBA")
        for tok in re.finditer(CASE_SENSITIVE_EDU_RE, ln):
            sub_canon, _, _, _ = match_degree(tok.group(0))
            if sub_canon:
                _add(sub_canon)

    return found if found else None


def extract_structured_jd(
    jd_text: str,
    extract_title_fn: Callable[[str], str],
    resolve_exp_fn: Callable[..., Dict[str, Any]],
    clean_jd_fn: Callable[[str], str],
    soft_skills: Set[str],
    skill_match_fn: Callable[[str, str, str], bool],
) -> Dict[str, Any]:
    """
    Extract all 11 structured JD fields cleanly in pure Python.
    Fields absent from the JD are returned strictly as None (null).
    """
    raw_title = extract_title_fn(jd_text)
    job_title = None if (not raw_title or raw_title == "Target Role") else raw_title

    exp_info = resolve_exp_fn(jd_text=jd_text)
    min_exp = exp_info.get("min_experience")
    max_exp = exp_info.get("max_experience")

    cleaned_desc = _clean_whitespace(clean_jd_fn(jd_text)) or None
    analysis_text = cleaned_desc or jd_text

    fields: Dict[str, Any] = {
        "job_title": job_title,
        "location": extract_location(analysis_text) or extract_location(jd_text),
        "work_mode": extract_work_mode(analysis_text) or extract_work_mode(jd_text),
        "number_of_positions": extract_number_of_positions(analysis_text) or extract_number_of_positions(jd_text),
        "job_description": cleaned_desc,
        "key_responsibilities": extract_key_responsibilities(analysis_text),
        "min_experience": min_exp,
        "max_experience": max_exp,
        "budget": extract_budget(analysis_text) or extract_budget(jd_text),
        "skills": extract_jd_skills(analysis_text, soft_skills=soft_skills, skill_match_fn=skill_match_fn),
        "education": extract_jd_education(analysis_text),
    }
    fields["missing_fields"] = [k for k, v in fields.items() if v is None]
    return fields

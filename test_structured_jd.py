"""Verification tests for Pure Python POST /api/extract-jd-structured across diverse JDs."""

import json
import sys
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as jd_main  # noqa: E402
from jd_structured_extractor import extract_structured_jd  # noqa: E402


def run_extractor(text: str) -> dict:
    return extract_structured_jd(
        jd_text=text,
        extract_title_fn=jd_main.extract_jd_title,
        resolve_exp_fn=jd_main.resolve_experience_filter,
        clean_jd_fn=jd_main.clean_jd_text,
        soft_skills=jd_main.GENERIC_SOFT_SKILLS,
        skill_match_fn=jd_main.skill_matches_jd_text,
    )


def main() -> None:
    # 1. Full structured JD (all 11 fields present)
    jd1 = """
Job Title: GenAI / Python Developer
Location: Noida (Hybrid)
Work Mode: Hybrid (3 days WFO, 2 days WFH)
Number of Positions: 3
Experience: 2 - 5 years
Budget: 12 - 18 LPA

About the Role:
We are looking for a skilled GenAI / Python Developer to build production LLM pipelines and REST APIs.

Key Responsibilities:
- Design and deploy FastAPI microservices for AI calling and RAG workflows.
- Build agent orchestration using LangChain, LangGraph, and Qdrant vector DB.
- Containerize services with Docker and deploy on AWS.

Required Skills:
Python, FastAPI, LangChain, LangGraph, Docker, AWS, PostgreSQL, Redis

Education:
B.Tech / B.E. / MCA in Computer Science
"""
    r1 = run_extractor(jd1)
    assert r1["job_title"] == "GenAI / Python Developer", r1
    assert r1["location"] == "Noida", r1
    assert r1["work_mode"] == "Hybrid", r1
    assert r1["number_of_positions"] == 3, r1
    assert r1["min_experience"] == 2.0 and r1["max_experience"] == 5.0, r1
    assert r1["budget"] == "12 - 18 LPA", r1
    assert len(r1["key_responsibilities"]) == 3, r1
    assert "Python" in r1["skills"] and "FastAPI" in r1["skills"] and "Docker" in r1["skills"], r1
    assert any(d in r1["education"] for d in ("B.Tech", "MCA")), r1
    assert r1["missing_fields"] == [], r1
    print("[PASS Case 1 - Full JD]:", json.dumps({k: r1[k] for k in ("job_title", "location", "work_mode", "number_of_positions", "min_experience", "max_experience", "budget", "education", "missing_fields")}, ensure_ascii=False))

    # 2. Messy JD with vague salary ("Best in Industry"), omitted openings, omitted work mode -> MUST return null!
    jd2 = """
About Us:
Acme FinTech is headquartered in London with 500+ employees globally.

Position: Chartered Accountant
Job Location: Mumbai
Experience Required: 5+ years
Salary: Best in Industry

Roles & Responsibilities:
• Lead statutory audit and GST compliance across business units.
• Prepare quarterly financial statements and board tax filings.

Qualifications:
Qualified Chartered Accountant (CA) or MBA Finance
Skills required: Auditing, Taxation, GST, Tally, Financial Reporting
"""
    r2 = run_extractor(jd2)
    assert r2["job_title"] == "Chartered Accountant", r2
    assert r2["location"] == "Mumbai", r2
    assert r2["work_mode"] is None, f"Expected None work_mode, got {r2['work_mode']}"
    assert r2["number_of_positions"] is None, f"Expected None positions, got {r2['number_of_positions']}"
    assert r2["min_experience"] == 5.0 and r2["max_experience"] is None, r2
    assert r2["budget"] is None, f"Expected None budget for 'Best in Industry', got {r2['budget']}"
    assert len(r2["key_responsibilities"]) == 2, r2
    assert "CA" in r2["education"], r2
    assert set(["work_mode", "number_of_positions", "max_experience", "budget"]).issubset(set(r2["missing_fields"])), r2
    print("[PASS Case 2 - Strict Nulls on Vague Salary & Missing Fields]:", json.dumps({k: r2[k] for k in ("job_title", "location", "work_mode", "number_of_positions", "min_experience", "max_experience", "budget", "education", "missing_fields")}, ensure_ascii=False))

    # 3. Minimal JD (no location, no work_mode, no budget, no responsibilities, no education, no positions)
    jd3 = "We are hiring a React Developer with 2 to 4 years of experience in JavaScript, React, TypeScript, and CSS."
    r3 = run_extractor(jd3)
    assert r3["job_title"] == "React Developer", r3
    assert r3["location"] is None and r3["work_mode"] is None and r3["budget"] is None, r3
    assert r3["number_of_positions"] is None and r3["key_responsibilities"] is None and r3["education"] is None, r3
    assert r3["min_experience"] == 2.0 and r3["max_experience"] == 4.0, r3
    assert "React" in r3["skills"] and "TypeScript" in r3["skills"], r3
    print("[PASS Case 3 - Minimal Short JD]:", json.dumps({k: r3[k] for k in ("job_title", "min_experience", "max_experience", "skills", "missing_fields")}, ensure_ascii=False))

    # 4. End-to-End FastAPI HTTP TestClient uploading a real PDF + JSON body
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Role: Senior Backend Engineer\n"
        "Location: Bengaluru\n"
        "Work Mode: Remote\n"
        "Openings: 2\n"
        "Experience: 4-7 yrs\n"
        "CTC: Rs. 15,00,000 - Rs. 22,00,000 per annum\n"
        "Responsibilities:\n"
        "- Build scalable Python and Kubernetes microservices.\n"
        "Education: B.Tech\n"
        "Skills: Python, Kubernetes, AWS, Docker\n",
    )
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    client = TestClient(jd_main.app)
    resp_pdf = client.post(
        "/api/extract-jd-structured",
        files={"jd_file": ("backend_jd.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp_pdf.status_code == 200, resp_pdf.text
    p_data = resp_pdf.json()
    assert p_data["success"] is True and p_data["filename"] == "backend_jd.pdf", p_data
    assert p_data["job_title"] == "Senior Backend Engineer", p_data
    assert p_data["location"] == "Bengaluru" and p_data["work_mode"] == "Remote", p_data
    assert p_data["number_of_positions"] == 2 and p_data["budget"] == "15 - 22 LPA", p_data
    assert p_data["min_experience"] == 4.0 and p_data["max_experience"] == 7.0, p_data
    assert "B.Tech" in p_data["education"], p_data
    print("[PASS Case 4 - HTTP PDF Upload /api/extract-jd-structured]:", json.dumps({k: p_data[k] for k in ("filename", "extraction_method", "extract_time_ms", "job_title", "location", "work_mode", "number_of_positions", "budget", "education", "skills")}, ensure_ascii=False))

    resp_json = client.post(
        "/api/extract-jd-structured",
        json={"jd_text": jd3},
    )
    assert resp_json.status_code == 200 and resp_json.json()["job_title"] == "React Developer", resp_json.text
    print("[PASS Case 5 - HTTP JSON Body /api/extract-jd-structured]: OK")


if __name__ == "__main__":
    main()

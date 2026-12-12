"""Tests for salary normalization, skill canonicalization, deduplication, and metrics."""

from __future__ import annotations

from talent_scout.models import BatchAnalysisResult, JobPosting
from talent_scout.normalization import (
    canonicalize_skill,
    compute_market_metrics,
    deduplicate_postings,
    enforce_confidence_tag,
    extract_skills_deterministic,
    normalize_posting_salary,
    parse_salary_from_text,
)


def test_skill_canonicalization_merges_variants() -> None:
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    assert canonicalize_skill("k8s") == "Kubernetes"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("  ms excel  ") == "Excel"
    assert canonicalize_skill("reactjs") == "React"


def test_deterministic_skill_extractor_counts_once() -> None:
    skills = extract_skills_deterministic(
        "Senior Data Analyst (SQL / Python)",
        "Must know Python, Postgres, PostgreSQL, Power BI, and SQL.",
    )
    assert skills.count("Python") == 1
    assert skills.count("PostgreSQL") == 1
    assert skills.count("SQL") == 1
    assert skills.count("Power BI") == 1


def test_salary_normalization_hourly_monthly_and_inr_lpa() -> None:
    hourly = JobPosting(
        posting_id="1",
        source="adzuna",
        title="Data Analyst",
        salary_min_raw=50.0,
        salary_max_raw=60.0,
        salary_currency_raw="USD",
        salary_period_raw="hourly",
    )
    norm_h = normalize_posting_salary(hourly, "USD")
    assert norm_h.salary_min_normalized == 104000.0
    assert norm_h.salary_max_normalized == 124800.0
    assert norm_h.salary_annual_normalized == 114400.0

    # Parse Indian LPA notation from text
    s_min, s_max, cur, period = parse_salary_from_text("Compensation: 10 - 15 LPA", "INR")
    assert (s_min, s_max, cur, period) == (1_000_000.0, 1_500_000.0, "INR", "annual")

    # strict_context ignores non-pay numbers like years of experience or Fortune 500
    assert parse_salary_from_text(
        "Fortune 500 company seeking 5 years experience.", "USD", strict_context=True
    ) == (None, None, "USD", "unknown")

    # Sanity filter drops garbage placeholder salaries like $1/yr
    garbage = JobPosting(
        posting_id="2",
        source="adzuna",
        title="Data Analyst",
        salary_min_raw=1.0,
        salary_max_raw=2.0,
        salary_currency_raw="USD",
        salary_period_raw="annual",
    )
    norm_g = normalize_posting_salary(garbage, "USD")
    assert norm_g.salary_annual_normalized is None


def test_deduplicate_postings_removes_url_and_composite_dupes() -> None:
    p1 = JobPosting(
        posting_id="a1",
        source="adzuna",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/job/1",
    )
    p2 = JobPosting(
        posting_id="a2",
        source="adzuna",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        url="https://example.com/job/1",
    )
    p3 = JobPosting(
        posting_id="t1",
        source="themuse",
        title="Data Analyst!",
        company="Acme Corp.",
        location="Bangalore",
        url="https://other.example.com/job/99",
    )
    p4 = JobPosting(
        posting_id="a3",
        source="adzuna",
        title="Senior Data Analyst",
        company="Beta Inc",
        location="Bangalore",
        url="https://example.com/job/2",
    )
    unique = deduplicate_postings([p1, p2, p3, p4])
    assert len(unique) == 2
    assert [u.posting_id for u in unique] == ["a1", "a3"]


def test_compute_market_metrics_and_confidence_thresholds() -> None:
    postings = [
        JobPosting(
            posting_id=f"p{i}",
            source="adzuna",
            title="Data Analyst",
            company="Alpha" if i < 3 else "Beta",
            location="Bangalore",
            country_code="in",
            age_days=i,
            salary_min_raw=800_000.0 + i * 100_000 if i < 4 else None,
            salary_max_raw=1_000_000.0 + i * 100_000 if i < 4 else None,
            salary_currency_raw="INR",
            salary_period_raw="annual",
        )
        for i in range(6)
    ]
    batches = [
        BatchAnalysisResult(
            batch_index=0,
            total_in_batch=6,
            relevant_posting_ids=[f"p{i}" for i in range(5)],
            skill_counts={"SQL": 5, "postgres": 3, "Python": 4},
        )
    ]
    metrics, _ = compute_market_metrics(
        raw_count=8,
        deduped_postings=postings,
        batch_results=batches,
        target_currency="INR",
    )
    assert metrics.total_fetched_raw == 8
    assert metrics.total_deduplicated == 6
    assert metrics.total_relevant == 5
    assert metrics.salary_disclosed_count == 4
    assert metrics.salary_disclosure_rate == 0.8
    assert metrics.salary_median is not None
    assert metrics.top_skills[0].skill == "SQL"
    assert any(s.skill == "PostgreSQL" and s.posting_count == 3 for s in metrics.top_skills)

    assert enforce_confidence_tag("Demand & Volume", 30) == "High"
    assert enforce_confidence_tag("Demand & Volume", 12) == "Medium"
    assert enforce_confidence_tag("Demand & Volume", 4) == "Low"
    assert enforce_confidence_tag("Compensation", 15) == "High"
    assert enforce_confidence_tag("Compensation", 5) == "Medium"
    assert enforce_confidence_tag("Compensation", 4) == "Low"

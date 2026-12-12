"""Deterministic normalization, deduplication, skill merging, and market metrics computation.

All quantitative numbers in the final MarketBrief (counts, recency, top employers,
normalized compensation IQR/median, disclosure rates, skill frequencies, and confidence
thresholds) are computed here from verified JobPosting records so that no metric is
hallucinated by an LLM.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable, Optional

from talent_scout.models import (
    BatchAnalysisResult,
    ConfidenceTag,
    EmployerCount,
    JobPosting,
    MarketMetrics,
    SkillCount,
)

# Static FX table relative to USD (approximate market rates; documented in RunNotes)
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.75,
    "INR": 0.0118,
    "CHF": 1.13,
    "NZD": 0.59,
    "JPY": 0.0065,
}

# Default currency by country code
COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "uk": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "nz": "NZD",
    "jp": "JPY",
}

# Deterministic canonicalization table for common skill spelling variants
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "microsoft sql server": "SQL Server",
    "sql server": "SQL Server",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "r programming": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "big query": "BigQuery",
    "redshift": "Amazon Redshift",
    "dbt": "dbt",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "apache spark": "Apache Spark",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "pandas": "pandas",
    "numpy": "NumPy",
    "git": "Git",
    "github": "GitHub",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "terraform": "Terraform",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "nlp": "NLP",
    "etl": "ETL",
    "elt": "ELT",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "golang": "Go",
    "go": "Go",
    "rust": "Rust",
    "scala": "Scala",
    "jira": "Jira",
    "figma": "Figma",
    "salesforce": "Salesforce",
    "sap": "SAP",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "rag": "RAG",
}

FALLBACK_SKILL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpython\b", re.I), "Python"),
    (re.compile(r"\bpostgresql|postgres\b", re.I), "PostgreSQL"),
    (re.compile(r"\bmysql\b", re.I), "MySQL"),
    (re.compile(r"\bsql\b", re.I), "SQL"),
    (re.compile(r"\btableau\b", re.I), "Tableau"),
    (re.compile(r"\bpower\s*bi\b", re.I), "Power BI"),
    (re.compile(r"\bexcel\b", re.I), "Excel"),
    (re.compile(r"\blooker\b", re.I), "Looker"),
    (re.compile(r"\bsnowflake\b", re.I), "Snowflake"),
    (re.compile(r"\bbig\s*query\b", re.I), "BigQuery"),
    (re.compile(r"\bdbt\b", re.I), "dbt"),
    (re.compile(r"\bairflow\b", re.I), "Apache Airflow"),
    (re.compile(r"\bspark|pyspark\b", re.I), "Apache Spark"),
    (re.compile(r"\baws|amazon web services\b", re.I), "AWS"),
    (re.compile(r"\bgcp|google cloud\b", re.I), "GCP"),
    (re.compile(r"\bazure\b", re.I), "Microsoft Azure"),
    (re.compile(r"\bdocker\b", re.I), "Docker"),
    (re.compile(r"\bkubernetes|k8s\b", re.I), "Kubernetes"),
    (re.compile(r"\bterraform\b", re.I), "Terraform"),
    (re.compile(r"\breact(?:\.js)?\b", re.I), "React"),
    (re.compile(r"\btypescript\b", re.I), "TypeScript"),
    (re.compile(r"\bjavascript\b", re.I), "JavaScript"),
    (re.compile(r"\bnode\.?js\b", re.I), "Node.js"),
    (re.compile(r"\bjava\b", re.I), "Java"),
    (re.compile(r"\bscikit-learn|sklearn\b", re.I), "scikit-learn"),
    (re.compile(r"\bpytorch\b", re.I), "PyTorch"),
    (re.compile(r"\btensorflow\b", re.I), "TensorFlow"),
    (re.compile(r"\bpandas\b", re.I), "pandas"),
    (re.compile(r"\bmachine learning\b", re.I), "Machine Learning"),
    (re.compile(r"\bstatistics|statistical\b", re.I), "Statistics"),
    (re.compile(r"\ba/b testing|ab testing\b", re.I), "A/B Testing"),
    (re.compile(r"\bgit\b", re.I), "Git"),
    (re.compile(r"\bci/cd|cicd\b", re.I), "CI/CD"),
    (re.compile(r"\bgo|golang\b", re.I), "Go"),
    (re.compile(r"\br\b"), "R"),
]

# Confidence thresholds (explicit and justified in README & write-up):
# Volume / Skills insights depend on total relevant postings;
# Compensation insights depend on postings that actually disclose pay.
VOLUME_HIGH_THRESHOLD = 25
VOLUME_MEDIUM_THRESHOLD = 8
COMP_HIGH_THRESHOLD = 15
COMP_MEDIUM_THRESHOLD = 5


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize skill spelling variants (e.g., 'Postgres' -> 'PostgreSQL')."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    # Preserve casing of short acronyms or multi-word canonical forms
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    return cleaned


def extract_skills_deterministic(title: str, description: str) -> list[str]:
    """Fallback deterministic skill extractor used when LLM batch extraction fails."""
    text = f"{title}\n{description}"
    found: list[str] = []
    seen: set[str] = set()
    for pattern, canonical in FALLBACK_SKILL_PATTERNS:
        if pattern.search(text) and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found


def compute_age_days(created_at: Optional[str], now: Optional[datetime] = None) -> Optional[int]:
    """Parse ISO timestamp into integer age in days (>= 0)."""
    if not created_at:
        return None
    ref = now or datetime.now(timezone.utc)
    try:
        iso = created_at.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (ref - dt).days
        return max(0, delta)
    except ValueError:
        return None


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """Convert monetary amount using static FX table."""
    src = (from_currency or "USD").upper()
    dst = (to_currency or "USD").upper()
    if src == dst:
        return amount
    src_usd = USD_PER_UNIT.get(src, 1.0)
    dst_usd = USD_PER_UNIT.get(dst, 1.0)
    return (amount * src_usd) / dst_usd


def infer_salary_period(
    amount: float,
    explicit_period: str = "unknown",
    description: str = "",
    currency: str = "USD",
) -> str:
    """Infer whether a raw salary figure is hourly, daily, weekly, monthly, or annual."""
    if explicit_period in ("annual", "monthly", "weekly", "daily", "hourly"):
        return explicit_period

    desc_lower = (description or "").lower()
    if re.search(r"(\bper\s*hour\b|/hr\b|/hour\b|\bhourly\b)", desc_lower):
        # Only trust hourly hint if numeric value is plausible for hourly pay
        if amount < 500 or (currency == "INR" and amount < 15000):
            return "hourly"
    if re.search(r"(\bper\s*day\b|/day\b|\bdaily\b)", desc_lower):
        if amount < 3000 or (currency == "INR" and amount < 40000):
            return "daily"
    if re.search(r"(\bper\s*month\b|/mo\b|/month\b|\bmonthly\b)", desc_lower):
        if amount < 25000 or (currency == "INR" and amount < 400000):
            return "monthly"

    # Numeric magnitude heuristic when explicit period is missing
    if currency == "INR":
        if amount < 2500:
            return "hourly"
        if amount < 12000:
            return "daily"
        if amount < 180000:
            return "monthly"
        return "annual"

    if amount < 250:
        return "hourly"
    if amount < 1500:
        return "daily"
    if amount < 15000:
        return "monthly"
    return "annual"


def annualize_amount(amount: float, period: str) -> float:
    """Convert an amount in the given period to an annualized figure."""
    multipliers = {
        "hourly": 2080.0,  # 40 hrs/week * 52 weeks
        "daily": 260.0,    # 5 days/week * 52 weeks
        "weekly": 52.0,
        "monthly": 12.0,
        "annual": 1.0,
    }
    return amount * multipliers.get(period, 1.0)


def parse_salary_from_text(
    text: str,
    default_currency: str = "USD",
    *,
    strict_context: bool = False,
) -> tuple[Optional[float], Optional[float], str, str]:
    """Extract numeric salary range from free-text salary snippet or job description.

    When `strict_context=True` (used for full job descriptions), requires an explicit
    currency marker ($, £, €, ₹, USD, INR, GBP, EUR, Rs.) or LPA notation so non-pay
    numbers like '5 years experience' or 'Fortune 500' are never misparsed as salaries.
    """
    if not text:
        return None, None, default_currency, "unknown"

    currency = default_currency
    if "₹" in text or re.search(r"\b(inr|lpa|rs\.?)\b", text, re.I):
        currency = "INR"
    elif "£" in text or re.search(r"\bgbp\b", text, re.I):
        currency = "GBP"
    elif "€" in text or re.search(r"\beur\b", text, re.I):
        currency = "EUR"
    elif re.search(r"\b(a\$|aud)\b", text, re.I):
        currency = "AUD"
    elif re.search(r"\b(c\$|cad)\b", text, re.I):
        currency = "CAD"
    elif "$" in text or re.search(r"\busd\b", text, re.I):
        currency = "USD"

    # Handle Indian LPA notation like "8 - 14 LPA"
    lpa_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:[-–to]+\s*(\d+(?:\.\d+)?))?\s*lpa\b",
        text,
        re.IGNORECASE,
    )
    if lpa_match:
        low = float(lpa_match.group(1)) * 100_000
        high = float(lpa_match.group(2)) * 100_000 if lpa_match.group(2) else low
        return low, high, "INR", "annual"

    cur_prefix = r"(?:[$£€₹]\s*|(?:USD|INR|GBP|EUR|CAD|AUD|Rs\.?)\s*)"
    num_pat = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k)?"
    if strict_context:
        pattern = (
            cur_prefix + num_pat
            + r"(?:\s*(?:[-–]|to)\s*" + cur_prefix + r"?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k)?)?"
        )
    else:
        pattern = (
            cur_prefix + r"?" + num_pat
            + r"(?:\s*(?:[-–]|to)\s*" + cur_prefix + r"?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k)?)?"
        )

    range_match = re.search(pattern, text, re.IGNORECASE)
    if not range_match:
        return None, None, currency, "unknown"

    def _to_num(num_str: str, k_suffix: Optional[str]) -> float:
        val = float(num_str.replace(",", ""))
        if k_suffix:
            val *= 1000.0
        return val

    low = _to_num(range_match.group(1), range_match.group(2))
    high = (
        _to_num(range_match.group(3), range_match.group(4) or range_match.group(2))
        if range_match.group(3)
        else low
    )
    if low <= 0 or (high < low):
        return None, None, currency, "unknown"

    # Re-detect currency from the matched snippet itself to avoid cross-currency confusion
    snippet = range_match.group(0)
    if "₹" in snippet or re.search(r"\b(inr|rs\.?)\b", snippet, re.I):
        currency = "INR"
    elif "£" in snippet or re.search(r"\bgbp\b", snippet, re.I):
        currency = "GBP"
    elif "€" in snippet or re.search(r"\beur\b", snippet, re.I):
        currency = "EUR"
    elif "$" in snippet or re.search(r"\busd\b", snippet, re.I):
        currency = "USD"

    period = infer_salary_period(low, "unknown", text[max(0, range_match.start() - 20):range_match.end() + 30], currency)
    return low, high, currency, period


def normalize_posting_salary(posting: JobPosting, target_currency: str) -> JobPosting:
    """Return a copy of JobPosting with normalized annual salary in target_currency."""
    low = posting.salary_min_raw
    high = posting.salary_max_raw
    raw_currency = posting.salary_currency_raw or COUNTRY_CURRENCY_MAP.get(
        posting.country_code.lower(), "USD"
    )
    period = posting.salary_period_raw

    if low is None and high is None:
        return posting

    if low is None:
        low = high
    if high is None:
        high = low
    assert low is not None and high is not None

    if low <= 0 or high <= 0:
        return posting

    if high < low:
        low, high = high, low

    inferred_period = infer_salary_period((low + high) / 2.0, period, posting.description, raw_currency)
    annual_low_src = annualize_amount(low, inferred_period)
    annual_high_src = annualize_amount(high, inferred_period)

    norm_low = round(convert_currency(annual_low_src, raw_currency, target_currency), 2)
    norm_high = round(convert_currency(annual_high_src, raw_currency, target_currency), 2)
    norm_mid = round((norm_low + norm_high) / 2.0, 2)

    # Sanity filter against garbage placeholder salaries (e.g., $1/yr or $50,000,000/yr)
    usd_equiv = convert_currency(norm_mid, target_currency, "USD")
    if usd_equiv < 4_000 or usd_equiv > 1_500_000:
        return posting.model_copy(
            update={
                "salary_period_raw": inferred_period,  # type: ignore[arg-type]
                "salary_min_normalized": None,
                "salary_max_normalized": None,
                "salary_annual_normalized": None,
            }
        )

    return posting.model_copy(
        update={
            "salary_period_raw": inferred_period,  # type: ignore[arg-type]
            "salary_min_normalized": norm_low,
            "salary_max_normalized": norm_high,
            "salary_annual_normalized": norm_mid,
        }
    )


def deduplicate_postings(postings: Iterable[JobPosting]) -> list[JobPosting]:
    """Deduplicate job postings using normalized (company, title, location) and URL."""
    seen_keys: set[str] = set()
    seen_urls: set[str] = set()
    unique: list[JobPosting] = []

    def _norm(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()

    for p in postings:
        url_key = (p.url or "").strip().lower()
        composite_key = f"{_norm(p.company)}|{_norm(p.title)}|{_norm(p.location)}"
        if url_key and url_key in seen_urls:
            continue
        if composite_key in seen_keys:
            continue
        if url_key:
            seen_urls.add(url_key)
        seen_keys.add(composite_key)
        unique.append(p)
    return unique


def _percentile(sorted_vals: list[float], pct: float) -> Optional[float]:
    """Linear-interpolated percentile (pct in [0, 1]) on a pre-sorted list."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = pct * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_market_metrics(
    raw_count: int,
    deduped_postings: list[JobPosting],
    batch_results: list[BatchAnalysisResult],
    target_currency: str,
) -> tuple[MarketMetrics, list[JobPosting]]:
    """Merge batch analysis outputs with deterministic metrics computation."""
    relevant_ids: set[str] = set()
    merged_skills: Counter[str] = Counter()

    for batch in batch_results:
        relevant_ids.update(batch.relevant_posting_ids)
        for raw_skill, count in batch.skill_counts.items():
            canonical = canonicalize_skill(raw_skill)
            if canonical:
                merged_skills[canonical] += count

    if batch_results:
        relevant_postings = [p for p in deduped_postings if p.posting_id in relevant_ids]
    else:
        relevant_postings = list(deduped_postings)

    normalized_postings = [
        normalize_posting_salary(p, target_currency) for p in relevant_postings
    ]
    total_rel = len(normalized_postings)

    # Recency
    ages = [p.age_days for p in normalized_postings if p.age_days is not None]
    last_7 = sum(1 for a in ages if a <= 7)
    last_30 = sum(1 for a in ages if a <= 30)
    median_age = round(statistics.median(ages), 1) if ages else None
    if total_rel == 0:
        recency_summary = "No relevant postings found."
    elif ages:
        recency_summary = (
            f"{last_7}/{total_rel} posted in the last 7 days; "
            f"{last_30}/{total_rel} in the last 30 days (median age: {median_age} days)."
        )
    else:
        recency_summary = f"{total_rel} relevant postings collected (publication dates unavailable from source)."

    # Top employers
    emp_counter: Counter[str] = Counter()
    for p in normalized_postings:
        comp = (p.company or "").strip()
        if comp and comp.lower() not in ("unknown", "unknown employer", "confidential", "n/a"):
            emp_counter[comp] += 1
    top_employers = [
        EmployerCount(company=comp, posting_count=cnt)
        for comp, cnt in emp_counter.most_common(8)
    ]

    # Compensation
    salaries = sorted(
        p.salary_annual_normalized
        for p in normalized_postings
        if p.salary_annual_normalized is not None
    )
    disclosed_count = len(salaries)
    disclosure_rate = round(disclosed_count / total_rel, 4) if total_rel > 0 else 0.0

    sal_min = round(salaries[0], 0) if salaries else None
    sal_p25 = round(_percentile(salaries, 0.25), 0) if salaries else None
    sal_median = round(_percentile(salaries, 0.50), 0) if salaries else None
    sal_p75 = round(_percentile(salaries, 0.75), 0) if salaries else None
    sal_max = round(salaries[-1], 0) if salaries else None

    # Skills
    top_skills = [
        SkillCount(
            skill=skill,
            posting_count=min(cnt, total_rel) if total_rel > 0 else cnt,
            share_pct=round((min(cnt, total_rel) / total_rel) * 100.0, 1) if total_rel > 0 else 0.0,
        )
        for skill, cnt in merged_skills.most_common(15)
    ]

    metrics = MarketMetrics(
        total_fetched_raw=raw_count,
        total_deduplicated=len(deduped_postings),
        total_relevant=total_rel,
        posted_last_7_days=last_7,
        posted_last_30_days=last_30,
        median_age_days=median_age,
        recency_summary=recency_summary,
        top_employers=top_employers,
        salary_disclosed_count=disclosed_count,
        salary_disclosure_rate=disclosure_rate,
        target_currency=target_currency.upper(),
        salary_period="annual",
        salary_min=sal_min,
        salary_p25=sal_p25,
        salary_median=sal_median,
        salary_p75=sal_p75,
        salary_max=sal_max,
        top_skills=top_skills,
    )
    return metrics, normalized_postings


def enforce_confidence_tag(dimension: str, posting_count: int) -> ConfidenceTag:
    """Assign deterministic confidence tag using documented evidence thresholds."""
    if dimension == "Compensation":
        if posting_count >= COMP_HIGH_THRESHOLD:
            return "High"
        if posting_count >= COMP_MEDIUM_THRESHOLD:
            return "Medium"
        return "Low"

    if posting_count >= VOLUME_HIGH_THRESHOLD:
        return "High"
    if posting_count >= VOLUME_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"

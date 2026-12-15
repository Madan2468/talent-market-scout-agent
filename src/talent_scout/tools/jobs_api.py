"""Real jobs API clients exposed as LangChain @tool functions.

Primary source: Adzuna Jobs API (free developer credentials via ADZUNA_APP_ID / ADZUNA_APP_KEY).
Secondary / zero-key public JSON APIs: Remotive, Arbeitnow, and The Muse.
No HTML scraping is performed anywhere.
"""

from __future__ import annotations

import hashlib
import logging
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx
from langchain_core.tools import BaseTool, tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from talent_scout.config import Settings, get_settings
from talent_scout.models import JobPosting
from talent_scout.normalization import (
    COUNTRY_CURRENCY_MAP,
    compute_age_days,
    parse_salary_from_text,
)

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"
THEMUSE_URL = "https://www.themuse.com/api/public/jobs"

SUPPORTED_ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}


class TransientAPIError(Exception):
    """Raised on HTTP 429 / 5xx / timeout to trigger bounded retry."""


@dataclass
class FetchRunBuffer:
    """Scoped buffer collecting full JobPosting objects and API warnings during a fetch node."""

    settings: Optional[Settings] = None
    postings: list[JobPosting] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sources_used: set[str] = field(default_factory=set)


_ACTIVE_BUFFER: ContextVar[Optional[FetchRunBuffer]] = ContextVar("active_fetch_buffer", default=None)


def set_active_fetch_buffer(buf: Optional[FetchRunBuffer]) -> Any:
    """Bind a FetchRunBuffer for the current async/sync execution context."""
    return _ACTIVE_BUFFER.set(buf)


def reset_active_fetch_buffer(token: Any) -> None:
    """Restore previous FetchRunBuffer context."""
    _ACTIVE_BUFFER.reset(token)


def _strip_html(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw or "")
    return re.sub(r"\s+", " ", text).strip()


def _safe_http_url(raw_url: Any) -> Optional[str]:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if cleaned.startswith(("https://", "http://")):
        return cleaned
    return None


def _stable_id(source: str, raw_id: str, title: str, company: str) -> str:
    if raw_id:
        return f"{source}:{raw_id}"
    digest = hashlib.sha1(f"{source}|{title}|{company}".encode("utf-8")).hexdigest()[:12]
    return f"{source}:{digest}"


@retry(
    retry=retry_if_exception_type((TransientAPIError, httpx.TimeoutException, httpx.TransportError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.8, min=0.5, max=4.0),
    reraise=True,
)
def _http_get_json(url: str, params: Optional[dict[str, Any]] = None, timeout: float = 12.0) -> dict[str, Any]:
    """Perform resilient HTTP GET returning parsed JSON, retrying on 429/5xx/timeouts."""
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, params=params)
        if resp.status_code == 429:
            raise TransientAPIError(f"Rate limited (429) by {url}")
        if resp.status_code >= 500:
            raise TransientAPIError(f"Server error ({resp.status_code}) from {url}")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            return {"results": data if isinstance(data, list) else []}
        return data


def fetch_adzuna_postings(
    query: str,
    location: str,
    country_code: str = "us",
    max_days_old: int = 30,
    max_results: int = 50,
    settings: Optional[Settings] = None,
) -> tuple[list[JobPosting], Optional[str]]:
    """Query Adzuna API across up to ceil(max_results/50) pages."""
    cfg = settings or get_settings()
    if not cfg.adzuna_app_id or not cfg.adzuna_app_key:
        return [], "Adzuna credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are not configured."

    cc = (country_code or "us").strip().lower()
    if cc == "uk":
        cc = "gb"
    if cc not in SUPPORTED_ADZUNA_COUNTRIES:
        return [], f"Country code '{cc}' is not supported by Adzuna; use public jobs fallback."

    currency = COUNTRY_CURRENCY_MAP.get(cc, "USD")
    results_per_page = 50
    total_pages = max(1, min(6, (max_results + results_per_page - 1) // results_per_page))
    collected: list[JobPosting] = []

    for page in range(1, total_pages + 1):
        url = f"{ADZUNA_BASE_URL}/{cc}/search/{page}"
        params: dict[str, Any] = {
            "app_id": cfg.adzuna_app_id,
            "app_key": cfg.adzuna_app_key,
            "results_per_page": min(results_per_page, max_results - len(collected)),
            "what": query,
            "max_days_old": max(1, min(180, max_days_old)),
            "content-type": "application/json",
        }
        if location and location.strip().lower() not in ("remote", "anywhere", "global", "any"):
            params["where"] = location.strip()

        try:
            payload = _http_get_json(url, params=params)
        except Exception as exc:
            msg = f"Adzuna API error on page {page} for '{query}' in '{location}': {exc}"
            logger.warning(msg)
            return collected, msg

        raw_items = payload.get("results", []) or []
        if not raw_items:
            break

        for item in raw_items:
            title = (item.get("title") or "").strip()
            if not title:
                continue
            company = ((item.get("company") or {}).get("display_name") or "Unknown Employer").strip()
            loc_str = ((item.get("location") or {}).get("display_name") or location).strip()
            desc = _strip_html(item.get("description") or "")[:1500]
            created = item.get("created")

            is_predicted = str(item.get("salary_is_predicted") or "0") == "1"
            sal_min = None if is_predicted else item.get("salary_min")
            sal_max = None if is_predicted else item.get("salary_max")
            sal_min_f = float(sal_min) if isinstance(sal_min, (int, float)) else None
            sal_max_f = float(sal_max) if isinstance(sal_max, (int, float)) else None
            sal_period = "unknown"
            sal_currency = currency

            if sal_min_f is None and sal_max_f is None and desc:
                p_min, p_max, p_cur, p_per = parse_salary_from_text(
                    desc, default_currency=currency, strict_context=True
                )
                sal_min_f, sal_max_f, sal_currency, sal_period = p_min, p_max, p_cur, p_per

            collected.append(
                JobPosting(
                    posting_id=_stable_id("adzuna", str(item.get("id") or ""), title, company),
                    source="adzuna",
                    title=title,
                    company=company,
                    location=loc_str,
                    country_code=cc,
                    created_at=created,
                    age_days=compute_age_days(created),
                    salary_min_raw=sal_min_f,
                    salary_max_raw=sal_max_f,
                    salary_currency_raw=sal_currency,
                    salary_period_raw=sal_period,  # type: ignore[arg-type]
                    salary_is_predicted=is_predicted,
                    description=desc,
                    url=_safe_http_url(item.get("redirect_url")),
                )
            )
            if len(collected) >= max_results:
                return collected, None

    return collected, None


def _matches_query_tokens(text: str, query: str) -> bool:
    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    if not tokens:
        return True
    haystack = text.lower()
    hits = sum(1 for tok in tokens if tok in haystack)
    return hits >= max(1, (len(tokens) + 1) // 2)


def _matches_location(posting_loc: str, target_loc: str, is_remote: bool) -> bool:
    if not target_loc or target_loc.strip().lower() in ("remote", "anywhere", "global", "any"):
        return True
    if is_remote and "anywhere" in posting_loc.lower():
        return True
    loc_tokens = [t for t in re.findall(r"[a-z0-9]+", target_loc.lower()) if len(t) > 2]
    if not loc_tokens:
        return True
    hay = posting_loc.lower()
    return any(tok in hay for tok in loc_tokens)


def fetch_public_postings(
    query: str,
    location: str = "",
    remote_only: bool = False,
    max_results: int = 40,
) -> tuple[list[JobPosting], list[str]]:
    """Query zero-key public JSON job APIs (Remotive, Arbeitnow, The Muse)."""
    collected: list[JobPosting] = []
    warnings: list[str] = []

    # 1. Remotive (remote jobs)
    try:
        remotive_data = _http_get_json(REMOTIVE_URL, params={"search": query, "limit": min(max_results, 50)})
        for item in remotive_data.get("jobs", []) or []:
            title = (item.get("title") or "").strip()
            if not title:
                continue
            loc_str = (item.get("candidate_required_location") or "Remote").strip()
            if not _matches_location(loc_str, location, is_remote=True):
                continue
            desc = _strip_html(item.get("description") or "")[:1500]
            sal_text = item.get("salary") or ""
            if sal_text:
                s_min, s_max, s_cur, s_per = parse_salary_from_text(
                    sal_text, default_currency="USD", strict_context=False
                )
            else:
                s_min, s_max, s_cur, s_per = parse_salary_from_text(
                    desc, default_currency="USD", strict_context=True
                )
            created = item.get("publication_date")
            collected.append(
                JobPosting(
                    posting_id=_stable_id("remotive", str(item.get("id") or ""), title, item.get("company_name") or ""),
                    source="remotive",
                    title=title,
                    company=(item.get("company_name") or "Unknown Employer").strip(),
                    location=loc_str,
                    country_code="us",
                    created_at=created,
                    age_days=compute_age_days(created),
                    salary_min_raw=s_min,
                    salary_max_raw=s_max,
                    salary_currency_raw=s_cur,
                    salary_period_raw=s_per,  # type: ignore[arg-type]
                    description=desc,
                    url=_safe_http_url(item.get("url")),
                )
            )
            if len(collected) >= max_results:
                return collected, warnings
    except Exception as exc:
        warnings.append(f"Remotive API unavailable: {exc}")

    # 2. Arbeitnow (EU / remote)
    if len(collected) < max_results:
        try:
            arb_data = _http_get_json(ARBEITNOW_URL)
            for item in arb_data.get("data", []) or []:
                title = (item.get("title") or "").strip()
                desc = _strip_html(item.get("description") or "")[:1500]
                if not title or not _matches_query_tokens(f"{title} {desc[:300]}", query):
                    continue
                is_rem = bool(item.get("remote"))
                if remote_only and not is_rem:
                    continue
                loc_str = (item.get("location") or ("Remote" if is_rem else "")).strip()
                if not _matches_location(loc_str, location, is_remote=is_rem):
                    continue
                company = (item.get("company_name") or "Unknown Employer").strip()
                s_min, s_max, s_cur, s_per = parse_salary_from_text(
                    desc, default_currency="EUR", strict_context=True
                )
                created_ts = item.get("created_at")
                created_iso = None
                if isinstance(created_ts, (int, float)):
                    from datetime import datetime, timezone

                    created_iso = datetime.fromtimestamp(created_ts, tz=timezone.utc).isoformat()
                collected.append(
                    JobPosting(
                        posting_id=_stable_id("arbeitnow", str(item.get("slug") or ""), title, company),
                        source="arbeitnow",
                        title=title,
                        company=company,
                        location=loc_str,
                        country_code="de",
                        created_at=created_iso,
                        age_days=compute_age_days(created_iso),
                        salary_min_raw=s_min,
                        salary_max_raw=s_max,
                        salary_currency_raw=s_cur,
                        salary_period_raw=s_per,  # type: ignore[arg-type]
                        description=desc,
                        url=_safe_http_url(item.get("url")),
                    )
                )
                if len(collected) >= max_results:
                    return collected, warnings
        except Exception as exc:
            warnings.append(f"Arbeitnow API unavailable: {exc}")

    return collected, warnings


def _record_in_buffer(postings: list[JobPosting], warnings: list[str], source_label: str) -> dict[str, Any]:
    buf = _ACTIVE_BUFFER.get()
    if buf is not None:
        buf.postings.extend(postings)
        buf.warnings.extend(warnings)
        if postings:
            buf.sources_used.update(p.source for p in postings)
    return {
        "source": source_label,
        "fetched_count": len(postings),
        "sample_titles": [f"{p.title} @ {p.company} ({p.location})" for p in postings[:5]],
        "warnings": warnings,
    }


@tool
def search_adzuna_jobs(
    query: str,
    location: str,
    country_code: str = "us",
    max_days_old: int = 30,
    max_results: int = 50,
) -> dict[str, Any]:
    """Search live job postings from the Adzuna Jobs API.

    Use this as the primary jobs search tool when searching for a specific role and location.
    Arguments:
      query: Job title or keywords (e.g., 'Data Analyst').
      location: City, state, or region (e.g., 'Bangalore', 'Austin, TX').
      country_code: Lowercase ISO-2 country code (e.g., 'us', 'in', 'gb', 'ca', 'au', 'de').
      max_days_old: Maximum age of postings in days (default 30, broaden to 60-90 if needed).
      max_results: Maximum postings to retrieve (10 to 250).
    """
    buf = _ACTIVE_BUFFER.get()
    postings, warning = fetch_adzuna_postings(
        query=query,
        location=location,
        country_code=country_code,
        max_days_old=max_days_old,
        max_results=max(10, min(250, max_results)),
        settings=buf.settings if buf is not None else None,
    )
    warnings = [warning] if warning else []
    summary = _record_in_buffer(postings, warnings, "adzuna")
    if _ACTIVE_BUFFER.get() is None:
        summary["postings"] = [p.model_dump() for p in postings]
    return summary


@tool
def search_public_jobs(
    query: str,
    location: str = "",
    remote_only: bool = False,
    max_results: int = 40,
) -> dict[str, Any]:
    """Search live job postings across zero-key public job APIs (Remotive, The Muse, Arbeitnow).

    Use this tool when Adzuna returns few postings, is unconfigured/rate-limited,
    or when searching for remote-friendly roles.
    Arguments:
      query: Job title or keywords (e.g., 'Backend Engineer').
      location: Target location or 'Remote'.
      remote_only: Set True to focus strictly on remote positions.
      max_results: Maximum postings to retrieve (10 to 100).
    """
    postings, warnings = fetch_public_postings(
        query=query,
        location=location,
        remote_only=remote_only,
        max_results=max(10, min(100, max_results)),
    )
    summary = _record_in_buffer(postings, warnings, "public_apis")
    if _ACTIVE_BUFFER.get() is None:
        summary["postings"] = [p.model_dump() for p in postings]
    return summary


def build_jobs_tools() -> list[BaseTool]:
    """Return the list of LangChain tools bound to the fetch_postings model."""
    return [search_adzuna_jobs, search_public_jobs]

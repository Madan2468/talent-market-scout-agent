"""Pydantic data schemas and structured output models for the Talent Market Scout Agent."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field


WorkMode = Literal["remote", "hybrid", "onsite", "any"]
SalaryPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly", "unknown"]
JobSource = Literal["adzuna", "remotive", "arbeitnow", "themuse"]
ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
InsightDimension = Literal[
    "Demand & Volume",
    "Compensation",
    "Skills",
    "Market Dynamics",
]


class HiringRequest(BaseModel):
    """Input hiring request supplied by the user or CSM."""

    role: str = Field(..., min_length=1, description="Target job role or title.")
    location: str = Field(..., min_length=1, description="Target city, state, country, or 'Remote'.")
    seniority: Optional[str] = Field(
        default=None,
        description="Optional seniority level (e.g., Junior, Mid, Senior, Staff, Lead).",
    )
    work_mode: Optional[WorkMode] = Field(
        default=None,
        description="Optional work arrangement: remote, hybrid, onsite, or any.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Preferred output currency ISO code (e.g., USD, INR, GBP, EUR).",
    )
    user_id: str = Field(
        default="default",
        description="User identifier for cross-run long-term memory in LangGraph Store.",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional extra context from the hiring manager or client.",
    )


class ClarificationAssessment(BaseModel):
    """Structured LLM assessment determining whether the hiring request needs clarification."""

    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to search accurately; False if ambiguous.",
    )
    reasoning: str = Field(
        ...,
        description="Brief justification for why the request is clear or ambiguous.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )
    resolved_role: Optional[str] = Field(
        default=None,
        description="Normalized or clarified role title when clear.",
    )
    resolved_location: Optional[str] = Field(
        default=None,
        description="Normalized or clarified location when clear.",
    )
    inferred_country_code: str = Field(
        default="us",
        description="Lowercase ISO 3166-1 alpha-2 country code for jobs API routing (e.g., us, in, gb, ca, de, au).",
    )


class ClarificationAnswerResolution(BaseModel):
    """Structured LLM extraction merging user's clarifying answers into clean parameters."""

    resolved_role: str = Field(..., description="Clarified job role.")
    resolved_location: str = Field(..., description="Clarified target location.")
    seniority: Optional[str] = Field(default=None, description="Clarified seniority if mentioned.")
    work_mode: Optional[WorkMode] = Field(default=None, description="Clarified work mode if mentioned.")
    currency: Optional[str] = Field(default=None, description="Clarified ISO currency code if mentioned.")
    inferred_country_code: str = Field(default="us", description="ISO-2 lowercase country code.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made if the user's answer was still partial or vague.",
    )


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling jobs APIs."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Role title variants to query (e.g., ['Data Analyst', 'Business Intelligence Analyst']).",
    )
    location: str = Field(..., description="Search location string.")
    country_code: str = Field(
        default="us",
        description="ISO-2 lowercase country code for Adzuna (us, in, gb, ca, au, de, fr, sg, etc.).",
    )
    date_range_days: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Maximum posting age in days.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=300,
        description="Target number of deduplicated postings to collect.",
    )
    work_mode: Optional[WorkMode] = Field(default=None, description="Remote/hybrid/onsite filter.")
    broadening_notes: list[str] = Field(
        default_factory=list,
        description="History of broadening steps applied on retries.",
    )


class JobPosting(BaseModel):
    """Canonicalized job posting collected from a real jobs API."""

    posting_id: str
    source: JobSource
    title: str
    company: str = "Unknown Employer"
    location: str = ""
    country_code: str = "us"
    created_at: Optional[str] = None
    age_days: Optional[int] = None
    salary_min_raw: Optional[float] = None
    salary_max_raw: Optional[float] = None
    salary_currency_raw: Optional[str] = None
    salary_period_raw: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False
    salary_min_normalized: Optional[float] = None
    salary_max_normalized: Optional[float] = None
    salary_annual_normalized: Optional[float] = None
    description: str = ""
    url: Optional[str] = None


class PostingSkillsItem(BaseModel):
    """Skill extraction and relevance tag for a single posting."""

    posting_id: str = Field(..., description="Exact posting_id from the input batch.")
    is_relevant: bool = Field(
        ...,
        description="True if this posting genuinely matches the target role; False if irrelevant noise.",
    )
    extracted_skills: list[str] = Field(
        default_factory=list,
        description="Distinct canonical technical/domain skills mentioned in this posting (deduplicated per posting).",
    )


class BatchSkillExtraction(BaseModel):
    """Structured LLM output for a single parallel batch of job postings."""

    items: list[PostingSkillsItem] = Field(default_factory=list)
    market_observations: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Concise factual observations noticed across postings in this batch.",
    )


class BatchAnalysisResult(BaseModel):
    """Aggregated output produced by one analyze_batch worker node."""

    batch_index: int
    total_in_batch: int
    relevant_posting_ids: list[str] = Field(default_factory=list)
    skill_counts: dict[str, int] = Field(default_factory=dict)
    observations: list[str] = Field(default_factory=list)
    used_fallback_extractor: bool = False


class EmployerCount(BaseModel):
    """Top employer posting volume."""

    company: str
    posting_count: int


class SkillCount(BaseModel):
    """Canonicalized skill frequency across relevant postings."""

    skill: str
    posting_count: int
    share_pct: float


class MarketMetrics(BaseModel):
    """Quantitative metrics computed directly from deduplicated, relevant postings."""

    total_fetched_raw: int
    total_deduplicated: int
    total_relevant: int
    posted_last_7_days: int
    posted_last_30_days: int
    median_age_days: Optional[float] = None
    recency_summary: str
    top_employers: list[EmployerCount] = Field(default_factory=list)
    salary_disclosed_count: int
    salary_disclosure_rate: float
    target_currency: str
    salary_period: str = "annual"
    salary_min: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_median: Optional[float] = None
    salary_p75: Optional[float] = None
    salary_max: Optional[float] = None
    top_skills: list[SkillCount] = Field(default_factory=list)


class InsightItem(BaseModel):
    """Single evidence-backed finding in the market brief."""

    dimension: InsightDimension
    finding: str = Field(..., description="Specific, evidence-backed finding grounded in postings.")
    confidence: ConfidenceTag = Field(..., description="High, Medium, or Low confidence based on posting count.")
    posting_count: int = Field(..., ge=0, description="Exact count of postings supporting this finding.")
    rationale: str = Field(..., description="Why this confidence tag applies.")


class Recommendations(BaseModel):
    """Actionable campaign recommendations for the CSM/client."""

    suggested_job_title: str
    salary_band: str
    top_skills_to_lead: list[str] = Field(default_factory=list, max_length=8)
    sourcing_notes: str


class HiringOutlook(BaseModel):
    """Single overall hiring difficulty rating with one-line rationale."""

    label: HiringOutlookLabel
    reason: str


class MarketBriefDraft(BaseModel):
    """Structured LLM draft for the narrative sections of the Market Brief."""

    summary: str = Field(..., description="2 to 3 crisp sentences summarizing the market for this role and location.")
    insights: list[InsightItem] = Field(..., min_length=3, max_length=7)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook


class RunNotes(BaseModel):
    """Audit trail of HITL interactions, search iterations, sources, and assumptions."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    plan_approved_by_user: bool = False
    postings_fetched_raw: int = 0
    postings_deduplicated: int = 0
    postings_analysed: int = 0
    batches_processed: int = 0
    search_retries: int = 0
    sources_used: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final client-ready Talent Market Brief output in JSON and Markdown."""

    role: str
    location: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    summary: str
    insights: list[InsightItem]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    run_notes: RunNotes

    def to_markdown(self) -> str:
        """Render the structured market brief as clean, client-ready Markdown."""
        cur = self.metrics.target_currency
        lines: list[str] = [
            f"# Talent Market Brief: {self.role} — {self.location}",
            f"_Generated: {self.generated_at}_",
            "",
            "## Summary",
            self.summary,
            "",
            f"## Hiring Outlook: **{self.hiring_outlook.label}**",
            f"> {self.hiring_outlook.reason}",
            "",
            "## Key Metrics",
            f"- **Relevant Postings Analysed:** {self.metrics.total_relevant} "
            f"(from {self.metrics.total_deduplicated} deduplicated / {self.metrics.total_fetched_raw} raw fetched)",
            f"- **Recency:** {self.metrics.recency_summary}",
        ]

        if self.metrics.salary_median is not None:
            lines.append(
                f"- **Compensation ({cur}, Annual):** "
                f"Median **{cur} {self.metrics.salary_median:,.0f}** | "
                f"Middle 50% (IQR): **{cur} {self.metrics.salary_p25:,.0f} – {cur} {self.metrics.salary_p75:,.0f}** | "
                f"Disclosed in {self.metrics.salary_disclosed_count}/{self.metrics.total_relevant} "
                f"({self.metrics.salary_disclosure_rate:.0%}) postings"
            )
        else:
            lines.append(
                f"- **Compensation ({cur}, Annual):** No disclosed salary data across "
                f"{self.metrics.total_relevant} relevant postings (0% disclosure rate)."
            )

        if self.metrics.top_employers:
            emp_str = ", ".join(
                f"{e.company} ({e.posting_count})" for e in self.metrics.top_employers[:5]
            )
            lines.append(f"- **Top Hiring Employers:** {emp_str}")

        if self.metrics.top_skills:
            skills_str = ", ".join(
                f"{s.skill} ({s.posting_count}/{self.metrics.total_relevant}, {s.share_pct:.0f}%)"
                for s in self.metrics.top_skills[:10]
            )
            lines.append(f"- **Top Requested Skills:** {skills_str}")

        lines.extend(["", "## Insights"])
        for item in self.insights:
            lines.append(
                f"- **[{item.confidence} Confidence | {item.posting_count} postings] {item.dimension}:** "
                f"{item.finding} _(Basis: {item.rationale})_"
            )

        lines.extend(
            [
                "",
                "## Recommendations",
                f"- **Suggested Job Title:** {self.recommendations.suggested_job_title}",
                f"- **Recommended Salary Band:** {self.recommendations.salary_band}",
                f"- **Top Skills to Lead With:** {', '.join(self.recommendations.top_skills_to_lead) or 'N/A'}",
                f"- **Sourcing Notes:** {self.recommendations.sourcing_notes}",
                "",
                "## Run Notes",
                f"- **Postings Analysed:** {self.run_notes.postings_analysed} "
                f"({self.run_notes.batches_processed} batch(es), {self.run_notes.search_retries} search retry/retries)",
                f"- **Plan Approved by User:** {'Yes' if self.run_notes.plan_approved_by_user else 'Auto-approved'}",
                f"- **Sources Used:** {', '.join(self.run_notes.sources_used) or 'None'}",
            ]
        )

        if self.run_notes.questions_asked:
            lines.append("- **Clarifying Questions & Answers:**")
            for idx, q in enumerate(self.run_notes.questions_asked):
                ans = (
                    self.run_notes.answers_given[idx]
                    if idx < len(self.run_notes.answers_given)
                    else "(no answer provided)"
                )
                lines.append(f"  - Q: {q} -> A: {ans}")
        else:
            lines.append("- **Clarifying Questions:** None required (request was sufficiently specific).")

        if self.run_notes.assumptions:
            lines.append("- **Assumptions:**")
            for assumption in self.run_notes.assumptions:
                lines.append(f"  - {assumption}")

        if self.run_notes.warnings:
            lines.append("- **Warnings / Data Caveats:**")
            for warning in self.run_notes.warnings:
                lines.append(f"  - {warning}")

        return "\n".join(lines) + "\n"

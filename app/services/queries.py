"""Dashboard/API job queries: filters, local search, stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from sqlalchemy import Select, and_, case, func, nulls_last, or_, select
from sqlalchemy.orm import Session, selectinload

from app.enums import FilterStatus, JobStatus, Recommendation
from app.models import Job, JobSource, TargetCompany, utcnow


@dataclass
class JobFilters:
    q: str = ""
    countries: list[str] = field(default_factory=list)  # empty = every country; "unknown" = no country; "*" = all
    location: str = ""
    min_score: float | None = None
    sector: str = ""
    role_family: str = ""
    company: str = ""
    source: str = ""
    seniority: str = ""
    remote: str = ""
    status: str = ""
    since_days: int | None = None
    company_priority: str = ""
    recommendation: str = ""
    relevance: str = ""
    unreviewed: bool = True
    show_rejected: bool = False
    show_inactive: bool = False
    sort: str = "priority"  # priority tier, then distance from home, then score
    page: int = 1
    track: str = "main"  # main = career search; side = part-time / temporary (own page)
    research: bool = False  # research positions only (the Research page)
    # being selective
    no_gaps: bool = False  # the analysis found no missing must-have
    strong_match: bool = False  # technical match 8+ in the analysis
    max_km: float | None = None  # at most this far from home (remote jobs always pass)
    max_years: float | None = None  # asks for at most this many years of experience (unknown passes)
    posted_days: int | None = None  # posted (or first seen) in the last N days
    exclude: str = ""  # comma-separated words: titles containing one are hidden
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_params(cls, params: dict[str, str], default_since: int | None, countries: list[str] | None = None,
                    default_countries: list[str] | tuple = ()) -> JobFilters:
        """`countries`: the ticked country boxes (several); none → `default_countries` (the job list: Germany only
        unless you tick more). The JSON API passes a single `country` and no default (= every country)."""
        def num(key: str, typ=float):
            try:
                return typ(params[key]) if params.get(key) not in (None, "") else None
            except ValueError:
                return None

        # Checkbox semantics: an explicitly submitted form carries "applied=1".
        submitted = params.get("applied") == "1"
        return cls(
            q=params.get("q", "").strip(),
            countries=[c for c in (countries if countries is not None else [params.get("country", "")]) if c]
            or list(default_countries),
            location=params.get("location", "").strip(),
            min_score=num("min_score"),
            sector=params.get("sector", ""),
            role_family=params.get("role_family", ""),
            company=params.get("company", "").strip(),
            source=params.get("source", ""),
            seniority=params.get("seniority", ""),
            remote=params.get("remote", ""),
            status=params.get("status", ""),
            since_days=num("since_days", int) if "since_days" in params else default_since,
            company_priority=params.get("company_priority", ""),
            recommendation=params.get("recommendation", ""),
            relevance=params.get("relevance", ""),
            unreviewed=(params.get("unreviewed") == "1") if submitted else True,
            show_rejected=params.get("show_rejected") == "1",
            show_inactive=params.get("show_inactive") == "1",
            sort=params.get("sort", "priority"),
            page=max(1, num("page", int) or 1),
            research=params.get("research") == "1",
            no_gaps=params.get("no_gaps") == "1",
            strong_match=params.get("strong_match") == "1",
            max_km=num("max_km"),
            max_years=num("max_years"),
            posted_days=num("posted_days", int),
            exclude=params.get("exclude", "").strip(),
        )


# Research positions: from an academic source, or a research title (Wissenschaftliche/r Mitarbeiter/in, Doktorand, PhD …).
RESEARCH_TITLES = ("%wissenschaftl%mitarbeit%", "%wiss. mitarbeit%", "%akademisch%mitarbeit%", "%doktorand%",
                   "%promotion%", "%promovier%", "%phd%", "%ph.d%", "%doctoral%", "%research associate%",
                   "%research assistant%", "%research scientist%", "%pre-doc%", "%predoc%", "%wissenschaftler%")


def research_condition():
    return or_(Job.sources.any(JobSource.source == "academic"), *(func.lower(Job.title).like(p) for p in RESEARCH_TITLES))


def country_condition(countries: list[str]):
    real = [c for c in countries if c != "unknown"]
    parts = ([Job.country.in_(real)] if real else []) + ([Job.country.is_(None)] if "unknown" in countries else [])
    return or_(*parts) if parts else Job.country.is_(None)


_TIER = case((Job.recommendation == Recommendation.PRIORITY, 0), (Job.recommendation == Recommendation.REVIEW, 1),
             (Job.recommendation == Recommendation.LOW_PRIORITY, 2), (Job.recommendation == Recommendation.PENDING, 3),
             else_=4)


def _apply(stmt: Select, f: JobFilters) -> Select:
    conds = [Job.track == f.track]
    if f.research:
        conds.append(research_condition())
    if f.no_gaps:
        conds += [Job.fit_score.is_not(None), Job.score_breakdown["gap_penalty"].as_float() == 0]
    if f.strong_match:
        conds.append(Job.score_breakdown[("components", "technical_match")].as_float() >= 8)
    if f.max_km is not None:
        conds.append(or_(Job.distance_km <= f.max_km, Job.remote_status == "remote"))
    if f.max_years is not None:
        conds.append(or_(Job.years_experience_required.is_(None), Job.years_experience_required <= f.max_years))
    if f.posted_days:
        conds.append(func.coalesce(Job.date_posted, Job.first_seen) >= utcnow() - timedelta(days=f.posted_days))
    for word in (w.strip().lower() for w in f.exclude.split(",")):
        if word:
            conds.append(~func.lower(Job.title).contains(word, autoescape=True))
    if f.q:
        for term in f.q.lower().split():
            conds.append(Job.search_text.contains(term, autoescape=True))
    if f.countries and "*" not in f.countries:
        conds.append(country_condition(f.countries))
    if f.location:
        conds.append(func.lower(Job.location).contains(f.location.lower()))
    if f.min_score is not None:
        conds.append(Job.fit_score >= f.min_score)
    if f.sector:
        conds.append(Job.sector == f.sector)
    if f.role_family:
        conds.append(Job.role_family == f.role_family)
    if f.company:
        conds.append(func.lower(Job.company).contains(f.company.lower()))
    if f.source:
        conds.append(Job.sources.any(JobSource.source == f.source))
    if f.seniority:
        conds.append(Job.seniority == f.seniority)
    if f.remote:
        conds.append(Job.remote_status == f.remote)
    if f.status:
        conds.append(Job.status == f.status)
    elif f.unreviewed:
        conds.append(Job.status == JobStatus.NEW)
    if f.since_days:
        conds.append(Job.first_seen >= utcnow() - timedelta(days=f.since_days))
    if f.company_priority:
        conds.append(Job.target_company.has(TargetCompany.priority == f.company_priority))
    if f.recommendation:
        conds.append(Job.recommendation == f.recommendation)
    if f.relevance:
        conds.append(Job.relevance_label == f.relevance)
    if not f.show_rejected and f.recommendation != Recommendation.REJECTED:
        conds.append(Job.filter_status != FilterStatus.REJECTED)
        conds.append(Job.recommendation != Recommendation.REJECTED)  # e.g. below your bar for its region
    if not f.show_inactive and f.status != JobStatus.EXPIRED:
        conds.append(Job.active.is_(True))
    return stmt.where(and_(*conds)) if conds else stmt


def search_jobs(s: Session, f: JobFilters, page_size: int = 50) -> tuple[list[Job], int]:
    base = _apply(select(Job), f)
    total = s.scalar(select(func.count()).select_from(base.subquery())) or 0
    order = {
        "priority": [_TIER, nulls_last(Job.distance_km.asc()), nulls_last(Job.fit_score.desc()), Job.first_seen.desc()],
        "distance": [nulls_last(Job.distance_km.asc()), nulls_last(Job.fit_score.desc())],
        "score": [nulls_last(Job.fit_score.desc()), Job.first_seen.desc()],
        "newest": [Job.first_seen.desc()],
        "posted": [nulls_last(Job.date_posted.desc()), Job.first_seen.desc()],
        "company": [Job.company.asc(), nulls_last(Job.fit_score.desc())],
    }.get(f.sort, [_TIER, nulls_last(Job.distance_km.asc()), nulls_last(Job.fit_score.desc())])
    stmt = (
        base.options(selectinload(Job.sources), selectinload(Job.current_analysis), selectinload(Job.target_company))
        .order_by(*order)
        .offset((f.page - 1) * page_size)
        .limit(page_size)
    )
    return list(s.scalars(stmt)), total


def dashboard_stats(s: Session, since_days: int | None, countries: list[str] | None = None,
                    research: bool = False) -> dict[str, int]:
    since = utcnow() - timedelta(days=since_days or 3650)
    where = [country_condition(countries)] if countries and "*" not in countries else []
    where += [research_condition()] if research else []
    window = [Job.first_seen >= since, Job.track == "main", *where]
    count = lambda *c: s.scalar(select(func.count(Job.id)).where(*window, *c)) or 0  # noqa: E731
    return {
        "new_jobs": count(),
        "passed": count(Job.filter_status != FilterStatus.REJECTED),
        "rejected": count(Job.filter_status == FilterStatus.REJECTED),
        "high_match": count(Job.recommendation.in_([Recommendation.REVIEW, Recommendation.PRIORITY])),
        "priority": count(Job.recommendation == Recommendation.PRIORITY),
        "pending": count(Job.recommendation == Recommendation.PENDING, Job.filter_status != FilterStatus.REJECTED),
        "unreviewed": s.scalar(
            select(func.count(Job.id)).where(Job.status == JobStatus.NEW, Job.active.is_(True), Job.filter_status != FilterStatus.REJECTED,
                                             Job.track == "main", *where)
        ) or 0,
    }


def country_counts(s: Session) -> dict[str, int]:
    """Active, not-rejected main-track jobs per country ("unknown" = none) — the numbers on the country boxes."""
    rows = s.execute(select(Job.country, func.count(Job.id)).where(
        Job.track == "main", Job.active.is_(True), Job.filter_status != FilterStatus.REJECTED).group_by(Job.country)).all()
    return {(c or "unknown"): n for c, n in rows}


def filter_options(s: Session) -> dict[str, list[str]]:
    def distinct_values(col) -> list[str]:
        return [v for v in s.scalars(select(col).distinct().where(col.is_not(None), col != "").order_by(col)) if v]

    return {
        "country": distinct_values(Job.country),
        "sector": distinct_values(Job.sector),
        "role_family": distinct_values(Job.role_family),
        "seniority": distinct_values(Job.seniority),
        "source": [v for v in s.scalars(select(JobSource.source).distinct().order_by(JobSource.source)) if v],
        "remote": ["remote", "hybrid", "onsite"],
        "status": [st.value for st in JobStatus],
        "recommendation": [r.value for r in Recommendation],
        "company_priority": ["A", "B", "C"],
        "relevance": ["UNRATED", "GREAT", "MAYBE", "BAD"],
    }

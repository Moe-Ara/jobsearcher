"""Welcome assistant: a step-by-step first-time setup anyone can follow — your details, the AI helper, your CV, what
you are looking for, job alert e-mails and a password. Every step saves on its own; any step can be skipped and
revisited (Settings → "Run the setup assistant again")."""

from __future__ import annotations

from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.config_files import get_prefs, get_profile
from app.services import config_writer, onboarding, tasks
from app.services.config_writer import ConfigError
from app.settings import get_settings, save_app_settings
from app.web.setup import COUNTRIES, _lines, _redirect
from app.web.templating import templates

router = APIRouter(include_in_schema=False)

STEPS = [("start", "Welcome"), ("you", "About you"), ("ai", "AI helper"), ("cv", "Your CV"),
         ("goals", "What you want"), ("mail", "Job alerts"), ("access", "Password"), ("done", "Ready")]
KEYS = [k for k, _ in STEPS]

# Mail providers people actually use: their IMAP server, and where to create an app password if one is needed.
MAIL_PROVIDERS = {
    "web.de": ("imap.web.de", "In web.de: Einstellungen → POP3/IMAP Abruf → „Zugriff erlauben“ ticken."),
    "gmx": ("imap.gmx.net", "In GMX: Einstellungen → POP3/IMAP Abruf → „Zugriff erlauben“ ticken."),
    "gmail": ("imap.gmail.com", "Gmail needs an app password: Google account → Security → 2-Step Verification → App passwords."),
    "outlook": ("outlook.office365.com", "Outlook / Hotmail: use your normal password, or an app password if 2-step login is on."),
    "t-online": ("secureimap.t-online.de", "T-Online: create an e-mail password in the Telekom e-mail settings."),
    "icloud": ("imap.mail.me.com", "iCloud needs an app-specific password: appleid.apple.com → Sign-In and Security."),
    "yahoo": ("imap.mail.yahoo.com", "Yahoo needs an app password: Account security → Generate app password."),
}


def needs_welcome() -> bool:
    """First run: nobody has told JobSearcher who they are yet."""
    return not get_prefs().writing.applicant_name and not get_profile().headline


def _next(step: str) -> RedirectResponse:
    i = KEYS.index(step)
    return RedirectResponse(f"/welcome?step={KEYS[min(i + 1, len(KEYS) - 1)]}", status_code=303)


def _draft_summary() -> dict[str, Any] | None:
    """The CV draft in plain words (what the AI read) instead of YAML."""
    drafts = onboarding.drafts()
    if not drafts:
        return None
    try:
        profile = yaml.safe_load(drafts.get("profile.yaml") or "") or {}
        cv = yaml.safe_load(drafts.get("cv.yaml") or "") or {}
    except yaml.YAMLError:
        return {"raw": True, "drafts": drafts}

    def text(v: Any) -> str:
        return (v.get("en") or v.get("de") or "") if isinstance(v, dict) else str(v or "")

    skills = profile.get("skills") or {}
    return {
        "drafts": drafts, "name": cv.get("name") or "", "headline": text(cv.get("headline")) or profile.get("headline", ""),
        "years": profile.get("years_professional_experience"),
        "jobs": [f"{text(r.get('title'))} — {r.get('org', '')} ({r.get('start', '')}–{r.get('end', '')})" for r in cv.get("experience") or []],
        "education": [f"{text(e.get('title'))} — {e.get('org', '')}" for e in cv.get("education") or []],
        "skills": [s for level in skills.values() if isinstance(level, list) for s in level][:30],
    }


@router.get("/welcome", response_class=HTMLResponse)
def welcome(request: Request, step: str = "start"):
    from app.email_ingest.service import IMAP_STATUS
    from app.llm.factory import get_llm
    from app.services.drive_time import home_point

    step = step if step in KEYS else "start"
    prefs, profile, st = get_prefs(), get_profile(), get_settings()
    llm = get_llm()
    return templates.TemplateResponse(request, "welcome.html", {
        "request": request, "step": step, "steps": STEPS, "index": KEYS.index(step), "prefs": prefs, "profile": profile,
        "home": home_point(prefs)[0], "countries": COUNTRIES, "providers": MAIL_PROVIDERS, "settings": st,
        "has_ai": llm.has_llm, "ai_local": bool(st.local_llm_enabled), "ai_cloud": bool(st.anthropic_api_key or st.openai_api_key),
        "imap": IMAP_STATUS, "draft": _draft_summary(), "importing": tasks.is_running(onboarding.TASK),
        "import_state": tasks.task_status().get(onboarding.TASK) or {},
        "has_password": bool(st.app_password and st.app_password.get_secret_value()),
        "checklist": onboarding.checklist(),
    })


@router.post("/welcome/you")
def welcome_you(name: Annotated[str, Form()] = "", home: Annotated[str, Form()] = "",
                citizenships: Annotated[str, Form()] = "", enrolled: Annotated[str, Form()] = ""):
    from app.services.drive_time import geocode, place_query

    if not name.strip():
        return _redirect("/welcome?step=you", err="Please enter your name — it signs your letters")
    changes: dict = {"writing.applicant_name": name.strip()}
    home = home.strip()
    if home:
        q = place_query(home)
        point = geocode([q]).get(q) if q else None  # OpenStreetMap, one request
        changes.update({"locations.home": home, "locations.home_lat": point[0] if point else None,
                        "locations.home_lon": point[1] if point else None})
    try:
        config_writer.update("preferences.yaml", changes)
        config_writer.update("profile.yaml", {"citizenships": _lines(citizenships), "enrolled_student": bool(enrolled)})
    except ConfigError as exc:
        return _redirect("/welcome?step=you", err=f"Not saved: {str(exc)[:300]}")
    return _next("you")


@router.post("/welcome/ai")
def welcome_ai(api_key: Annotated[str, Form()] = ""):
    from app.llm.factory import reset_llm

    key = api_key.strip()
    if key:
        provider = "anthropic_api_key" if key.startswith("sk-ant-") else "openai_api_key"
        save_app_settings({provider: key})
        reset_llm()
    return _next("ai")


@router.post("/welcome/goals")
def welcome_goals(roles: Annotated[str, Form()] = "", countries: Annotated[list[str] | None, Form()] = None,
                  other_countries: Annotated[str, Form()] = "", kinds: Annotated[list[str] | None, Form()] = None,
                  max_years: Annotated[str, Form()] = ""):
    kinds = kinds or []
    targets = list(dict.fromkeys([*(countries or []), *_lines(other_countries)]))
    if not targets:
        return _redirect("/welcome?step=goals", err="Pick at least one country")
    changes: dict = {
        "locations.target_countries": targets, "phd.enabled": "research" in kinds,
        "internships.enabled": "internships" in kinds, "side_jobs.enabled": "side_jobs" in kinds,
    }
    if _lines(roles):
        changes["search.queries"] = _lines(roles)
    if max_years.strip().isdigit():
        changes["hard_filters.max_years_experience_required"] = max(0, min(int(max_years), 40))
    try:
        config_writer.update("preferences.yaml", changes)
    except ConfigError as exc:
        return _redirect("/welcome?step=goals", err=f"Not saved: {str(exc)[:300]}")
    return _next("goals")


@router.post("/welcome/mail")
def welcome_mail(provider: Annotated[str, Form()] = "", host: Annotated[str, Form()] = "",
                 address: Annotated[str, Form()] = "", password: Annotated[str, Form()] = ""):
    from app.email_ingest.service import check_imap

    server = MAIL_PROVIDERS.get(provider, (host.strip(), ""))[0]
    if not (server and address.strip() and password):
        return _redirect("/welcome?step=mail", err="Please choose your mail provider and enter your address and password")
    save_app_settings({"imap_host": server, "imap_user": address.strip(), "imap_password": password})
    status = check_imap()
    if not status.get("ok"):
        return _redirect("/welcome?step=mail", err=f"Could not sign in: {str(status.get('error'))[:300]}")
    tasks.run_in_background("email", tasks.task_poll_email)
    return _redirect("/welcome?step=access", msg=f"Connected to {address.strip()} — your job alerts are being read now.")


@router.post("/welcome/access")
def welcome_access(password: Annotated[str, Form()] = "", repeat: Annotated[str, Form()] = ""):
    if password:
        if password != repeat:
            return _redirect("/welcome?step=access", err="The two passwords are not the same")
        if len(password) < 8:
            return _redirect("/welcome?step=access", err="Please use at least 8 characters")
        save_app_settings({"app_password": password})
    return _next("access")


@router.post("/welcome/start")
def welcome_start():
    """Finish: look for jobs right away (company pages, job platforms, alert e-mails), then show the list."""
    tasks.run_in_background("companies", tasks.task_check_all_companies)
    if get_settings().imap_configured:
        tasks.run_in_background("email", tasks.task_poll_email)
    return RedirectResponse("/?msg=JobSearcher+is+looking+for+jobs+now+%E2%80%94+the+first+ones+appear+within+minutes.",
                            status_code=303)

"""Optional sign-in: set APP_PASSWORD in .env to protect every page and the API (needed as soon as the app is
reachable by anyone but you — e.g. hosted on a server). Without it the app stays open, as it is meant to run on
127.0.0.1 only.

Browser: a signed, HttpOnly session cookie (valid 30 days; changing the password signs everyone out).
Scripts / JSON API: "Authorization: Bearer <APP_PASSWORD>".
Several people (scripts/add-person): signing in here with another person's name and password hands you over to
their own copy (its port), already signed in — one address, one sign-in page, separate data.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import re
import time
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

from app.settings import get_settings

# cookies ignore the port: each person's copy on this computer needs its own name, or signing in to one signs you out of the other
COOKIE = "js_session" + (f"_{os.environ['JS_INSTANCE']}" if os.environ.get("JS_INSTANCE") else "")
MAX_AGE = 30 * 24 * 3600
OPEN_PATHS = ("/login", "/logout", "/api/health", "/static/")
HANDOFF_SECONDS = 60

router = APIRouter()


def _password() -> str | None:
    pw = get_settings().app_password
    return pw.get_secret_value() if pw and pw.get_secret_value() else None


def _sign(issued: int, password: str) -> str:
    key = hashlib.sha256(f"jobsearcher-session:{password}".encode()).digest()
    return hmac.new(key, str(issued).encode(), hashlib.sha256).hexdigest()


def make_cookie(password: str, now: float | None = None) -> str:
    issued = int(now or time.time())
    return f"{issued}.{_sign(issued, password)}"


def valid_cookie(value: str | None, password: str, now: float | None = None) -> bool:
    if not value or "." not in value:
        return False
    issued, sig = value.split(".", 1)
    if not issued.isdigit() or (now or time.time()) - int(issued) > MAX_AGE:
        return False
    return hmac.compare_digest(sig, _sign(int(issued), password))


def people_dir() -> Path:
    return Path(os.environ.get("PEOPLE_DIR", "/people"))  # ./people mounted read-only (docker-compose.yml)


def person(name: str) -> tuple[str, int, str] | None:
    """Another person's copy on this computer: (slug, port, password), or None (unknown, or no password set)."""
    from dotenv import dotenv_values

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    home = people_dir() / slug
    if not slug or not (home / "compose.env").is_file():
        return None
    values: dict = {}
    for f in (home / ".env", home / "data" / "app-settings.env"):  # what they set in the app wins
        if f.is_file():
            values.update({k: v for k, v in dotenv_values(f).items() if v})
    port = dotenv_values(home / "compose.env").get("APP_PORT") or ""
    return (slug, int(port), values["APP_PASSWORD"]) if port.isdigit() and values.get("APP_PASSWORD") else None


def _handoff_sig(slug: str, expires: int, password: str) -> str:
    key = hashlib.sha256(f"jobsearcher-handoff:{password}".encode()).digest()
    return hmac.new(key, f"{slug}|{expires}".encode(), hashlib.sha256).hexdigest()


def handoff_token(slug: str, password: str, now: float | None = None) -> str:
    # shortcut: the token can be reused for HANDOFF_SECONDS (it sits in a URL); fine on a home network
    expires = int(now or time.time()) + HANDOFF_SECONDS
    return f"{expires}.{_handoff_sig(slug, expires, password)}"


def valid_handoff(token: str, slug: str, password: str, now: float | None = None) -> bool:
    expires, _, sig = (token or "").partition(".")
    now = now or time.time()
    if not expires.isdigit() or not now <= int(expires) <= now + HANDOFF_SECONDS:
        return False
    return hmac.compare_digest(sig, _handoff_sig(slug, int(expires), password))


def authorized(request: Request) -> bool:
    password = _password()
    if password is None or request.url.path.startswith(OPEN_PATHS):
        return True
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].encode(), password.encode()):
        return True
    return valid_cookie(request.cookies.get(COOKIE), password)


def deny(request: Request):
    path = request.url.path
    if path.startswith("/api/"):
        return JSONResponse({"detail": "Sign in required"}, status_code=401)
    if request.method in ("GET", "HEAD"):
        target = path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(f"/login?next={quote(target)}", status_code=303)
    return PlainTextResponse("Sign in required", status_code=401)


_FORM = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sign in · JobSearcher</title><link rel="stylesheet" href="/static/style.css"></head>
<body class="login-page"><main class="login-box"><div class="brand"><span class="brand-mark">JS</span>JobSearcher</div>
<form method="post" action="/login"><input type="hidden" name="next" value="{next}">
{name_field}<label>Password<input type="password" name="password" autofocus required autocomplete="current-password"></label>
{error}<button class="btn primary" type="submit">Sign in</button></form></main></body></html>"""


_NAME_FIELD = ('<label>Name <small class="muted">— leave empty for the main account</small>'
               '<input name="name" autocomplete="username"></label>')


def _form(next: str, error: str = "") -> str:
    from html import escape

    has_people = any(people_dir().glob("*/compose.env"))
    return _FORM.format(next=escape(_safe_next(next)), error=error, name_field=_NAME_FIELD if has_people else "")


def _safe_next(target: str) -> str:
    return target if target.startswith("/") and not target.startswith("//") else "/"


@router.get("/login", response_class=HTMLResponse)
def login_form(next: str = "/"):
    if _password() is None:
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(_form(next))


@router.post("/login")
async def login(request: Request, password: str = Form(""), next: str = Form("/"), name: str = Form("")):
    expected = _password()
    if expected is None:
        return RedirectResponse("/", status_code=303)
    other = person(name) if name.strip() else None
    if other and hmac.compare_digest(password.encode(), other[2].encode()) and not hmac.compare_digest(password.encode(), expected.encode()):
        slug, port, their_password = other
        query = urlencode({"t": handoff_token(slug, their_password), "next": _safe_next(next)})
        host = request.url.hostname or "localhost"
        host = f"[{host}]" if ":" in host else host  # IPv6
        return RedirectResponse(f"{request.url.scheme}://{host}:{port}/login/handoff?{query}", status_code=303)
    if not hmac.compare_digest(password.encode(), expected.encode()):
        await asyncio.sleep(1.0)  # slows down guessing
        return HTMLResponse(_form(next, '<p class="flash bad">Wrong name or password.</p>'), status_code=401)
    response = RedirectResponse(_safe_next(next), status_code=303)
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(COOKIE, make_cookie(expected), max_age=MAX_AGE, httponly=True, samesite="lax", secure=secure)
    return response


@router.get("/login/handoff")
def login_handoff(request: Request, t: str = "", next: str = "/"):
    """Arriving from the shared sign-in page (another copy on this computer) with a short-lived signed token."""
    expected, slug = _password(), os.environ.get("JS_INSTANCE", "")
    if expected is None or not slug or not valid_handoff(t, slug, expected):
        return RedirectResponse("/login", status_code=303)
    response = RedirectResponse(_safe_next(next), status_code=303)
    response.set_cookie(COOKIE, make_cookie(expected), max_age=MAX_AGE, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https")
    return response


@router.post("/logout")
def logout():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(COOKIE)
    return response

"""FastAPI web server and REST API for the Talent Market Scout Agent."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import HiringRequest, WorkMode
from talent_scout.normalization import USD_PER_UNIT
from talent_scout.security import (
    AbuseGuard,
    SecurityHeadersMiddleware,
    SessionManager,
    extract_client_ip,
)
from talent_scout.store import PersistentMemoryStore, load_user_preferences

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
SUPPORTED_CURRENCIES = set(USD_PER_UNIT.keys())
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_text(value: str, field_name: str, min_len: int, max_len: int) -> str:
    cleaned = CONTROL_CHAR_RE.sub("", value).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) < min_len:
        raise ValueError(f"{field_name} must be at least {min_len} characters.")
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} must be at most {max_len} characters.")
    # Reject obvious repeated-character spam like 'AAAAAA...'
    alpha = [c.lower() for c in cleaned if c.isalnum()]
    if len(alpha) >= 12 and len(set(alpha)) <= 2:
        raise ValueError(f"{field_name} does not look like a valid value.")
    return cleaned


class StartRunRequest(BaseModel):
    role: str = Field(..., min_length=2, max_length=100)
    location: str = Field(..., min_length=2, max_length=100)
    seniority: Optional[str] = Field(default=None, max_length=40)
    work_mode: Optional[WorkMode] = None
    currency: Optional[str] = Field(default=None, max_length=3)
    notes: Optional[str] = Field(default=None, max_length=500)
    auto_approve_plan: bool = False

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        return _clean_text(v, "Role", 2, 100)

    @field_validator("location")
    @classmethod
    def validate_location(cls, v: str) -> str:
        return _clean_text(v, "Location", 2, 100)

    @field_validator("seniority")
    @classmethod
    def validate_seniority(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _clean_text(v, "Seniority", 2, 40)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        code = v.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"Unsupported currency '{code}'. Supported: {', '.join(sorted(SUPPORTED_CURRENCIES))}."
            )
        return code

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        return _clean_text(v, "Extra context", 1, 500)


class ResumeRunRequest(BaseModel):
    resume: Any

    @field_validator("resume")
    @classmethod
    def validate_resume(cls, v: Any) -> Any:
        if isinstance(v, dict):
            if "answers" in v:
                ans = v["answers"]
                if not isinstance(ans, list) or len(ans) > 5:
                    raise ValueError("Answers must be a list of at most 5 items.")
                v["answers"] = [
                    _clean_text(str(item), "Answer", 1, 300) for item in ans
                ]
            if "title_variants" in v:
                tv = v["title_variants"]
                if not isinstance(tv, list) or not (1 <= len(tv) <= 6):
                    raise ValueError("Title variants must contain 1 to 6 items.")
                v["title_variants"] = [
                    _clean_text(str(item), "Title variant", 2, 100) for item in tv
                ]
            if v.get("location"):
                v["location"] = _clean_text(str(v["location"]), "Location", 2, 100)
            if v.get("country_code"):
                cc = str(v["country_code"]).strip().lower()
                if not re.fullmatch(r"[a-z]{2}", cc):
                    raise ValueError("Country code must be a 2-letter ISO code.")
                v["country_code"] = cc
        elif isinstance(v, str):
            return _clean_text(v, "Resume input", 1, 300)
        return v


def _extract_interrupt(graph: Any, config: dict[str, Any]) -> Optional[dict[str, Any]]:
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.tasks:
        return None
    for task in snapshot.tasks:
        interrupts = getattr(task, "interrupts", None) or []
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            if isinstance(val, dict):
                return val
            return {"value": val}
    return None


def _serialize_run_response(thread_id: str, graph: Any, config: dict[str, Any]) -> dict[str, Any]:
    snapshot = graph.get_state(config)
    values = dict(snapshot.values) if snapshot and snapshot.values else {}
    pending_interrupt = _extract_interrupt(graph, config)

    if pending_interrupt is not None:
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupt": pending_interrupt,
            "role": values.get("role"),
            "location": values.get("location"),
            "target_currency": values.get("target_currency"),
        }

    brief = values.get("market_brief")
    return {
        "thread_id": thread_id,
        "status": "completed" if brief else "running",
        "brief": brief.model_dump() if brief is not None else None,
        "brief_markdown": values.get("brief_markdown", ""),
    }


def create_app(
    *,
    graph: Optional[Any] = None,
    store: Optional[PersistentMemoryStore] = None,
    abuse_guard: Optional[AbuseGuard] = None,
    session_manager: Optional[SessionManager] = None,
) -> FastAPI:
    """Create FastAPI application wired to the compiled LangGraph agent."""
    settings = get_settings()
    active_store = store or PersistentMemoryStore(settings.store_persist_path)
    active_checkpointer = MemorySaver()
    active_sessions = session_manager or SessionManager(settings.session_secret or None)
    active_guard = abuse_guard or AbuseGuard(
        max_scans_per_ip_per_hour=settings.max_scans_per_ip_per_hour,
        max_concurrent_scans=settings.max_concurrent_scans,
        daily_scan_budget=settings.daily_scan_budget,
    )

    app = FastAPI(
        title="Talent Market Scout Agent",
        description="Human-in-the-loop LangGraph talent market intelligence agent.",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.state.scout_graph = graph
    app.state.scout_store = active_store
    app.state.thread_owners: dict[str, str] = {}

    def get_graph() -> Any:
        if app.state.scout_graph is None:
            app.state.scout_graph = build_scout_graph(
                checkpointer=active_checkpointer,
                store=app.state.scout_store,
                settings=settings,
            )
        return app.state.scout_graph

    def _check_demo_token(request: Request) -> None:
        if settings.demo_access_token:
            provided = request.headers.get("x-demo-token", "")
            if not provided or provided != settings.demo_access_token:
                raise HTTPException(status_code=401, detail="Valid access token required.")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
    def index(request: Request, response: Response) -> Any:
        session_id, is_new = active_sessions.get_or_create_session(request)
        if is_new:
            active_sessions.attach_cookie(response, session_id, request)
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            resp = FileResponse(index_path)
            if is_new:
                active_sessions.attach_cookie(resp, session_id, request)
            return resp
        return HTMLResponse("<h1>Talent Market Scout Agent</h1><p>UI static files missing.</p>")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/architecture.svg")
    def architecture_svg() -> Any:
        for candidate in (
            STATIC_DIR / "architecture.svg",
            DOCS_DIR / "architecture.svg",
            Path("/app/docs/architecture.svg"),
        ):
            if candidate.exists():
                return FileResponse(candidate, media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="Architecture diagram not found.")

    @app.get("/api/preferences")
    def get_session_preferences(request: Request, response: Response) -> dict[str, Any]:
        session_id, is_new = active_sessions.get_or_create_session(request)
        if is_new:
            active_sessions.attach_cookie(response, session_id, request)
        prefs = load_user_preferences(app.state.scout_store, f"session:{session_id}")
        return {"preferences": prefs}

    @app.post("/api/runs")
    def start_run(payload: StartRunRequest, request: Request, response: Response) -> dict[str, Any]:
        _check_demo_token(request)
        session_id, is_new = active_sessions.get_or_create_session(request)
        if is_new:
            active_sessions.attach_cookie(response, session_id, request)

        client_ip = extract_client_ip(request)
        block_reason = active_guard.acquire_scan_slot(client_ip, session_id)
        if block_reason:
            raise HTTPException(status_code=429, detail=block_reason)

        active_graph = get_graph()
        thread_id = str(uuid.uuid4())
        server_user_id = f"session:{session_id}"
        app.state.thread_owners[thread_id] = server_user_id

        config = {"configurable": {"thread_id": thread_id}}
        req = HiringRequest(
            role=payload.role,
            location=payload.location,
            seniority=payload.seniority,
            work_mode=payload.work_mode,
            currency=payload.currency,
            user_id=server_user_id,
            notes=payload.notes,
        )
        initial_state = {
            "request": req,
            "user_id": server_user_id,
            "auto_approve_plan": payload.auto_approve_plan,
        }
        try:
            active_graph.invoke(initial_state, config=config)
        except Exception:
            logger.exception("Agent execution failed for thread %s", thread_id)
            raise HTTPException(status_code=500, detail="Market scan failed. Please try again.")
        finally:
            active_guard.release_scan_slot(session_id)
        return _serialize_run_response(thread_id, active_graph, config)

    @app.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, payload: ResumeRunRequest, request: Request) -> dict[str, Any]:
        _check_demo_token(request)
        session_id, is_new = active_sessions.get_or_create_session(request)
        if is_new:
            raise HTTPException(status_code=403, detail="Session required to resume run.")

        owner = app.state.thread_owners.get(thread_id)
        if owner != f"session:{session_id}":
            raise HTTPException(status_code=404, detail="Run not found.")

        client_ip = extract_client_ip(request)
        block_reason = active_guard.acquire_scan_slot(client_ip, session_id)
        if block_reason:
            raise HTTPException(status_code=429, detail=block_reason)

        active_graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = active_graph.get_state(config)
        if not snapshot or not snapshot.values:
            active_guard.release_scan_slot(session_id)
            raise HTTPException(status_code=404, detail="Run not found.")

        try:
            active_graph.invoke(Command(resume=payload.resume), config=config)
        except Exception:
            logger.exception("Resume failed for thread %s", thread_id)
            raise HTTPException(status_code=500, detail="Failed to resume run. Please try again.")
        finally:
            active_guard.release_scan_slot(session_id)
        return _serialize_run_response(thread_id, active_graph, config)

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str, request: Request) -> dict[str, Any]:
        session_id, is_new = active_sessions.get_or_create_session(request)
        if is_new or app.state.thread_owners.get(thread_id) != f"session:{session_id}":
            raise HTTPException(status_code=404, detail="Run not found.")
        active_graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = active_graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail="Run not found.")
        return _serialize_run_response(thread_id, active_graph, config)

    return app


app = create_app()

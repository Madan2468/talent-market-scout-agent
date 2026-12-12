"""FastAPI web server and REST API for the Talent Market Scout Agent."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import HiringRequest, WorkMode
from talent_scout.store import PersistentMemoryStore, load_user_preferences

STATIC_DIR = Path(__file__).parent / "static"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"


class StartRunRequest(BaseModel):
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    currency: Optional[str] = None
    user_id: str = "default"
    notes: Optional[str] = None
    auto_approve_plan: bool = False


class ResumeRunRequest(BaseModel):
    resume: Any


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
        "warnings": values.get("warnings", []),
    }


def create_app(
    *,
    graph: Optional[Any] = None,
    store: Optional[PersistentMemoryStore] = None,
) -> FastAPI:
    """Create FastAPI application wired to the compiled LangGraph agent."""
    settings = get_settings()
    active_store = store or PersistentMemoryStore(settings.store_persist_path)
    active_checkpointer = MemorySaver()

    app = FastAPI(
        title="Talent Market Scout Agent",
        description="Human-in-the-loop LangGraph talent market intelligence agent.",
        version="0.1.0",
    )
    app.state.scout_graph = graph
    app.state.scout_store = active_store

    def get_graph() -> Any:
        if app.state.scout_graph is None:
            app.state.scout_graph = build_scout_graph(
                checkpointer=active_checkpointer,
                store=app.state.scout_store,
                settings=settings,
            )
        return app.state.scout_graph

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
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

    @app.get("/api/preferences/{user_id}")
    def get_preferences(user_id: str) -> dict[str, Any]:
        prefs = load_user_preferences(app.state.scout_store, user_id)
        return {"user_id": user_id, "preferences": prefs}

    @app.post("/api/runs")
    def start_run(payload: StartRunRequest) -> dict[str, Any]:
        active_graph = get_graph()
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        req = HiringRequest(
            role=payload.role,
            location=payload.location,
            seniority=payload.seniority or None,
            work_mode=payload.work_mode,
            currency=payload.currency or None,
            user_id=payload.user_id or "default",
            notes=payload.notes or None,
        )
        initial_state = {
            "request": req,
            "user_id": req.user_id,
            "auto_approve_plan": payload.auto_approve_plan,
        }
        try:
            active_graph.invoke(initial_state, config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
        return _serialize_run_response(thread_id, active_graph, config)

    @app.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, payload: ResumeRunRequest) -> dict[str, Any]:
        active_graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = active_graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        try:
            active_graph.invoke(Command(resume=payload.resume), config=config)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Resume failed: {exc}") from exc
        return _serialize_run_response(thread_id, active_graph, config)

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str) -> dict[str, Any]:
        active_graph = get_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = active_graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        return _serialize_run_response(thread_id, active_graph, config)

    return app


app = create_app()

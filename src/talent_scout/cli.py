"""Interactive CLI and server launcher for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional

import typer
import uvicorn
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import HiringRequest, WorkMode

app = typer.Typer(
    name="talent-scout",
    help="Human-in-the-loop Talent Market Scout Agent built with LangGraph & LangChain.",
)
console = Console()


def _get_pending_interrupt(graph: Any, config: dict[str, Any]) -> Optional[dict[str, Any]]:
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.tasks:
        return None
    for task in snapshot.tasks:
        interrupts = getattr(task, "interrupts", None) or []
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            return val if isinstance(val, dict) else {"value": val}
    return None


@app.command()
def run(
    role: str = typer.Option(..., "--role", "-r", help="Target role or job title."),
    location: str = typer.Option(..., "--location", "-l", help="Target location (city, state, country, or Remote)."),
    seniority: Optional[str] = typer.Option(None, "--seniority", "-s", help="Optional seniority level."),
    work_mode: Optional[str] = typer.Option(None, "--work-mode", "-w", help="remote | hybrid | onsite | any"),
    currency: Optional[str] = typer.Option(None, "--currency", "-c", help="Target currency (e.g., USD, INR, GBP)."),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User profile ID for long-term Store memory."),
    auto_approve_plan: bool = typer.Option(
        False,
        "--auto-approve-plan",
        help="Skip the second HITL pause for search plan approval.",
    ),
    out_json: Optional[Path] = typer.Option(None, "--out-json", help="Optional path to save JSON brief."),
    out_md: Optional[Path] = typer.Option(None, "--out-md", help="Optional path to save Markdown brief."),
) -> None:
    """Run the Talent Market Scout Agent interactively in the terminal."""
    settings = get_settings()
    graph = build_scout_graph(settings=settings)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    wm: Optional[WorkMode] = work_mode  # type: ignore[assignment]
    req = HiringRequest(
        role=role,
        location=location,
        seniority=seniority,
        work_mode=wm,
        currency=currency,
        user_id=user_id,
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Talent Market Scout[/bold cyan]\n"
            f"Role: [bold]{role}[/bold] | Location: [bold]{location}[/bold] | Thread: [dim]{thread_id}[/dim]",
            border_style="cyan",
        )
    )

    with console.status("[bold green]Evaluating request...[/bold green]"):
        graph.invoke(
            {
                "request": req,
                "user_id": user_id,
                "auto_approve_plan": auto_approve_plan,
            },
            config=config,
        )

    # Interactive HITL loop handling Pause #1 (Clarification) and Pause #2 (Plan Approval)
    while True:
        intr = _get_pending_interrupt(graph, config)
        if intr is None:
            break

        intr_type = intr.get("type")
        if intr_type == "clarification":
            console.print(
                Panel(
                    f"[bold yellow]Clarification Needed[/bold yellow]\n{intr.get('reasoning', '')}",
                    border_style="yellow",
                )
            )
            questions = intr.get("questions", [])
            answers: list[str] = []
            for idx, q in enumerate(questions, start=1):
                ans = Prompt.ask(f"[bold]Q{idx}[/bold]: {q}")
                answers.append(ans)
            with console.status("[bold green]Resuming with your answers...[/bold green]"):
                graph.invoke(Command(resume={"answers": answers}), config=config)

        elif intr_type == "plan_approval":
            plan = intr.get("search_plan", {})
            console.print(
                Panel(
                    f"[bold yellow]Search Plan Review[/bold yellow]\n"
                    f"Title variants: [cyan]{', '.join(plan.get('title_variants', []))}[/cyan]\n"
                    f"Location: [cyan]{plan.get('location')}[/cyan] ({plan.get('country_code')})\n"
                    f"Date range: [cyan]last {plan.get('date_range_days')} days[/cyan] | "
                    f"Target postings: [cyan]{plan.get('target_postings')}[/cyan]",
                    border_style="yellow",
                )
            )
            edit = Confirm.ask("Would you like to edit this search plan before fetching?", default=False)
            resume_val: dict[str, Any] = {"approved": True}
            if edit:
                titles_str = Prompt.ask(
                    "Title variants (comma-separated)",
                    default=", ".join(plan.get("title_variants", [])),
                )
                loc_str = Prompt.ask("Location", default=plan.get("location", location))
                days_str = Prompt.ask("Max age (days)", default=str(plan.get("date_range_days", 30)))
                target_str = Prompt.ask("Target postings", default=str(plan.get("target_postings", 60)))
                resume_val.update(
                    {
                        "title_variants": [t.strip() for t in titles_str.split(",") if t.strip()],
                        "location": loc_str.strip(),
                        "date_range_days": int(days_str),
                        "target_postings": int(target_str),
                    }
                )
            with console.status("[bold green]Fetching job postings & analyzing batches...[/bold green]"):
                graph.invoke(Command(resume=resume_val), config=config)
        else:
            val = Prompt.ask(f"Interrupt ({intr_type}) response")
            graph.invoke(Command(resume=val), config=config)

    snapshot = graph.get_state(config)
    brief = snapshot.values.get("market_brief")
    brief_md = snapshot.values.get("brief_markdown", "")

    if not brief:
        console.print("[red]Run finished without producing a market brief.[/red]")
        raise typer.Exit(code=1)

    console.print(Markdown(brief_md))

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(brief.model_dump(), indent=2), encoding="utf-8")
        console.print(f"[green]Saved JSON brief to {out_json}[/green]")

    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(brief_md, encoding="utf-8")
        console.print(f"[green]Saved Markdown brief to {out_md}[/green]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Launch the FastAPI Web UI for the Talent Market Scout Agent."""
    uvicorn.run("talent_scout.web:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()

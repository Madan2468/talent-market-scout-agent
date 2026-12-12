"""Generate the two required sample runs in samples/ using configured live API keys.

Usage:
    python scripts/generate_samples.py

Outputs:
    samples/clear_request/{brief.json, brief.md, interaction.json}
    samples/ambiguous_request/{brief.json, brief.md, interaction.json}
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import build_scout_graph
from talent_scout.models import HiringRequest

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def _extract_interrupt(graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    snap = graph.get_state(config)
    if not snap or not snap.tasks:
        return None
    for task in snap.tasks:
        interrupts = getattr(task, "interrupts", None) or []
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            return val if isinstance(val, dict) else {"value": val}
    return None


def _save_run(folder: Path, final_state: dict[str, Any], interactions: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    brief = final_state["market_brief"]
    (folder / "brief.json").write_text(
        json.dumps(brief.model_dump(), indent=2),
        encoding="utf-8",
    )
    (folder / "brief.md").write_text(final_state["brief_markdown"], encoding="utf-8")
    (folder / "interaction.json").write_text(
        json.dumps(interactions, indent=2),
        encoding="utf-8",
    )
    print(f"Saved sample run to {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live sample runs.")
    parser.add_argument("--only", choices=["all", "clear", "ambiguous"], default="all")
    parser.add_argument(
        "--cooldown",
        type=int,
        default=65,
        help="Seconds to pause between clear and ambiguous runs to respect free-tier LLM RPM limits.",
    )
    args = parser.parse_args()

    settings = get_settings()
    graph = build_scout_graph(settings=settings)

    if args.only in ("all", "clear"):
        # 1. Clear request: Data Analyst, Bangalore (goes straight through)
        clear_cfg = {"configurable": {"thread_id": f"sample-clear-{uuid.uuid4().hex[:8]}"}}
        clear_interactions: list[dict[str, Any]] = []
        clear_state = graph.invoke(
            {
                "request": HiringRequest(
                    role="Data Analyst",
                    location="Bangalore",
                    currency="INR",
                    user_id="sample_csm_in",
                ),
                "auto_approve_plan": True,
            },
            config=clear_cfg,
        )
        _save_run(SAMPLES_DIR / "clear_request", clear_state, clear_interactions)

    if args.only == "all" and args.cooldown > 0:
        print(f"Cooling down {args.cooldown}s before ambiguous run to avoid free-tier RPM throttling...")
        time.sleep(args.cooldown)

    if args.only in ("all", "ambiguous"):
        # 2. Ambiguous request: Engineer, Texas (triggers clarifying pause + plan approval)
        ambig_cfg = {"configurable": {"thread_id": f"sample-ambig-{uuid.uuid4().hex[:8]}"}}
        ambig_interactions: list[dict[str, Any]] = []
        graph.invoke(
            {
                "request": HiringRequest(
                    role="Engineer",
                    location="Texas",
                    user_id="sample_csm_us",
                ),
                "auto_approve_plan": False,
            },
            config=ambig_cfg,
        )

        while True:
            intr = _extract_interrupt(graph, ambig_cfg)
            if intr is None:
                break
            if intr.get("type") == "clarification":
                answers = [
                    "Backend Software Engineer (Senior level)",
                    "Austin, TX metro area, hybrid preferred, USD",
                ]
                ambig_interactions.append({"interrupt": intr, "resumed_with": {"answers": answers}})
                graph.invoke(Command(resume={"answers": answers}), config=ambig_cfg)
            elif intr.get("type") == "plan_approval":
                approval = {"approved": True}
                ambig_interactions.append({"interrupt": intr, "resumed_with": approval})
                graph.invoke(Command(resume=approval), config=ambig_cfg)
            else:
                raise RuntimeError(f"Unexpected interrupt: {intr}")

        ambig_final = dict(graph.get_state(ambig_cfg).values)
        _save_run(SAMPLES_DIR / "ambiguous_request", ambig_final, ambig_interactions)


if __name__ == "__main__":
    main()

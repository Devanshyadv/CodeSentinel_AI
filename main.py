"""
CodeSentinel CLI entry point.

Commands:
  analyze   --repo <url>  [--output json|pretty]  Run the full agent pipeline.
  index     --repo-path <path>                     Build the FAISS+BM25 index.
  eval      --repo-path <path>                     Run evaluation benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import print as rprint

console = Console()


def _configure_logging(level: str = "INFO") -> None:
    logger.remove()
    logger.add(sys.stderr, level=level, colorize=True,
               format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}")


def cmd_analyze(args: argparse.Namespace) -> int:
    """Run the full CodeSentinel pipeline on a GitHub repository."""
    from codesentinel.config import settings
    from codesentinel.graph.builder import build_graph
    from codesentinel.graph.checkpointer import make_thread_config
    from codesentinel.graph.state import AgentState

    _configure_logging(settings.LOG_LEVEL)
    console.print(Panel.fit(
        f"[bold cyan]CodeSentinel[/bold cyan] — Analyzing [green]{args.repo}[/green]",
        border_style="cyan",
    ))

    initial_state: AgentState = {
        "repo_url": args.repo,
        "repo_local_path": "",
        "repo_metadata": {},
        "file_tree": [],
        "task_graph": [],
        "current_task_index": 0,
        "detected_bugs": [],
        "proposed_fixes": [],
        "generated_tests": [],
        "critic_scores": [],
        "retry_count": 0,
        "low_confidence_flag": False,
        "pr_url": None,
        "error": None,
        "messages": [],
        "agent_timings": {},
    }

    thread_config = make_thread_config()

    final_state = None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Running agents...", total=None)

        try:
            graph = build_graph()

            steps = [
                "Planner",
                "Code Analyzer",
                "Fix Generator",
                "Test Writer",
                "Critic",
                "PR Creator",
            ]
            step_idx = 0

            for chunk in graph.stream(initial_state, config=thread_config):
                node_name = list(chunk.keys())[0] if chunk else "unknown"
                if step_idx < len(steps):
                    progress.update(task, description=f"[cyan]{steps[min(step_idx, len(steps)-1)]}[/cyan] running...")
                    step_idx += 1
                # Keep the last chunk as final state
                if chunk:
                    node_state = list(chunk.values())[0]
                    if isinstance(node_state, dict):
                        if final_state is None:
                            final_state = dict(initial_state)
                        final_state.update(node_state)

            progress.update(task, description="[green]Complete![/green]")

        except Exception as exc:
            progress.update(task, description=f"[red]Error: {exc}[/red]")
            console.print(f"\n[red]Pipeline failed:[/red] {exc}")
            logger.exception("Pipeline error")
            return 1

    if final_state is None:
        console.print("[red]No state returned from pipeline.[/red]")
        return 1

    if args.output == "json":
        # Sanitise non-serialisable fields
        output = json.dumps(final_state, indent=2, default=str)
        print(output)
    else:
        _pretty_print_results(final_state)

    return 0


def _pretty_print_results(state: dict) -> None:
    """Render pipeline results using Rich tables."""
    console.print()

    # Bugs table
    bugs = state.get("detected_bugs", [])
    if bugs:
        table = Table(title=f"[bold]Bugs Detected ({len(bugs)})[/bold]", show_lines=True)
        table.add_column("Bug ID", style="cyan", max_width=25)
        table.add_column("File", style="yellow", max_width=30)
        table.add_column("Line", justify="right")
        table.add_column("Type", style="magenta")
        table.add_column("Severity", style="red")
        table.add_column("Description", max_width=50)
        for bug in bugs:
            sev = bug.get("severity", "")
            sev_styled = f"[red]{sev}[/red]" if sev == "critical" else f"[yellow]{sev}[/yellow]"
            table.add_row(
                bug.get("bug_id", "")[:24],
                bug.get("file_path", "")[-29:],
                str(bug.get("line_start", "")),
                bug.get("bug_type", ""),
                sev_styled,
                bug.get("description", "")[:49],
            )
        console.print(table)
    else:
        console.print("[green]No bugs detected.[/green]")

    # Critic scores table
    scores = state.get("critic_scores", [])
    if scores:
        table = Table(title="[bold]Critic Scores[/bold]", show_lines=True)
        table.add_column("Fix ID", style="cyan", max_width=25)
        table.add_column("Correctness", justify="right")
        table.add_column("Safety", justify="right")
        table.add_column("Style", justify="right")
        table.add_column("Test Quality", justify="right")
        table.add_column("Overall", justify="right", style="bold")
        table.add_column("Passed")
        for s in scores:
            passed_icon = "[green]YES[/green]" if s.get("passed") else "[red]NO[/red]"
            table.add_row(
                s.get("fix_id", "")[:24],
                f"{s.get('correctness', 0):.2f}",
                f"{s.get('safety', 0):.2f}",
                f"{s.get('style', 0):.2f}",
                f"{s.get('test_quality', 0):.2f}",
                f"{s.get('overall_score', 0):.2f}",
                passed_icon,
            )
        console.print(table)

    # PR URL
    pr_url = state.get("pr_url")
    if pr_url:
        console.print(Panel(f"[bold green]Pull Request Created:[/bold green]\n{pr_url}", border_style="green"))
    else:
        console.print("[yellow]No PR created (no GITHUB_TOKEN or no passing fixes).[/yellow]")

    # Timings
    timings = state.get("agent_timings", {})
    if timings:
        console.print("\n[dim]Agent timings:[/dim]")
        for agent, secs in timings.items():
            console.print(f"  [dim]{agent}: {secs:.1f}s[/dim]")

    error = state.get("error")
    if error:
        console.print(f"\n[yellow]Warning:[/yellow] {error}")


def cmd_index(args: argparse.Namespace) -> int:
    """Build the FAISS+BM25 retrieval index for a local repository."""
    from codesentinel.retrieval.indexer import build_index

    _configure_logging()
    console.print(f"[cyan]Building index for:[/cyan] {args.repo_path}")

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as p:
        t = p.add_task("Indexing...", total=None)
        try:
            index = build_index(args.repo_path)
            p.update(t, description=f"[green]Done — {len(index)} chunks indexed.[/green]")
        except Exception as exc:
            p.update(t, description=f"[red]Failed: {exc}[/red]")
            console.print(f"[red]Index build failed:[/red] {exc}")
            return 1

    console.print(f"[green]Index saved to:[/green] {args.output or 'default path'}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Run evaluation benchmarks against the sample buggy repo."""
    from codesentinel.evaluation.run_eval import run_evaluation

    _configure_logging()
    console.print(f"[cyan]Running evaluation on:[/cyan] {args.repo_path}")

    try:
        results = run_evaluation(args.repo_path)
        console.print_json(json.dumps(results, indent=2))
        return 0
    except Exception as exc:
        console.print(f"[red]Evaluation failed:[/red] {exc}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="codesentinel",
        description="Multi-agent AI code review system",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a GitHub repository")
    analyze_parser.add_argument("--repo", required=True, help="GitHub repository URL")
    analyze_parser.add_argument(
        "--output", choices=["json", "pretty"], default="pretty",
        help="Output format"
    )

    # index
    index_parser = subparsers.add_parser("index", help="Build retrieval index for a local repo")
    index_parser.add_argument("--repo-path", required=True, help="Path to local repo")
    index_parser.add_argument("--output", help="Override index output path")

    # eval
    eval_parser = subparsers.add_parser("eval", help="Run evaluation benchmarks")
    eval_parser.add_argument(
        "--repo-path",
        default="codesentinel/evaluation/benchmarks/sample_buggy_repo",
        help="Path to benchmark repo",
    )

    args = parser.parse_args()

    dispatch = {
        "analyze": cmd_analyze,
        "index": cmd_index,
        "eval": cmd_eval,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

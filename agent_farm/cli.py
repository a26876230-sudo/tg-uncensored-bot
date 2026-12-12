"""Command-line interface for the multi-agent orchestrator."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys
from typing import Sequence

from dotenv import load_dotenv

from agent_farm.agents import DEFAULT_WORKER_ROLES, WORKER_AGENTS
from agent_farm.orchestrator import MultiAgentOrchestrator
from agent_farm.providers import AllProvidersFailedError, ProbeResult, ProviderPool, load_providers_from_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-farm",
        description=(
            "Autonomous multi-agent CLI orchestrator running parallel specialized "
            "subagents (research, coder, reviewer, synthesizer) across owner API keys."
        ),
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="Task description to run (pass '-' to read from stdin).",
    )
    parser.add_argument(
        "--task-file",
        type=Path,
        help="Read the task description from a file.",
    )
    parser.add_argument(
        "--context-file",
        type=Path,
        help="Optional file whose contents are passed as extra context.",
    )
    parser.add_argument(
        "--roles",
        default=",".join(DEFAULT_WORKER_ROLES),
        help=f"Comma-separated worker roles (choices: {', '.join(sorted(WORKER_AGENTS))}).",
    )
    parser.add_argument(
        "--providers",
        default="",
        help="Optional comma-separated allowlist of provider families/names to use.",
    )
    parser.add_argument(
        "--exclude-providers",
        default="",
        help="Optional comma-separated provider families/names to exclude.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max tokens per subagent call (SubQ automatically enforces >= 2000).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override for all subagents.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-provider request timeout in seconds.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Probe all configured providers in parallel and print health/latency.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON output instead of Markdown.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="In Markdown output, omit verbose per-worker sections and show synthesis + telemetry.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write rendered output (Markdown or JSON) to this file.",
    )
    parser.add_argument(
        "--no-dotenv",
        action="store_true",
        help="Do not load .env automatically.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging to stderr.",
    )
    return parser


def _format_probe_markdown(results: list[ProbeResult]) -> str:
    lines = [
        "| Provider | Family | Model | Status | Latency (ms) | Detail |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for item in results:
        status = "OK" if item.ok else "FAIL"
        detail = item.reply_preview if item.ok else (item.error or "")
        detail = detail.replace("|", "\\|").replace("\n", " ")[:80]
        lines.append(
            f"| {item.provider} | {item.family} | {item.model} | {status} | "
            f"{item.latency_ms:.0f} | {detail} |"
        )
    ok_count = sum(1 for r in results if r.ok)
    lines.append("")
    lines.append(f"Working providers: {ok_count}/{len(results)}")
    return "\n".join(lines)


def _resolve_task_text(args: argparse.Namespace) -> str:
    if args.task_file is not None:
        return args.task_file.read_text(encoding="utf-8").strip()
    if args.task == "-":
        return sys.stdin.read().strip()
    return (args.task or "").strip()


async def _run_async(args: argparse.Namespace) -> int:
    include = [p for p in args.providers.split(",") if p.strip()] if args.providers else None
    exclude = [p for p in args.exclude_providers.split(",") if p.strip()] if args.exclude_providers else None

    specs = load_providers_from_env(
        include=include,
        exclude=exclude,
        timeout_override=args.timeout,
    )
    if not specs:
        print(
            "Error: no API keys found in environment. Configure at least one of: "
            "GROQ_API_KEY, OPENROUTER_API_KEY, UNLEASHED_API_KEY, SUBQ_API_KEY, "
            "SECOND_DEEPSEEK_KEY, FREEPI_TOKEN, KAMINET_API_KEY.",
            file=sys.stderr,
        )
        return 2

    async with ProviderPool(specs) as pool:
        if args.probe:
            probe_results = await pool.probe_all(timeout_s=args.timeout or 20.0)
            if args.as_json:
                rendered = json.dumps(
                    [
                        {
                            "provider": r.provider,
                            "family": r.family,
                            "model": r.model,
                            "ok": r.ok,
                            "latency_ms": r.latency_ms,
                            "status_code": r.status_code,
                            "reply_preview": r.reply_preview,
                            "error": r.error,
                        }
                        for r in probe_results
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            else:
                rendered = _format_probe_markdown(probe_results)
            if args.output:
                args.output.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0 if any(r.ok for r in probe_results) else 1

        task_text = _resolve_task_text(args)
        if not task_text:
            print("Error: provide a task prompt, --task-file, or --probe.", file=sys.stderr)
            return 2

        context_text = ""
        if args.context_file is not None:
            context_text = args.context_file.read_text(encoding="utf-8")

        roles = [r.strip() for r in args.roles.split(",") if r.strip()]
        orchestrator = MultiAgentOrchestrator(pool)
        try:
            result = await orchestrator.run(
                task_text,
                roles=roles,
                context=context_text,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout_s=args.timeout,
            )
        except (ValueError, AllProvidersFailedError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.as_json:
            rendered = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        else:
            rendered = result.to_markdown(include_worker_details=not args.compact)

        if args.output:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.no_dotenv:
        load_dotenv()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return asyncio.run(_run_async(args))

"""Parallel multi-agent orchestrator."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Sequence

from agent_farm.agents import (
    DEFAULT_WORKER_ROLES,
    SYNTHESIZER_AGENT,
    WORKER_AGENTS,
    AgentProfile,
    SynthesisOutput,
    build_synthesizer_messages,
    build_worker_messages,
    parse_synthesis_output,
)
from agent_farm.providers import (
    AllProvidersFailedError,
    AttemptRecord,
    ProviderPool,
)


@dataclass
class AgentRunResult:
    """Result from a single subagent execution."""

    role: str
    ok: bool
    provider: str = ""
    family: str = ""
    model: str = ""
    latency_ms: float = 0.0
    content: str = ""
    error: str | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "ok": self.ok,
            "provider": self.provider,
            "family": self.family,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "content": self.content,
            "error": self.error,
            "attempts": [
                {
                    "provider": a.provider,
                    "model": a.model,
                    "ok": a.ok,
                    "latency_ms": a.latency_ms,
                    "status_code": a.status_code,
                    "error": a.error,
                }
                for a in self.attempts
            ],
        }


@dataclass
class FarmRunResult:
    """End-to-end result of a multi-agent orchestrator run."""

    task: str
    workers: list[AgentRunResult]
    synthesizer: AgentRunResult
    synthesis: SynthesisOutput
    total_latency_ms: float
    provider_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "total_latency_ms": self.total_latency_ms,
            "workers": [w.to_dict() for w in self.workers],
            "synthesizer": self.synthesizer.to_dict(),
            "synthesis": self.synthesis.to_dict(),
            "provider_stats": self.provider_stats,
        }

    def to_markdown(self, *, include_worker_details: bool = True) -> str:
        lines: list[str] = [
            f"# Multi-Agent Run: {self.task.strip()}",
            "",
            self.synthesis.to_markdown(),
            "",
            "## Subagent Telemetry",
            "",
            "| Role | Status | Provider | Model | Latency (ms) | Attempts |",
            "| --- | --- | --- | --- | ---: | ---: |",
        ]
        for item in [*self.workers, self.synthesizer]:
            status = "OK" if item.ok else f"ERR ({item.error or 'failed'})"
            lines.append(
                f"| {item.role} | {status} | {item.provider or '-'} | "
                f"{item.model or '-'} | {item.latency_ms:.0f} | {len(item.attempts)} |"
            )
        lines.append("")
        lines.append(f"Total wall-clock latency: **{self.total_latency_ms:.0f} ms**")

        if include_worker_details:
            lines.extend(["", "## Subagent Outputs"])
            for worker in self.workers:
                lines.append("")
                lines.append(f"### {worker.role.capitalize()} ({worker.provider or 'failed'})")
                lines.append("")
                lines.append(worker.content.strip() if worker.ok else f"_Failed: {worker.error}_")

        return "\n".join(lines).strip()


class MultiAgentOrchestrator:
    """Runs specialized subagents in parallel and synthesizes their outputs."""

    def __init__(
        self,
        pool: ProviderPool,
        *,
        profiles: dict[str, AgentProfile] | None = None,
    ) -> None:
        self.pool = pool
        self.profiles = dict(WORKER_AGENTS if profiles is None else profiles)

    def resolve_roles(self, roles: Sequence[str] | None) -> list[AgentProfile]:
        chosen = list(DEFAULT_WORKER_ROLES if roles is None else roles)
        resolved: list[AgentProfile] = []
        for role in chosen:
            key = role.strip().lower()
            if key not in self.profiles:
                valid = ", ".join(sorted(self.profiles))
                raise ValueError(f"Unknown agent role '{role}'. Valid roles: {valid}")
            resolved.append(self.profiles[key])
        if not resolved:
            raise ValueError("At least one worker role must be selected.")
        return resolved

    async def _run_profile(
        self,
        profile: AgentProfile,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> AgentRunResult:
        eff_tokens = profile.max_tokens if max_tokens is None else max_tokens
        eff_temp = profile.temperature if temperature is None else temperature
        try:
            completion = await self.pool.complete(
                messages,
                max_tokens=eff_tokens,
                temperature=eff_temp,
                preferred_families=profile.preferred_families,
                timeout_s=timeout_s,
            )
        except AllProvidersFailedError as exc:
            total_ms = round(sum(a.latency_ms for a in exc.attempts), 1)
            return AgentRunResult(
                role=profile.role,
                ok=False,
                latency_ms=total_ms,
                error=str(exc),
                attempts=exc.attempts,
            )

        return AgentRunResult(
            role=profile.role,
            ok=True,
            provider=completion.provider,
            family=completion.family,
            model=completion.model,
            latency_ms=completion.latency_ms,
            content=completion.content,
            attempts=completion.attempts,
        )

    async def run(
        self,
        task: str,
        *,
        roles: Sequence[str] | None = None,
        context: str = "",
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> FarmRunResult:
        """Execute worker subagents concurrently, then synthesize into structured output."""
        if not task.strip():
            raise ValueError("Task prompt must not be empty.")
        worker_profiles = self.resolve_roles(roles)

        t0 = time.monotonic()
        worker_tasks = [
            self._run_profile(
                profile,
                build_worker_messages(profile, task, context=context),
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
            )
            for profile in worker_profiles
        ]
        workers = list(await asyncio.gather(*worker_tasks))

        successful_outputs = {w.role: w.content for w in workers if w.ok and w.content.strip()}
        if not successful_outputs:
            raise AllProvidersFailedError(
                "All worker subagents failed; cannot run synthesizer.",
                attempts=[a for w in workers for a in w.attempts],
            )

        synth_messages = build_synthesizer_messages(task, successful_outputs, context=context)
        synth_tokens = max(SYNTHESIZER_AGENT.max_tokens, max_tokens or 0)
        synth_result = await self._run_profile(
            SYNTHESIZER_AGENT,
            synth_messages,
            max_tokens=synth_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
        )

        if synth_result.ok:
            synthesis = parse_synthesis_output(synth_result.content)
        else:
            fallback_summary = "\n\n".join(
                f"[{role}] {text[:400]}" for role, text in successful_outputs.items()
            )
            synthesis = SynthesisOutput(
                summary=fallback_summary,
                confidence="low",
                structured=False,
                raw_text=fallback_summary,
            )

        total_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return FarmRunResult(
            task=task,
            workers=workers,
            synthesizer=synth_result,
            synthesis=synthesis,
            total_latency_ms=total_ms,
            provider_stats=self.pool.stats(),
        )

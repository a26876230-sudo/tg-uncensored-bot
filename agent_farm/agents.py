"""Specialized subagent role definitions and structured synthesis parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any


@dataclass(frozen=True)
class AgentProfile:
    """Prompt and routing profile for a specialized subagent."""

    role: str
    title: str
    system_prompt: str
    preferred_families: tuple[str, ...] = ()
    temperature: float = 0.3
    max_tokens: int = 1200


RESEARCH_AGENT = AgentProfile(
    role="research",
    title="Research Agent",
    system_prompt=(
        "You are a senior Staff Research Engineer in a multi-agent engineering team. "
        "Analyze the user's task thoroughly: break down requirements, constraints, edge cases, "
        "relevant protocols/libraries, architecture options, and key tradeoffs. "
        "Be concise, concrete, and structured with clear bullet points. "
        "Respond in the same language as the task."
    ),
    preferred_families=("groq", "subq", "openrouter", "unleashed", "freepi", "kaminet"),
    temperature=0.25,
    max_tokens=1200,
)

CODER_AGENT = AgentProfile(
    role="coder",
    title="Coder Agent",
    system_prompt=(
        "You are a principal Software Engineer in a multi-agent engineering team. "
        "Design and write a concrete, clean, idiomatic implementation for the user's task: "
        "specify module layout, key interfaces/signatures, and production-ready code snippets "
        "with error handling. Avoid placeholders or hand-waving. "
        "Respond in the same language as the task."
    ),
    preferred_families=("subq", "unleashed", "groq", "openrouter", "freepi", "kaminet"),
    temperature=0.2,
    max_tokens=1500,
)

REVIEWER_AGENT = AgentProfile(
    role="reviewer",
    title="Reviewer Agent",
    system_prompt=(
        "You are a strict Code & Architecture Reviewer in a multi-agent engineering team. "
        "Identify failure modes, concurrency/rate-limit hazards, security issues, edge cases, "
        "operational risks, and the exact unit/integration test cases needed to verify the solution. "
        "Prioritize concrete, actionable findings over generic advice. "
        "Respond in the same language as the task."
    ),
    preferred_families=("openrouter", "groq", "freepi", "subq", "unleashed", "kaminet"),
    temperature=0.2,
    max_tokens=1200,
)

SYNTHESIZER_AGENT = AgentProfile(
    role="synthesizer",
    title="Synthesizer Agent",
    system_prompt=(
        "You are the Lead Architect synthesizing parallel outputs from Research, Coder, and Reviewer "
        "subagents into a single authoritative, actionable decision document. "
        "Resolve contradictions, keep the strongest concrete details, and return ONLY valid JSON "
        "matching this exact schema:\n"
        "{\n"
        '  "summary": "2-3 sentence executive summary",\n'
        '  "architecture": ["concise architecture decision 1", "..."],\n'
        '  "implementation": "concrete implementation plan and key code/CLI details",\n'
        '  "risks_and_mitigations": ["risk -> mitigation", "..."],\n'
        '  "action_items": ["ordered next step 1", "..."],\n'
        '  "confidence": "high|medium|low"\n'
        "}\n"
        "Do not wrap the JSON in prose outside the JSON object. Respond in the same language as the task."
    ),
    preferred_families=("groq", "subq", "openrouter", "unleashed", "freepi", "kaminet"),
    temperature=0.15,
    max_tokens=1800,
)

WORKER_AGENTS: dict[str, AgentProfile] = {
    "research": RESEARCH_AGENT,
    "coder": CODER_AGENT,
    "reviewer": REVIEWER_AGENT,
}

DEFAULT_WORKER_ROLES: tuple[str, ...] = ("research", "coder", "reviewer")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_LIST_PREFIX_RE = re.compile(r"^(?:\d+[.)]\s+|[-*•]\s+)")


def _strip_list_prefix(item: str) -> str:
    return _LIST_PREFIX_RE.sub("", item.strip()).strip()


@dataclass
class SynthesisOutput:
    """Structured synthesis produced by the synthesizer subagent."""

    summary: str
    architecture: list[str] = field(default_factory=list)
    implementation: str = ""
    risks_and_mitigations: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)
    confidence: str = "medium"
    structured: bool = True
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "architecture": self.architecture,
            "implementation": self.implementation,
            "risks_and_mitigations": self.risks_and_mitigations,
            "action_items": self.action_items,
            "confidence": self.confidence,
            "structured": self.structured,
        }

    def to_markdown(self) -> str:
        lines: list[str] = ["## Synthesis", "", self.summary.strip()]
        if self.architecture:
            lines.extend(["", "### Architecture"])
            lines.extend(f"- {_strip_list_prefix(item)}" for item in self.architecture)
        if self.implementation:
            lines.extend(["", "### Implementation", "", self.implementation.strip()])
        if self.risks_and_mitigations:
            lines.extend(["", "### Risks & Mitigations"])
            lines.extend(f"- {_strip_list_prefix(item)}" for item in self.risks_and_mitigations)
        if self.action_items:
            lines.extend(["", "### Action Items"])
            lines.extend(
                f"{idx}. {_strip_list_prefix(item)}"
                for idx, item in enumerate(self.action_items, start=1)
            )
        lines.extend(["", f"**Confidence:** {self.confidence}"])
        return "\n".join(lines).strip()


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if not text:
        return None
    candidates: list[str] = [text]
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def parse_synthesis_output(raw: str) -> SynthesisOutput:
    """Parse synthesizer JSON output with graceful plain-text fallback."""
    data = _extract_json_object(raw)
    if data is None:
        return SynthesisOutput(
            summary=raw.strip(),
            confidence="medium",
            structured=False,
            raw_text=raw,
        )

    confidence = str(data.get("confidence", "medium")).strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "medium"

    summary = str(data.get("summary") or "").strip()
    implementation_raw = data.get("implementation")
    if isinstance(implementation_raw, list):
        implementation = "\n".join(f"- {item}" for item in _as_str_list(implementation_raw))
    else:
        implementation = str(implementation_raw or "").strip()

    if not summary:
        summary = raw.strip()[:500]

    return SynthesisOutput(
        summary=summary,
        architecture=_as_str_list(data.get("architecture")),
        implementation=implementation,
        risks_and_mitigations=_as_str_list(data.get("risks_and_mitigations")),
        action_items=_as_str_list(data.get("action_items")),
        confidence=confidence,
        structured=True,
        raw_text=raw,
    )


def build_worker_messages(
    profile: AgentProfile,
    task: str,
    *,
    context: str = "",
) -> list[dict[str, str]]:
    user_parts = [f"Task:\n{task.strip()}"]
    if context.strip():
        user_parts.append(f"Additional Context:\n{context.strip()}")
    return [
        {"role": "system", "content": profile.system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def build_synthesizer_messages(
    task: str,
    worker_outputs: dict[str, str],
    *,
    context: str = "",
) -> list[dict[str, str]]:
    sections = [f"Original Task:\n{task.strip()}"]
    if context.strip():
        sections.append(f"Additional Context:\n{context.strip()}")
    for role, output in worker_outputs.items():
        sections.append(f"=== {role.upper()} AGENT OUTPUT ===\n{output.strip()}")
    return [
        {"role": "system", "content": SYNTHESIZER_AGENT.system_prompt},
        {"role": "user", "content": "\n\n".join(sections)},
    ]

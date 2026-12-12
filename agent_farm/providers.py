"""Provider pool with key rotation, concurrency caps, cooldowns, and fallback."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
import logging
import os
import re
import time
from typing import Any, Mapping, Sequence

import httpx

LOG = logging.getLogger(__name__)

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

DEFAULT_UNLEASHED_BASE_URL = "https://api.unleashedapi.com/v1"
DEFAULT_UNLEASHED_MODEL = "deepseek-v4.1-flash-abliterated"

DEFAULT_SUBQ_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_SUBQ_MODEL = "subq-savant-latest"
SUBQ_MIN_MAX_TOKENS = 2000

DEFAULT_SECOND_DEEPSEEK_BASE_URL = "https://uncensoredlabs.dev/v1"
DEFAULT_SECOND_DEEPSEEK_MODEL = "deepseek-v4.1-flash-abliterated-fast"

DEFAULT_FREEPI_BASE_URL = "https://api.freepi.ai/v1"
DEFAULT_FREEPI_MODEL = "deepseek-v4.1-flash"
FREEPI_EXTRA_REASONING_TOKENS = 512

DEFAULT_KAMINET_BASE_URL = "https://ai.kaminet.xyz/kaminet/v1"
DEFAULT_KAMINET_MODEL = "(R) gpt-4o-mini"

UNLEASHED_MAX_CONCURRENCY = 2

_FREEPI_FOOTER_RE = re.compile(
    r"\n*[\u2060-\u2064\u200b-\u200d\ufeff]*Using free-pi from another tool\?.*\Z",
    re.DOTALL | re.IGNORECASE,
)

RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524})
PERMANENT_ERROR_STATUS_CODES = frozenset({401, 402, 403})


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration for a single OpenAI-compatible provider/key slot."""

    name: str
    family: str
    base_url: str
    api_key: str = field(repr=False)
    model: str
    max_concurrency: int = 2
    min_max_tokens: int = 0
    extra_tokens: int = 0
    timeout_s: float = 35.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    strip_freepi_footer: bool = False
    fixed_temperature: float | None = None

    def endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def effective_max_tokens(self, requested: int) -> int:
        tokens = max(1, requested) + self.extra_tokens
        if self.min_max_tokens > 0:
            tokens = max(tokens, self.min_max_tokens)
        return tokens


@dataclass
class AttemptRecord:
    """Telemetry for a single provider attempt."""

    provider: str
    model: str
    ok: bool
    latency_ms: float
    status_code: int | None = None
    error: str | None = None


@dataclass
class CompletionResult:
    """Successful completion returned by ProviderPool."""

    provider: str
    family: str
    model: str
    content: str
    latency_ms: float
    attempts: list[AttemptRecord] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeResult:
    """Result of probing a single provider."""

    provider: str
    family: str
    model: str
    ok: bool
    latency_ms: float
    status_code: int | None = None
    reply_preview: str = ""
    error: str | None = None


class AllProvidersFailedError(RuntimeError):
    """Raised when every configured provider fails to complete a request."""

    def __init__(self, message: str, attempts: list[AttemptRecord]) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass
class _ProviderState:
    spec: ProviderSpec
    semaphore: asyncio.Semaphore
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    total_requests: int = 0
    total_successes: int = 0
    total_latency_ms: float = 0.0


def _split_keys(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def clean_provider_text(text: str, *, strip_freepi_footer: bool = False) -> str:
    cleaned = text
    if strip_freepi_footer:
        cleaned = _FREEPI_FOOTER_RE.sub("", cleaned)
    return cleaned.strip()


def load_providers_from_env(
    env: Mapping[str, str] | None = None,
    *,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    timeout_override: float | None = None,
) -> list[ProviderSpec]:
    """Build ProviderSpec list from owner API keys in environment variables."""
    source = os.environ if env is None else env
    include_set = {item.strip().lower() for item in include if item.strip()} if include else None
    exclude_set = {item.strip().lower() for item in exclude if item.strip()} if exclude else set()

    def _want(family: str, name: str) -> bool:
        fl, nl = family.lower(), name.lower()
        if fl in exclude_set or nl in exclude_set:
            return False
        if include_set is not None:
            return fl in include_set or nl in include_set
        return True

    specs: list[ProviderSpec] = []

    def _add_family(
        *,
        family: str,
        env_var: str,
        extra_keys_env_var: str | None = None,
        base_url: str,
        model: str,
        max_concurrency: int,
        min_max_tokens: int = 0,
        extra_tokens: int = 0,
        timeout_s: float = 35.0,
        extra_headers: dict[str, str] | None = None,
        strip_freepi_footer: bool = False,
        fixed_temperature: float | None = None,
    ) -> None:
        keys: list[str] = []
        primary = (source.get(env_var) or "").strip()
        if primary:
            keys.append(primary)
        if extra_keys_env_var:
            for extra in _split_keys(source.get(extra_keys_env_var)):
                if extra not in keys:
                    keys.append(extra)
        if not keys:
            return
        eff_timeout = timeout_override if timeout_override is not None else timeout_s
        for idx, key in enumerate(keys, start=1):
            name = family if len(keys) == 1 else f"{family}#{idx}"
            if not _want(family, name):
                continue
            specs.append(
                ProviderSpec(
                    name=name,
                    family=family,
                    base_url=base_url.rstrip("/"),
                    api_key=key,
                    model=model,
                    max_concurrency=max_concurrency,
                    min_max_tokens=min_max_tokens,
                    extra_tokens=extra_tokens,
                    timeout_s=eff_timeout,
                    extra_headers=dict(extra_headers or {}),
                    strip_freepi_footer=strip_freepi_footer,
                    fixed_temperature=fixed_temperature,
                )
            )

    _add_family(
        family="groq",
        env_var="GROQ_API_KEY",
        extra_keys_env_var="GROQ_API_KEYS",
        base_url=(source.get("GROQ_BASE_URL") or DEFAULT_GROQ_BASE_URL).strip(),
        model=(source.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip(),
        max_concurrency=2,
        min_max_tokens=512,
        timeout_s=35.0,
    )
    _add_family(
        family="openrouter",
        env_var="OPENROUTER_API_KEY",
        extra_keys_env_var="OPENROUTER_API_KEYS",
        base_url=(source.get("OPENROUTER_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL).strip(),
        model=(source.get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL).strip(),
        max_concurrency=4,
        min_max_tokens=512,
        timeout_s=40.0,
        extra_headers={
            "HTTP-Referer": "https://github.com/a26876230-sudo/tg-uncensored-bot",
            "X-Title": "tg-uncensored-bot agent_farm",
        },
    )
    _add_family(
        family="subq",
        env_var="SUBQ_API_KEY",
        extra_keys_env_var="SUBQ_API_KEYS",
        base_url=(source.get("SUBQ_BASE_URL") or DEFAULT_SUBQ_BASE_URL).strip(),
        model=(source.get("SUBQ_MODEL") or DEFAULT_SUBQ_MODEL).strip(),
        max_concurrency=4,
        min_max_tokens=SUBQ_MIN_MAX_TOKENS,
        timeout_s=45.0,
        fixed_temperature=1.0,
    )
    _add_family(
        family="unleashed",
        env_var="UNLEASHED_API_KEY",
        extra_keys_env_var="UNLEASHED_API_KEYS",
        base_url=(source.get("UNLEASHED_BASE_URL") or DEFAULT_UNLEASHED_BASE_URL).strip(),
        model=(source.get("UNLEASHED_MODEL") or DEFAULT_UNLEASHED_MODEL).strip(),
        max_concurrency=UNLEASHED_MAX_CONCURRENCY,
        timeout_s=35.0,
    )
    _add_family(
        family="freepi",
        env_var="FREEPI_TOKEN",
        extra_keys_env_var="FREEPI_TOKENS",
        base_url=(source.get("FREEPI_BASE_URL") or DEFAULT_FREEPI_BASE_URL).strip(),
        model=(source.get("FREEPI_MODEL") or DEFAULT_FREEPI_MODEL).strip(),
        max_concurrency=1,
        extra_tokens=FREEPI_EXTRA_REASONING_TOKENS,
        timeout_s=30.0,
        strip_freepi_footer=True,
    )
    _add_family(
        family="second_deepseek",
        env_var="SECOND_DEEPSEEK_KEY",
        extra_keys_env_var="SECOND_DEEPSEEK_KEYS",
        base_url=(source.get("SECOND_DEEPSEEK_BASE_URL") or DEFAULT_SECOND_DEEPSEEK_BASE_URL).strip(),
        model=(source.get("SECOND_DEEPSEEK_MODEL") or DEFAULT_SECOND_DEEPSEEK_MODEL).strip(),
        max_concurrency=2,
        timeout_s=30.0,
    )
    _add_family(
        family="kaminet",
        env_var="KAMINET_API_KEY",
        extra_keys_env_var="KAMINET_API_KEYS",
        base_url=(source.get("KAMINET_BASE_URL") or DEFAULT_KAMINET_BASE_URL).strip(),
        model=(
            source.get("KAMINET_CHAT_MODEL")
            or source.get("KAMINET_MODEL")
            or DEFAULT_KAMINET_MODEL
        ).strip(),
        max_concurrency=2,
        timeout_s=35.0,
        extra_headers={"User-Agent": "curl/8.7.1"},
    )

    return specs


class ProviderPool:
    """Async multi-provider router with round-robin rotation, concurrency caps, and fallback."""

    def __init__(
        self,
        specs: Sequence[ProviderSpec],
        *,
        http_client: httpx.AsyncClient | None = None,
        rate_limit_cooldown_s: float = 20.0,
        transient_cooldown_s: float = 10.0,
        permanent_cooldown_s: float = 600.0,
        clock: Any = time.monotonic,
    ) -> None:
        if not specs:
            raise ValueError("ProviderPool requires at least one ProviderSpec.")
        self._states: list[_ProviderState] = [
            _ProviderState(spec=spec, semaphore=asyncio.Semaphore(max(1, spec.max_concurrency)))
            for spec in specs
        ]
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(follow_redirects=True)
        self._rate_limit_cooldown_s = rate_limit_cooldown_s
        self._transient_cooldown_s = transient_cooldown_s
        self._permanent_cooldown_s = permanent_cooldown_s
        self._clock = clock
        self._rr_cursor = 0
        self._cursor_lock = asyncio.Lock()

    async def __aenter__(self) -> ProviderPool:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def providers(self) -> list[ProviderSpec]:
        return [state.spec for state in self._states]

    def stats(self) -> dict[str, dict[str, Any]]:
        now = self._clock()
        out: dict[str, dict[str, Any]] = {}
        for st in self._states:
            avg_ms = (st.total_latency_ms / st.total_successes) if st.total_successes else 0.0
            out[st.spec.name] = {
                "family": st.spec.family,
                "model": st.spec.model,
                "max_concurrency": st.spec.max_concurrency,
                "requests": st.total_requests,
                "successes": st.total_successes,
                "avg_latency_ms": round(avg_ms, 1),
                "cooling_down": now < st.cooldown_until,
                "consecutive_failures": st.consecutive_failures,
            }
        return out

    async def _ordered_candidates(
        self,
        preferred_families: Sequence[str] | None = None,
    ) -> list[_ProviderState]:
        async with self._cursor_lock:
            n = len(self._states)
            start = self._rr_cursor % n
            self._rr_cursor = (self._rr_cursor + 1) % n
            rotated = self._states[start:] + self._states[:start]

        now = self._clock()
        ready = [st for st in rotated if now >= st.cooldown_until]
        cooling = sorted(
            (st for st in rotated if now < st.cooldown_until),
            key=lambda st: st.cooldown_until,
        )

        if preferred_families:
            pref_order = {fam.lower(): idx for idx, fam in enumerate(preferred_families)}
            # Within ready providers, prefer unbusy preferred families first while preserving rotation.
            ready.sort(
                key=lambda st: (
                    pref_order.get(st.spec.family.lower(), len(pref_order)),
                    1 if st.semaphore.locked() else 0,
                )
            )
        else:
            # Prefer providers with free concurrency slots before ones currently saturated.
            ready.sort(key=lambda st: 1 if st.semaphore.locked() else 0)

        return ready + cooling

    def _record_failure(
        self,
        state: _ProviderState,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        now = self._clock()
        state.consecutive_failures += 1
        backoff_mult = min(4, 2 ** (state.consecutive_failures - 1))
        if status_code in PERMANENT_ERROR_STATUS_CODES:
            cooldown = self._permanent_cooldown_s
        elif status_code == 429:
            base = retry_after if retry_after is not None else self._rate_limit_cooldown_s
            cooldown = min(120.0, max(base, self._rate_limit_cooldown_s) * backoff_mult)
        else:
            cooldown = min(90.0, self._transient_cooldown_s * backoff_mult)
        state.cooldown_until = max(state.cooldown_until, now + cooldown)

    def _record_success(self, state: _ProviderState, latency_ms: float) -> None:
        state.consecutive_failures = 0
        state.cooldown_until = 0.0
        state.total_successes += 1
        state.total_latency_ms += latency_ms

    async def _call_single(
        self,
        state: _ProviderState,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        timeout_s: float | None = None,
        skip_if_cooling: bool = False,
    ) -> tuple[CompletionResult | None, AttemptRecord]:
        spec = state.spec
        eff_max_tokens = spec.effective_max_tokens(max_tokens)
        eff_timeout = timeout_s if timeout_s is not None else spec.timeout_s
        headers = {
            "Authorization": f"Bearer {spec.api_key}",
            "Content-Type": "application/json",
            **spec.extra_headers,
        }
        eff_temperature = (
            spec.fixed_temperature if spec.fixed_temperature is not None else temperature
        )
        payload = {
            "model": spec.model,
            "messages": messages,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temperature,
        }

        t0 = self._clock()
        try:
            async with state.semaphore:
                if skip_if_cooling and self._clock() < state.cooldown_until:
                    return None, AttemptRecord(
                        provider=spec.name,
                        model=spec.model,
                        ok=False,
                        latency_ms=0.0,
                        error="Skipped (provider cooling down)",
                    )
                state.total_requests += 1
                t0 = self._clock()
                async with asyncio.timeout(eff_timeout):
                    response = await self._client.post(
                        spec.endpoint(),
                        headers=headers,
                        json=payload,
                        timeout=eff_timeout,
                    )
        except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
            elapsed_ms = (self._clock() - t0) * 1000.0
            self._record_failure(state)
            err = f"Timeout ({type(exc).__name__})"
            LOG.warning("Provider %s timed out after %.0fms", spec.name, elapsed_ms)
            return None, AttemptRecord(
                provider=spec.name,
                model=spec.model,
                ok=False,
                latency_ms=round(elapsed_ms, 1),
                error=err,
            )
        except httpx.HTTPError as exc:
            elapsed_ms = (self._clock() - t0) * 1000.0
            self._record_failure(state)
            err = f"{type(exc).__name__}: {exc}"
            LOG.warning("Provider %s network error: %s", spec.name, err)
            return None, AttemptRecord(
                provider=spec.name,
                model=spec.model,
                ok=False,
                latency_ms=round(elapsed_ms, 1),
                error=err,
            )

        elapsed_ms = (self._clock() - t0) * 1000.0
        status = response.status_code

        if status >= 400:
            retry_after = _parse_retry_after(response.headers.get("retry-after"))
            self._record_failure(state, status_code=status, retry_after=retry_after)
            snippet = response.text[:200].replace("\n", " ").strip()
            err = f"HTTP {status}: {snippet}"
            LOG.warning("Provider %s failed: %s", spec.name, err)
            return None, AttemptRecord(
                provider=spec.name,
                model=spec.model,
                ok=False,
                latency_ms=round(elapsed_ms, 1),
                status_code=status,
                error=err,
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            msg = choice["message"]
            if not isinstance(msg, dict):
                raise ValueError("Missing or non-object message in completion choice")
            raw_content = msg.get("content")
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise ValueError("Empty content in completion response")
            content = clean_provider_text(
                raw_content,
                strip_freepi_footer=spec.strip_freepi_footer,
            )
            if not content:
                raise ValueError("Empty content after cleanup")
            actual_model = str(data.get("model") or spec.model)
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        except (AttributeError, ValueError, KeyError, IndexError, TypeError) as exc:
            self._record_failure(state)
            err = f"Invalid response payload: {exc}"
            LOG.warning("Provider %s returned invalid payload: %s", spec.name, err)
            return None, AttemptRecord(
                provider=spec.name,
                model=spec.model,
                ok=False,
                latency_ms=round(elapsed_ms, 1),
                status_code=status,
                error=err,
            )

        self._record_success(state, elapsed_ms)
        attempt = AttemptRecord(
            provider=spec.name,
            model=actual_model,
            ok=True,
            latency_ms=round(elapsed_ms, 1),
            status_code=status,
        )
        return (
            CompletionResult(
                provider=spec.name,
                family=spec.family,
                model=actual_model,
                content=content,
                latency_ms=round(elapsed_ms, 1),
                attempts=[attempt],
                usage=usage,
            ),
            attempt,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1200,
        temperature: float = 0.3,
        preferred_families: Sequence[str] | None = None,
        timeout_s: float | None = None,
    ) -> CompletionResult:
        """Complete a chat prompt, rotating providers and falling back on errors."""
        candidates = await self._ordered_candidates(preferred_families=preferred_families)
        attempts: list[AttemptRecord] = []
        skipped_cooling: list[_ProviderState] = []

        for idx, state in enumerate(candidates):
            has_healthy_fallback = any(
                self._clock() >= other.cooldown_until for other in candidates[idx + 1 :]
            )
            result, attempt = await self._call_single(
                state,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                skip_if_cooling=has_healthy_fallback,
            )
            attempts.append(attempt)
            if result is not None:
                result.attempts = attempts
                return result
            if attempt.error == "Skipped (provider cooling down)":
                skipped_cooling.append(state)

        for state in sorted(skipped_cooling, key=lambda st: st.cooldown_until):
            result, attempt = await self._call_single(
                state,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                skip_if_cooling=False,
            )
            attempts.append(attempt)
            if result is not None:
                result.attempts = attempts
                return result

        summary = "; ".join(
            f"{a.provider}={a.error or a.status_code}" for a in attempts
        )
        raise AllProvidersFailedError(
            f"All {len(attempts)} providers failed: {summary}",
            attempts=attempts,
        )

    async def probe_all(self, *, timeout_s: float = 20.0) -> list[ProbeResult]:
        """Probe every configured provider in parallel and return health + latency."""
        probe_messages = [{"role": "user", "content": "Reply with one word: pong"}]

        async def _probe_one(state: _ProviderState) -> ProbeResult:
            result, attempt = await self._call_single(
                state,
                probe_messages,
                max_tokens=64,
                temperature=0.0,
                timeout_s=min(timeout_s, state.spec.timeout_s),
            )
            if result is not None:
                return ProbeResult(
                    provider=state.spec.name,
                    family=state.spec.family,
                    model=result.model,
                    ok=True,
                    latency_ms=result.latency_ms,
                    status_code=attempt.status_code,
                    reply_preview=result.content[:80],
                )
            return ProbeResult(
                provider=state.spec.name,
                family=state.spec.family,
                model=state.spec.model,
                ok=False,
                latency_ms=attempt.latency_ms,
                status_code=attempt.status_code,
                error=attempt.error,
            )

        return list(await asyncio.gather(*(_probe_one(st) for st in self._states)))

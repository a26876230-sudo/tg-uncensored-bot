"""Unit tests for the multi-agent CLI orchestrator (agent_farm)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from agent_farm.agents import parse_synthesis_output
from agent_farm.cli import main as cli_main
from agent_farm.orchestrator import MultiAgentOrchestrator
from agent_farm.providers import (
    SUBQ_MIN_MAX_TOKENS,
    UNLEASHED_MAX_CONCURRENCY,
    AllProvidersFailedError,
    ProviderPool,
    ProviderSpec,
    clean_provider_text,
    load_providers_from_env,
)


def _ok_response(content: str, model: str = "test-model") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 12},
        },
    )


def test_load_providers_from_env_all_keys_and_constraints():
    env = {
        "GROQ_API_KEY": "gsk_a",
        "GROQ_API_KEYS": "gsk_b, gsk_a",
        "OPENROUTER_API_KEY": "sk-or-1",
        "UNLEASHED_API_KEY": "ulk_1",
        "SUBQ_API_KEY": "sk-subq-1",
        "SECOND_DEEPSEEK_KEY": "ul_second",
        "FREEPI_TOKEN": "jwt_freepi",
        "KAMINET_API_KEY": "km_1",
        "KAMINET_BASE_URL": "https://ai.kaminet.xyz/kaminet/v1/",
    }
    specs = load_providers_from_env(env)
    by_name = {s.name: s for s in specs}

    assert set(by_name) == {
        "groq#1",
        "groq#2",
        "openrouter",
        "unleashed",
        "subq",
        "second_deepseek",
        "freepi",
        "kaminet",
    }
    assert by_name["unleashed"].max_concurrency == UNLEASHED_MAX_CONCURRENCY == 2
    assert by_name["subq"].min_max_tokens >= 2000
    assert by_name["subq"].effective_max_tokens(256) == SUBQ_MIN_MAX_TOKENS
    assert by_name["subq"].effective_max_tokens(3000) == 3000
    assert by_name["freepi"].strip_freepi_footer is True
    assert by_name["freepi"].effective_max_tokens(400) == 912
    assert by_name["kaminet"].base_url == "https://ai.kaminet.xyz/kaminet/v1"


def test_load_providers_include_exclude_and_timeout():
    env = {
        "GROQ_API_KEY": "gsk_1",
        "OPENROUTER_API_KEY": "sk-or-1",
        "SUBQ_API_KEY": "sk-subq-1",
    }
    specs = load_providers_from_env(env, include=["groq", "subq"], exclude=["groq"], timeout_override=12.5)
    assert [s.name for s in specs] == ["subq"]
    assert specs[0].timeout_s == 12.5


def test_clean_provider_text_strips_freepi_footer():
    raw = "pong\n\n\u2063\u2060Using free-pi from another tool? Get your own API key at https://freepi.ai"
    assert clean_provider_text(raw, strip_freepi_footer=True) == "pong"
    assert "Using free-pi" in clean_provider_text(raw, strip_freepi_footer=False)


def test_unleashed_concurrency_cap_enforced():
    in_flight = 0
    peak_in_flight = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        return _ok_response("ok", model="deepseek-v4.1-flash-abliterated")

    spec = ProviderSpec(
        name="unleashed",
        family="unleashed",
        base_url="https://api.unleashedapi.com/v1",
        api_key="ulk_test",
        model="deepseek-v4.1-flash-abliterated",
        max_concurrency=2,
    )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool([spec], http_client=client)
            results = await asyncio.gather(
                *(
                    pool.complete([{"role": "user", "content": f"req {i}"}])
                    for i in range(6)
                )
            )
            assert len(results) == 6
            assert all(r.content == "ok" for r in results)

    asyncio.run(run())
    assert peak_in_flight == 2


def test_subq_min_max_tokens_and_temperature_enforced_in_payload():
    seen_payloads: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return _ok_response("subq-ok", model="subq-savant-latest")

    spec = ProviderSpec(
        name="subq",
        family="subq",
        base_url="https://api.subq.ai/v1",
        api_key="sk-subq",
        model="subq-savant-latest",
        max_concurrency=4,
        min_max_tokens=2000,
        fixed_temperature=1.0,
    )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool([spec], http_client=client)
            res = await pool.complete([{"role": "user", "content": "hi"}], max_tokens=128, temperature=0.2)
            assert res.content == "subq-ok"

    asyncio.run(run())
    assert seen_payloads[0]["max_tokens"] == 2000
    assert seen_payloads[0]["temperature"] == 1.0


def test_provider_rotation_and_fallback_on_429_5xx_402_timeout():
    call_log: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        call_log.append(host)
        if host == "p1.test":
            return httpx.Response(429, headers={"Retry-After": "30"}, text="rate limited")
        if host == "p2.test":
            return httpx.Response(503, text="upstream unavailable")
        if host == "p3.test":
            raise httpx.ReadTimeout("timed out")
        if host == "p4.test":
            return httpx.Response(402, text="insufficient credit")
        return _ok_response("winner", model="m5")

    specs = [
        ProviderSpec(name="p1", family="p1", base_url="https://p1.test/v1", api_key="k1", model="m1"),
        ProviderSpec(name="p2", family="p2", base_url="https://p2.test/v1", api_key="k2", model="m2"),
        ProviderSpec(name="p3", family="p3", base_url="https://p3.test/v1", api_key="k3", model="m3"),
        ProviderSpec(name="p4", family="p4", base_url="https://p4.test/v1", api_key="k4", model="m4"),
        ProviderSpec(name="p5", family="p5", base_url="https://p5.test/v1", api_key="k5", model="m5"),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            res = await pool.complete([{"role": "user", "content": "hello"}])
            assert res.provider == "p5"
            assert res.content == "winner"
            assert len(res.attempts) == 5
            assert res.attempts[0].status_code == 429
            assert res.attempts[1].status_code == 503
            assert "Timeout" in (res.attempts[2].error or "")
            assert res.attempts[3].status_code == 402
            assert res.attempts[4].ok is True

            # Next call should go straight to healthy p5 because p1..p4 are cooling down.
            call_log.clear()
            res2 = await pool.complete([{"role": "user", "content": "second"}])
            assert res2.provider == "p5"
            assert call_log == ["p5.test"]

    asyncio.run(run())


def test_round_robin_rotates_across_healthy_providers():
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return _ok_response(f"from-{request.url.host}")

    specs = [
        ProviderSpec(name="a", family="a", base_url="https://a.test/v1", api_key="ka", model="ma"),
        ProviderSpec(name="b", family="b", base_url="https://b.test/v1", api_key="kb", model="mb"),
        ProviderSpec(name="c", family="c", base_url="https://c.test/v1", api_key="kc", model="mc"),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            for _ in range(3):
                await pool.complete([{"role": "user", "content": "ping"}])

    asyncio.run(run())
    assert seen == ["a.test", "b.test", "c.test"]


def test_queued_worker_skips_provider_after_in_flight_429():
    hits: dict[str, int] = {"p1.test": 0, "p2.test": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        hits[host] += 1
        if host == "p1.test":
            await asyncio.sleep(0.03)
            return httpx.Response(429, headers={"Retry-After": "30"}, text="rate limited")
        return _ok_response("from-p2", model="m2")

    specs = [
        ProviderSpec(
            name="p1",
            family="p1",
            base_url="https://p1.test/v1",
            api_key="k1",
            model="m1",
            max_concurrency=1,
        ),
        ProviderSpec(
            name="p2",
            family="p2",
            base_url="https://p2.test/v1",
            api_key="k2",
            model="m2",
            max_concurrency=2,
        ),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            r1, r2 = await asyncio.gather(
                pool.complete([{"role": "user", "content": "one"}], preferred_families=["p1", "p2"]),
                pool.complete([{"role": "user", "content": "two"}], preferred_families=["p1", "p2"]),
            )
            assert r1.provider == "p2"
            assert r2.provider == "p2"

    asyncio.run(run())
    assert hits["p1.test"] == 1
    assert hits["p2.test"] == 2


def test_skipped_cooling_provider_revisited_if_fallbacks_fail():
    p1_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal p1_calls
        if request.url.host == "p1.test":
            p1_calls += 1
            if p1_calls == 1:
                await asyncio.sleep(0.02)
                return httpx.Response(429, headers={"Retry-After": "0.01"}, text="brief 429")
            return _ok_response("p1-recovered", model="m1")
        await asyncio.sleep(0.05)
        return httpx.Response(503, text="p2 down")

    specs = [
        ProviderSpec(
            name="p1",
            family="p1",
            base_url="https://p1.test/v1",
            api_key="k1",
            model="m1",
            max_concurrency=1,
        ),
        ProviderSpec(
            name="p2",
            family="p2",
            base_url="https://p2.test/v1",
            api_key="k2",
            model="m2",
            max_concurrency=2,
        ),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client, rate_limit_cooldown_s=0.01)
            r1, r2 = await asyncio.gather(
                pool.complete([{"role": "user", "content": "one"}], preferred_families=["p1", "p2"]),
                pool.complete([{"role": "user", "content": "two"}], preferred_families=["p1", "p2"]),
                return_exceptions=True,
            )
            # Worker 2 skipped cooling p1, hit 503 on p2, then revisited recovered p1 and succeeded.
            assert not isinstance(r2, Exception)
            assert r2.provider == "p1"
            assert r2.content == "p1-recovered"

    asyncio.run(run())


def test_wall_clock_timeout_enforced_and_falls_back():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "slow.test":
            await asyncio.sleep(0.5)
            return _ok_response("too-late")
        return _ok_response("fast-fallback", model="fast-model")

    specs = [
        ProviderSpec(
            name="slow",
            family="slow",
            base_url="https://slow.test/v1",
            api_key="k1",
            model="m1",
            timeout_s=0.05,
        ),
        ProviderSpec(
            name="fast",
            family="fast",
            base_url="https://fast.test/v1",
            api_key="k2",
            model="m2",
            timeout_s=5.0,
        ),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            res = await pool.complete([{"role": "user", "content": "hi"}])
            assert res.provider == "fast"
            assert res.content == "fast-fallback"
            assert "Timeout" in (res.attempts[0].error or "")

    asyncio.run(run())


def test_malformed_null_message_falls_back_to_next_provider():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bad.test":
            return httpx.Response(200, json={"choices": [{"index": 0, "message": None}]})
        return _ok_response("recovered", model="good-model")

    specs = [
        ProviderSpec(name="bad", family="bad", base_url="https://bad.test/v1", api_key="k1", model="m1"),
        ProviderSpec(name="good", family="good", base_url="https://good.test/v1", api_key="k2", model="m2"),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            res = await pool.complete([{"role": "user", "content": "hi"}])
            assert res.provider == "good"
            assert res.content == "recovered"
            assert len(res.attempts) == 2
            assert res.attempts[0].ok is False

    asyncio.run(run())


def test_all_providers_failed_raises_with_attempts():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    specs = [
        ProviderSpec(name="a", family="a", base_url="https://a.test/v1", api_key="ka", model="ma"),
        ProviderSpec(name="b", family="b", base_url="https://b.test/v1", api_key="kb", model="mb"),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            with pytest.raises(AllProvidersFailedError) as exc_info:
                await pool.complete([{"role": "user", "content": "ping"}])
            assert len(exc_info.value.attempts) == 2

    asyncio.run(run())


def test_parse_synthesis_output_variants():
    fenced = (
        "Here is the result:\n```json\n"
        '{"summary":"Solid plan","architecture":["Use async pool"],'
        '"implementation":"Create agent_farm","risks_and_mitigations":["429 -> cooldown"],'
        '"action_items":["Write tests"],"confidence":"high"}\n```'
    )
    parsed = parse_synthesis_output(fenced)
    assert parsed.structured is True
    assert parsed.summary == "Solid plan"
    assert parsed.architecture == ["Use async pool"]
    assert parsed.confidence == "high"
    assert "### Architecture" in parsed.to_markdown()

    plain = parse_synthesis_output("Just a plain text fallback summary.")
    assert plain.structured is False
    assert plain.summary == "Just a plain text fallback summary."


def test_orchestrator_runs_workers_in_parallel_and_synthesizes():
    active_workers = 0
    peak_workers = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active_workers, peak_workers
        body = json.loads(request.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        if "Lead Architect synthesizing" in sys_prompt:
            synth_json = json.dumps(
                {
                    "summary": "Unified multi-agent design ready.",
                    "architecture": ["Async httpx ProviderPool", "Parallel gather + synthesis"],
                    "implementation": "Implement providers.py, agents.py, orchestrator.py, cli.py",
                    "risks_and_mitigations": ["Rate limits -> per-provider semaphores and cooldowns"],
                    "action_items": ["Run pytest", "Run live probe"],
                    "confidence": "high",
                }
            )
            return _ok_response(synth_json, model="synth-model")

        active_workers += 1
        peak_workers = max(peak_workers, active_workers)
        await asyncio.sleep(0.04)
        active_workers -= 1
        return _ok_response(f"Output from {request.url.host}", model=body["model"])

    specs = [
        ProviderSpec(name="groq", family="groq", base_url="https://groq.test/v1", api_key="k1", model="m-groq"),
        ProviderSpec(name="subq", family="subq", base_url="https://subq.test/v1", api_key="k2", model="m-subq", min_max_tokens=2000),
        ProviderSpec(name="openrouter", family="openrouter", base_url="https://or.test/v1", api_key="k3", model="m-or"),
    ]

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool(specs, http_client=client)
            orch = MultiAgentOrchestrator(pool)
            result = await orch.run("Design a rate-limited queue")
            assert len(result.workers) == 3
            assert all(w.ok for w in result.workers)
            assert result.synthesizer.ok is True
            assert result.synthesis.structured is True
            assert result.synthesis.summary == "Unified multi-agent design ready."
            md = result.to_markdown()
            assert "## Synthesis" in md
            assert "## Subagent Telemetry" in md
            as_dict = result.to_dict()
            assert len(as_dict["workers"]) == 3

    asyncio.run(run())
    assert peak_workers >= 2


def test_orchestrator_honors_explicit_max_tokens_for_synthesizer():
    seen_max_tokens: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_max_tokens.append(body["max_tokens"])
        if "Lead Architect synthesizing" in body["messages"][0]["content"]:
            return _ok_response(json.dumps({"summary": "Synthesized", "confidence": "high"}))
        return _ok_response("worker output")

    spec = ProviderSpec(
        name="unleashed",
        family="unleashed",
        base_url="https://unleashed.test/v1",
        api_key="ulk_1",
        model="deepseek-v4.1-flash-abliterated",
        max_concurrency=2,
    )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            pool = ProviderPool([spec], http_client=client)
            orch = MultiAgentOrchestrator(pool)
            res = await orch.run("Short task", roles=["research"], max_tokens=600)
            assert res.synthesizer.ok is True

    asyncio.run(run())
    assert seen_max_tokens == [600, 600]


def test_cli_missing_keys_returns_exit_code_2(capsys):
    with patch.dict("os.environ", {}, clear=True):
        code = cli_main(["--no-dotenv", "--probe"])
    assert code == 2
    assert "no API keys found" in capsys.readouterr().err


def test_cli_probe_and_run_write_output_file(tmp_path: Path, capsys):
    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "Lead Architect synthesizing" in body["messages"][0]["content"]:
            return _ok_response(json.dumps({"summary": "Done", "confidence": "high"}))
        return _ok_response("pong")

    spec = ProviderSpec(name="groq", family="groq", base_url="https://groq.test/v1", api_key="k1", model="m1")
    out_file = tmp_path / "result.json"

    def _make_pool(specs, **kwargs):
        return ProviderPool(specs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    with (
        patch("agent_farm.cli.load_providers_from_env", return_value=[spec]),
        patch("agent_farm.cli.ProviderPool", side_effect=_make_pool),
    ):
        probe_code = cli_main(["--no-dotenv", "--probe", "--json"])
        assert probe_code == 0
        probe_data = json.loads(capsys.readouterr().out)
        assert probe_data[0]["ok"] is True

        run_code = cli_main(["--no-dotenv", "--roles", "research,coder", "--json", "-o", str(out_file), "Test task"])
        assert run_code == 0
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["synthesis"]["summary"] == "Done"
        assert len(saved["workers"]) == 2

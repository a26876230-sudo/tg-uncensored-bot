import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import re

import httpx
import pytest

from nori_images import (
    DEFAULT_FAL_EDIT_MODEL,
    DEFAULT_FAL_IMAGE_MODEL,
    ImageError,
    ImageGenerator,
    ImageSafetyError,
    check_generated_image_safe,
    parse_image_intent,
    resolve_style,
)


FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
FAKE_JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
NAME_PATTERN = re.compile(r"(?<!\w)нори(?!\w)")


@pytest.mark.parametrize(("text", "expected_key"), [
    ("lego", "lego"),
    ("ЛЕГО", "lego"),
    ("gta", "gta"),
    ("ГТА 6", "gta"),
    ("Vice City", "gta"),
    ("halloween", "halloween"),
    ("Хэллоуин", "halloween"),
    ("аниме", "anime"),
    ("киберпанк", "cyberpunk"),
    ("пиксар", "pixar"),
    ("масло", "oil"),
    ("скетч", "sketch"),
])
def test_resolve_style_matches_mira_presets(text, expected_key):
    preset, prompt = resolve_style(text)
    assert preset is not None
    assert preset.key == expected_key
    assert len(prompt) > 20


def test_resolve_style_supports_preset_with_extra_details_and_custom_style():
    preset, prompt = resolve_style("хэллоуин в шляпе ведьмы")
    assert preset is not None and preset.key == "halloween"
    assert "в шляпе ведьмы" in prompt

    custom_preset, custom_prompt = resolve_style("средневековый рыцарь")
    assert custom_preset is None
    assert custom_prompt == "средневековый рыцарь"


@pytest.mark.parametrize(("query", "has_photo", "expected_kind", "expected_prompt"), [
    ("нарисуй картинку с рыжим котом", False, "generate", "рыжим котом"),
    ("нарисуй картинку с текстом С Новым годом", False, "generate", "текстом С Новым годом"),
    ("сгенерируй картинку с набором дорожных знаков", False, "generate", "набором дорожных знаков"),
    ("Нори, сгенерируй изображение заката над морем", False, "generate", "заката над морем"),
    ("@chat_bot создай арт киберпанк-города", False, "generate", "киберпанк-города"),
    ("лего", True, "restyle", "лего"),
    ("Нори, переделай в стиле гта", True, "restyle", "гта"),
    ("преврати меня в ведьму", True, "restyle", "ведьму"),
    ("сделай в стиле хэллоуин", True, "restyle", "хэллоуин"),
])
def test_parse_image_intent_matches_expected_requests(query, has_photo, expected_kind, expected_prompt):
    req = parse_image_intent(query, has_photo=has_photo, name_pattern=NAME_PATTERN, username="chat_bot")
    assert req is not None
    assert req.kind == expected_kind
    assert req.prompt == expected_prompt


@pytest.mark.parametrize(("query", "has_photo"), [
    ("нарисуй котика", False),
    ("сделай арт голой девушки из точек и скобок", False),
    ("сделай арт с помощью точек и скобок", False),
    ("сделай арт из символа # в форме сердца", False),
    ("нарисуй картинку на python matplotlib", False),
    ("что на фото?", True),
    ("переведи текст с картинки", True),
    ("привет, как дела?", False),
])
def test_parse_image_intent_ignores_non_image_requests(query, has_photo):
    assert parse_image_intent(query, has_photo=has_photo, name_pattern=NAME_PATTERN, username="chat_bot") is None


def test_fal_generate_and_safety_flag():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.headers.get("Authorization")))
        if request.url.host == "fal.run":
            body = json.loads(request.content)
            assert body["prompt"] == "cute cat"
            nsfw = body.get("enable_safety_checker") and "unsafe" in body["prompt"]
            return httpx.Response(200, json={
                "images": [{"url": "https://v3.fal.media/files/out.png"}],
                "has_nsfw_concepts": [nsfw],
            })
        if request.url.host == "v3.fal.media":
            return httpx.Response(200, content=FAKE_PNG)
        pytest.fail(f"unexpected request: {request.url}")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http, fal_key="fal-secret")
            img = await gen.generate("cute cat", safe_mode=True)
            assert img.data == FAKE_PNG
            assert img.filename == "nori.png"
            assert img.provider == "fal.ai"

    asyncio.run(run())
    assert calls[0] == ("POST", f"https://fal.run/{DEFAULT_FAL_IMAGE_MODEL}", "Key fal-secret")


def test_fal_generate_blocks_nsfw_only_in_safe_mode():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fal.run":
            return httpx.Response(200, json={
                "images": [{"url": "https://v3.fal.media/files/out.jpg"}],
                "has_nsfw_concepts": [True],
            })
        return httpx.Response(200, content=FAKE_JPG)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http, fal_key="fal-secret")
            with pytest.raises(ImageSafetyError):
                await gen.generate("spicy art", safe_mode=True)
            img = await gen.generate("spicy art", safe_mode=False)
            assert img.data == FAKE_JPG

    asyncio.run(run())


def test_fal_restyle_sends_base64_photo_and_tolerance():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fal.run":
            assert request.url.path == f"/{DEFAULT_FAL_EDIT_MODEL}"
            captured["body"] = json.loads(request.content)
            encoded = base64.b64encode(FAKE_PNG).decode("ascii")
            return httpx.Response(200, json={"images": [{"url": f"data:image/png;base64,{encoded}"}]})
        pytest.fail(f"unexpected request: {request.url}")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http, fal_key="fal-secret")
            img = await gen.restyle(FAKE_JPG, "lego", safe_mode=True, groq=None, vision_model="vision")
            assert img.data == FAKE_PNG
            assert not img.used_vision_fallback

    asyncio.run(run())
    assert captured["body"]["safety_tolerance"] == "2"
    assert captured["body"]["image_url"].startswith("data:image/jpeg;base64,")
    assert "LEGO minifigure" in captured["body"]["prompt"]


def test_fal_paid_rate_limit_blocks_non_privileged_and_exempts_privileged():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        encoded = base64.b64encode(FAKE_PNG).decode("ascii")
        return httpx.Response(200, json={"images": [{"url": f"data:image/png;base64,{encoded}"}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http, fal_key="fal-secret", paid_limit_per_hour=2)
            await gen.generate("cat 1", safe_mode=True, user_id=101, privileged=False)
            await gen.generate("cat 2", safe_mode=True, user_id=101, privileged=False)
            with pytest.raises(ImageError, match="Лимит"):
                await gen.generate("cat 3", safe_mode=True, user_id=101, privileged=False)
            # Other user still has quota, and privileged user bypasses limit
            await gen.generate("dog 1", safe_mode=True, user_id=202, privileged=False)
            for i in range(3):
                await gen.generate(f"priv {i}", safe_mode=False, user_id=789, privileged=True)
            # Anonymous admins in different groups have independent chat-scoped quotas
            await gen.generate("anon a1", safe_mode=True, user_id=None, chat_id=-1001, privileged=False)
            await gen.generate("anon a2", safe_mode=True, user_id=None, chat_id=-1001, privileged=False)
            with pytest.raises(ImageError, match="Лимит"):
                await gen.generate("anon a3", safe_mode=True, user_id=None, chat_id=-1001, privileged=False)
            await gen.generate("anon b1", safe_mode=True, user_id=None, chat_id=-1002, privileged=False)

    asyncio.run(run())
    assert calls == 9


def test_pollinations_fallback_generate_and_vision_restyle():
    requested_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=FAKE_JPG)

    create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="young man with glasses and red hoodie"))],
    ))
    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http)
            img = await gen.generate("red cat", safe_mode=True)
            assert img.data == FAKE_JPG
            assert img.provider == "pollinations"

            restyled = await gen.restyle(FAKE_JPG, "gta", safe_mode=False, groq=groq, vision_model="vision")
            assert restyled.data == FAKE_JPG
            assert restyled.used_vision_fallback

    asyncio.run(run())
    assert "safe=true" in requested_urls[0]
    assert "safe=false" in requested_urls[1]
    assert "young%20man%20with%20glasses" in requested_urls[1]


def test_pollinations_restyle_preserves_subject_with_long_style_prompt():
    requested_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=FAKE_JPG)

    create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="woman with curly dark hair and green scarf"))],
    ))
    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http)
            long_style = "cinematic neon rain reflections " * 30
            await gen.restyle(FAKE_JPG, long_style, safe_mode=False, groq=groq, vision_model="vision")

    asyncio.run(run())
    assert "woman%20with%20curly%20dark%20hair%20and%20green%20scarf" in requested_urls[0]


def test_pollinations_restyle_keeps_full_subject_when_style_is_short():
    requested_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=FAKE_JPG)

    long_subject = ("detailed portrait description " * 12) + "TAIL_MARKER"
    create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=long_subject))],
    ))
    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http)
            await gen.restyle(FAKE_JPG, "watercolor", safe_mode=False, groq=groq, vision_model="vision")

    asyncio.run(run())
    assert "TAIL_MARKER" in requested_urls[0]


def test_pollinations_rejects_non_image_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>error</html>")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http)
            with pytest.raises(ImageError):
                await gen.generate("cat", safe_mode=True)

    asyncio.run(run())


def test_pollinations_rate_limit_returns_clear_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"code": "FREE_LIMIT"}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            gen = ImageGenerator(http)
            with pytest.raises(ImageError, match="Лимит"):
                await gen.generate("cat", safe_mode=True)

    asyncio.run(run())


@pytest.mark.parametrize(("content", "expected"), [
    ("0", True),
    ("2", False),
    ("maybe", None),
    ("", None),
])
def test_check_generated_image_safe_is_strict_and_fail_closed(content, expected):
    create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    ))
    groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert asyncio.run(check_generated_image_safe(groq, FAKE_JPG, "vision")) is expected
    assert asyncio.run(check_generated_image_safe(None, FAKE_JPG, "vision")) is None

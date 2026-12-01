import asyncio
import json

import httpx
import pytest
from telegram import Update
from telegram.ext import Application, TypeHandler
from telegram.request import HTTPXRequest

import bot
import bridge
import webhooks


def make_applications(monkeypatch, calls):
    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        calls.append(url.rsplit("/", 1)[-1])
        assert calls[-1] == "getMe"
        result = {"id": 123, "is_bot": True, "first_name": "Test"}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", fake_telegram)
    for key, value in {
        "CHAT_BOT_TOKEN": "123:test-nori",
        "TELEGRAM_BOT_TOKEN": "124:test-bridge",
        "UNLEASHED_API_KEY": "test-key",
        "GROQ_API_KEY": "test-key",
        "TELEGRAM_OWNER_ID": "111",
        "DEVIN_WEBHOOK_URL": "https://example.invalid",
        "DEVIN_WEBHOOK_SECRET": "test-devin",
        "NORI_TELEGRAM_WEBHOOK_SECRET": "test-nori",
        "BRIDGE_TELEGRAM_WEBHOOK_SECRET": "test-bridge",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(webhooks, "load_dotenv", lambda **kwargs: None)
    processed = []

    def build(config):
        async def process(update, context):
            processed.append((config.token, update.update_id))

        async def shutdown(application):
            calls.append("shutdown")

        application = Application.builder().token(config.token).post_shutdown(shutdown).build()
        application.add_handler(TypeHandler(Update, process))
        return application

    monkeypatch.setattr(bot, "build_application", build)
    monkeypatch.setattr(bridge, "build_application", build)
    return webhooks.create_application(), processed


def test_webhooks_authenticate_and_route_with_no_polling(monkeypatch):
    api_calls = []
    app, processed = make_applications(monkeypatch, api_calls)
    header = "X-Telegram-Bot-Api-Secret-Token"

    async def run():
        events = asyncio.Queue()
        results = asyncio.Queue()
        task = asyncio.create_task(app({"type": "lifespan"}, events.get, results.put))
        await events.put({"type": "lifespan.startup"})
        assert await asyncio.wait_for(results.get(), timeout=3) == {"type": "lifespan.startup.complete"}
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                assert (await http.get("/healthz")).status_code == 200
                assert (await http.get("/telegram/nori")).status_code == 405
                assert (await http.post("/telegram/unknown")).status_code == 404
                assert (await http.post("/telegram/bridge", json={"update_id": 1})).status_code == 403
                assert (await http.post("/telegram/bridge", headers={header: "test-nori"})).status_code == 403
                assert (await http.post("/telegram/bridge", headers={header: "test-bridge"}, content=b"{")).status_code == 400
                for route, secret, update_id in (("nori", "test-nori", 7), ("bridge", "test-bridge", 9)):
                    response = await http.post(
                        f"/telegram/{route}", headers={header: secret}, json={"update_id": update_id},
                    )
                    assert response.status_code == 200
        finally:
            await events.put({"type": "lifespan.shutdown"})
            await asyncio.wait_for(task, timeout=3)
            assert results.get_nowait() == {"type": "lifespan.shutdown.complete"}

    asyncio.run(run())
    assert sorted(processed) == [("123:test-nori", 7), ("124:test-bridge", 9)]
    assert api_calls == ["getMe", "getMe", "shutdown", "shutdown"]


def test_webhooks_reject_large_requests_and_retry_when_queue_is_full(monkeypatch):
    app, _ = make_applications(monkeypatch, [])
    monkeypatch.setattr(webhooks, "MAX_QUEUED_UPDATES", 1)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            path = "/telegram/nori"
            headers = {"X-Telegram-Bot-Api-Secret-Token": "test-nori"}
            oversized = b"x" * (webhooks.MAX_BODY_BYTES + 1)
            assert (await http.post(path, headers=headers, content=oversized)).status_code == 413
            assert (await http.post(path, headers=headers, json={"update_id": 2})).status_code == 200
            assert (await http.post(path, headers=headers, json={"update_id": 3})).status_code == 503

    asyncio.run(run())


@pytest.mark.parametrize("secret", ["", "not valid", "test-nori"])
def test_webhook_requires_valid_distinct_secrets(monkeypatch, secret):
    make_applications(monkeypatch, [])
    monkeypatch.setenv("BRIDGE_TELEGRAM_WEBHOOK_SECRET", secret)
    with pytest.raises(ValueError, match="BRIDGE_TELEGRAM_WEBHOOK_SECRET|distinct"):
        webhooks.create_application()


def make_guest_site(monkeypatch, sent):
    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        assert endpoint in ("sendMessage", "sendDocument")
        params = dict(request_data.parameters)
        files = request_data.multipart_data or {}
        sent.append((endpoint, params.pop("chat_id"), params, {key: value[:2] for key, value in files.items()}))
        result = {"message_id": 1, "date": 1, "chat": {"id": 1, "type": "private"}}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    for key, value in {
        "TELEGRAM_GUEST_IDS": "444,555,666",
        "DEVIN_GUEST_WEBHOOK_URL_444": "https://guest-444.invalid",
        "DEVIN_GUEST_WEBHOOK_SECRET_444": "secret-444",
        "DEVIN_GUEST_WEBHOOK_URL_555": "https://guest-555.invalid",
        "DEVIN_GUEST_WEBHOOK_SECRET_555": "secret-555",
    }.items():
        monkeypatch.setenv(key, value)
    app, _ = make_applications(monkeypatch, [])
    monkeypatch.setattr(HTTPXRequest, "do_request", fake_telegram)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def test_guest_secret_cannot_double_as_telegram_secret(monkeypatch):
    make_guest_site(monkeypatch, [])
    monkeypatch.setenv("BRIDGE_TELEGRAM_WEBHOOK_SECRET", "secret-444")
    with pytest.raises(ValueError, match="Guest secrets"):
        webhooks.create_application()


def test_guest_reply_reaches_only_that_guests_chat(monkeypatch):
    sent = []

    async def run():
        async with make_guest_site(monkeypatch, sent) as http:
            headers = {"X-Webhook-Secret": "secret-444"}
            # Чат из тела запроса игнорируется: адресат задаётся только путём и секретом.
            reply = {"text": "Готово", "chat_id": 111}
            assert (await http.post("/guest/444/reply", headers=headers, json=reply)).status_code == 200
            response = await http.post(
                "/guest/444/file", headers=headers, content=b"%PDF",
                params={"name": "../report.pdf", "caption": "Отчёт"},
            )
            assert response.status_code == 200

    asyncio.run(run())
    assert sent == [
        ("sendMessage", 444, {"text": "Готово"}, {}),
        ("sendDocument", 444, {"caption": "Отчёт"}, {"document": ("report.pdf", b"%PDF")}),
    ]


@pytest.mark.parametrize(
    ("chat_id", "secret"),
    [
        (111, "secret-444"),      # чат владельца с секретом гостя
        (111, "test-devin"),      # чат владельца с секретом вебхука владельца
        (555, "secret-444"),      # чужой гость
        (666, "secret-444"),      # гость без настроенного вебхука
        (999, "secret-444"),      # посторонний чат
        (444, "wrong"),
        (444, None),
    ],
)
@pytest.mark.parametrize("kind", ["reply", "file?name=a.txt"])
def test_guest_secret_cannot_send_to_any_other_chat(monkeypatch, chat_id, secret, kind):
    sent = []

    async def run():
        async with make_guest_site(monkeypatch, sent) as http:
            headers = {"X-Webhook-Secret": secret} if secret else {}
            response = await http.post(f"/guest/{chat_id}/{kind}", headers=headers, json={"text": "Привет"})
            assert response.status_code == 403

    asyncio.run(run())
    assert sent == []


def test_guest_reply_rejects_bad_requests_without_sending(monkeypatch):
    sent = []
    monkeypatch.setattr(webhooks, "MAX_FILE_BYTES", 8)

    async def run():
        async with make_guest_site(monkeypatch, sent) as http:
            headers = {"X-Webhook-Secret": "secret-444"}
            assert (await http.get("/guest/444/reply", headers=headers)).status_code == 405
            assert (await http.post("/guest/444/reply", headers=headers, json={"text": " "})).status_code == 400
            assert (await http.post("/guest/444/reply", headers=headers, content=b"{")).status_code == 400
            assert (await http.post("/guest/444/file", headers=headers, content=b"data")).status_code == 400
            too_large = await http.post("/guest/444/file?name=a.bin", headers=headers, content=b"x" * 9)
            assert too_large.status_code == 413

    asyncio.run(run())
    assert sent == []

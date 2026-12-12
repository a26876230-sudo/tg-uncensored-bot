import os
import asyncio
import json

import httpx
import pytest
from telegram import Update
from telegram.error import TimedOut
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


def make_guest_site(monkeypatch, sent, files=None):
    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        assert endpoint in ("sendMessage", "sendDocument")
        params = dict(request_data.parameters)
        files = request_data.multipart_data or {}
        sent.append((endpoint, params.pop("chat_id"), params, {key: value[:2] for key, value in files.items()}))
        result = {"message_id": 1, "date": 1, "chat": {"id": 1, "type": "private"}}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    site = {"SITE_PUBLIC_URL": "http://test/", "SITE_FILES_DIR": str(files), "OWNER_FILE_SECRET": "secret-owner"}
    for key, value in (site if files else {}).items():
        monkeypatch.setenv(key, value)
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
    monkeypatch.setattr(webhooks, "MAX_TELEGRAM_FILE_BYTES", 8)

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


def test_file_too_big_for_telegram_is_sent_as_an_expiring_link(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(webhooks, "MAX_TELEGRAM_FILE_BYTES", 8)

    async def run():
        async with make_guest_site(monkeypatch, sent, tmp_path) as http:
            guest, owner = {"X-Webhook-Secret": "secret-444"}, {"X-Webhook-Secret": "secret-owner"}
            small = await http.post("/guest/444/file?name=a.txt", headers=guest, content=b"12345678")
            big = await http.post("/guest/444/file", headers=guest, content=b"x" * 9, params={"name": "сборка.apk"})
            mine = await http.post("/owner/111/file?name=app.apk&caption=APK", headers=owner, content=b"y" * 9)
            assert [small.status_code, big.status_code, mine.status_code] == [200, 200, 200]
            # Секрет действует только для своего чата и своей роли.
            for path, headers in [
                ("/owner/111/file?name=a", guest), ("/guest/444/file?name=a", owner), ("/owner/444/file?name=a", owner),
            ]:
                assert (await http.post(path, headers=headers, content=b"z" * 9)).status_code == 403
            assert (await http.post("/owner/111/reply", headers=owner, json={"text": "x"})).status_code == 404

            link = sent[1][2]["text"].rsplit("\n", 1)[-1]
            assert link.startswith("http://test/files/") and "%D1%81" in link
            download = await http.get(link)
            assert download.content == b"x" * 9 and "attachment" in download.headers["content-disposition"]
            wrong_key = link.replace("/files/", "/files/" + "A" * 43 + "/x/").rsplit("/", 2)[0] + "/сборка.apk"
            assert (await http.get(wrong_key)).status_code == 404
            (tmp_path / "secret.txt").write_text("outside the public store")
            key = link.split("/")[4]
            for name in ("..%252F..%252Fsecret.txt", "..%2F..%2Fsecret.txt", ".."):
                assert (await http.get(f"/files/{key}/{name}")).status_code == 404, name
            stored = next((tmp_path / "public").rglob("сборка.apk"))
            os.utime(stored, (0, 0))
            assert (await http.get(link)).status_code == 404

    asyncio.run(run())
    assert [(endpoint, chat_id) for endpoint, chat_id, _, _ in sent] == [
        ("sendDocument", 444), ("sendMessage", 444), ("sendMessage", 111),
    ]
    assert "сборка.apk (0 МБ) не помещается в Telegram. Ссылка действует 24 часа:" in sent[1][2]["text"]
    assert sent[2][2]["text"].startswith("APK\n\n📎 app.apk")
    assert not list((tmp_path / "tmp").iterdir())


def test_document_sized_reply_does_not_evict_stored_files(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setenv("SITE_FILES_MAX_BYTES", "16")

    async def chunks():
        yield b"1234"
        yield b"5678"

    async def run():
        async with make_guest_site(monkeypatch, sent, tmp_path) as http:
            headers = {"X-Webhook-Secret": "secret-444"}
            url = webhooks.SiteFiles.from_env().save_private(444, b"x" * 16)
            assert (await http.post("/guest/444/file?name=a.txt", headers=headers, content=b"12345678")).status_code == 200
            assert (await http.post("/guest/444/file?name=b.txt", headers=headers, content=chunks())).status_code == 200
            assert (await http.get(url, headers=headers)).content == b"x" * 16

    asyncio.run(run())
    assert [endpoint for endpoint, *_ in sent] == ["sendDocument", "sendDocument"]


def test_upload_larger_than_the_site_store_is_rejected(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setenv("SITE_FILES_MAX_BYTES", "16")
    monkeypatch.setattr(webhooks, "MAX_TELEGRAM_FILE_BYTES", 8)

    async def run():
        async with make_guest_site(monkeypatch, sent, tmp_path) as http:
            response = await http.post(
                "/guest/444/file?name=a.bin", headers={"X-Webhook-Secret": "secret-444"}, content=b"x" * 17,
            )
            assert response.status_code == 413

    asyncio.run(run())
    assert sent == [] and not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_guest_file_opens_only_with_that_guests_secret(monkeypatch, tmp_path):
    async def run():
        async with make_guest_site(monkeypatch, [], tmp_path) as http:
            url = webhooks.SiteFiles.from_env().save_private(444, b"photo")
            key = url.rsplit("/", 1)[-1]
            assert url == f"http://test/guest/444/files/{key}"
            opened = await http.get(url, headers={"X-Webhook-Secret": "secret-444"})
            assert (opened.status_code, opened.content) == (200, b"photo")
            for path, secret, status in [
                (f"/guest/444/files/{key}", "secret-555", 403),    # чужой гость
                (f"/guest/444/files/{key}", "secret-owner", 403),
                (f"/guest/444/files/{key}", "test-devin", 403),
                (f"/guest/444/files/{key}", None, 403),
                (f"/guest/555/files/{key}", "secret-555", 404),    # свой секрет не открывает чужую папку
                (f"/guest/111/files/{key}", "secret-444", 403),    # файлов владельца на сайте нет вовсе
                (f"/owner/111/files/{key}", "secret-owner", 404),
                (f"/files/{key}/photo.jpg", None, 404),            # и без секрета по публичной ссылке
            ]:
                headers = {"X-Webhook-Secret": secret} if secret else {}
                assert (await http.get(path, headers=headers)).status_code == status, path

    asyncio.run(run())


@pytest.mark.parametrize("taken", ["secret-444", "test-bridge", "test-devin"])
def test_owner_file_secret_must_be_unique(monkeypatch, tmp_path, taken):
    make_guest_site(monkeypatch, [], tmp_path)
    monkeypatch.setenv("OWNER_FILE_SECRET", taken)
    with pytest.raises(ValueError, match="OWNER_FILE_SECRET"):
        webhooks.create_application()


def test_expired_files_are_deleted_while_the_site_is_idle(monkeypatch, tmp_path):
    async def run():
        make_guest_site(monkeypatch, [], tmp_path)
        app, _ = make_applications(monkeypatch, [])
        files = webhooks.SiteFiles.from_env()
        expired = files.private_path(444, files.save_private(444, b"old").rsplit("/", 1)[-1])
        kept = files.private_path(444, files.save_private(444, b"new").rsplit("/", 1)[-1])
        os.utime(expired, (1, 1))
        events, results = asyncio.Queue(), asyncio.Queue()
        task = asyncio.create_task(app({"type": "lifespan"}, events.get, results.put))
        await events.put({"type": "lifespan.startup"})
        assert await asyncio.wait_for(results.get(), timeout=3) == {"type": "lifespan.startup.complete"}
        await asyncio.sleep(0)
        assert not expired.exists() and kept.exists()
        await events.put({"type": "lifespan.shutdown"})
        await asyncio.wait_for(task, timeout=3)

    asyncio.run(run())


def test_bot_with_revoked_token_does_not_take_down_the_other(monkeypatch):
    app, processed = make_applications(monkeypatch, [])

    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        if "123:test-nori" in url:
            return 401, json.dumps({"ok": False, "error_code": 401, "description": "Unauthorized"}).encode()
        return 200, json.dumps({"ok": True, "result": {"id": 124, "is_bot": True, "first_name": "Test"}}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", fake_telegram)
    header = "X-Telegram-Bot-Api-Secret-Token"

    async def run():
        events = asyncio.Queue()
        results = asyncio.Queue()
        task = asyncio.create_task(app({"type": "lifespan"}, events.get, results.put))
        await events.put({"type": "lifespan.startup"})
        assert await asyncio.wait_for(results.get(), timeout=3) == {"type": "lifespan.startup.complete"}
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                update = {"update_id": 9}
                assert (await http.post("/telegram/bridge", headers={header: "test-bridge"}, json=update)).status_code == 200
                assert (await http.post("/telegram/nori", headers={header: "test-nori"}, json=update)).status_code == 404
        finally:
            await events.put({"type": "lifespan.shutdown"})
            await asyncio.wait_for(task, timeout=3)
            assert results.get_nowait() == {"type": "lifespan.shutdown.complete"}

    asyncio.run(run())
    assert processed == [("124:test-bridge", 9)]


def test_startup_fails_when_no_bot_can_start(monkeypatch):
    app, _ = make_applications(monkeypatch, [])

    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        return 401, json.dumps({"ok": False, "error_code": 401, "description": "Unauthorized"}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", fake_telegram)

    async def run():
        events = asyncio.Queue()
        results = asyncio.Queue()
        await events.put({"type": "lifespan.startup"})
        await asyncio.wait_for(app({"type": "lifespan"}, events.get, results.put), timeout=3)
        assert results.get_nowait()["type"] == "lifespan.startup.failed"

    asyncio.run(run())


def test_startup_fails_on_a_temporary_telegram_error(monkeypatch):
    app, _ = make_applications(monkeypatch, [])

    async def fake_telegram(self, url, method, request_data=None, **kwargs):
        if "123:test-nori" in url:
            raise TimedOut()
        return 200, json.dumps({"ok": True, "result": {"id": 124, "is_bot": True, "first_name": "Test"}}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", fake_telegram)

    async def run():
        events = asyncio.Queue()
        results = asyncio.Queue()
        await events.put({"type": "lifespan.startup"})
        await asyncio.wait_for(app({"type": "lifespan"}, events.get, results.put), timeout=3)
        assert results.get_nowait()["type"] == "lifespan.startup.failed"

    asyncio.run(run())

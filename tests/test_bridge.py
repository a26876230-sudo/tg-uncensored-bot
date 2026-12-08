import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram import Update
from telegram.error import TelegramError
from telegram.request import HTTPXRequest

from site_files import SiteFiles
from bridge import (
    GUEST_FILE_TOO_BIG, GUEST_NO_FILES, GUEST_PENDING, MERGE_FAILED, MERGE_FORBIDDEN, OWNER_BATCH_DELAY,
    NO_ACCESS, NO_ACCESS_COOLDOWN, OWNER_REACTION, STATUS_REQUEST, THINKING_TEXT, Bridge, Config, Denials, Modes,
    Webhook, build_application,
    parse_batch_delay,
)
from telegram_common import merge_callback


def make_message(user_id=111, **fields):
    thinking = SimpleNamespace(message_id=99, edit_text=AsyncMock())
    defaults = {"message_id": 42} | dict.fromkeys(
        ("text", "caption", "voice", "audio", "video_note", "document", "photo")
    )
    return SimpleNamespace(
        chat=SimpleNamespace(id=user_id, type="private"),
        from_user=SimpleNamespace(id=user_id, is_bot=False, username="owner", full_name="Owner Name"),
        reply_text=AsyncMock(return_value=thinking),
        set_reaction=AsyncMock(),
        **defaults | fields,
    )


GUESTS = {444: Webhook("https://guest.example/hook", "guest-secret"), 555: None}


def make_bridge(transport, groq=None, files=None, modes=None, batch_delay=0, denials=None):
    config = Config("123:fake", "fake", (111, 222), "https://devin.example/hook", "fake-secret", GUESTS)
    return Bridge(
        config, groq, httpx.AsyncClient(transport=httpx.MockTransport(transport)), files, modes,
        batch_delay=batch_delay, denials=denials,
    )


def route(bridge, message):
    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=message), None)
    asyncio.run(run())


def test_unauthorized_never_forwards_or_downloads():
    media = SimpleNamespace(get_file=AsyncMock())
    message = make_message(333, voice=media)
    route(make_bridge(lambda request: pytest.fail("unexpected webhook")), message)
    media.get_file.assert_not_awaited()
    message.reply_text.assert_awaited_once_with(NO_ACCESS.format(user_id=333))
    assert "@zgrttg" in NO_ACCESS and "Ваш Telegram ID: 333" in NO_ACCESS.format(user_id=333)


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def test_stranger_is_answered_once_per_cooldown_and_never_forwarded(tmp_path):
    clock = Clock()
    path = tmp_path / "state" / "denials.json"
    bridge_denials = Denials(path, clock=clock)

    def replies(user_id, denials):
        message = make_message(user_id, text="Привет")
        route(make_bridge(lambda request: pytest.fail("unexpected webhook"), denials=denials), message)
        return [call.args for call in message.reply_text.await_args_list]

    assert replies(333, bridge_denials) == [(NO_ACCESS.format(user_id=333),)]
    clock.now += 60
    assert replies(333, bridge_denials) == []
    assert replies(334, bridge_denials) == [(NO_ACCESS.format(user_id=334),)]
    # Перезапуск сайта не сбрасывает отметку.
    assert replies(333, Denials(path, clock=clock)) == []
    clock.now += NO_ACCESS_COOLDOWN
    assert replies(333, Denials(path, clock=clock)) == [(NO_ACCESS.format(user_id=333),)]
    assert set(json.loads(path.read_text())) == {"333"}


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"333": "soon", "444": true}'])
def test_unreadable_denials_file_answers_again(tmp_path, content):
    path = tmp_path / "denials.json"
    path.write_text(content)
    assert Denials(path).due(333)


def test_failed_refusal_is_retried_on_next_message(tmp_path):
    path = tmp_path / "denials.json"
    bridge = make_bridge(lambda request: pytest.fail("unexpected webhook"), denials=Denials(path))
    failed = make_message(333, text="Привет")
    failed.reply_text.side_effect = TelegramError("Timed out")
    with pytest.raises(TelegramError):
        route(bridge, failed)
    assert not path.exists()
    retry = make_message(333, text="Привет")
    route(make_bridge(lambda request: pytest.fail("unexpected webhook"), denials=Denials(path)), retry)
    retry.reply_text.assert_awaited_once_with(NO_ACCESS.format(user_id=333))


def make_voice(transcript):
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"audio")))
    media = SimpleNamespace(get_file=AsyncMock(return_value=file))
    create = AsyncMock(return_value=SimpleNamespace(text=transcript))
    groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    return media, groq


@pytest.mark.parametrize(
    ("user_id", "url", "secret", "mode"),
    [
        (111, "https://devin.example/hook", "fake-secret", "ultra"),
        (444, "https://guest.example/hook", "guest-secret", "normal"),
    ],
)
@pytest.mark.parametrize("kind", ["text", "voice"])
def test_owner_and_guest_reach_only_their_own_webhook(user_id, url, secret, mode, kind):
    media, groq = make_voice("Собери APK")
    fields = {"voice": media} if kind == "voice" else {"text": "Собери APK"}
    message = make_message(user_id, **fields)
    requests = []

    def post(request):
        requests.append((str(request.url), request.headers["X-Webhook-Secret"], json.loads(request.content)))
        return httpx.Response(204)

    route(make_bridge(post, groq), message)
    expected_payload = {
        "source": "telegram", "kind": kind, "chat_id": user_id,
        "message_id": 42, "from": "owner", "text": "Собери APK", "mode": mode,
    }
    if user_id == 111:
        expected_payload["thinking_message_id"] = 99
        message.set_reaction.assert_awaited_once_with(OWNER_REACTION)
        assert message.reply_text.await_args.args == (THINKING_TEXT,)
    else:
        message.set_reaction.assert_not_awaited()
        assert message.reply_text.await_args.args == ("✅ Передал задачу",)
    assert requests == [(url, secret, expected_payload)]


def press(bridge, user_id, *texts):
    """Открывает меню /mode, нажимает кнопки и отправляет задачу; возвращает ответы бота."""
    message = make_message(user_id)

    async def run():
        async with bridge.http:
            await bridge.show_modes(SimpleNamespace(message=message), None)
            for text in texts:
                message.text = text
                await bridge.choose_mode(SimpleNamespace(message=message), None)
            message.text = "Собери APK"
            await bridge.handle_message(SimpleNamespace(message=message), None)
    asyncio.run(run())
    return message.reply_text.await_args_list


@pytest.mark.parametrize(
    ("user_id", "current", "button", "chosen", "name"),
    [(111, "Ультра", "🚀 Нормал", "normal", "Нормал"), (444, "Нормал", "⚡ Ультра", "ultra", "Ультра")],
)
def test_mode_menu_choice_is_sent_with_later_tasks_and_survives_restart(
    tmp_path, user_id, current, button, chosen, name,
):
    forwarded = []

    def post(request):
        forwarded.append(json.loads(request.content)["mode"])
        return httpx.Response(204)

    path = tmp_path / "state" / "modes.json"
    menu, confirmation, _ = press(make_bridge(post, modes=Modes(path)), user_id, button)
    assert menu.args == (f"Сейчас режим: {current}. Выберите режим для новых задач:",)
    assert [[key.text for key in row] for row in menu.kwargs["reply_markup"].keyboard] == [["🚀 Нормал", "⚡ Ультра"]]
    assert confirmation.args == (f"Режим: {name}. Новые задачи пойдут в нём.",)
    assert [[key.text for key in row] for row in confirmation.kwargs["reply_markup"].keyboard] == [["📊 Статус"]]

    menu, _ = press(make_bridge(post, modes=Modes(path)), user_id)
    assert menu.args == (f"Сейчас режим: {name}. Выберите режим для новых задач:",)
    assert forwarded == [chosen, chosen]


def test_mode_choice_of_one_chat_does_not_change_another(tmp_path):
    forwarded = []

    def post(request):
        forwarded.append(json.loads(request.content)["mode"])
        return httpx.Response(204)

    modes = Modes(tmp_path / "modes.json")
    press(make_bridge(post, modes=modes), 444, "⚡ Ультра")
    press(make_bridge(post, modes=modes), 111, "🚀 Нормал")
    press(make_bridge(post, modes=modes), 222)
    assert forwarded == ["ultra", "normal", "ultra"]


@pytest.mark.parametrize("content", ["not json", '["ultra"]', '{"444": "turbo"}', '{"444": ["ultra"]}', '{"444": {}}'])
def test_unreadable_mode_file_falls_back_to_defaults(tmp_path, content):
    path = tmp_path / "modes.json"
    path.write_text(content)
    bridge = make_bridge(lambda request: httpx.Response(204), modes=Modes(path))
    assert (bridge.mode(111), bridge.mode(444)) == ("ultra", "normal")


def test_mode_that_could_not_be_saved_is_used_but_the_chat_is_warned(tmp_path):
    forwarded = []

    def post(request):
        forwarded.append(json.loads(request.content)["mode"])
        return httpx.Response(204)

    (tmp_path / "taken").write_text("")
    _, confirmation, _ = press(make_bridge(post, modes=Modes(tmp_path / "taken" / "modes.json")), 444, "⚡ Ультра")
    assert confirmation.args == (
        "Режим: Ультра. Новые задачи пойдут в нём. "
        "⚠️ Сохранить выбор не удалось: после перезапуска моста выберите режим снова.",
    )
    assert forwarded == ["ultra"]


def test_strangers_cannot_open_the_mode_menu_or_choose(tmp_path):
    path = tmp_path / "modes.json"
    replies = press(make_bridge(lambda request: pytest.fail("unexpected webhook"), modes=Modes(path)), 333, "⚡ Ультра")
    assert [call.args for call in replies] == [(NO_ACCESS.format(user_id=333),)]
    assert not path.exists()


def ask_status(bridge, user_id):
    message = make_message(user_id, text="📊 Статус")

    async def run():
        async with bridge.http:
            await bridge.ask_status(SimpleNamespace(message=message), None)
    asyncio.run(run())
    return message.reply_text.await_args_list


@pytest.mark.parametrize(
    ("user_id", "url", "secret", "mode"),
    [
        (111, "https://devin.example/hook", "fake-secret", "ultra"),
        (444, "https://guest.example/hook", "guest-secret", "normal"),
    ],
)
def test_status_button_asks_the_chat_own_webhook_and_keeps_the_button(user_id, url, secret, mode):
    requests = []

    def post(request):
        requests.append((str(request.url), request.headers["X-Webhook-Secret"], json.loads(request.content)))
        return httpx.Response(204)

    [reply] = ask_status(make_bridge(post), user_id)
    assert requests == [(url, secret, {
        "source": "telegram", "kind": "status", "chat_id": user_id,
        "message_id": 42, "from": "owner", "text": STATUS_REQUEST, "mode": mode,
    })]
    assert reply.args == ("⏳ Спросил статус, ответ придёт сюда",)
    assert [[key.text for key in row] for row in reply.kwargs["reply_markup"].keyboard] == [["📊 Статус"]]
    assert reply.kwargs["reply_markup"].is_persistent


@pytest.mark.parametrize(
    ("user_id", "reply"),
    [(111, "❌ Не удалось запросить статус в Software Factory."), (444, "❌ Не удалось запросить статус.")],
)
def test_failed_status_request_is_reported(user_id, reply):
    [call] = ask_status(make_bridge(lambda request: httpx.Response(500)), user_id)
    assert call.args == (reply,)


@pytest.mark.parametrize(("user_id", "reply"), [(333, NO_ACCESS.format(user_id=333)), (555, GUEST_PENDING)])
def test_status_is_not_asked_for_strangers_or_unconfigured_guests(user_id, reply):
    [call] = ask_status(make_bridge(lambda request: pytest.fail("unexpected webhook")), user_id)
    assert call.args == (reply,)


@pytest.mark.parametrize("kind", ["text", "voice"])
def test_unconfigured_guest_is_told_to_wait_and_nothing_leaves(kind):
    media, groq = make_voice("Собери APK")
    fields = {"voice": media} if kind == "voice" else {"text": "Собери APK"}
    message = make_message(555, **fields)
    route(make_bridge(lambda request: pytest.fail("unexpected webhook"), groq), message)
    media.get_file.assert_not_awaited()
    message.reply_text.assert_awaited_once_with(GUEST_PENDING)


def test_guest_replies_do_not_name_the_owner_setup():
    message = make_message(444, text="Собери APK")
    bridge = make_bridge(lambda request: httpx.Response(403))

    async def run():
        async with bridge.http:
            await bridge.start(SimpleNamespace(message=message), None)
            await bridge.handle_message(SimpleNamespace(message=message), None)
    asyncio.run(run())
    assert [call.args[0] for call in message.reply_text.await_args_list] == [
        "Отправьте текст или голосовое сообщение — передам задачу. "
        "Режим выбирается командой /mode, кнопка «📊 Статус» показывает, что сейчас в работе.",
        "❌ Не удалось передать задачу.",
    ]


def test_forward_status_and_unforwarded_start_are_logged_without_text_or_secret(caplog):
    message = make_message(444, text="Собери APK")
    bridge = make_bridge(lambda request: httpx.Response(403))

    async def run():
        async with bridge.http:
            await bridge.start(SimpleNamespace(message=message), None)
            await bridge.handle_message(SimpleNamespace(message=message), None)
    with caplog.at_level("INFO", logger="bridge"):
        asyncio.run(run())
    assert "Команда /start от 444: в вебхук не пересылается" in caplog.messages
    assert "Вебхук для чата 444 ответил HTTP 403" in caplog.messages
    assert "Собери APK" not in caplog.text and "guest-secret" not in caplog.text


@pytest.mark.parametrize("field", ["document", "photo"])
def test_guest_attachments_are_refused_without_a_site_to_serve_them(field):
    attachment = SimpleNamespace(file_id="file-id", file_name="task.txt")
    message = make_message(444, caption="Смотри файл", **{field: [attachment] if field == "photo" else attachment})
    route(make_bridge(lambda request: pytest.fail("unexpected webhook")), message)
    message.reply_text.assert_awaited_once_with(GUEST_NO_FILES)


OWNER_ENV = {
    "TELEGRAM_BOT_TOKEN": "123:fake", "GROQ_API_KEY": "fake", "TELEGRAM_OWNER_ID": "111",
    "DEVIN_WEBHOOK_URL": "https://devin.example/hook", "DEVIN_WEBHOOK_SECRET": "fake-secret",
}


def make_attachment(data, size):
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(data)))
    return SimpleNamespace(
        file_id="file-id", file_name="task.txt", file_size=size, get_file=AsyncMock(return_value=file),
    )


@pytest.mark.parametrize(("field", "name"), [("document", "task.txt"), ("photo", "photo.jpg")])
def test_guest_attachment_is_handed_over_as_a_site_link_not_a_file_id(tmp_path, field, name):
    attachment = make_attachment(b"content", 7)
    message = make_message(444, caption="Смотри", **{field: [attachment] if field == "photo" else attachment})
    requests = []

    def post(request):
        requests.append((str(request.url), json.loads(request.content)))
        return httpx.Response(204)

    route(make_bridge(post, files=SiteFiles(str(tmp_path), "https://site.example")), message)
    (url, payload), = requests
    link = payload["attachments"][0]["url"]
    assert url == "https://guest.example/hook"
    assert payload["attachments"] == [{"url": link, "file_name": name}] and "file-id" not in json.dumps(payload)
    assert link.startswith("https://site.example/guest/444/files/")
    assert (tmp_path / "private" / "444" / link.rsplit("/", 1)[-1]).read_bytes() == b"content"
    assert message.reply_text.await_args.args == ("✅ Передал задачу",)


def test_guest_attachment_over_telegram_limit_is_refused_in_russian(tmp_path):
    attachment = make_attachment(b"", 20 * 1024 * 1024 + 1)
    message = make_message(444, document=attachment)
    files = SiteFiles(str(tmp_path), "https://site.example")
    route(make_bridge(lambda request: pytest.fail("unexpected webhook"), files=files), message)
    attachment.get_file.assert_not_awaited()
    message.reply_text.assert_awaited_once_with(GUEST_FILE_TOO_BIG)
    assert GUEST_FILE_TOO_BIG == "📎 Файл слишком большой: принимаются файлы до 20 МБ."


def test_site_files_expire_and_oldest_are_evicted_to_fit(tmp_path):
    files = SiteFiles(str(tmp_path), "https://site.example", max_bytes=10)
    old, kept = (files.save_private(444, b"12345").rsplit("/", 1)[-1] for _ in range(2))
    os.utime(files.private_path(444, old), (1, 1))
    assert files.private_path(444, old) is None                     # старше суток не отдаётся
    newest = files.save_private(555, b"123456").rsplit("/", 1)[-1]  # и удаляется, а затем вытесняется самый старый
    assert [path.name for path in files.stored()] == [newest]
    assert files.private_path(444, kept) is None and files.save_private(444, b"x" * 11) is None
    upload = files.temporary()
    upload.write_bytes(b"12345")                                    # загрузка в процессе не вытесняется
    assert files.save_private(444, b"123456") is None and upload.exists()
    assert files.save_private(444, b"12345") and [path.parent.name for path in files.stored()] == ["tmp", "444"]


def load_config(monkeypatch, **env):
    for name in [key for key in os.environ if "GUEST" in key]:
        monkeypatch.delenv(name)
    for name, value in (OWNER_ENV | env).items():
        monkeypatch.setenv(name, value)
    return Config.from_env()


def test_guests_are_read_from_env(monkeypatch):
    assert load_config(monkeypatch).guests == {}
    config = load_config(
        monkeypatch, TELEGRAM_GUEST_IDS="444, 555, 444",
        DEVIN_GUEST_WEBHOOK_URL_444="https://guest.example/hook",
        DEVIN_GUEST_WEBHOOK_SECRET_444="guest-secret",
    )
    assert config.guests == GUESTS
    assert (config.webhook_url, config.webhook_secret) == ("https://devin.example/hook", "fake-secret")


@pytest.mark.parametrize(
    "env",
    [
        {"TELEGRAM_GUEST_IDS": "abc"},
        {"TELEGRAM_GUEST_IDS": "111"},
        {"TELEGRAM_GUEST_IDS": "444", "DEVIN_GUEST_WEBHOOK_URL_444": "https://devin.example/hook"},
        {
            "TELEGRAM_GUEST_IDS": "444", "DEVIN_GUEST_WEBHOOK_URL_444": "https://guest.example/hook",
            "DEVIN_GUEST_WEBHOOK_SECRET_444": "fake-secret",
        },
        {
            "TELEGRAM_GUEST_IDS": "444,555", "DEVIN_GUEST_WEBHOOK_URL_444": "https://guest.example/hook",
            "DEVIN_GUEST_WEBHOOK_SECRET_444": "same", "DEVIN_GUEST_WEBHOOK_URL_555": "https://other.example/hook",
            "DEVIN_GUEST_WEBHOOK_SECRET_555": "same",
        },
    ],
)
def test_guest_config_that_could_reach_the_owner_is_rejected(monkeypatch, env):
    with pytest.raises(ValueError):
        load_config(monkeypatch, **env)


def test_guest_with_only_url_or_only_secret_stays_unconfigured(monkeypatch):
    config = load_config(
        monkeypatch, TELEGRAM_GUEST_IDS="444", DEVIN_GUEST_WEBHOOK_URL_444="https://guest.example/hook",
    )
    assert config.guests == {444: None}


def test_groups_are_ignored_even_for_owner():
    message = make_message(text="private task")
    message.chat.type = "group"
    route(make_bridge(lambda request: pytest.fail("unexpected webhook")), message)
    message.reply_text.assert_not_awaited()


@pytest.mark.parametrize(
    ("field", "file_name"),
    [("voice", "voice.ogg"), ("audio", "recording.wav"), ("video_note", "video.mp4")],
)
@pytest.mark.parametrize("caption", [None, "Это обновление приложения"])
def test_transcribes_and_echoes_before_forwarding(field, file_name, caption):
    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"audio")))
    media = SimpleNamespace(get_file=AsyncMock(return_value=file), file_name="recording.wav")
    message = make_message(222, caption=caption, **{field: media})
    create = AsyncMock(return_value=SimpleNamespace(text="  Собери APK  "))
    groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))

    def post(request):
        assert [call.args for call in message.reply_text.await_args_list] == [("🎙 Собери APK",), (THINKING_TEXT,)]
        assert request.method == "POST"
        assert request.headers["X-Webhook-Secret"] == "fake-secret"
        assert json.loads(request.content) == {
            "source": "telegram", "kind": "voice", "chat_id": 222,
            "message_id": 42, "from": "owner",
            "text": "Это обновление приложения\n\n🎙 Собери APK" if caption else "Собери APK",
            "mode": "ultra",
            "thinking_message_id": 99,
        }
        return httpx.Response(204)

    route(make_bridge(post, groq), message)
    message.set_reaction.assert_awaited_once_with(OWNER_REACTION)
    create.assert_awaited_once_with(file=(file_name, b"audio"), model="whisper-large-v3")
    assert message.reply_text.await_count == 2
    assert message.reply_text.await_args.args == (THINKING_TEXT,)


def test_document_metadata_and_failed_webhook():
    document = SimpleNamespace(file_id="document-id", file_name="task.txt")
    message = make_message(document=document, caption="Смотри файл")
    message.from_user.username = None

    def post(request):
        assert json.loads(request.content) == {
            "source": "telegram", "kind": "text", "chat_id": 111,
            "message_id": 42, "from": "Owner Name", "text": "Смотри файл", "mode": "ultra",
            "attachments": [{"file_id": "document-id", "file_name": "task.txt"}],
            "thinking_message_id": 99,
        }
        return httpx.Response(403)

    route(make_bridge(post), message)
    message.set_reaction.assert_awaited_once_with(OWNER_REACTION)
    message.reply_text.assert_awaited_once()
    assert message.reply_text.await_args.args == (THINKING_TEXT,)
    message.reply_text.return_value.edit_text.assert_awaited_once_with(
        "❌ Не удалось передать задачу в Software Factory."
    )


@pytest.mark.parametrize(
    ("text", "reply", "forwarded"),
    [
        ("Собери APK", THINKING_TEXT, True),
        ("/health check APK", THINKING_TEXT, True),
        ("/id", "Ваш Telegram ID: 111", False),
        (
            "/start",
            "Отправьте текст или голосовое сообщение — передам задачу в Software Factory. "
            "Режим выбирается командой /mode, кнопка «📊 Статус» показывает, что сейчас в работе.",
            False,
        ),
        ("📊 Статус", "⏳ Спросил статус, ответ придёт сюда", "status"),
        ("/status", "⏳ Спросил статус, ответ придёт сюда", "status"),
        ("📊 Статус проекта?", THINKING_TEXT, True),
        ("/mode", "Сейчас режим: Ультра. Выберите режим для новых задач:", False),
        ("🚀 Нормал", "Режим: Нормал. Новые задачи пойдут в нём.", False),
        ("🚀 Нормал и побыстрее", THINKING_TEXT, True),
    ],
)
def test_application_dispatches_text_to_local_webhook(monkeypatch, tmp_path, text, reply, forwarded):
    monkeypatch.setenv("BRIDGE_MODES_FILE", str(tmp_path / "modes.json"))
    received = []
    telegram_calls = []
    reactions = []

    class Webhook(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers["X-Webhook-Secret"], payload))
            self.send_response(204)
            self.end_headers()

    sender = {"id": 111, "is_bot": False, "first_name": "Owner", "username": "owner"}
    bot = {"id": 123, "is_bot": True, "first_name": "Bridge", "username": "bridge_bot"}
    message = {
        "message_id": 42, "date": 1, "chat": {"id": 111, "type": "private"}, "from": sender,
    }

    async def telegram_api(self, url, method, request_data=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "getMe":
            result = bot
        elif endpoint == "setMessageReaction":
            reactions.append(request_data.parameters)
            result = True
        elif endpoint == "sendMessage":
            telegram_calls.append(request_data.parameters)
            result = {**message, "message_id": 99, "from": bot, "text": request_data.parameters["text"]}
        else:
            pytest.fail(f"unexpected Telegram call: {endpoint}")
        return 200, json.dumps({"ok": True, "result": result}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", telegram_api)
    with ThreadingHTTPServer(("127.0.0.1", 0), Webhook) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()

        async def run():
            config = Config(
                "123:fake", "fake", (111,),
                f"http://127.0.0.1:{server.server_port}/hook", "fake-secret",
            )
            application = build_application(config)
            try:
                async with application:
                    await application.start()
                    try:
                        update = Update.de_json({
                            "update_id": 1,
                            "message": {
                                **message,
                                "text": text,
                                "entities": [
                                    {"type": "bot_command", "offset": 0, "length": len(text.split()[0])}
                                ] if text.startswith("/") else [],
                            },
                        }, application.bot)
                        await application.process_update(update)
                    finally:
                        await application.stop()
            finally:
                await application.post_shutdown(application)

        try:
            asyncio.run(run())
        finally:
            server.shutdown()
            thread.join()

    kind, sent = ("status", STATUS_REQUEST) if forwarded == "status" else ("text", text)
    expected_payload = {
        "source": "telegram", "kind": kind, "chat_id": 111,
        "message_id": 42, "from": "owner", "text": sent, "mode": "ultra",
    }
    if forwarded is True:
        expected_payload["thinking_message_id"] = 99
        assert len(reactions) == 1
        assert reactions[0]["chat_id"] == 111 and reactions[0]["message_id"] == 42
    else:
        assert reactions == []
    expected = [("/hook", "fake-secret", expected_payload)]
    assert received == (expected if forwarded else [])
    assert [(call["chat_id"], call["text"]) for call in telegram_calls] == [
        (111, reply),
    ]


PR_URL = "https://github.com/a26876230-sudo/tg-uncensored-bot/pull/29"


def press_merge(monkeypatch, tmp_path, user_id=111, webhook_status=204, data=None, markup_error=False, answer_error=False):
    """Нажимает кнопку «Смержить» через настоящее приложение и возвращает
    ушедшие вебхуки и вызовы Telegram API."""
    monkeypatch.setenv("BRIDGE_MODES_FILE", str(tmp_path / "modes.json"))
    received, calls = [], []

    class Webhook(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers["X-Webhook-Secret"], payload))
            self.send_response(webhook_status)
            self.end_headers()

    bot = {"id": 123, "is_bot": True, "first_name": "Bridge", "username": "bridge_bot"}
    message = {"message_id": 77, "date": 1, "chat": {"id": user_id, "type": "private"}, "from": bot, "text": "PR готов"}

    async def telegram_api(self, url, method, request_data=None, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        if endpoint == "getMe":
            return 200, json.dumps({"ok": True, "result": bot}).encode()
        calls.append((endpoint, request_data.parameters))
        if endpoint == "editMessageReplyMarkup" and markup_error:
            return 400, json.dumps({"ok": False, "error_code": 400, "description": "Bad Request: message is not modified"}).encode()
        if endpoint == "answerCallbackQuery" and answer_error:
            return 400, json.dumps({"ok": False, "error_code": 400, "description": "Bad Request: query is too old"}).encode()
        result = True if endpoint == "answerCallbackQuery" else message
        return 200, json.dumps({"ok": True, "result": result}).encode()

    monkeypatch.setattr(HTTPXRequest, "do_request", telegram_api)
    with ThreadingHTTPServer(("127.0.0.1", 0), Webhook) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()

        async def run():
            config = Config("123:fake", "fake", (111,), f"http://127.0.0.1:{server.server_port}/hook", "fake-secret", GUESTS)
            application = build_application(config)
            try:
                async with application:
                    update = Update.de_json({"update_id": 1, "callback_query": {
                        "id": "cb1", "chat_instance": "ci",
                        "from": {"id": user_id, "is_bot": False, "first_name": "Owner", "username": "owner"},
                        "message": message, "data": data or merge_callback(PR_URL),
                    }}, application.bot)
                    await application.process_update(update)
            finally:
                await application.post_shutdown(application)

        try:
            asyncio.run(run())
        finally:
            server.shutdown()
            thread.join()
    return received, calls


def test_merge_button_hands_owner_confirmation_to_software_factory(monkeypatch, tmp_path):
    received, calls = press_merge(monkeypatch, tmp_path)
    assert received == [("/hook", "fake-secret", {
        "source": "telegram", "kind": "merge", "chat_id": 111, "message_id": 77, "from": "owner",
        "text": f"Мержь {PR_URL} (подтверждено кнопкой в Telegram)", "pr_url": PR_URL, "mode": "ultra",
    })]
    assert [endpoint for endpoint, _ in calls] == ["editMessageReplyMarkup", "answerCallbackQuery", "sendMessage"]
    assert "reply_markup" not in calls[0][1]
    assert calls[2][1]["text"] == f"✅ Передал на мерж: {PR_URL}"
    assert calls[2][1]["reply_parameters"]["message_id"] == 77


def test_expired_tap_still_hands_the_merge_off(monkeypatch, tmp_path):
    received, calls = press_merge(monkeypatch, tmp_path, answer_error=True)
    assert len(received) == 1
    assert [endpoint for endpoint, _ in calls] == ["editMessageReplyMarkup", "answerCallbackQuery", "sendMessage"]
    assert calls[2][1]["text"] == f"✅ Передал на мерж: {PR_URL}"


def test_failed_merge_hand_off_brings_the_button_back(monkeypatch, tmp_path):
    received, calls = press_merge(monkeypatch, tmp_path, webhook_status=500)
    assert len(received) == 1
    assert [endpoint for endpoint, _ in calls] == [
        "editMessageReplyMarkup", "answerCallbackQuery", "editMessageReplyMarkup", "sendMessage",
    ]
    assert calls[2][1]["reply_markup"] == {"inline_keyboard": [[
        {"text": "✅ Смержить", "callback_data": merge_callback(PR_URL)},
    ]]}
    assert calls[3][1]["text"] == MERGE_FAILED
    assert calls[3][1]["reply_parameters"]["message_id"] == 77


def test_second_press_after_the_button_is_gone_merges_nothing(monkeypatch, tmp_path):
    received, calls = press_merge(monkeypatch, tmp_path, markup_error=True)
    assert received == []
    assert [endpoint for endpoint, _ in calls] == ["editMessageReplyMarkup", "answerCallbackQuery"]


@pytest.mark.parametrize("user_id", [444, 333])
def test_only_the_owner_can_press_merge(monkeypatch, tmp_path, user_id):
    received, calls = press_merge(monkeypatch, tmp_path, user_id=user_id)
    assert received == []
    assert calls == [("answerCallbackQuery", {"callback_query_id": "cb1", "text": MERGE_FORBIDDEN, "show_alert": True})]


def test_malformed_merge_button_is_ignored(monkeypatch, tmp_path):
    received, calls = press_merge(monkeypatch, tmp_path, data="merge:not a pr")
    assert received == []
    assert calls == [("answerCallbackQuery", {"callback_query_id": "cb1"})]


def test_owner_batching_combines_rapid_messages_and_attachments_into_one_webhook():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    bridge = make_bridge(post, batch_delay=0.05)
    m1 = make_message(111, message_id=10, text="Первое сообщение")
    m2 = make_message(111, message_id=11, caption="Вот первый скрин", photo=[SimpleNamespace(file_id="photo-1")])
    m3 = make_message(111, message_id=12, photo=[SimpleNamespace(file_id="photo-2")])

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=m1), None)
            await bridge.handle_message(SimpleNamespace(message=m2), None)
            await bridge.handle_message(SimpleNamespace(message=m3), None)
            # Реакция ставится мгновенно, а вебхук ждёт окончания окна дебаунса.
            assert requests == []
            for msg in (m1, m2, m3):
                msg.set_reaction.assert_awaited_once_with(OWNER_REACTION)
            await asyncio.sleep(0.12)

    asyncio.run(run())
    assert requests == [{
        "source": "telegram",
        "kind": "text",
        "chat_id": 111,
        "message_id": 12,
        "message_ids": [10, 11, 12],
        "from": "owner",
        "text": "Первое сообщение\n\nВот первый скрин",
        "mode": "ultra",
        "attachments": [
            {"file_id": "photo-1", "file_name": "photo.jpg"},
            {"file_id": "photo-2", "file_name": "photo.jpg"},
        ],
        "thinking_message_id": 99,
    }]
    m1.reply_text.assert_not_awaited()
    m2.reply_text.assert_not_awaited()
    m3.reply_text.assert_awaited_once()
    assert m3.reply_text.await_args.args == (THINKING_TEXT,)


def test_owner_batching_resets_timer_and_isolates_owner_chats():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    bridge = make_bridge(post, batch_delay=0.06)
    a1 = make_message(111, message_id=1, text="часть 1")
    a2 = make_message(111, message_id=2, text="часть 2")
    b1 = make_message(222, message_id=3, text="другой владелец")

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=a1), None)
            await bridge.handle_message(SimpleNamespace(message=b1), None)
            await asyncio.sleep(0.03)
            # Новое сообщение в чат 111 сдвигает его таймер, но не трогает чат 222.
            await bridge.handle_message(SimpleNamespace(message=a2), None)
            await asyncio.sleep(0.04)
            assert [req["chat_id"] for req in requests] == [222]
            await asyncio.sleep(0.05)

    asyncio.run(run())
    assert [req["chat_id"] for req in requests] == [222, 111]
    assert requests[0]["text"] == "другой владелец"
    assert requests[1]["text"] == "часть 1\n\nчасть 2"
    assert requests[1]["message_ids"] == [1, 2]


def test_guest_messages_are_not_batched_or_reacted():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    bridge = make_bridge(post, batch_delay=OWNER_BATCH_DELAY)
    g1 = make_message(444, message_id=20, text="первое")
    g2 = make_message(444, message_id=21, text="второе")

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=g1), None)
            await bridge.handle_message(SimpleNamespace(message=g2), None)

    asyncio.run(run())
    assert [req["text"] for req in requests] == ["первое", "второе"]
    assert all("thinking_message_id" not in req for req in requests)
    g1.set_reaction.assert_not_awaited()
    g2.set_reaction.assert_not_awaited()
    assert g1.reply_text.await_args.args == ("✅ Передал задачу",)
    assert g2.reply_text.await_args.args == ("✅ Передал задачу",)


def test_owner_reaction_or_thinking_error_does_not_block_forwarding():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    message = make_message(111, text="важная задача")
    message.set_reaction = AsyncMock(side_effect=TelegramError("reaction unsupported"))
    message.reply_text = AsyncMock(side_effect=TelegramError("send failed"))

    route(make_bridge(post), message)
    assert requests == [{
        "source": "telegram",
        "kind": "text",
        "chat_id": 111,
        "message_id": 42,
        "from": "owner",
        "text": "важная задача",
        "mode": "ultra",
    }]


def test_owner_batch_flushes_once_on_shutdown():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    bridge = make_bridge(post, batch_delay=OWNER_BATCH_DELAY)
    m1 = make_message(111, message_id=1, text="перед рестартом")

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=m1), None)
            assert requests == []
            await bridge.flush_all()
            await bridge.flush_all()

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0]["text"] == "перед рестартом"


def test_batch_delay_env_validation(monkeypatch):
    monkeypatch.delenv("BRIDGE_BATCH_DELAY", raising=False)
    assert parse_batch_delay() == 3.0
    monkeypatch.setenv("BRIDGE_BATCH_DELAY", "1.5")
    assert parse_batch_delay() == 1.5
    for bad in ("-1", "abc", "nan", "inf"):
        monkeypatch.setenv("BRIDGE_BATCH_DELAY", bad)
        with pytest.raises(ValueError, match="BRIDGE_BATCH_DELAY"):
            parse_batch_delay()


def test_slow_voice_followup_stays_in_same_owner_batch():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    async def slow_transcribe(**kwargs):
        await asyncio.sleep(0.08)
        return SimpleNamespace(text="и вот голосовое пояснение")

    file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"audio")))
    media = SimpleNamespace(get_file=AsyncMock(return_value=file))
    groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=AsyncMock(side_effect=slow_transcribe))))
    bridge = make_bridge(post, groq=groq, batch_delay=0.05)
    m1 = make_message(111, message_id=10, text="Вот баг")
    m2 = make_message(111, message_id=11, voice=media)

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=m1), None)
            await asyncio.sleep(0.02)
            # Голосовое приходит внутри окна, но расшифровывается дольше batch_delay.
            await bridge.handle_message(SimpleNamespace(message=m2), None)
            assert requests == []
            await asyncio.sleep(0.09)

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0]["text"] == "Вот баг\n\nи вот голосовое пояснение"
    assert requests[0]["message_ids"] == [10, 11]


def test_mode_change_during_batch_window_does_not_overwrite_queued_task_mode():
    requests = []

    def post(request):
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    bridge = make_bridge(post, batch_delay=0.05)
    task_msg = make_message(111, message_id=10, text="Задача в ультра")
    mode_msg = make_message(111, message_id=11, text="🚀 Нормал")

    async def run():
        async with bridge.http:
            await bridge.handle_message(SimpleNamespace(message=task_msg), None)
            await bridge.choose_mode(SimpleNamespace(message=mode_msg), None)
            await asyncio.sleep(0.09)

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0]["mode"] == "ultra"

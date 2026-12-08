import json
import sys
from unittest.mock import Mock

import pytest

from telegram_common import merge_callback, merge_target, split_text
import tg_send


def test_split_text_preserves_emoji_and_content():
    text = "я" * 4095 + "🎙" + "б" * 4095
    chunks = list(split_text(text))
    assert chunks == ["я" * 4095, "🎙" + "б" * 4094, "б"]
    assert "".join(chunks) == text


def test_send_text_uses_first_owner_and_splits(monkeypatch):
    post = Mock(return_value=Mock(ok=True, **{"json.return_value": {"ok": True}}))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setenv("TELEGRAM_OWNER_ID", " 111, 222 ")
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--text", "я" * 4097])

    assert tg_send.main() == 0
    assert [call.kwargs["data"] for call in post.call_args_list] == [
        {"chat_id": 111, "text": "я" * 4096},
        {"chat_id": 111, "text": "я"},
    ]
    assert all(call.args[0].endswith("/sendMessage") for call in post.call_args_list)


def test_send_apk_as_document(monkeypatch, tmp_path):
    apk = tmp_path / "app.apk"
    apk.write_bytes(b"apk")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setattr(sys, "argv", [
        "tg_send.py", "--chat", "222", "--file", str(apk), "--caption", "Готово",
    ])

    def post(url, *, data, files, **kwargs):
        assert url.endswith("/sendDocument")
        assert data == {"chat_id": 222, "caption": "Готово"}
        name, file = files["document"]
        assert name == "app.apk"
        assert file.read() == b"apk"
        return Mock(ok=True, **{"json.return_value": {"ok": True}})

    monkeypatch.setattr(tg_send.requests, "post", post)
    assert tg_send.main() == 0


def test_file_over_telegram_limit_goes_to_the_bridge_site(monkeypatch, tmp_path, capsys):
    apk = tmp_path / "app.apk"
    apk.write_bytes(b"apk!")
    monkeypatch.setattr(tg_send, "MAX_FILE_SIZE", 3)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.delenv("BRIDGE_SITE_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "222", "--file", str(apk), "--caption", "Готово"])
    monkeypatch.setattr(tg_send, "load_dotenv", lambda: None)
    post = Mock(side_effect=lambda url, **kwargs: Mock(status_code=200, body=kwargs["data"].read()))
    monkeypatch.setattr(tg_send.requests, "post", post)

    assert tg_send.main() == 1
    assert "BRIDGE_SITE_URL" in capsys.readouterr().err and not post.called

    monkeypatch.setenv("BRIDGE_SITE_URL", "https://site.example/")
    monkeypatch.setenv("OWNER_FILE_SECRET", "owner-secret")
    assert tg_send.main() == 0
    call, = post.call_args_list
    assert call.args == ("https://site.example/owner/222/file",)
    assert call.kwargs["params"] == {"name": "app.apk", "caption": "Готово"}
    assert call.kwargs["headers"] == {"X-Webhook-Secret": "owner-secret"}


def test_merge_button_rides_on_the_last_chunk(monkeypatch):
    post = Mock(return_value=Mock(ok=True, **{"json.return_value": {"ok": True}}))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    url = "https://github.com/a26876230-sudo/tg-uncensored-bot/pull/29"
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--text", "я" * 4097, "--merge", url])

    assert tg_send.main() == 0
    first, last = (call.kwargs["data"] for call in post.call_args_list)
    assert "reply_markup" not in first
    assert json.loads(last.pop("reply_markup")) == {"inline_keyboard": [[
        {"text": "✅ Смержить", "callback_data": "merge:a26876230-sudo/tg-uncensored-bot/29"},
    ]]}
    assert last == {"chat_id": 111, "text": "я"}


@pytest.mark.parametrize("url", [
    "",
    "https://github.com/owner/repo/issues/1",
    "https://example.com/owner/repo/pull/1",
    f"https://github.com/owner/{'r' * 60}/pull/1",
])
def test_bad_merge_link_sends_nothing(monkeypatch, capsys, url):
    post = Mock()
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--text", "PR готов", "--merge", url])

    assert tg_send.main() == 1
    assert "Ошибка" in capsys.readouterr().err and not post.called


def test_merge_requires_text(monkeypatch, tmp_path):
    apk = tmp_path / "app.apk"
    apk.write_bytes(b"apk")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setattr(sys, "argv", [
        "tg_send.py", "--file", str(apk), "--merge", "https://github.com/owner/repo/pull/1",
    ])
    with pytest.raises(SystemExit):
        tg_send.main()


def test_merge_callback_round_trips():
    data = merge_callback("https://github.com/a26876230-sudo/tg-uncensored-bot/pull/7/")
    assert data == "merge:a26876230-sudo/tg-uncensored-bot/7"
    assert merge_target(data) == "https://github.com/a26876230-sudo/tg-uncensored-bot/pull/7"
    assert merge_target("merge:owner/repo/7?x") is None
    assert merge_target("mode:ultra") is None


def test_stream_frames_splits_on_word_boundaries_and_caps_steps():
    assert tg_send.stream_frames("Короткий ответ") == ["Короткий ответ"]
    long_text = " ".join(f"слово{i}" for i in range(60))
    frames = tg_send.stream_frames(long_text)
    assert 2 <= len(frames) <= tg_send.MAX_STREAM_STEPS
    assert frames[-1] == long_text
    assert all(len(a) < len(b) for a, b in zip(frames, frames[1:]))
    assert all(long_text.startswith(frame) for frame in frames)
    for frame in frames[:-1]:
        assert long_text[len(frame)] in (" ", "\n")


def test_edit_replaces_thinking_message_progressively_with_merge_button(monkeypatch):
    post = Mock(return_value=Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 500}}}))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setattr(tg_send, "STREAM_EDIT_INTERVAL", 0)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    text = "Собрал релиз, прогнал все автотесты и проверил отправку сообщений через новый мост без ошибок."
    url = "https://github.com/a26876230-sudo/tg-uncensored-bot/pull/43"
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--edit", "500", "--text", text, "--merge", url])

    assert tg_send.main() == 0
    assert len(post.call_args_list) >= 2
    assert all(call.args[0].endswith("/editMessageText") for call in post.call_args_list)
    assert all(call.kwargs["data"]["message_id"] == 500 for call in post.call_args_list)
    for call in post.call_args_list[:-1]:
        assert "reply_markup" not in call.kwargs["data"]
    last = post.call_args_list[-1].kwargs["data"]
    assert last["text"] == text
    assert json.loads(last["reply_markup"]) == {"inline_keyboard": [[
        {"text": "✅ Смержить", "callback_data": "merge:a26876230-sudo/tg-uncensored-bot/43"},
    ]]}


def test_edit_falls_back_to_send_message_when_placeholder_cannot_be_edited(monkeypatch):
    responses = iter([
        Mock(ok=False, status_code=400, **{"json.return_value": {"ok": False, "description": "Bad Request: message to edit not found"}}),
        Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 501}}}),
    ])
    post = Mock(side_effect=lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setattr(tg_send, "STREAM_EDIT_INTERVAL", 0)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    text = "Полный ответ, который должен дойти даже если сообщение «Думаю...» уже удалено."
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--edit", "500", "--text", text])

    assert tg_send.main() == 0
    assert [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list] == ["editMessageText", "sendMessage"]
    assert post.call_args_list[1].kwargs["data"] == {"chat_id": 111, "text": text}


def test_edit_handles_429_rate_limit_by_waiting_and_finishing_with_full_text(monkeypatch):
    sleeps = []
    monkeypatch.setattr(tg_send.time, "sleep", sleeps.append)
    monkeypatch.setattr(tg_send, "STREAM_EDIT_INTERVAL", 0)
    responses = iter([
        Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 500}}}),
        Mock(ok=False, status_code=429, **{"json.return_value": {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 12}}}),
        Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 500}}}),
    ])
    post = Mock(side_effect=lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    text = " ".join(f"слово{i}" for i in range(40))
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--edit", "500", "--text", text])

    assert tg_send.main() == 0
    assert sleeps == [12.0]
    assert [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list] == [
        "editMessageText", "editMessageText", "editMessageText",
    ]
    assert post.call_args_list[-1].kwargs["data"]["text"] == text


def test_edit_with_multi_chunk_text_edits_first_chunk_and_sends_rest(monkeypatch):
    post = Mock(return_value=Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 500}}}))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setattr(tg_send, "STREAM_EDIT_INTERVAL", 0)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    url = "https://github.com/a26876230-sudo/tg-uncensored-bot/pull/43"
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--edit", "500", "--no-stream", "--text", "я" * 4097, "--merge", url])

    assert tg_send.main() == 0
    methods = [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list]
    assert methods == ["editMessageText", "sendMessage"]
    assert post.call_args_list[0].kwargs["data"] == {"chat_id": 111, "message_id": 500, "text": "я" * 4096}
    last = post.call_args_list[1].kwargs["data"]
    assert last["text"] == "я" and "reply_markup" in last


def test_stream_flag_sends_initial_message_and_edits_progressively(monkeypatch):
    post = Mock(return_value=Mock(ok=True, status_code=200, **{"json.return_value": {"ok": True, "result": {"message_id": 777}}}))
    monkeypatch.setattr(tg_send.requests, "post", post)
    monkeypatch.setattr(tg_send, "STREAM_EDIT_INTERVAL", 0)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    text = "Собрал релиз, прогнал все автотесты и проверил отправку сообщений через новый мост без ошибок."
    monkeypatch.setattr(sys, "argv", ["tg_send.py", "--chat", "111", "--stream", "--text", text])

    assert tg_send.main() == 0
    methods = [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list]
    assert methods[0] == "sendMessage"
    assert len(methods) >= 2 and all(method == "editMessageText" for method in methods[1:])
    assert all(call.kwargs["data"]["message_id"] == 777 for call in post.call_args_list[1:])
    assert post.call_args_list[-1].kwargs["data"]["text"] == text


@pytest.mark.parametrize("argv", [
    ["tg_send.py", "--edit", "0", "--text", "привет"],
    ["tg_send.py", "--no-stream", "--text", "привет"],
    ["tg_send.py", "--edit", "10", "--stream", "--no-stream", "--text", "привет"],
])
def test_edit_and_stream_cli_validation(monkeypatch, argv):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        tg_send.main()

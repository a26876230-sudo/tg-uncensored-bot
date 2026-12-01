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

import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

from telegram_common import MERGE_BUTTON, merge_callback, parse_owner_ids, split_text


MAX_FILE_SIZE = 50 * 1024 * 1024


def send(token: str, method: str, data: dict, files: dict | None = None):
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/{method}",
            data=data,
            files=files,
            timeout=(10, 120),
            allow_redirects=False,
        )
    except requests.RequestException:
        raise RuntimeError("Не удалось связаться с Telegram Bot API.") from None
    try:
        accepted = response.ok and response.json().get("ok") is True
    except (ValueError, AttributeError):
        accepted = False
    if not accepted:
        hint = " Лимит отправки файла через Telegram Bot API — 50 МБ." if files else ""
        raise RuntimeError(f"Telegram отклонил {method} (HTTP {response.status_code}).{hint}")


def send_link(site: str, secret: str, chat_id: int, path: Path, caption: str | None):
    """Файл больше лимита Telegram уходит на сайт моста, а тот присылает в чат ссылку."""
    params = {"name": path.name} | ({"caption": caption} if caption is not None else {})
    try:
        with path.open("rb") as file:
            response = requests.post(
                f"{site.rstrip('/')}/owner/{chat_id}/file",
                params=params,
                headers={"X-Webhook-Secret": secret},
                data=file,
                timeout=(10, 600),
                allow_redirects=False,
            )
    except requests.RequestException:
        raise RuntimeError("Не удалось загрузить файл на сайт моста.") from None
    if response.status_code != 200:
        raise RuntimeError(f"Сайт моста отклонил файл (HTTP {response.status_code}).")


def main():
    parser = argparse.ArgumentParser(description="Отправить сообщение или файл в Telegram.")
    parser.add_argument("--chat", type=int, help="ID чата (по умолчанию первый TELEGRAM_OWNER_ID).")
    content = parser.add_mutually_exclusive_group(required=True)
    content.add_argument("--text", help="Текст сообщения.")
    content.add_argument("--file", type=Path, help="Путь к файлу; больше 50 МБ уходит ссылкой через сайт моста.")
    parser.add_argument("--caption", help="Подпись к файлу.")
    parser.add_argument("--merge", metavar="PR_URL", help="Добавить к тексту кнопку «Смержить» для этого PR на GitHub.")
    args = parser.parse_args()
    if args.caption is not None and args.file is None:
        parser.error("--caption требует --file")
    if args.merge is not None and args.text is None:
        parser.error("--merge требует --text")
    if args.text is not None and not args.text.strip():
        parser.error("--text не должен быть пустым")

    load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        parser.error("Укажите TELEGRAM_BOT_TOKEN")

    try:
        chat_id = args.chat if args.chat is not None else parse_owner_ids(
            os.environ.get("TELEGRAM_OWNER_ID", "")
        )[0]
        if args.file is not None:
            data = {"chat_id": chat_id}
            if args.caption is not None:
                data["caption"] = args.caption
            if args.file.stat().st_size > MAX_FILE_SIZE:
                site = os.environ.get("BRIDGE_SITE_URL", "").strip()
                secret = os.environ.get("OWNER_FILE_SECRET", "").strip()
                if not (site and secret):
                    raise ValueError(
                        "Лимит отправки файла через Telegram Bot API — 50 МБ. Чтобы отправить файл "
                        "ссылкой, задайте BRIDGE_SITE_URL и OWNER_FILE_SECRET."
                    )
                send_link(site, secret, chat_id, args.file, args.caption)
            else:
                with args.file.open("rb") as file:
                    send(token, "sendDocument", data, files={"document": (args.file.name, file)})
        else:
            # Неверная ссылка на PR не должна оставить в чате текст без кнопки.
            button = {"text": MERGE_BUTTON, "callback_data": merge_callback(args.merge)} if args.merge is not None else None
            chunks = list(split_text(args.text))
            for index, chunk in enumerate(chunks, 1):
                data = {"chat_id": chat_id, "text": chunk}
                if button and index == len(chunks):
                    data["reply_markup"] = json.dumps({"inline_keyboard": [[button]]})
                send(token, "sendMessage", data)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

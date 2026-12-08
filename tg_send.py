import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from telegram_common import MERGE_BUTTON, merge_callback, parse_owner_ids, split_text


MAX_FILE_SIZE = 50 * 1024 * 1024
MIN_STREAM_CHARS = 40
MAX_STREAM_STEPS = 6
STREAM_EDIT_INTERVAL = 0.35
MAX_RETRY_AFTER = 60.0


class TelegramAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int, description: str = "", retry_after: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.description = description
        self.retry_after = retry_after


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
        payload = response.json()
    except (ValueError, AttributeError):
        payload = None
    accepted = response.ok and isinstance(payload, dict) and payload.get("ok") is True
    if not accepted:
        hint = " Лимит отправки файла через Telegram Bot API — 50 МБ." if files else ""
        description = str(payload.get("description") or "") if isinstance(payload, dict) else ""
        params = payload.get("parameters") if isinstance(payload, dict) else None
        raw_retry = params.get("retry_after") if isinstance(params, dict) else None
        retry_after = (
            float(raw_retry)
            if isinstance(raw_retry, (int, float)) and not isinstance(raw_retry, bool) and raw_retry >= 0
            else None
        )
        raise TelegramAPIError(
            f"Telegram отклонил {method} (HTTP {response.status_code}).{hint}",
            status_code=response.status_code,
            description=description,
            retry_after=retry_after,
        )
    return payload.get("result")


def stream_frames(text: str, min_chars: int = MIN_STREAM_CHARS, max_steps: int = MAX_STREAM_STEPS) -> list[str]:
    """Разбивает текст на нарастающие префиксы по границам слов для плавного показа."""
    if len(text) < min_chars or max_steps <= 1:
        return [text]
    steps = min(max_steps, max(2, len(text) // 60 + 1))
    frames: list[str] = []
    last_end = 0
    for step in range(1, steps):
        target = len(text) * step // steps
        cut = max(text.rfind(" ", last_end + 1, target + 1), text.rfind("\n", last_end + 1, target + 1))
        if cut <= last_end:
            candidates = [
                pos for pos in (text.find(" ", target), text.find("\n", target))
                if 0 < pos < len(text) - 1
            ]
            cut = min(candidates) if candidates else target
        prefix = text[:cut].rstrip()
        if prefix and (not frames or len(prefix) > len(frames[-1])) and prefix != text:
            frames.append(prefix)
            last_end = cut
    if not frames or frames[-1] != text:
        frames.append(text)
    return frames


def _fallback_send(token: str, chat_id: int, text: str, reply_markup: str | None):
    data = {"chat_id": chat_id, "text": text}
    if reply_markup:
        data["reply_markup"] = reply_markup
    send(token, "sendMessage", data)


def send_progressive(
    token: str,
    chat_id: int,
    text: str,
    *,
    edit_message_id: int | None = None,
    reply_markup: str | None = None,
    stream: bool = True,
):
    """Отправляет фрагмент с постепенным показом через editMessageText.

    При заданном edit_message_id заменяет существующее сообщение («Думаю...»);
    при лимите 429 ждёт retry_after и сразу ставит финальный текст, а при сбое
    редактирования безопасно падает обратно на sendMessage.
    """
    frames = stream_frames(text) if stream else [text]
    message_id = edit_message_id

    if message_id is None:
        data = {"chat_id": chat_id, "text": frames[0]}
        if reply_markup and len(frames) == 1:
            data["reply_markup"] = reply_markup
        result = send(token, "sendMessage", data)
        if len(frames) == 1:
            return
        message_id = result.get("message_id") if isinstance(result, dict) else None
        if not isinstance(message_id, int):
            _fallback_send(token, chat_id, text, reply_markup)
            return
        frames = frames[1:]
        if STREAM_EDIT_INTERVAL > 0:
            time.sleep(STREAM_EDIT_INTERVAL)

    for index, frame in enumerate(frames):
        is_last = index == len(frames) - 1
        data = {"chat_id": chat_id, "message_id": message_id, "text": frame}
        if is_last and reply_markup:
            data["reply_markup"] = reply_markup
        try:
            send(token, "editMessageText", data)
        except TelegramAPIError as exc:
            if "message is not modified" in exc.description.lower():
                pass
            elif exc.status_code == 429:
                wait = min(exc.retry_after if exc.retry_after is not None else 1.0, MAX_RETRY_AFTER)
                if wait > 0:
                    time.sleep(wait)
                final_data = {"chat_id": chat_id, "message_id": message_id, "text": text}
                if reply_markup:
                    final_data["reply_markup"] = reply_markup
                try:
                    send(token, "editMessageText", final_data)
                except TelegramAPIError as retry_exc:
                    if "message is not modified" not in retry_exc.description.lower():
                        _fallback_send(token, chat_id, text, reply_markup)
                except RuntimeError:
                    _fallback_send(token, chat_id, text, reply_markup)
                return
            else:
                _fallback_send(token, chat_id, text, reply_markup)
                return
        except RuntimeError:
            _fallback_send(token, chat_id, text, reply_markup)
            return
        if not is_last and STREAM_EDIT_INTERVAL > 0:
            time.sleep(STREAM_EDIT_INTERVAL)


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
    parser.add_argument(
        "--edit", type=int, metavar="MESSAGE_ID",
        help="Заменить существующее сообщение (например, «Думаю...») с постепенным показом текста.",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="Показывать текст постепенно через editMessageText без дополнительного расхода токенов.",
    )
    parser.add_argument(
        "--no-stream", action="store_true",
        help="При --edit заменить сообщение сразу одним editMessageText без анимации.",
    )
    args = parser.parse_args()
    if args.caption is not None and args.file is None:
        parser.error("--caption требует --file")
    if args.merge is not None and args.text is None:
        parser.error("--merge требует --text")
    if args.edit is not None and args.text is None:
        parser.error("--edit требует --text")
    if args.edit is not None and args.edit <= 0:
        parser.error("--edit должен быть положительным числом")
    if args.stream and args.text is None:
        parser.error("--stream требует --text")
    if args.no_stream and args.edit is None:
        parser.error("--no-stream требует --edit")
    if args.stream and args.no_stream:
        parser.error("--stream и --no-stream нельзя указывать вместе")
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
            markup = json.dumps({"inline_keyboard": [[button]]}) if button else None
            chunks = list(split_text(args.text))
            if args.edit is not None or args.stream:
                send_progressive(
                    token,
                    chat_id,
                    chunks[0],
                    edit_message_id=args.edit,
                    reply_markup=markup if len(chunks) == 1 else None,
                    stream=not args.no_stream,
                )
                for index, chunk in enumerate(chunks[1:], 2):
                    data = {"chat_id": chat_id, "text": chunk}
                    if markup and index == len(chunks):
                        data["reply_markup"] = markup
                    send(token, "sendMessage", data)
            else:
                for index, chunk in enumerate(chunks, 1):
                    data = {"chat_id": chat_id, "text": chunk}
                    if markup and index == len(chunks):
                        data["reply_markup"] = markup
                    send(token, "sendMessage", data)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

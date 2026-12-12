import asyncio
import json
import logging
import os
import re
from contextlib import AsyncExitStack
from hmac import compare_digest
from http import HTTPStatus
from pathlib import PurePosixPath
from urllib.parse import parse_qs, quote

from dotenv import load_dotenv
from telegram import InputFile, Update
from telegram.error import InvalidToken, TelegramError

import bot
import bridge
from site_files import KEY, SiteFiles
from telegram_common import split_text


LOG = logging.getLogger(__name__)
SECRET_HEADER = b"x-telegram-bot-api-secret-token"
GUEST_SECRET_HEADER = b"x-webhook-secret"
REPLY_PATH = re.compile(rf"/(guest|owner)/(\d{{1,20}})/(reply|file|files/{KEY})")
DOWNLOAD_PATH = re.compile(rf"/files/({KEY})/([^/]+)")
MAX_BODY_BYTES = 1024 * 1024
# Больше Telegram не принимает от бота через sendDocument; файл крупнее уходит ссылкой.
MAX_TELEGRAM_FILE_BYTES = 50 * 1024 * 1024
SEND_FILE_TIMEOUT = 120
CHUNK_BYTES = 1024 * 1024
EXPIRE_INTERVAL = 60 * 60
MAX_QUEUED_UPDATES = 16


class TooLarge(Exception):
    pass


async def read_body(receive, limit):
    body = bytearray()
    while True:
        event = await receive()
        if event["type"] == "http.disconnect":
            return None
        chunk = event.get("body", b"")
        if len(body) + len(chunk) > limit:
            raise TooLarge
        body.extend(chunk)
        if not event.get("more_body"):
            return bytes(body)


async def read_to_file(receive, limit, path):
    size = 0
    with path.open("wb") as file:
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return None
            chunk = event.get("body", b"")
            size += len(chunk)
            if size > limit:
                raise TooLarge
            file.write(chunk)
            if not event.get("more_body"):
                return size


def has_secret(scope, header, secret):
    supplied = [value for key, value in scope["headers"] if key == header]
    return len(supplied) == 1 and compare_digest(supplied[0], secret)


class ChatReplies:
    """Отправляет ответ только в чат из пути и отдаёт только файлы этого чата:
    ID чата подтверждается секретом именно этого чата, тело запроса чат не
    выбирает. Гости отвечают по /guest/<ID>/..., владелец шлёт сюда только
    файлы, которые не помещаются в Telegram, по /owner/<ID>/file."""

    def __init__(self, telegram_bot, secrets, files=None):
        self.bot = telegram_bot
        self.secrets = secrets
        self.files = files

    async def handle(self, scope, receive, role, chat_id, kind):
        download = kind.startswith("files/")
        if role == "owner" and kind != "file":
            return HTTPStatus.NOT_FOUND
        if scope["method"] != ("GET" if download else "POST"):
            return HTTPStatus.METHOD_NOT_ALLOWED
        secret = self.secrets.get((role, chat_id))
        if secret is None or not has_secret(scope, GUEST_SECRET_HEADER, secret):
            return HTTPStatus.FORBIDDEN
        if download:
            return (self.files and self.files.private_path(chat_id, kind.removeprefix("files/"))) or HTTPStatus.NOT_FOUND
        if kind == "file":
            return await self.send_file(scope, receive, chat_id)
        body = await read_body(receive, MAX_BODY_BYTES)
        if body is None:
            return None
        try:
            text = json.loads(body)["text"]
        except (KeyError, TypeError, ValueError, RecursionError):
            return HTTPStatus.BAD_REQUEST
        if not isinstance(text, str) or not text.strip():
            return HTTPStatus.BAD_REQUEST
        return await self.deliver(self.send_text(chat_id, text))

    async def send_text(self, chat_id, text):
        for chunk in split_text(text):
            await self.bot.send_message(chat_id, chunk)

    async def send_file(self, scope, receive, chat_id):
        try:
            query = parse_qs(scope.get("query_string", b"").decode("utf-8"), strict_parsing=True)
            name = PurePosixPath(query["name"][-1]).name
        except (KeyError, ValueError):
            return HTTPStatus.BAD_REQUEST
        if not name:
            return HTTPStatus.BAD_REQUEST
        caption = query.get("caption", [None])[-1]
        declared = dict(scope["headers"]).get(b"content-length", b"")
        declared = int(declared) if declared.isdigit() else None
        # Файл, который уйдёт документом, на диск не попадает и чужие ссылки не вытесняет.
        if self.files is None or (declared is not None and declared <= MAX_TELEGRAM_FILE_BYTES):
            body = await read_body(receive, MAX_TELEGRAM_FILE_BYTES)
            if body is None:
                return None
            return await self.deliver(self.send_document(chat_id, body, name, caption)) if body else HTTPStatus.BAD_REQUEST
        if declared and not self.files.make_room(declared):
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        upload = self.files.temporary()
        try:
            size = await read_to_file(receive, self.files.max_bytes, upload)
            if size is None:
                return None
            if not size:
                return HTTPStatus.BAD_REQUEST
            if size <= MAX_TELEGRAM_FILE_BYTES:
                return await self.deliver(self.send_document(chat_id, upload.read_bytes(), name, caption))
            if not self.files.make_room(0):
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            link = self.files.publish(upload, name)
            megabytes = size / 1024 / 1024
            note = f"📎 {name} ({megabytes:.0f} МБ) не помещается в Telegram. Ссылка действует 24 часа:\n{link}"
            return await self.deliver(self.send_text(chat_id, f"{caption}\n\n{note}" if caption else note))
        finally:
            upload.unlink(missing_ok=True)

    async def send_document(self, chat_id, body, name, caption):
        await self.bot.send_document(
            chat_id, InputFile(body, filename=name), caption=caption, write_timeout=SEND_FILE_TIMEOUT,
        )

    @staticmethod
    async def deliver(sending):
        try:
            await sending
        except TelegramError as exc:
            LOG.warning("Could not deliver reply: %s", type(exc).__name__)
            return HTTPStatus.BAD_GATEWAY
        return HTTPStatus.OK


class TelegramWebhooks:
    def __init__(self, routes, replies=None):
        self.routes = routes
        self.replies = replies

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.lifespan(receive, send)
            return
        response = await self.handle_http(scope, receive)
        if response is None:
            return
        if isinstance(response, HTTPStatus):
            await send({"type": "http.response.start", "status": response, "headers": []})
            await send({"type": "http.response.body"})
            return
        headers = [
            (b"content-type", b"application/octet-stream"),
            (b"content-length", str(response.stat().st_size).encode()),
            (b"content-disposition", f"attachment; filename*=UTF-8''{quote(response.name)}".encode()),
        ]
        await send({"type": "http.response.start", "status": HTTPStatus.OK, "headers": headers})
        with response.open("rb") as file:
            while chunk := file.read(CHUNK_BYTES):
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body"})

    async def expire_files(self):
        """Удаляет просроченные файлы и тогда, когда на сайт никто ничего не загружает."""
        while True:
            self.replies.files.expire()
            await asyncio.sleep(EXPIRE_INTERVAL)

    async def lifespan(self, receive, send):
        await receive()
        async with AsyncExitStack() as stack:
            if self.replies and self.replies.files:
                stack.callback(asyncio.create_task(self.expire_files()).cancel)
            # Один бот с отозванным токеном не должен ронять сайт и второго бота вместе с ним.
            for path, (application, _) in list(self.routes.items()):
                async with AsyncExitStack() as starting:
                    try:
                        if application.post_shutdown:
                            starting.push_async_callback(application.post_shutdown, application)
                        await starting.enter_async_context(application)
                        await application.start()
                        starting.push_async_callback(application.stop)
                    except InvalidToken:
                        LOG.error("Could not initialize %s: InvalidToken", path)
                        del self.routes[path]
                        continue
                    except Exception as exc:
                        # Временный сбой: хостинг перезапустит сайт, и оба бота поднимутся снова.
                        LOG.error("Could not initialize Telegram webhooks: %s", type(exc).__name__)
                        await send({"type": "lifespan.startup.failed", "message": "Telegram initialization failed"})
                        return
                    stack.push_async_exit(starting.pop_all())
            if not self.routes:
                await send({"type": "lifespan.startup.failed", "message": "Telegram initialization failed"})
                return
            await send({"type": "lifespan.startup.complete"})
            await receive()
        await send({"type": "lifespan.shutdown.complete"})

    async def handle_http(self, scope, receive):
        path, method = scope["path"], scope["method"]
        if path == "/healthz" and method == "GET":
            return HTTPStatus.OK
        try:
            reply = REPLY_PATH.fullmatch(path)
            if reply and self.replies:
                return await self.replies.handle(scope, receive, reply[1], int(reply[2]), reply[3])
            download = DOWNLOAD_PATH.fullmatch(path)
            if download and self.replies and self.replies.files:
                if method != "GET":
                    return HTTPStatus.METHOD_NOT_ALLOWED
                # Путь уже раскодирован сервером: повторное раскодирование впустило бы «../».
                return self.replies.files.public_path(download[1], download[2]) or HTTPStatus.NOT_FOUND
            if path not in self.routes:
                return HTTPStatus.NOT_FOUND
            if method != "POST":
                return HTTPStatus.METHOD_NOT_ALLOWED
            application, secret = self.routes[path]
            if not has_secret(scope, SECRET_HEADER, secret):
                return HTTPStatus.FORBIDDEN
            body = await read_body(receive, MAX_BODY_BYTES)
        except TooLarge:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        if body is None:
            return None

        try:
            data = json.loads(body)
            if not isinstance(data, dict) or type(data.get("update_id")) is not int:
                return HTTPStatus.BAD_REQUEST
            update = Update.de_json(data, application.bot)
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            return HTTPStatus.BAD_REQUEST

        if application.update_queue.qsize() >= MAX_QUEUED_UPDATES:
            return HTTPStatus.SERVICE_UNAVAILABLE
        application.update_queue.put_nowait(update)
        return HTTPStatus.OK


def read_secret(name):
    value = os.environ.get(name, "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value):
        raise ValueError(f"Missing or invalid {name}")
    return value.encode("ascii")


def create_application():
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv(interpolate=False)
    nori_secret = read_secret("NORI_TELEGRAM_WEBHOOK_SECRET")
    bridge_secret = read_secret("BRIDGE_TELEGRAM_WEBHOOK_SECRET")
    if compare_digest(nori_secret, bridge_secret):
        raise ValueError("Telegram webhook secrets must be distinct")
    nori_config = bot.Config.from_env()
    bridge_config = bridge.Config.from_env()
    bridge_application = bridge.build_application(bridge_config)
    secrets = {
        ("guest", chat_id): webhook.secret.encode() for chat_id, webhook in bridge_config.guests.items() if webhook
    }
    # Необязательный секрет, которым tg_send.py владельца загружает файлы больше 50 МБ.
    if os.environ.get("OWNER_FILE_SECRET"):
        owner_secret = read_secret("OWNER_FILE_SECRET")
        secrets |= {("owner", chat_id): owner_secret for chat_id in bridge_config.owner_ids}
        taken = [nori_secret, bridge_secret, bridge_config.webhook_secret.encode()]
    else:
        owner_secret, taken = None, [nori_secret, bridge_secret]
    guest_secrets = [secret for (role, _), secret in secrets.items() if role == "guest"]
    if owner_secret and any(compare_digest(owner_secret, other) for other in taken + guest_secrets):
        raise ValueError("OWNER_FILE_SECRET must differ from every other secret")
    if any(compare_digest(secret, other) for secret in guest_secrets for other in taken):
        raise ValueError("Guest secrets must differ from Telegram webhook secrets")
    return TelegramWebhooks({
        "/telegram/nori": (bot.build_application(nori_config), nori_secret),
        "/telegram/bridge": (bridge_application, bridge_secret),
    }, ChatReplies(bridge_application.bot, secrets, SiteFiles.from_env()))

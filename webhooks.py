import json
import logging
import os
import re
from contextlib import AsyncExitStack
from hmac import compare_digest
from http import HTTPStatus
from pathlib import PurePosixPath
from urllib.parse import parse_qs

from dotenv import load_dotenv
from telegram import InputFile, Update
from telegram.error import TelegramError

import bot
import bridge
from telegram_common import split_text


LOG = logging.getLogger(__name__)
SECRET_HEADER = b"x-telegram-bot-api-secret-token"
GUEST_SECRET_HEADER = b"x-webhook-secret"
GUEST_PATH = re.compile(r"/guest/(\d{1,20})/(reply|file)")
MAX_BODY_BYTES = 1024 * 1024
MAX_FILE_BYTES = 20 * 1024 * 1024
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


def has_secret(scope, header, secret):
    supplied = [value for key, value in scope["headers"] if key == header]
    return len(supplied) == 1 and compare_digest(supplied[0], secret)


class GuestReplies:
    """Отправляет ответ гостя только в его собственный чат: ID чата берётся из
    пути и подтверждается секретом этого гостя, тело запроса чат не выбирает."""

    def __init__(self, telegram_bot, secrets):
        self.bot = telegram_bot
        self.secrets = secrets

    async def handle(self, scope, receive, chat_id, kind):
        if scope["method"] != "POST":
            return HTTPStatus.METHOD_NOT_ALLOWED
        secret = self.secrets.get(chat_id)
        if secret is None or not has_secret(scope, GUEST_SECRET_HEADER, secret):
            return HTTPStatus.FORBIDDEN
        body = await read_body(receive, MAX_FILE_BYTES if kind == "file" else MAX_BODY_BYTES)
        if body is None:
            return None
        try:
            if kind == "file":
                query = parse_qs(scope.get("query_string", b"").decode("utf-8"), strict_parsing=True)
                name = PurePosixPath(query["name"][-1]).name
                if not name or not body:
                    return HTTPStatus.BAD_REQUEST
                caption = query.get("caption", [None])[-1]
            else:
                text = json.loads(body)["text"]
                if not isinstance(text, str) or not text.strip():
                    return HTTPStatus.BAD_REQUEST
        except (KeyError, TypeError, ValueError, RecursionError):
            return HTTPStatus.BAD_REQUEST
        try:
            if kind == "file":
                await self.bot.send_document(chat_id, InputFile(body, filename=name), caption=caption)
            else:
                for chunk in split_text(text):
                    await self.bot.send_message(chat_id, chunk)
        except TelegramError as exc:
            LOG.warning("Could not deliver guest reply: %s", type(exc).__name__)
            return HTTPStatus.BAD_GATEWAY
        return HTTPStatus.OK


class TelegramWebhooks:
    def __init__(self, routes, guest_replies=None):
        self.routes = routes
        self.guest_replies = guest_replies

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.lifespan(receive, send)
            return
        status = await self.handle_http(scope, receive)
        if status is not None:
            await send({"type": "http.response.start", "status": status, "headers": []})
            await send({"type": "http.response.body"})

    async def lifespan(self, receive, send):
        await receive()
        async with AsyncExitStack() as stack:
            try:
                for application, _ in self.routes.values():
                    if application.post_shutdown:
                        stack.push_async_callback(application.post_shutdown, application)
                    await stack.enter_async_context(application)
                    await application.start()
                    stack.push_async_callback(application.stop)
            except Exception as exc:
                LOG.error("Could not initialize Telegram webhooks: %s", type(exc).__name__)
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
            guest = GUEST_PATH.fullmatch(path)
            if guest and self.guest_replies:
                return await self.guest_replies.handle(scope, receive, int(guest[1]), guest[2])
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
    guest_secrets = {
        chat_id: webhook.secret.encode() for chat_id, webhook in bridge_config.guests.items() if webhook
    }
    if any(compare_digest(secret, taken) for secret in guest_secrets.values() for taken in (nori_secret, bridge_secret)):
        raise ValueError("Guest secrets must differ from Telegram webhook secrets")
    return TelegramWebhooks({
        "/telegram/nori": (bot.build_application(nori_config), nori_secret),
        "/telegram/bridge": (bridge_application, bridge_secret),
    }, GuestReplies(bridge_application.bot, guest_secrets))

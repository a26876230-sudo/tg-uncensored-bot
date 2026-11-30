import json
import logging
import os
import re
from contextlib import AsyncExitStack
from hmac import compare_digest
from http import HTTPStatus

from dotenv import load_dotenv
from telegram import Update

import bot
import bridge


LOG = logging.getLogger(__name__)
SECRET_HEADER = b"x-telegram-bot-api-secret-token"
MAX_BODY_BYTES = 1024 * 1024
MAX_QUEUED_UPDATES = 16


class TelegramWebhooks:
    def __init__(self, routes):
        self.routes = routes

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
        if path not in self.routes:
            return HTTPStatus.NOT_FOUND
        if method != "POST":
            return HTTPStatus.METHOD_NOT_ALLOWED
        application, secret = self.routes[path]
        supplied = [value for key, value in scope["headers"] if key == SECRET_HEADER]
        if len(supplied) != 1 or not compare_digest(supplied[0], secret):
            return HTTPStatus.FORBIDDEN

        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return None
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            body.extend(chunk)
            if not event.get("more_body"):
                break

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
    return TelegramWebhooks({
        "/telegram/nori": (bot.build_application(nori_config), nori_secret),
        "/telegram/bridge": (bridge.build_application(bridge_config), bridge_secret),
    })

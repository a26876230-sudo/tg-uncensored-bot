import asyncio
import contextlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv
from groq import AsyncGroq
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, ReplyKeyboardMarkup, Update
from telegram.constants import ChatType
from telegram.error import TelegramError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from site_files import SiteFiles
from telegram_common import MERGE_BUTTON, MERGE_PREFIX, merge_callback, merge_target, parse_owner_ids, split_text


LOG = logging.getLogger(__name__)
GUEST_PENDING = "⏳ Доступ ещё настраивается. Попробуйте позже."
NO_ACCESS = "🔒 У вас нет доступа к этому боту.\nДля покупки пишите @zgrttg\nВаш Telegram ID: {user_id}"
# Постороннему отказ приходит не чаще раза за это время, остальные сообщения бот молча игнорирует.
NO_ACCESS_COOLDOWN = 24 * 60 * 60
GUEST_NO_FILES = "📎 Файлы и фото пока не принимаются. Отправьте текст или голосовое сообщение."
GUEST_FILE_TOO_BIG = "📎 Файл слишком большой: принимаются файлы до 20 МБ."
GUEST_FILE_FAILED = "❌ Не удалось получить файл. Попробуйте отправить его ещё раз."
# Больше Telegram не отдаёт боту через getFile.
MAX_GUEST_FILE_BYTES = 20 * 1024 * 1024
# Режим, в котором бот запускает рабочие сессии: подпись кнопки меню -> значение в вебхуке.
MODE_BUTTONS = {"🚀 Нормал": "normal", "⚡ Ультра": "ultra"}
MODE_NAMES = {"normal": "Нормал", "ultra": "Ультра"}
OWNER_DEFAULT_MODE = "ultra"
GUEST_DEFAULT_MODE = "normal"
MODE_NOT_SAVED = " ⚠️ Сохранить выбор не удалось: после перезапуска моста выберите режим снова."
MERGE_FORBIDDEN = "Мержить может только владелец."
MERGE_SENT = "✅ Передал на мерж: {url}"
MERGE_FAILED = "❌ Не удалось передать мерж в Software Factory. Попробуйте ещё раз."
STATUS_BUTTON = "📊 Статус"
# Получатель вебхука видит только текст, поэтому вопрос сформулирован целиком.
STATUS_REQUEST = "📊 Статус: что ты делаешь сейчас и что ждёт меня?"
STATUS_KEYBOARD = ReplyKeyboardMarkup([[STATUS_BUTTON]], resize_keyboard=True, is_persistent=True)
OWNER_REACTION = "👀"
THINKING_TEXT = "💭 Думаю..."
OWNER_BATCH_DELAY = 3.0


def parse_batch_delay() -> float:
    raw = os.environ.get("BRIDGE_BATCH_DELAY", "").strip()
    if not raw:
        return OWNER_BATCH_DELAY
    try:
        delay = float(raw)
    except ValueError:
        raise ValueError("BRIDGE_BATCH_DELAY должен быть неотрицательным числом.") from None
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("BRIDGE_BATCH_DELAY должен быть неотрицательным числом.")
    return delay


@dataclass
class _BatchItem:
    message: Message
    user_id: int
    sender_name: str
    kind: str
    text: str
    mode: str
    attachments: list[dict] = field(default_factory=list)


@dataclass
class _PendingBatch:
    items: list[_BatchItem] = field(default_factory=list)
    timer: asyncio.Task | None = None


@dataclass(frozen=True)
class Webhook:
    url: str
    secret: str


def parse_guests(owner_ids: tuple[int, ...], owner: Webhook) -> dict[int, Webhook | None]:
    raw = os.environ.get("TELEGRAM_GUEST_IDS", "").strip()
    if not raw:
        return {}
    try:
        ids = tuple(int(item.strip()) for item in raw.split(","))
    except ValueError:
        ids = ()
    if not ids or any(user_id <= 0 for user_id in ids):
        raise ValueError("TELEGRAM_GUEST_IDS должен содержать числовые ID через запятую.")
    guests = {}
    for user_id in dict.fromkeys(ids):
        if user_id in owner_ids:
            raise ValueError(f"ID {user_id} указан и в TELEGRAM_OWNER_ID, и в TELEGRAM_GUEST_IDS.")
        url = os.environ.get(f"DEVIN_GUEST_WEBHOOK_URL_{user_id}", "").strip()
        secret = os.environ.get(f"DEVIN_GUEST_WEBHOOK_SECRET_{user_id}", "").strip()
        if url == owner.url:
            raise ValueError(f"DEVIN_GUEST_WEBHOOK_URL_{user_id} не должен совпадать с DEVIN_WEBHOOK_URL.")
        # Секрет гостя подтверждает и его ответы, поэтому он не может быть общим.
        taken = [owner.secret, *(guest.secret for guest in guests.values() if guest)]
        if secret and secret in taken:
            raise ValueError(f"DEVIN_GUEST_WEBHOOK_SECRET_{user_id} должен быть уникальным.")
        guests[user_id] = Webhook(url, secret) if url and secret else None
    return guests


@dataclass(frozen=True)
class Config:
    token: str
    groq_key: str
    owner_ids: tuple[int, ...]
    webhook_url: str
    webhook_secret: str
    # Гость без настроенного вебхука хранится как None и никуда не пересылается.
    guests: dict[int, Webhook | None] = field(default_factory=dict)

    @classmethod
    def from_env(cls):
        names = (
            "TELEGRAM_BOT_TOKEN", "GROQ_API_KEY", "TELEGRAM_OWNER_ID",
            "DEVIN_WEBHOOK_URL", "DEVIN_WEBHOOK_SECRET",
        )
        values = [os.environ.get(name, "").strip() for name in names]
        missing = [name for name, value in zip(names, values) if not value]
        if missing:
            raise ValueError(f"Укажите переменные: {', '.join(missing)}")
        token, groq_key, owner_ids, webhook_url, webhook_secret = values
        owner_ids = parse_owner_ids(owner_ids)
        guests = parse_guests(owner_ids, Webhook(webhook_url, webhook_secret))
        return cls(token, groq_key, owner_ids, webhook_url, webhook_secret, guests)


class Modes:
    """Выбранный режим каждого чата. Хранится в файле, потому что сайт с
    вебхуками засыпает и перезапускается между сообщениями."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.chosen: dict[str, str] = {}
        if path is None:
            return
        try:
            stored = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            LOG.warning("Не удалось прочитать режимы: %s", type(exc).__name__)
            return
        if isinstance(stored, dict):
            self.chosen = {chat: mode for chat, mode in stored.items() if isinstance(mode, str) and mode in MODE_NAMES}

    @classmethod
    def from_env(cls):
        return cls(Path(os.environ.get("BRIDGE_MODES_FILE", "").strip() or ".bridge-modes.json"))

    def get(self, chat_id: int, default: str) -> str:
        return self.chosen.get(str(chat_id), default)

    def set(self, chat_id: int, mode: str) -> bool:
        """Запоминает режим и сообщает, переживёт ли выбор перезапуск."""
        self.chosen[str(chat_id)] = mode
        if self.path is None:
            return False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            draft = self.path.with_name(self.path.name + ".tmp")
            draft.write_text(json.dumps(self.chosen))
            draft.replace(self.path)
        except OSError as exc:
            LOG.warning("Не удалось сохранить режимы: %s", type(exc).__name__)
            return False
        return True


class Denials:
    """Когда каждому постороннему последний раз ответили отказом. Хранится в
    файле, чтобы перезапуск сайта с вебхуками не возобновлял ответы."""

    def __init__(self, path: Path | None = None, cooldown: float = NO_ACCESS_COOLDOWN, clock=time.time):
        self.path = path
        self.cooldown = cooldown
        self.clock = clock
        self.notified: dict[str, float] = {}
        if path is None:
            return
        try:
            stored = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            LOG.warning("Не удалось прочитать отказы: %s", type(exc).__name__)
            return
        if isinstance(stored, dict):
            self.notified = {
                user: float(at) for user, at in stored.items()
                if isinstance(at, (int, float)) and not isinstance(at, bool) and math.isfinite(at)
            }

    @classmethod
    def from_env(cls):
        return cls(Path(os.environ.get("BRIDGE_DENIALS_FILE", "").strip() or ".bridge-denials.json"))

    def should_notify(self, user_id: int) -> bool:
        """Отмечает ответ и сообщает, пора ли снова написать этому человеку."""
        now = self.clock()
        last = self.notified.get(str(user_id))
        if last is not None and 0 <= now - last < self.cooldown:
            return False
        self.notified = {user: at for user, at in self.notified.items() if 0 <= now - at < self.cooldown}
        self.notified[str(user_id)] = now
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                draft = self.path.with_name(self.path.name + ".tmp")
                draft.write_text(json.dumps(self.notified))
                draft.replace(self.path)
            except OSError as exc:
                LOG.warning("Не удалось сохранить отказы: %s", type(exc).__name__)
        return True


def merge_keyboard(pr_url: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton(MERGE_BUTTON, callback_data=merge_callback(pr_url))]])


class Bridge:
    def __init__(
        self, config: Config, groq: AsyncGroq, http: httpx.AsyncClient,
        files: SiteFiles | None = None, modes: Modes | None = None,
        batch_delay: float = OWNER_BATCH_DELAY, denials: Denials | None = None,
    ):
        self.config = config
        self.groq = groq
        self.http = http
        # Без сайта с вебхуками гостю неоткуда скачать файл, и вложения не принимаются.
        self.files = files
        self.modes = modes or Modes()
        self.denials = denials or Denials()
        self.batch_delay = batch_delay
        self._batches: dict[int, _PendingBatch] = {}
        self._preparing: dict[int, int] = {}
        self._inflight: set[asyncio.Task] = set()

    async def authorized(self, message: Message) -> bool:
        user = message.from_user
        if message.chat.type != ChatType.PRIVATE or user is None or user.is_bot:
            return False
        if user.id in self.config.owner_ids:
            return True
        if user.id not in self.config.guests:
            if self.denials.should_notify(user.id):
                await message.reply_text(NO_ACCESS.format(user_id=user.id))
            else:
                LOG.info("Посторонний %s снова написал: отказ уже отправлен", user.id)
            return False
        if self.config.guests[user.id] is None:
            await message.reply_text(GUEST_PENDING)
            return False
        return True

    def webhook_for(self, user_id: int) -> Webhook:
        if user_id in self.config.owner_ids:
            return Webhook(self.config.webhook_url, self.config.webhook_secret)
        return self.config.guests[user_id]

    def destination(self, user_id: int) -> str:
        return " в Software Factory" if user_id in self.config.owner_ids else ""

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message and await self.authorized(update.message):
            LOG.info("Команда /start от %s: в вебхук не пересылается", update.message.from_user.id)
            destination = self.destination(update.message.from_user.id)
            await update.message.reply_text(
                f"Отправьте текст или голосовое сообщение — передам задачу{destination}. "
                f"Режим выбирается командой /mode, кнопка «{STATUS_BUTTON}» показывает, что сейчас в работе.",
                reply_markup=STATUS_KEYBOARD,
            )

    def mode(self, user_id: int) -> str:
        default = OWNER_DEFAULT_MODE if user_id in self.config.owner_ids else GUEST_DEFAULT_MODE
        return self.modes.get(user_id, default)

    async def show_modes(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message and await self.authorized(update.message):
            current = MODE_NAMES[self.mode(update.message.from_user.id)]
            await update.message.reply_text(
                f"Сейчас режим: {current}. Выберите режим для новых задач:",
                reply_markup=ReplyKeyboardMarkup([list(MODE_BUTTONS)], resize_keyboard=True, one_time_keyboard=True),
            )

    async def choose_mode(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message and await self.authorized(update.message):
            mode = MODE_BUTTONS[update.message.text]
            saved = self.modes.set(update.message.from_user.id, mode)
            LOG.info("Чат %s выбрал режим %s", update.message.from_user.id, mode)
            note = "" if saved else MODE_NOT_SAVED
            await update.message.reply_text(
                f"Режим: {MODE_NAMES[mode]}. Новые задачи пойдут в нём.{note}", reply_markup=STATUS_KEYBOARD,
            )

    async def show_id(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.message and await self.authorized(update.message):
            await update.message.reply_text(f"Ваш Telegram ID: {update.message.from_user.id}")

    async def transcribe(self, message: Message) -> str:
        if message.voice:
            media, name = message.voice, "voice.ogg"
        elif message.audio:
            media, name = message.audio, message.audio.file_name or "audio.mp3"
        else:
            media, name = message.video_note, "video.mp4"
        file = await media.get_file()
        data = await file.download_as_bytearray()
        result = await self.groq.audio.transcriptions.create(
            file=(name, bytes(data)), model="whisper-large-v3",
        )
        return result.text.strip()

    async def forward(self, webhook: Webhook, payload: dict):
        response = await self.http.post(
            webhook.url,
            headers={"X-Webhook-Secret": webhook.secret},
            json=payload,
        )
        LOG.info("Вебхук для чата %s ответил HTTP %s", payload["chat_id"], response.status_code)
        response.raise_for_status()

    async def guest_attachment(self, message: Message, name: str) -> dict | None:
        """Гостю нельзя отдавать file_id: без токена бота он бесполезен. Мост
        скачивает файл сам и передаёт ссылку на свой сайт."""
        if self.files is None:
            await message.reply_text(GUEST_NO_FILES)
            return None
        media = message.document or message.photo[-1]
        if (media.file_size or 0) > MAX_GUEST_FILE_BYTES:
            await message.reply_text(GUEST_FILE_TOO_BIG)
            return None
        try:
            file = await media.get_file()
            data = await file.download_as_bytearray()
        except TelegramError as exc:
            LOG.warning("Не удалось скачать файл гостя: %s", type(exc).__name__)
            await message.reply_text(GUEST_FILE_FAILED)
            return None
        url = self.files.save_private(message.chat.id, bytes(data))
        if url is None:
            await message.reply_text(GUEST_FILE_FAILED)
            return None
        return {"url": url, "file_name": name}

    async def confirm_merge(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Кнопка «Смержить» под ссылкой на PR: мост сам не мержит, а передаёт
        подтверждение владельца в Software Factory, как текстовую задачу."""
        query = update.callback_query
        message = query.message
        user = query.from_user
        if (
            message is None or message.chat.type != ChatType.PRIVATE
            or user.id not in self.config.owner_ids or message.chat.id != user.id
        ):
            await query.answer(MERGE_FORBIDDEN, show_alert=True)
            return
        url = merge_target(query.data)
        if url is None:
            await query.answer()
            return
        # Кнопка убирается до отправки, чтобы повторное нажатие не запросило мерж дважды:
        # у второго нажатия убрать уже нечего, и Telegram отвечает ошибкой.
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except TelegramError:
            await query.answer()
            return
        # Нажатие подтверждается сразу, а итог приходит сообщением в чат: устаревшее
        # нажатие Telegram подтвердить не даст, но мерж всё равно нужно передать.
        with contextlib.suppress(TelegramError):
            await query.answer()
        payload = {
            "source": "telegram",
            "kind": "merge",
            "chat_id": message.chat.id,
            "message_id": message.message_id,
            "from": user.username or user.full_name,
            "text": f"Мержь {url} (подтверждено кнопкой в Telegram)",
            "pr_url": url,
            "mode": self.mode(user.id),
        }
        try:
            await self.forward(self.webhook_for(user.id), payload)
        except httpx.HTTPError as exc:
            LOG.warning("Не удалось передать мерж: %s", type(exc).__name__)
            await query.edit_message_reply_markup(reply_markup=merge_keyboard(url))
            await message.reply_text(MERGE_FAILED, do_quote=True)
            return
        await message.reply_text(MERGE_SENT.format(url=url), do_quote=True, disable_web_page_preview=True)

    def payload(self, message: Message, kind: str, text: str) -> dict:
        sender = message.from_user
        return {
            "source": "telegram",
            "kind": kind,
            "chat_id": message.chat.id,
            "message_id": message.message_id,
            "from": sender.username or sender.full_name,
            "text": text,
            "mode": self.mode(sender.id),
        }

    async def deliver(self, message: Message, payload: dict, done: str, failed: str):
        try:
            await self.forward(self.webhook_for(message.from_user.id), payload)
        except httpx.HTTPError as exc:
            LOG.warning("Не удалось передать сообщение (%s): %s", payload["kind"], type(exc).__name__)
            await message.reply_text(f"{failed}{self.destination(message.from_user.id)}.")
        else:
            await message.reply_text(done, reply_markup=STATUS_KEYBOARD)

    async def ask_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.message
        if message and await self.authorized(message):
            await self.deliver(
                message, self.payload(message, "status", STATUS_REQUEST),
                "⏳ Спросил статус, ответ придёт сюда", "❌ Не удалось запросить статус",
            )

    async def react(self, message: Message):
        try:
            await message.set_reaction(OWNER_REACTION)
        except TelegramError as exc:
            LOG.warning("Не удалось поставить реакцию: %s", type(exc).__name__)

    def _build_batch_payload(self, chat_id: int, items: list[_BatchItem]) -> dict:
        last = items[-1]
        kinds = {item.kind for item in items}
        kind = items[0].kind if len(kinds) == 1 else "text"
        text = "\n\n".join(item.text for item in items if item.text)
        attachments = [attachment for item in items for attachment in item.attachments]
        payload = {
            "source": "telegram",
            "kind": kind,
            "chat_id": chat_id,
            "message_id": last.message.message_id,
            "from": last.sender_name,
            "text": text,
            "mode": last.mode,
        }
        if len(items) > 1:
            payload["message_ids"] = [item.message.message_id for item in items]
        if attachments:
            payload["attachments"] = attachments
        return payload

    async def _deliver_owner_batch(self, chat_id: int, items: list[_BatchItem]):
        last = items[-1]
        payload = self._build_batch_payload(chat_id, items)
        thinking = None
        try:
            thinking = await last.message.reply_text(THINKING_TEXT)
        except TelegramError as exc:
            LOG.warning("Не удалось отправить статус «Думаю»: %s", type(exc).__name__)
        else:
            if thinking is not None and isinstance(getattr(thinking, "message_id", None), int):
                payload["thinking_message_id"] = thinking.message_id

        try:
            await self.forward(self.webhook_for(last.user_id), payload)
        except httpx.HTTPError as exc:
            LOG.warning("Не удалось передать сообщение (%s): %s", payload["kind"], type(exc).__name__)
            error_text = f"❌ Не удалось передать задачу{self.destination(last.user_id)}."
            if thinking is not None:
                try:
                    await thinking.edit_text(error_text)
                    return
                except TelegramError:
                    pass
            with contextlib.suppress(TelegramError):
                await last.message.reply_text(error_text)

    def _schedule_batch(self, chat_id: int, batch: _PendingBatch):
        if batch.timer is not None:
            batch.timer.cancel()
        task = asyncio.create_task(self._flush_after_delay(chat_id, batch))
        batch.timer = task
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    def _pause_batch(self, chat_id: int):
        batch = self._batches.get(chat_id)
        if batch is not None and batch.timer is not None:
            batch.timer.cancel()
            batch.timer = None

    async def _flush_after_delay(self, chat_id: int, batch: _PendingBatch):
        try:
            await asyncio.sleep(self.batch_delay)
        except asyncio.CancelledError:
            return
        if self._batches.get(chat_id) is not batch or self._preparing.get(chat_id, 0) > 0:
            return
        del self._batches[chat_id]
        try:
            await self._deliver_owner_batch(chat_id, batch.items)
        except Exception as exc:
            LOG.error("Ошибка при отправке пакета чата %s: %s", chat_id, type(exc).__name__)

    async def enqueue_owner_item(self, item: _BatchItem):
        chat_id = item.message.chat.id
        if self.batch_delay <= 0:
            await self._deliver_owner_batch(chat_id, [item])
            return
        batch = self._batches.get(chat_id)
        if batch is None:
            batch = _PendingBatch()
            self._batches[chat_id] = batch
        batch.items.append(item)
        if self._preparing.get(chat_id, 0) == 0:
            self._schedule_batch(chat_id, batch)

    async def flush_all(self):
        pending = list(self._batches.items())
        self._batches.clear()
        for chat_id, batch in pending:
            if batch.timer is not None:
                batch.timer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await batch.timer
            await self._deliver_owner_batch(chat_id, batch.items)
        if self._inflight:
            await asyncio.gather(*list(self._inflight), return_exceptions=True)

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        message = update.message
        if not message or not await self.authorized(message):
            return
        sender = message.from_user
        is_owner = sender.id in self.config.owner_ids
        has_content = bool(
            message.text or message.caption or message.document or message.photo
            or message.voice or message.audio or message.video_note
        )
        if not has_content:
            return
        chat_id = message.chat.id
        if is_owner and self.batch_delay > 0:
            self._preparing[chat_id] = self._preparing.get(chat_id, 0) + 1
            self._pause_batch(chat_id)
        try:
            if is_owner:
                await self.react(message)

            payload = self.payload(message, "text", message.text or message.caption or "")
            if message.document or message.photo:
                media = message.document or message.photo[-1]
                name = (message.document.file_name or "document") if message.document else "photo.jpg"
                if sender.id in self.config.guests:
                    attachment = await self.guest_attachment(message, name)
                    if attachment is None:
                        return
                else:
                    attachment = {"file_id": media.file_id, "file_name": name}
                payload["attachments"] = [attachment]

            if message.voice or message.audio or message.video_note:
                try:
                    transcript = await self.transcribe(message)
                except Exception as exc:
                    LOG.warning("Не удалось распознать сообщение: %s", type(exc).__name__)
                    await message.reply_text("❌ Не удалось распознать голосовое сообщение.")
                    return
                if not transcript:
                    await message.reply_text("❌ В голосовом сообщении не удалось разобрать речь.")
                    return
                echo = f"🎙 {transcript}"
                text = f"{message.caption}\n\n{echo}" if message.caption else transcript
                payload.update(kind="voice", text=text)
                for chunk in split_text(echo):
                    await message.reply_text(chunk)
            elif not (payload["text"] or payload.get("attachments")):
                return

            if is_owner:
                item = _BatchItem(
                    message=message,
                    user_id=sender.id,
                    sender_name=sender.username or sender.full_name,
                    kind=payload["kind"],
                    text=payload["text"],
                    mode=payload["mode"],
                    attachments=payload.get("attachments", []),
                )
                await self.enqueue_owner_item(item)
                return

            await self.deliver(message, payload, "✅ Передал задачу", "❌ Не удалось передать задачу")
        finally:
            if is_owner and self.batch_delay > 0:
                remaining = self._preparing.get(chat_id, 0) - 1
                if remaining > 0:
                    self._preparing[chat_id] = remaining
                else:
                    self._preparing.pop(chat_id, None)
                    batch = self._batches.get(chat_id)
                    if batch is not None and batch.timer is None:
                        self._schedule_batch(chat_id, batch)


def build_application(config: Config) -> Application:
    groq = AsyncGroq(api_key=config.groq_key, timeout=60)
    http = httpx.AsyncClient(timeout=15)
    bridge = Bridge(
        config, groq, http, SiteFiles.from_env(), Modes.from_env(),
        batch_delay=parse_batch_delay(), denials=Denials.from_env(),
    )

    async def shutdown(application: Application):
        await bridge.flush_all()
        await groq.close()
        await http.aclose()

    async def log_error(update: object, context: ContextTypes.DEFAULT_TYPE):
        LOG.error("Ошибка Telegram: %s", type(context.error).__name__)

    application = Application.builder().token(config.token).post_shutdown(shutdown).build()
    application.add_handler(CommandHandler("start", bridge.start, filters.UpdateType.MESSAGE))
    application.add_handler(CommandHandler("id", bridge.show_id, filters.UpdateType.MESSAGE))
    application.add_handler(CommandHandler("mode", bridge.show_modes, filters.UpdateType.MESSAGE))
    application.add_handler(CommandHandler("status", bridge.ask_status, filters.UpdateType.MESSAGE))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.Text(list(MODE_BUTTONS)), bridge.choose_mode,
    ))
    application.add_handler(CallbackQueryHandler(bridge.confirm_merge, pattern=f"^{MERGE_PREFIX}"))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.Text([STATUS_BUTTON]), bridge.ask_status,
    ))
    application.add_handler(MessageHandler(filters.UpdateType.MESSAGE, bridge.handle_message))
    application.add_error_handler(log_error)
    return application


def main():
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load_dotenv()
    try:
        config = Config.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    build_application(config).run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY])


if __name__ == "__main__":
    main()

import re


def parse_owner_ids(value: str) -> tuple[int, ...]:
    try:
        ids = tuple(int(item.strip()) for item in value.split(","))
    except ValueError:
        ids = ()
    if not ids or any(user_id <= 0 for user_id in ids):
        raise ValueError("TELEGRAM_OWNER_ID должен содержать числовые ID через запятую.")
    return ids


def split_text(text: str, limit: int = 4096):
    start = length = 0
    for index, char in enumerate(text):
        size = 2 if ord(char) > 0xFFFF else 1
        if length + size > limit:
            yield text[start:index]
            start, length = index, 0
        length += size
    if start < len(text):
        yield text[start:]


PULL_REQUEST_URL = re.compile(r"https://github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)/?")
MERGE_BUTTON = "✅ Смержить"
MERGE_PREFIX = "merge:"
MERGE_CALLBACK = re.compile(rf"{MERGE_PREFIX}([\w.-]+)/([\w.-]+)/(\d+)")
# Больше Telegram не хранит в callback_data кнопки.
MAX_CALLBACK_BYTES = 64


def merge_callback(pr_url: str) -> str:
    """Данные кнопки «Смержить» для PR на GitHub."""
    match = PULL_REQUEST_URL.fullmatch(pr_url.strip())
    if not match:
        raise ValueError("Кнопка мержа принимает только ссылку вида https://github.com/<owner>/<repo>/pull/<номер>.")
    data = f"{MERGE_PREFIX}{match[1]}/{match[2]}/{match[3]}"
    if len(data.encode()) > MAX_CALLBACK_BYTES:
        raise ValueError("Название репозитория слишком длинное для кнопки Telegram.")
    return data


def merge_target(data: str) -> str | None:
    """Ссылка на PR из данных кнопки или None, если кнопка не про мерж."""
    match = MERGE_CALLBACK.fullmatch(data)
    return f"https://github.com/{match[1]}/{match[2]}/pull/{match[3]}" if match else None

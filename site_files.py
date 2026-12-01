import os
import secrets
import time
from pathlib import Path
from urllib.parse import quote


KEY = r"[A-Za-z0-9_-]{22,43}"
TTL = 24 * 60 * 60
DEFAULT_MAX_BYTES = 500 * 1024 * 1024


class SiteFiles:
    """Файлы на диске сайта с вебхуками. Файлы гостя лежат в его папке и
    отдаются только по его секрету; большие исходящие файлы отдаются по
    случайной ссылке. Всё удаляется через сутки, а общий объём ограничен."""

    def __init__(self, root: str, base_url: str, max_bytes: int = DEFAULT_MAX_BYTES):
        self.root = Path(root)
        self.base_url = base_url.rstrip("/")
        self.max_bytes = max_bytes

    @classmethod
    def from_env(cls):
        base_url = os.environ.get("SITE_PUBLIC_URL", "").strip()
        if not base_url:
            return None
        root = os.environ.get("SITE_FILES_DIR", "").strip() or ".site-files"
        return cls(root, base_url, int(os.environ.get("SITE_FILES_MAX_BYTES", "").strip() or DEFAULT_MAX_BYTES))

    def stored(self) -> list[Path]:
        return sorted((path for path in self.root.rglob("*") if path.is_file()), key=lambda path: path.stat().st_mtime)

    def expire(self):
        deadline = time.time() - TTL
        for path in self.stored():
            if path.stat().st_mtime < deadline:
                path.unlink(missing_ok=True)

    def make_room(self, size: int) -> bool:
        """Удаляет просроченные файлы, затем самые старые, пока не поместится новый.
        Загрузки, которые ещё принимаются, занимают место, но не вытесняются."""
        self.expire()
        files = [(path, path.stat().st_size) for path in self.stored()]
        total = sum(stored for _, stored in files)
        for path, stored in files:
            if total + size <= self.max_bytes:
                break
            if self.root / "tmp" not in path.parents:
                path.unlink(missing_ok=True)
                total -= stored
        return total + size <= self.max_bytes

    def new_path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return path

    def save_private(self, chat_id: int, data: bytes) -> str | None:
        if not self.make_room(len(data)):
            return None
        key = secrets.token_urlsafe(16)
        self.new_path("private", str(chat_id), key).write_bytes(data)
        return f"{self.base_url}/guest/{chat_id}/files/{key}"

    def private_path(self, chat_id: int, key: str) -> Path | None:
        return self.fresh(self.root / "private" / str(chat_id) / key)

    def temporary(self) -> Path:
        return self.new_path("tmp", secrets.token_urlsafe(16))

    def publish(self, upload: Path, name: str) -> str:
        """Переносит загруженный файл под случайную ссылку, которую знает только получатель."""
        key = secrets.token_urlsafe(32)
        upload.replace(self.new_path("public", key, name))
        return f"{self.base_url}/files/{key}/{quote(name)}"

    def public_path(self, key: str, name: str) -> Path | None:
        if name != Path(name).name or name in (".", ".."):
            return None
        return self.fresh(self.root / "public" / key / name)

    @staticmethod
    def fresh(path: Path) -> Path | None:
        try:
            return path if path.is_file() and path.stat().st_mtime >= time.time() - TTL else None
        except OSError:
            return None

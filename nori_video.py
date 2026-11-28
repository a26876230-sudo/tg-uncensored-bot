import asyncio
import logging
import re
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import imageio_ffmpeg


DEFAULT_VIDEO_MODEL = "fal-ai/wan/v2.2-a14b/text-to-video"
LOG = logging.getLogger(__name__)
QUEUE_URL = "https://queue.fal.run"
POLL_INTERVAL = 3
VIDEO_TIMEOUT = 240
CANCEL_TIMEOUT = 5
MAX_VIDEO_BYTES = 45_000_000
MAX_CHECK_FRAMES = 10
VIDEO_COMMAND = re.compile(r"^/video(?:@([a-z0-9_]+))?(?=\s|$)\s*(.*)$", re.IGNORECASE | re.DOTALL)
VIDEO_REQUEST = re.compile(
    r"^(?:можешь\s+(?:ли\s+)?)?(?:(?:сделай|сгенерируй|создай)(?:те)?|сделать|сгенерировать|создать)"
    r"(?:\s+(?:мне|пожалуйста))?\s+видео(?=\W|$)[\s:,.!?–—-]*(.*)$",
    re.IGNORECASE | re.DOTALL,
)


class VideoError(Exception):
    pass


class VideoRefused(VideoError):
    pass


def response_object(response: httpx.Response) -> dict:
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise VideoError
    return data


def queue_link(value: object, suffix: str) -> httpx.URL:
    if not isinstance(value, str):
        raise VideoError
    url = httpx.URL(value)
    if (url.scheme != "https" or url.host != "queue.fal.run" or url.port is not None
            or url.userinfo or not url.path.endswith(suffix)):
        raise VideoError
    return url


async def generate_video(
    http: httpx.AsyncClient, key: str, model: str, prompt: str, *,
    strict: bool, on_submitted: Callable[[], None] | None = None,
) -> bytes:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_.-]+)+", model) or {"..", "."} & set(model.split("/")):
        raise VideoError
    headers = {"Authorization": f"Key {key}"}
    cancel_url = None
    try:
        async with asyncio.timeout(VIDEO_TIMEOUT):
            submission = await http.post(f"{QUEUE_URL}/{model}", headers=headers, json={
                "prompt": prompt, "enable_safety_checker": strict, "enable_output_safety_checker": strict,
            })
            submission.raise_for_status()
            try:
                job = response_object(submission)
                job_id = job.get("request_id")
                if not isinstance(job_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
                    raise VideoError
                cancel_suffix = f"/requests/{job_id}/cancel"
                cancel_url = httpx.URL(f"{QUEUE_URL}/{model}{cancel_suffix}")
                if "cancel_url" in job:
                    cancel_url = queue_link(job["cancel_url"], cancel_suffix)
                result_url = queue_link(job.get("response_url"), f"/requests/{job_id}")
                if "cancel_url" not in job:
                    cancel_url = result_url.copy_with(path=result_url.path + "/cancel")
                status_url = queue_link(job.get("status_url"), f"/requests/{job_id}/status")
            finally:
                if on_submitted is not None:
                    on_submitted()
            while True:
                status = response_object(await http.get(status_url, headers=headers)).get("status")
                if status == "COMPLETED":
                    cancel_url = None
                    break
                if status not in ("IN_QUEUE", "IN_PROGRESS"):
                    raise VideoError
                await asyncio.sleep(POLL_INTERVAL)
            result = await http.get(result_url, headers=headers)
            if strict and result.status_code == 422:
                raise VideoRefused
            return await download_video(http, response_object(result).get("video"))
    finally:
        if cancel_url is not None:
            try:
                async with asyncio.timeout(CANCEL_TIMEOUT):
                    response = await http.put(cancel_url, headers=headers, follow_redirects=False)
                    response.raise_for_status()
            except (TimeoutError, httpx.HTTPError) as exc:
                LOG.warning("Не удалось отменить задание fal.ai: %s", type(exc).__name__)


async def download_video(http: httpx.AsyncClient, video: object) -> bytes:
    if not isinstance(video, dict) or not isinstance(video.get("url"), str):
        raise VideoError
    url = httpx.URL(video["url"])
    cdn = (url.host.endswith(".fal.media") or url.host == "fal.media"
           or (url.host == "storage.googleapis.com" and url.path.startswith("/falserverless/")))
    if not cdn or url.scheme != "https" or url.port is not None or url.userinfo:
        raise VideoError
    data = bytearray()
    async with http.stream("GET", url, follow_redirects=False) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > MAX_VIDEO_BYTES:
                raise VideoError
            data.extend(chunk)
    if data[4:8] != b"ftyp":
        raise VideoError
    return bytes(data)


async def prepare_video_review(video: bytes) -> tuple[bytes, list[bytes]]:
    with TemporaryDirectory() as directory:
        path = Path(directory)
        source, silent = path / "original.mp4", path / "silent.mp4"
        source.write_bytes(video)
        try:
            proc = await asyncio.create_subprocess_exec(
                imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
                "-protocol_whitelist", "file", "-f", "mov", "-i", str(source),
                "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1",
                "-an", "-sn", "-dn", "-c:v", "copy", "-movflags", "+faststart", str(silent),
                "-map", "0:v:0", "-vf", "fps=1:start_time=0,scale=512:512:force_original_aspect_ratio=decrease",
                "-frames:v", str(MAX_CHECK_FRAMES + 1), str(path / "frame-%02d.png"),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                async with asyncio.timeout(25):
                    returncode = await proc.wait()
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
            frames = sorted(path.glob("frame-*.png"))
            if returncode or not 1 <= len(frames) <= MAX_CHECK_FRAMES or silent.stat().st_size > MAX_VIDEO_BYTES:
                raise VideoRefused
            return silent.read_bytes(), [frame.read_bytes() for frame in frames]
        except (OSError, RuntimeError, TimeoutError) as exc:
            raise VideoRefused from exc

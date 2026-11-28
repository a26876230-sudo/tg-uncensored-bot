import asyncio
import subprocess

import httpx
import imageio_ffmpeg
import pytest

from nori_video import DEFAULT_VIDEO_MODEL, VideoError, VideoRefused, generate_video, prepare_video_review


def test_fal_client_does_not_follow_queue_link_to_other_host():
    requests = []

    def api(request):
        requests.append(str(request.url))
        return httpx.Response(200, json={
            "request_id": "mock-job",
            "response_url": "https://elsewhere.example/requests/mock-job",
            "status_url": "https://elsewhere.example/requests/mock-job/status",
        })

    async def generate():
        async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as client:
            await generate_video(client, "test-key", DEFAULT_VIDEO_MODEL, "кот", strict=True)

    with pytest.raises(VideoError):
        asyncio.run(generate())
    assert requests == [f"https://queue.fal.run/{DEFAULT_VIDEO_MODEL}"]


def test_review_samples_video_and_removes_audio(tmp_path):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    source = tmp_path / "source.mp4"
    subprocess.run([
        exe, "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=8:d=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest", str(source),
    ], check=True, timeout=10)
    silent, frames = asyncio.run(prepare_video_review(source.read_bytes()))
    assert len(frames) == 3
    assert all(frame.startswith(b"\x89PNG\r\n\x1a\n") for frame in frames)
    result = tmp_path / "result.mp4"
    result.write_bytes(silent)
    metadata = subprocess.run(
        [exe, "-hide_banner", "-i", str(result)], capture_output=True, timeout=10,
    ).stderr
    assert b"Video:" in metadata
    assert b"Audio:" not in metadata


def test_review_refuses_undecodable_mp4():
    with pytest.raises(VideoRefused):
        asyncio.run(prepare_video_review(b"\x00\x00\x00\x18ftypmp42"))

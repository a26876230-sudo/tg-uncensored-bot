import asyncio
import subprocess

import httpx
import imageio_ffmpeg
import pytest

from nori_video import DEFAULT_VIDEO_MODEL, VideoError, VideoRefused, generate_video, prepare_video_review


def test_fal_client_does_not_follow_queue_link_to_other_host():
    requests = []

    def api(request):
        requests.append((request.method, str(request.url)))
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(200, json={
            "request_id": "mock-job",
            "response_url": "https://elsewhere.example/requests/mock-job",
            "status_url": "https://elsewhere.example/requests/mock-job/status",
            "cancel_url": "https://elsewhere.example/requests/mock-job/cancel",
        })

    async def generate():
        async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as client:
            await generate_video(client, "test-key", DEFAULT_VIDEO_MODEL, "кот", strict=True)

    with pytest.raises(VideoError):
        asyncio.run(generate())
    endpoint = f"https://queue.fal.run/{DEFAULT_VIDEO_MODEL}"
    assert requests == [("POST", endpoint), ("PUT", endpoint + "/requests/mock-job/cancel")]


@pytest.mark.parametrize("failure", ["timeout", "status", "cancelled"])
def test_fal_abandoned_job_is_cancelled(failure, monkeypatch, caplog):
    job = "https://queue.fal.run/fal-ai/wan/requests/mock-job"
    requests = []
    monkeypatch.setattr("nori_video.VIDEO_TIMEOUT", 0.05 if failure == "timeout" else 15)

    async def generate():
        status_requested = asyncio.Event()

        async def api(request):
            requests.append((request.method, str(request.url)))
            assert request.headers["Authorization"] == "Key test-key"
            if request.method == "POST":
                return httpx.Response(200, json={
                    "request_id": "mock-job", "response_url": job,
                    "status_url": job + "/status", "cancel_url": job + "/cancel",
                })
            if request.method == "PUT":
                return httpx.Response(503 if failure == "status" else 200)
            status_requested.set()
            if failure == "status":
                return httpx.Response(200, json={"status": "UNEXPECTED"})
            await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as client:
            task = asyncio.create_task(generate_video(client, "test-key", DEFAULT_VIDEO_MODEL, "кот", strict=True))
            if failure == "cancelled":
                await status_requested.wait()
                task.cancel()
            await task

    expected = {"timeout": TimeoutError, "status": VideoError, "cancelled": asyncio.CancelledError}[failure]
    with pytest.raises(expected):
        asyncio.run(generate())
    assert requests == [
        ("POST", f"https://queue.fal.run/{DEFAULT_VIDEO_MODEL}"), ("GET", job + "/status"), ("PUT", job + "/cancel"),
    ]
    if failure == "status":
        assert "Не удалось отменить задание fal.ai: HTTPStatusError" in caplog.text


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

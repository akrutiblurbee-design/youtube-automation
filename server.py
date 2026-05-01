from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse

from main import run_pipeline
from video_workspace import get_video_workspace_paths


BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PIPELINE_LOG_PATH = BASE_DIR / "pipeline.log"
MAX_UI_SHORTS = 20
PROCESS_DELAY_SECONDS = 5

app = FastAPI(title="Shorts Viral Pipeline UI")
log = logging.getLogger("server")


if sys.platform.startswith("win"):
    # Required for asyncio subprocess support on Windows.
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


class QueueLogHandler(logging.Handler):
    def __init__(self, queue: asyncio.Queue[str]) -> None:
        super().__init__()
        self.queue = queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(self.format(record))
        except Exception:
            pass


def _sse_event(payload: dict[str, Any]) -> dict[str, str]:
    return {"data": json.dumps(payload, ensure_ascii=False)}


def _latest_pipeline_output_file() -> Path:
    output_files = sorted(
        OUTPUTS_DIR.glob("pipeline_output_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not output_files:
        raise FileNotFoundError(
            "No pipeline output file found in outputs/ (pipeline_output_*.json)."
        )
    return output_files[0]


def _extract_shorts(payload: dict[str, Any]) -> list[dict[str, str]]:
    processed = payload.get("processed_shorts", [])
    ranked_top = payload.get("ranked", {}).get("top_shorts", [])

    # Prefer processed shorts (full dataset), fallback to ranked top list.
    source: list[dict[str, Any]] = []
    if isinstance(processed, list) and processed:
        source = [item for item in processed if isinstance(item, dict)]
    elif isinstance(ranked_top, list):
        source = [item for item in ranked_top if isinstance(item, dict)]

    filtered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in source:
        video_id = str(item.get("video_id", "")).strip()
        scene_description = str(item.get("scene_description", "")).strip()
        if not scene_description:
            fallback = str(item.get("description", "")).strip() or str(item.get("title", "")).strip()
            scene_description = fallback[:320].strip()
        if not video_id or not scene_description or video_id in seen:
            continue
        seen.add(video_id)
        filtered.append(item)

    # Keep only top N for UI cards.
    filtered.sort(
        key=lambda item: (
            float(item.get("views_per_hour", 0) or 0),
            float(item.get("viral_score", 0) or 0),
            int(item.get("views", 0) or 0),
        ),
        reverse=True,
    )
    top_shorts = filtered[:MAX_UI_SHORTS]

    results: list[dict[str, str]] = []
    for rank, item in enumerate(top_shorts, start=1):
        scene_description = str(item.get("scene_description", "")).strip()
        if not scene_description:
            fallback = str(item.get("description", "")).strip() or str(item.get("title", "")).strip()
            scene_description = fallback[:320].strip()
        results.append(
            {
                "rank": str(rank),
                "video_id": str(item.get("video_id", "")).strip(),
                "title": str(item.get("title", "")).strip(),
                "scene_description": scene_description,
            }
        )
    return results


def _payload_contains_video_id(payload: dict[str, Any], video_id: str) -> bool:
    processed = payload.get("processed_shorts", [])
    ranked_top = payload.get("ranked", {}).get("top_shorts", [])
    candidates: list[dict[str, Any]] = []

    if isinstance(processed, list):
        candidates.extend([item for item in processed if isinstance(item, dict)])
    if isinstance(ranked_top, list):
        candidates.extend([item for item in ranked_top if isinstance(item, dict)])

    for candidate in candidates:
        if str(candidate.get("video_id", "")).strip() == video_id:
            return True
    return False


def _video_exists_in_outputs(video_id: str) -> bool:
    if not OUTPUTS_DIR.exists():
        return False

    output_files = sorted(
        OUTPUTS_DIR.glob("pipeline_output_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for output_file in output_files:
        try:
            payload = json.loads(output_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if _payload_contains_video_id(payload, video_id):
            return True
    return False


async def _ensure_video_available_for_generation(
    video_id: str, request: Request
) -> AsyncGenerator[dict[str, str], None]:
    if _video_exists_in_outputs(video_id):
        yield _sse_event(
            {
                "type": "log",
                "message": (
                    f"Video ID '{video_id}' found in existing pipeline output JSON. "
                    "Continuing generation."
                ),
            }
        )
        return

    yield _sse_event(
        {
            "type": "log",
            "message": (
                f"Video ID '{video_id}' not found in output JSON. "
                "Running fetch pipeline for this video first."
            ),
        }
    )

    log_queue: asyncio.Queue[str] = asyncio.Queue()
    handler = QueueLogHandler(log_queue)
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    )

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    task = asyncio.create_task(run_pipeline(video_id=video_id))

    try:
        while True:
            if await request.is_disconnected():
                task.cancel()
                break
            if task.done() and log_queue.empty():
                break
            try:
                line = await asyncio.wait_for(log_queue.get(), timeout=0.4)
                yield _sse_event({"type": "log", "message": line})
            except asyncio.TimeoutError:
                continue

        await task
    finally:
        root_logger.removeHandler(handler)

    if not _video_exists_in_outputs(video_id):
        raise ValueError(
            f"Video ID '{video_id}' still not found in output JSON after pipeline run."
        )

    yield _sse_event(
        {
            "type": "log",
            "message": (
                f"Saved pipeline output JSON for video ID '{video_id}'. "
                "Starting generation stages."
            ),
        }
    )


async def _stream_subprocess(
    stage: str, command: list[str]
) -> AsyncGenerator[dict[str, str], None]:
    yield _sse_event({"type": "stage", "stage": stage})
    yield _sse_event({"type": "log", "stage": stage, "message": f"Running: {' '.join(command)}"})
    log.info("[%s] Running: %s", stage, " ".join(command))

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(BASE_DIR),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except NotImplementedError:
        log.warning(
            "[%s] Active event loop does not support asyncio subprocesses; "
            "falling back to threaded subprocess execution.",
            stage,
        )
        async for event in _stream_subprocess_threaded(stage=stage, command=command):
            yield event
        return
    assert process.stdout is not None

    while True:
        line = await process.stdout.readline()
        if not line:
            break
        message = line.decode("utf-8", errors="replace").rstrip()
        if message:
            log.info("[%s] %s", stage, message)
            yield _sse_event({"type": "log", "stage": stage, "message": message})

    return_code = await process.wait()
    log.info("[%s] Completed with exit code %d", stage, return_code)
    if return_code != 0:
        raise RuntimeError(f"Stage '{stage}' failed with exit code {return_code}.")


async def _stream_subprocess_threaded(
    stage: str, command: list[str]
) -> AsyncGenerator[dict[str, str], None]:
    """
    Stream subprocess output even when asyncio subprocess transports are unavailable.
    """
    output_queue: asyncio.Queue[str | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    return_code_holder = {"code": 1}

    def _worker() -> None:
        try:
            process = subprocess.Popen(
                command,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                bufsize=1,
            )
        except OSError as exc:
            return_code_holder["code"] = 127
            loop.call_soon_threadsafe(
                output_queue.put_nowait,
                f"Failed to start stage '{stage}': {exc}",
            )
            loop.call_soon_threadsafe(output_queue.put_nowait, None)
            return

        if process.stdout is not None:
            for raw_line in process.stdout:
                loop.call_soon_threadsafe(output_queue.put_nowait, raw_line.rstrip())
            process.stdout.close()
        return_code_holder["code"] = process.wait()
        loop.call_soon_threadsafe(output_queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    while True:
        line = await output_queue.get()
        if line is None:
            break
        if not line:
            continue
        log.info("[%s] %s", stage, line)
        yield _sse_event({"type": "log", "stage": stage, "message": line})

    return_code = return_code_holder["code"]
    log.info("[%s] Completed with exit code %d", stage, return_code)
    if return_code != 0:
        raise RuntimeError(f"Stage '{stage}' failed with exit code {return_code}.")


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/start-fetch")
async def start_fetch(request: Request) -> EventSourceResponse:
    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        log_queue: asyncio.Queue[str] = asyncio.Queue()
        handler = QueueLogHandler(log_queue)
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
        )
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)

        task = asyncio.create_task(run_pipeline())
        try:
            while True:
                if await request.is_disconnected():
                    break
                if task.done() and log_queue.empty():
                    break
                try:
                    line = await asyncio.wait_for(log_queue.get(), timeout=0.4)
                    yield _sse_event({"type": "log", "message": line})
                except asyncio.TimeoutError:
                    continue

            await task

            latest_file = _latest_pipeline_output_file()
            payload = json.loads(latest_file.read_text(encoding="utf-8"))
            shorts = _extract_shorts(payload)
            yield _sse_event({"type": "done", "shorts": shorts})
        except Exception as exc:
            yield _sse_event({"type": "error", "message": str(exc)})
        finally:
            root_logger.removeHandler(handler)

    return EventSourceResponse(event_generator())


@app.post("/api/generate/{video_id}")
async def generate_video(video_id: str, request: Request) -> EventSourceResponse:
    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        normalized_video_id = video_id.strip()
        if not normalized_video_id:
            yield _sse_event({"type": "error", "message": "videoID is required."})
            return

        workspace_paths = get_video_workspace_paths(video_id=normalized_video_id)
        output_video_path = workspace_paths["full_video"]
        steps: list[tuple[str, list[str]]] = [
            (
                "prompt_gen",
                [
                    sys.executable,
                    "-u",
                    "prompt_generator.py",
                    "--video-id",
                    normalized_video_id,
                ],
            ),
            (
                "image_gen",
                [
                    sys.executable,
                    "-u",
                    "generate_scene_images.py",
                    "--video-id",
                    normalized_video_id,
                ],
            ),
            (
                "clip_gen",
                [
                    sys.executable,
                    "-u",
                    "generate_video_clips.py",
                    "--video-id",
                    normalized_video_id,
                ],
            ),
            (
                "join",
                [
                    sys.executable,
                    "-u",
                    "join_video_clips.py",
                    "--video-id",
                    normalized_video_id,
                    "--output",
                    str(output_video_path),
                ],
            ),
        ]

        try:
            async for event in _ensure_video_available_for_generation(
                video_id=normalized_video_id, request=request
            ):
                yield event

            for step_idx, (stage, command) in enumerate(steps, start=1):
                if await request.is_disconnected():
                    break
                async for event in _stream_subprocess(stage=stage, command=command):
                    yield event
                if step_idx < len(steps):
                    yield _sse_event(
                        {
                            "type": "log",
                            "stage": stage,
                            "message": (
                                f"Sleeping {PROCESS_DELAY_SECONDS}s before next stage..."
                            ),
                        }
                    )
                    await asyncio.sleep(PROCESS_DELAY_SECONDS)

            if not output_video_path.exists():
                raise FileNotFoundError(
                    f"Generation completed, but output file was not found: {output_video_path}"
                )
            music_track_path = workspace_paths["audio"] / "musicful_track.mp3"
            full_audio_path = workspace_paths["full_audio"]
            yield _sse_event(
                {
                    "type": "done",
                    "video_path": output_video_path.as_posix(),
                    "music_track_path": (
                        music_track_path.as_posix() if music_track_path.exists() else ""
                    ),
                    "full_audio_path": (
                        full_audio_path.as_posix() if full_audio_path.exists() else ""
                    ),
                }
            )
        except Exception as exc:
            yield _sse_event({"type": "error", "message": str(exc)})

    return EventSourceResponse(event_generator())


@app.get("/api/video/{video_id}")
async def get_video(video_id: str) -> FileResponse:
    workspace_paths = get_video_workspace_paths(video_id=video_id)
    video_path = workspace_paths["full_video"]
    if not video_path.exists():
        legacy_path = BASE_DIR / "clips" / video_id / "full_video.mp4"
        if legacy_path.exists():
            video_path = legacy_path
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=video_path.name,
    )


@app.get("/api/logs/stream")
async def stream_logs(request: Request) -> EventSourceResponse:
    async def event_generator() -> AsyncGenerator[dict[str, str], None]:
        PIPELINE_LOG_PATH.touch(exist_ok=True)
        with PIPELINE_LOG_PATH.open("r", encoding="utf-8", errors="replace") as file_obj:
            file_obj.seek(0, os.SEEK_END)
            while True:
                if await request.is_disconnected():
                    break
                line = file_obj.readline()
                if line:
                    yield _sse_event({"type": "log", "message": line.rstrip()})
                else:
                    await asyncio.sleep(0.4)

    return EventSourceResponse(event_generator())

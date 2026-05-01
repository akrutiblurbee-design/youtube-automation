#!/usr/bin/env python3
"""
Generate scene-wise video clips from saved scene images using Gemini Veo.

Output layout:
  clips/<video_id>/
    - clip_scene_001.mp4
    - clip_scene_002.mp4
    - ...
    - clip_generation_log.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError
from google.genai import types
from video_workspace import get_video_workspace_paths


load_dotenv()

MODEL = os.getenv("VEO_MODEL", "veo-3.1-lite-generate-preview")
DEFAULT_FALLBACK_MODEL = os.getenv("VEO_FALLBACK_MODEL", "veo-3.1-generate-preview")
DEFAULT_FRAMES_ROOT = Path("outputs")
DEFAULT_PROMPTS_ROOT = Path("prompts")
DEFAULT_CLIPS_ROOT = Path("clips")
SCENE_IMAGE_PATTERN = "scene_*.png"
PROCESS_DELAY_SECONDS = 5
DEFAULT_MODEL_CANDIDATES = (
    DEFAULT_FALLBACK_MODEL,
    "veo-3.1-lite-generate-preview",
)


class ApiAccessDeniedError(RuntimeError):
    """Raised when the active project/key has no access to video generation."""


def _find_latest_scene_images_dir(frames_root: Path) -> Path:
    if not frames_root.exists():
        raise FileNotFoundError(f"Frames root directory not found: {frames_root}")

    candidates: list[Path] = []
    for child in frames_root.iterdir():
        if not child.is_dir():
            continue
        if any(child.glob(SCENE_IMAGE_PATTERN)):
            candidates.append(child)

    if not candidates:
        raise FileNotFoundError(
            f"No scene image directory found under '{frames_root}' "
            f"(expected files like {SCENE_IMAGE_PATTERN})."
        )

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_scene_images_dir_by_video_id(frames_root: Path, video_id: str) -> Path:
    workspace_scenes_dir = get_video_workspace_paths(video_id=video_id)["scenes"]
    if workspace_scenes_dir.exists() and any(workspace_scenes_dir.glob(SCENE_IMAGE_PATTERN)):
        return workspace_scenes_dir

    if not frames_root.exists():
        raise FileNotFoundError(f"Frames root directory not found: {frames_root}")

    candidates = sorted(
        (
            path for path in frames_root.glob(f"scene_prompts_{video_id}_*")
            if path.is_dir() and any(path.glob(SCENE_IMAGE_PATTERN))
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No scene image directory found for videoID '{video_id}' in '{frames_root}' "
            f"(expected folders like scene_prompts_{video_id}_* with {SCENE_IMAGE_PATTERN})."
        )
    return candidates[0]


def _find_latest_prompts_file(prompts_root: Path) -> Path:
    if not prompts_root.exists():
        raise FileNotFoundError(f"Prompts directory not found: {prompts_root}")

    prompt_files = sorted(
        prompts_root.glob("scene_prompts_*.txt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not prompt_files:
        raise FileNotFoundError(
            f"No prompt file found in '{prompts_root}' (scene_prompts_*.txt)."
        )
    return prompt_files[0]


def _find_prompts_file_by_video_id(prompts_root: Path, video_id: str) -> Path:
    workspace_prompts_dir = get_video_workspace_paths(video_id=video_id)["prompts"]
    workspace_prompt_files = sorted(
        workspace_prompts_dir.glob("scene_prompts_*.txt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if workspace_prompt_files:
        return workspace_prompt_files[0]

    if not prompts_root.exists():
        raise FileNotFoundError(f"Prompts directory not found: {prompts_root}")

    prompt_files = sorted(
        prompts_root.glob(f"scene_prompts_{video_id}_*.txt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not prompt_files:
        raise FileNotFoundError(
            f"No prompt file found for videoID '{video_id}' in '{prompts_root}' "
            f"(expected scene_prompts_{video_id}_*.txt)."
        )
    return prompt_files[0]


def _extract_video_id(prompts_file: Path, explicit_video_id: str | None) -> str:
    if explicit_video_id:
        return explicit_video_id.strip()

    stem = prompts_file.stem
    # Legacy: scene_prompts_<video_id>_<timestamp>
    match = re.match(r"scene_prompts_(.+)_\d{8}_\d{6}$", stem)
    if match:
        return match.group(1)

    # Fallback if filename does not match expected format
    return f"video_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _scene_number_from_name(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    if not match:
        return 0
    return int(match.group(1))


def _parse_scene_prompts(prompts_file: Path) -> dict[int, str]:
    text = prompts_file.read_text(encoding="utf-8")
    scene_prompts: dict[int, str] = {}

    # Supports:
    # [SCENE 1]
    # Prompt text...
    pattern = re.compile(
        r"\[SCENE\s*(\d+)\]\s*(.+?)(?=\n\[SCENE|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    matches = pattern.findall(text)
    if matches:
        for num, prompt in matches:
            prompt_text = " ".join(prompt.strip().split())
            if prompt_text:
                scene_prompts[int(num)] = prompt_text
        return scene_prompts

    # Fallback: numbered list
    numbered = re.findall(r"(\d+)[.)]\s+(.+?)(?=\n\d+[.)]|\Z)", text, re.DOTALL)
    for num, prompt in numbered:
        prompt_text = " ".join(prompt.strip().split())
        if prompt_text:
            scene_prompts[int(num)] = prompt_text

    return scene_prompts


def _build_fallback_prompt(scene_number: int) -> str:
    return (
        f"Animate this preschool-friendly scene {scene_number} into a short, vivid clip. "
        "Preserve character consistency from the source frame, keep smooth camera motion, "
        "gentle subject movement, bright lighting, and clean cinematic quality."
    )


def _poll_operation(
    client: genai.Client,
    operation: Any,
    poll_seconds: int,
) -> Any:
    while not operation.done:
        time.sleep(poll_seconds)
        operation = client.operations.get(operation=operation)
    return operation


def _extract_operation_error(operation: Any) -> str:
    error = getattr(operation, "error", None)
    if not error:
        return ""
    if isinstance(error, dict):
        code = error.get("code")
        message = error.get("message")
        if code and message:
            return f"{code}: {message}"
        if message:
            return str(message)
    return str(error)


def _save_generated_video(
    client: genai.Client,
    generated_video: types.GeneratedVideo,
    output_path: Path,
) -> None:
    video_obj = generated_video.video
    if video_obj is None:
        raise RuntimeError("No video object found in generated response.")

    data = client.files.download(file=video_obj)
    if not data:
        raise RuntimeError("Video download returned empty data.")

    output_path.write_bytes(data)


def _extract_client_error_message(exc: Exception) -> str:
    if isinstance(exc, ClientError):
        payload = getattr(exc, "response_json", None)
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if message:
                    return str(message)
    return str(exc)


def _is_model_not_found_error(exc: Exception) -> bool:
    if not isinstance(exc, ClientError):
        return False
    message = _extract_client_error_message(exc).lower()
    return "not found" in message and "model" in message


def _is_permission_denied_error(exc: Exception) -> bool:
    if not isinstance(exc, ClientError):
        return False
    message = _extract_client_error_message(exc).lower()
    return "permission_denied" in message or "denied access" in message


def _build_permission_denied_message(model_name: str) -> str:
    return (
        f"Permission denied for video generation model '{model_name}'. "
        "Your Google Cloud project/key does not currently have Veo access. "
        "Use a project with approved access (or request access/support), then retry."
    )


def _list_video_generation_models(client: genai.Client) -> list[str]:
    names: list[str] = []
    try:
        models = client.models.list()
    except Exception:
        return names

    for model in models:
        model_name = getattr(model, "name", "") or ""
        methods = getattr(model, "supported_generation_methods", None) or []
        method_set = {str(method) for method in methods}
        if "predictLongRunning" in method_set:
            # Normalize to short name (e.g. models/veo-3... -> veo-3...)
            names.append(model_name.split("/")[-1])
    return sorted(set(names))


def _resolve_model(client: genai.Client, requested_model: str) -> str:
    available_models = _list_video_generation_models(client)
    if not available_models:
        return requested_model
    if requested_model in available_models:
        return requested_model
    raise RuntimeError(
        f"Requested model '{requested_model}' is unavailable for video generation. "
        f"Available models: {', '.join(available_models)}"
    )


def _build_model_candidates(primary_model: str) -> list[str]:
    candidates: list[str] = []
    for model_name in (primary_model, *DEFAULT_MODEL_CANDIDATES):
        if model_name and model_name not in candidates:
            candidates.append(model_name)
    return candidates


def _call_generate_videos_with_fallbacks(
    *,
    client: genai.Client,
    model_name: str,
    prompt: str,
    frame_path: Path,
    duration_seconds: int,
    aspect_ratio: str,
    resolution: str,
) -> tuple[Any, str, bool]:
    config_with_audio = types.GenerateVideosConfig(
        number_of_videos=1,
        duration_seconds=duration_seconds,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        generate_audio=True,
    )
    config_without_audio = types.GenerateVideosConfig(
        number_of_videos=1,
        duration_seconds=duration_seconds,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
    )
    image = types.Image.from_file(location=str(frame_path))
    # Always have a deterministic local fallback chain even if list_models is unavailable.
    unique_candidates = _build_model_candidates(model_name)

    last_exception: Exception | None = None
    for model_index, active_model in enumerate(unique_candidates):
        audio_enabled = True
        while True:
            config = config_with_audio if audio_enabled else config_without_audio
            try:
                operation = client.models.generate_videos(
                    model=active_model,
                    prompt=prompt,
                    image=image,
                    config=config,
                )
                return operation, active_model, audio_enabled
            except ValueError as exc:
                if (
                    audio_enabled
                    and "generate_audio parameter is not supported in Gemini API" in str(exc)
                ):
                    print("Audio flag is not supported by current Gemini route; retrying without it.")
                    audio_enabled = False
                    continue
                raise
            except ClientError as exc:
                if _is_permission_denied_error(exc):
                    raise ApiAccessDeniedError(
                        _build_permission_denied_message(active_model)
                    ) from exc
                if (
                    _is_model_not_found_error(exc)
                    and model_index < len(unique_candidates) - 1
                ):
                    next_model = unique_candidates[model_index + 1]
                    print(
                        f"Model '{active_model}' is unavailable for video generation; "
                        f"retrying with '{next_model}'."
                    )
                    last_exception = exc
                    break
                raise

    if last_exception is not None:
        raise last_exception
    raise RuntimeError("Failed to initialize any candidate video generation model.")


def generate_clips(
    *,
    frames_dir: Path,
    prompts_file: Path,
    clips_root: Path,
    video_id: str,
    duration_seconds: int,
    aspect_ratio: str,
    resolution: str,
    poll_seconds: int,
) -> Path:
    client = genai.Client()
    scene_prompts = _parse_scene_prompts(prompts_file)
    scene_images = sorted(
        frames_dir.glob(SCENE_IMAGE_PATTERN),
        key=_scene_number_from_name,
    )
    if not scene_images:
        raise FileNotFoundError(f"No scene images found in {frames_dir}")

    workspace_clips_dir = get_video_workspace_paths(video_id=video_id)["clips"]
    out_dir = workspace_clips_dir if clips_root == DEFAULT_CLIPS_ROOT else clips_root / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_model = _resolve_model(client, MODEL)
    run_log: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "requested_model": MODEL,
        "model": resolved_model,
        "video_id": video_id,
        "frames_dir": frames_dir.as_posix(),
        "prompts_file": prompts_file.as_posix(),
        "settings": {
            "duration_seconds": duration_seconds,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "generate_audio_requested": True,
            "poll_seconds": poll_seconds,
        },
        "clips": [],
    }

    print(f"Model: {resolved_model}")
    print(f"Frames dir: {frames_dir.as_posix()}")
    print(f"Prompts file: {prompts_file.as_posix()}")
    print(f"Output dir: {out_dir.as_posix()}")
    print(f"Scenes: {len(scene_images)}")

    for idx, frame_path in enumerate(scene_images, start=1):
        scene_number = _scene_number_from_name(frame_path)
        prompt = scene_prompts.get(scene_number) or _build_fallback_prompt(scene_number)
        output_path = out_dir / f"clip_scene_{scene_number:03d}.mp4"
        scene_model_candidates = _build_model_candidates(resolved_model)

        print(f"\n[{idx}/{len(scene_images)}] scene_{scene_number:03d}")
        print(f"Frame: {frame_path.name}")
        print(f"Clip : {output_path.name}")
        last_scene_error: Exception | None = None
        for model_index, candidate_model in enumerate(scene_model_candidates):
            if model_index > 0:
                print(
                    f"Retrying scene_{scene_number:03d} with fallback model "
                    f"'{candidate_model}'..."
                )

            try:
                operation, used_model, used_audio = _call_generate_videos_with_fallbacks(
                    client=client,
                    model_name=candidate_model,
                    prompt=prompt,
                    frame_path=frame_path,
                    duration_seconds=duration_seconds,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                )

                operation = _poll_operation(client, operation, poll_seconds=poll_seconds)

                if not operation.done:
                    raise RuntimeError("Video generation operation did not complete.")

                operation_error = _extract_operation_error(operation)
                if operation_error:
                    raise RuntimeError(
                        f"Video generation operation failed for scene_{scene_number:03d}: "
                        f"{operation_error}"
                    )

                result = getattr(operation, "result", None)
                if result is None:
                    result = getattr(operation, "response", None)

                if not result:
                    raise RuntimeError(
                        f"Video generation returned no result for scene_{scene_number:03d}."
                    )

                filtered_count = getattr(result, "rai_media_filtered_count", 0) or 0
                filtered_reasons = getattr(result, "rai_media_filtered_reasons", None) or []
                if filtered_count and not getattr(result, "generated_videos", None):
                    reason_text = ", ".join(str(reason) for reason in filtered_reasons) or "unknown"
                    raise RuntimeError(
                        f"Video generation filtered by safety policy for scene_{scene_number:03d} "
                        f"(count={filtered_count}, reasons={reason_text})."
                    )

                if not result.generated_videos:
                    raise RuntimeError(
                        f"No generated videos returned by operation for scene_{scene_number:03d}."
                    )

                generated_video = result.generated_videos[0]
                _save_generated_video(client, generated_video, output_path)
                resolved_model = used_model
                run_log["clips"].append(
                    {
                        "scene_number": scene_number,
                        "frame": frame_path.as_posix(),
                        "clip": output_path.as_posix(),
                        "prompt": prompt,
                        "model": used_model,
                        "generate_audio": used_audio,
                        "operation_name": getattr(operation, "name", ""),
                        "attempted_models": scene_model_candidates[: model_index + 1],
                        "status": "ok",
                    }
                )
                print("Saved.")
                last_scene_error = None
                break
            except ApiAccessDeniedError:
                raise
            except Exception as exc:
                last_scene_error = exc
                if model_index < len(scene_model_candidates) - 1:
                    print(
                        f"Model '{candidate_model}' failed for scene_{scene_number:03d}: {exc}"
                    )
                    continue
                raise RuntimeError(
                    f"Scene_{scene_number:03d} failed after trying models "
                    f"{', '.join(scene_model_candidates)}: {exc}"
                ) from exc

        if last_scene_error is not None:
            raise RuntimeError(
                f"Unexpected fallback flow issue for scene_{scene_number:03d}: "
                f"{last_scene_error}"
            )

        if idx < len(scene_images):
            print(f"Sleeping {PROCESS_DELAY_SECONDS}s before next clip generation...")
            time.sleep(PROCESS_DELAY_SECONDS)

    log_path = out_dir / "clip_generation_log.json"
    log_path.write_text(json.dumps(run_log, indent=2), encoding="utf-8")
    print(f"\nDone. Log saved: {log_path.as_posix()}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate video clips from saved scene images using Gemini Veo.",
    )
    parser.add_argument(
        "--frames-dir",
        type=str,
        default="",
        help="Directory containing scene_*.png images. Defaults to title-based workspace scenes/.",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default="",
        help="Path to scene prompts file. Defaults to latest scene_prompts_*.txt in title-based workspace prompts/.",
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default="",
        help="Video ID used to resolve title-based workspace folders.",
    )
    parser.add_argument(
        "--clips-dir",
        type=str,
        default=str(DEFAULT_CLIPS_ROOT),
        help="Root output directory for clips (default: clips).",
    )
    parser.add_argument("--duration", type=int, default=6, help="Clip duration seconds.")
    parser.add_argument("--aspect-ratio", type=str, default="9:16", help="Aspect ratio.")
    parser.add_argument("--resolution", type=str, default="720p", help="Video resolution.")
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=12,
        help="Polling interval in seconds for long-running generation operations.",
    )
    args = parser.parse_args()

    video_id = args.video_id.strip()
    if not video_id:
        video_id = input("Enter videoID (e.g. amTmnnqQf_E): ").strip()
    if not video_id:
        raise ValueError("videoID is required. Pass --video-id or enter it when prompted.")

    frames_dir = (
        Path(args.frames_dir)
        if args.frames_dir
        else _find_scene_images_dir_by_video_id(DEFAULT_FRAMES_ROOT, video_id)
    )
    prompts_file = (
        Path(args.prompts_file)
        if args.prompts_file
        else _find_prompts_file_by_video_id(DEFAULT_PROMPTS_ROOT, video_id)
    )
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory not found: {frames_dir}")
    if not prompts_file.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompts_file}")

    video_id = _extract_video_id(prompts_file, video_id)
    if not video_id:
        raise ValueError("Could not determine video ID. Pass --video-id explicitly.")

    try:
        generate_clips(
            frames_dir=frames_dir,
            prompts_file=prompts_file,
            clips_root=Path(args.clips_dir),
            video_id=video_id,
            duration_seconds=args.duration,
            aspect_ratio=args.aspect_ratio,
            resolution=args.resolution,
            poll_seconds=max(2, args.poll_seconds),
        )
    except ApiAccessDeniedError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()

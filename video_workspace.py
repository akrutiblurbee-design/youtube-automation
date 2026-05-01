from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_OUTPUTS_DIR = Path("outputs")
DEFAULT_WORKSPACES_DIR = Path("video_projects")


def slugify_title(title: str) -> str:
    normalized = re.sub(r"[^\w\s-]", "", title, flags=re.UNICODE).strip().lower()
    normalized = re.sub(r"[-\s]+", "_", normalized)
    return normalized[:120].strip("_") or "untitled_video"


def _iter_video_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    processed = payload.get("processed_shorts", [])
    ranked_top = payload.get("ranked", {}).get("top_shorts", [])

    if isinstance(processed, list):
        candidates.extend([item for item in processed if isinstance(item, dict)])
    if isinstance(ranked_top, list):
        candidates.extend([item for item in ranked_top if isinstance(item, dict)])
    return candidates


def find_video_data(video_id: str, outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> dict[str, Any] | None:
    if not outputs_dir.exists():
        return None

    output_files = sorted(
        outputs_dir.glob("pipeline_output_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for output_file in output_files:
        try:
            payload = json.loads(output_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for candidate in _iter_video_candidates(payload):
            if str(candidate.get("video_id", "")).strip() == video_id:
                return candidate
    return None


def resolve_video_title(video_id: str, outputs_dir: Path = DEFAULT_OUTPUTS_DIR) -> str:
    video_data = find_video_data(video_id=video_id, outputs_dir=outputs_dir)
    if not video_data:
        return video_id
    title = str(video_data.get("title", "")).strip()
    return title or video_id


def get_video_workspace_dir(
    video_id: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    workspaces_dir: Path = DEFAULT_WORKSPACES_DIR,
) -> Path:
    title = resolve_video_title(video_id=video_id, outputs_dir=outputs_dir)
    return workspaces_dir / slugify_title(title)


def get_video_workspace_paths(
    video_id: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
    workspaces_dir: Path = DEFAULT_WORKSPACES_DIR,
) -> dict[str, Path]:
    workspace_dir = get_video_workspace_dir(
        video_id=video_id, outputs_dir=outputs_dir, workspaces_dir=workspaces_dir
    )
    return {
        "workspace": workspace_dir,
        "prompts": workspace_dir / "prompts",
        "scenes": workspace_dir / "scenes",
        "clips": workspace_dir / "clips",
        "audio": workspace_dir / "audio",
        "full_video": workspace_dir / "full_video.mp4",
        "full_audio": workspace_dir / "audio" / "full_audio.mp3",
    }

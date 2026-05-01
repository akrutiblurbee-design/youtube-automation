#!/usr/bin/env python3
"""
Join scene video clips into one final video.

Expected input layout:
  clips/<video_id>/
    - clip_scene_001.mp4
    - clip_scene_002.mp4
    - ...

Output:
  clips/<video_id>/full_video.mp4 (default)

Optional:
  Burn timed lyrics/subtitles from an .srt file with --lyrics-file
  Auto-generate lyrics/subtitles with local Whisper (enabled by default)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from config import Config
from video_workspace import get_video_workspace_paths

DEFAULT_CLIPS_ROOT = Path("clips")
CLIP_PATTERN = "clip_scene_*.mp4"
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_LYRICS_FONT = "Poppins"
DEFAULT_LYRICS_SIZE = 16
DEFAULT_LYRICS_COLOR = "&H00FFFFFF"  # White (ASS BGR format with alpha)
DEFAULT_LYRICS_OUTLINE_COLOR = "&H00FFFFFF"  # White
DEFAULT_LYRICS_OUTLINE = 0
DEFAULT_LYRICS_SHADOW = 1
DEFAULT_LYRICS_BOLD = 1
DEFAULT_LYRICS_ALIGNMENT = 2  # Bottom-center
DEFAULT_LYRICS_MARGIN_V = 28
SUBTITLE_SUPPORT_ENABLED = False
MUSICFUL_ENABLED = Config.MUSICFUL_ENABLED
MUSICFUL_API_KEY = Config.MUSICFUL_API_KEY.strip()
MUSICFUL_BASE_URL = Config.MUSICFUL_BASE_URL.rstrip("/")
MUSICFUL_GENERATE_PATH = Config.MUSICFUL_GENERATE_PATH
MUSICFUL_STATUS_PATH = Config.MUSICFUL_STATUS_PATH
MUSICFUL_TIMEOUT_SECONDS = Config.MUSICFUL_TIMEOUT_SECONDS
MUSICFUL_POLL_SECONDS = Config.MUSICFUL_POLL_SECONDS
MUSICFUL_VOLUME = Config.MUSICFUL_VOLUME
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "your",
    "you",
    "are",
    "also",
    "into",
    "about",
    "just",
    "have",
    "when",
    "what",
    "where",
    "they",
    "them",
    "their",
    "will",
    "been",
    "more",
    "than",
    "then",
    "there",
    "here",
    "because",
    "while",
    "would",
    "could",
    "should",
    "after",
    "before",
    "over",
    "under",
    "today",
    "daily",
    "life",
    "real",
}
COPYRIGHT_SENSITIVE_TERMS = {
    "disney",
    "marvel",
    "pixar",
    "netflix",
    "spotify",
    "youtube",
    "tiktok",
    "nike",
    "adidas",
    "apple",
    "microsoft",
    "google",
    "coca",
    "cola",
    "pepsi",
}


def _scene_number_from_name(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    if not match:
        return 0
    return int(match.group(1))


def _find_latest_clips_dir(clips_root: Path) -> Path:
    if not clips_root.exists():
        raise FileNotFoundError(f"Clips root directory not found: {clips_root}")

    candidates: list[Path] = []
    for child in clips_root.iterdir():
        if not child.is_dir():
            continue
        if any(child.glob(CLIP_PATTERN)):
            candidates.append(child)

    if not candidates:
        raise FileNotFoundError(
            f"No clip directories found under '{clips_root}' "
            f"(expected files like {CLIP_PATTERN})."
        )

    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def _write_concat_file(clip_paths: list[Path]) -> Path:
    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        prefix="ffmpeg_concat_",
        delete=False,
    )
    concat_path = Path(temp_file.name)
    try:
        for clip_path in clip_paths:
            # ffmpeg concat demuxer requires lines like: file '/absolute/path.mp4'
            escaped = clip_path.resolve().as_posix().replace("'", r"'\''")
            temp_file.write(f"file '{escaped}'\n")
    finally:
        temp_file.close()
    return concat_path


def _run_ffmpeg(command: list[str]) -> None:
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. Install ffmpeg and try again."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg failed with exit code {exc.returncode}.") from exc


def _run_ffprobe_json(command: list[str]) -> dict:
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffprobe is not installed or not on PATH. Install ffmpeg and try again."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffprobe failed with exit code {exc.returncode}.") from exc

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ffprobe returned invalid JSON.") from exc


def _concat_copy_or_reencode(concat_file: Path, output_path: Path) -> None:
    copy_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        str(output_path),
    ]
    try:
        _run_ffmpeg(copy_cmd)
    except RuntimeError:
        print("Stream copy failed, retrying with re-encode...")
        reencode_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_path),
        ]
        _run_ffmpeg(reencode_cmd)


def _extract_full_audio(video_path: Path, audio_output_path: Path) -> Path:
    audio_output_path.parent.mkdir(parents=True, exist_ok=True)
    audio_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-q:a",
        "2",
        str(audio_output_path),
    ]
    _run_ffmpeg(audio_cmd)
    return audio_output_path


def _extract_section_text(text: str, section_name: str) -> str:
    pattern = rf"\[{re.escape(section_name)}\]\s*(.+?)(?=\n\[[A-Z_]+\]|\Z)"
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1).strip() if match else "").strip()


def _resolve_latest_prompt_file(clips_dir: Path) -> Path | None:
    prompt_dirs = [
        clips_dir.parent / "prompts",
        clips_dir.parent.parent / "prompts",
    ]
    candidates: list[Path] = []
    for prompt_dir in prompt_dirs:
        if prompt_dir.exists():
            candidates.extend(prompt_dir.glob("scene_prompts_*.txt"))
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]


def _extract_musicful_inputs(clips_dir: Path) -> tuple[str, str]:
    latest_prompt = _resolve_latest_prompt_file(clips_dir)
    if latest_prompt is None:
        return "", ""

    text = latest_prompt.read_text(encoding="utf-8")
    rhyme = _extract_section_text(text, "RHYME")
    style = _extract_section_text(text, "MUSIC_STYLE")
    return rhyme, style


def _extract_duration_seconds(video_path: Path) -> float:
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_entries",
        "format=duration",
        str(video_path),
    ]
    payload = _run_ffprobe_json(probe_cmd)
    format_obj = payload.get("format") if isinstance(payload, dict) else {}
    raw_duration = (
        format_obj.get("duration")
        if isinstance(format_obj, dict)
        else None
    )
    try:
        return max(float(raw_duration), 1.0)
    except (TypeError, ValueError):
        return 30.0


def _extract_nested_value(payload: object, keys: tuple[str, ...]) -> str:
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_lc = str(key).lower()
            if key_lc in keys and isinstance(value, str) and value.strip():
                return value.strip()
            nested = _extract_nested_value(value, keys)
            if nested:
                return nested
    elif isinstance(payload, list):
        for item in payload:
            nested = _extract_nested_value(item, keys)
            if nested:
                return nested
    return ""


def _musicful_request(
    *,
    method: str,
    url: str,
    body: dict | None = None,
    timeout_seconds: int = 60,
) -> dict:
    request_data = None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {MUSICFUL_API_KEY}",
    }
    if body is not None:
        request_data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(
        url=url,
        data=request_data,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        error_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Musicful API HTTP {exc.code}: {error_text}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Musicful API request failed: {exc}") from exc

    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Musicful API returned non-JSON response.") from exc


def _download_file(url: str, output_path: Path, timeout_seconds: int = 120) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url=url, headers={"User-Agent": "Mozilla/5.0"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            output_path.write_bytes(response.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download generated music: {exc}") from exc
    return output_path


def _join_url(base_url: str, path: str) -> str:
    return urllib.parse.urljoin(f"{base_url}/", path.lstrip("/"))


def _generate_musicful_track(
    *,
    clips_dir: Path,
    output_video_path: Path,
    output_audio_path: Path,
) -> Path:
    if not MUSICFUL_ENABLED:
        raise RuntimeError("Musicful step is disabled via MUSICFUL_ENABLED=false.")
    if not MUSICFUL_API_KEY:
        raise RuntimeError("MUSICFUL_API_KEY is missing. Add it in your .env file.")

    rhyme_lyrics, music_style = _extract_musicful_inputs(clips_dir)
    if not rhyme_lyrics.strip():
        raise RuntimeError("Rhyme lyrics were not found in prompt file. Regenerate prompts first.")
    if not music_style.strip():
        music_style = "Kids nursery rhyme pop, upbeat 120 BPM, playful percussion, warm child-friendly vocal."

    duration_seconds = int(round(_extract_duration_seconds(output_video_path)))
    request_payload = {
        "lyrics": rhyme_lyrics,
        "style": music_style,
        "duration_seconds": duration_seconds,
    }
    generate_url = _join_url(MUSICFUL_BASE_URL, MUSICFUL_GENERATE_PATH)
    response_payload = _musicful_request(
        method="POST",
        url=generate_url,
        body=request_payload,
        timeout_seconds=min(MUSICFUL_TIMEOUT_SECONDS, 120),
    )

    audio_url = _extract_nested_value(response_payload, ("audio_url", "url", "download_url", "file_url"))
    job_id = _extract_nested_value(response_payload, ("job_id", "id", "generation_id", "task_id"))

    if not audio_url and job_id:
        status_path = MUSICFUL_STATUS_PATH.format(job_id=job_id)
        status_url = _join_url(MUSICFUL_BASE_URL, status_path)
        started = time.time()
        while True:
            status_payload = _musicful_request(method="GET", url=status_url, timeout_seconds=60)
            audio_url = _extract_nested_value(status_payload, ("audio_url", "url", "download_url", "file_url"))
            status_text = _extract_nested_value(status_payload, ("status", "state"))
            if audio_url:
                break
            if status_text.lower() in {"failed", "error", "cancelled"}:
                raise RuntimeError(f"Musicful generation failed with status '{status_text}'.")
            if (time.time() - started) > MUSICFUL_TIMEOUT_SECONDS:
                raise RuntimeError("Musicful generation timed out while polling.")
            time.sleep(max(MUSICFUL_POLL_SECONDS, 0.5))

    if not audio_url:
        raise RuntimeError("Musicful response did not include audio URL or pollable job ID.")

    return _download_file(audio_url, output_audio_path)


def _replace_video_audio_with_music(
    *,
    video_path: Path,
    music_audio_path: Path,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-stream_loop",
        "-1",
        "-i",
        str(music_audio_path),
        "-filter:a",
        f"volume={MUSICFUL_VOLUME}",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    _run_ffmpeg(ffmpeg_cmd)
    return output_path


def _build_subtitles_filter(
    lyrics_file: Path,
    *,
    lyrics_font: str,
    lyrics_size: int,
    lyrics_color: str,
    lyrics_outline_color: str,
    lyrics_outline: int,
    lyrics_shadow: int,
    lyrics_bold: int,
    lyrics_alignment: int,
    lyrics_margin_v: int,
) -> str:
    # Escape characters that are special inside ffmpeg filter args.
    normalized = lyrics_file.resolve().as_posix()
    escaped = (
        normalized.replace("\\", "/")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace(",", r"\,")
        .replace("[", r"\[")
        .replace("]", r"\]")
    )
    style = ",".join(
        [
            f"FontName={lyrics_font}",
            f"FontSize={lyrics_size}",
            f"PrimaryColour={lyrics_color}",
            f"OutlineColour={lyrics_outline_color}",
            f"Outline={lyrics_outline}",
            f"Shadow={lyrics_shadow}",
            f"Bold={lyrics_bold}",
            f"Alignment={lyrics_alignment}",
            f"MarginV={lyrics_margin_v}",
        ]
    )
    return f"subtitles='{escaped}':force_style='{style}'"


def _auto_detect_lyrics_file(clips_dir: Path) -> Path | None:
    preferred_names = ["lyrics.srt", "subtitles.srt", "caption.srt", "captions.srt"]
    for name in preferred_names:
        candidate = clips_dir / name
        if candidate.exists():
            return candidate

    srt_files = sorted(clips_dir.glob("*.srt"), key=lambda p: p.name.lower())
    if len(srt_files) == 1:
        return srt_files[0]
    return None


def _generate_lyrics_srt_from_video(
    video_path: Path,
    output_srt: Path,
    whisper_model: str,
) -> Path:
    with tempfile.TemporaryDirectory(prefix="whisper_transcribe_") as temp_dir:
        whisper_cmd = [
            "whisper",
            str(video_path),
            "--task",
            "transcribe",
            "--model",
            whisper_model,
            "--output_format",
            "srt",
            "--output_dir",
            temp_dir,
            "--fp16",
            "False",
            "--verbose",
            "False",
        ]
        try:
            subprocess.run(whisper_cmd, check=True)
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Whisper CLI not found. Install it with 'pip install openai-whisper'."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Whisper transcription failed with exit code {exc.returncode}."
            ) from exc

        generated_srt = Path(temp_dir) / f"{video_path.stem}.srt"
        if not generated_srt.exists():
            srt_candidates = list(Path(temp_dir).glob("*.srt"))
            if len(srt_candidates) == 1:
                generated_srt = srt_candidates[0]
            else:
                raise RuntimeError("Whisper did not produce an .srt file.")

        output_srt.write_text(generated_srt.read_text(encoding="utf-8"), encoding="utf-8")
        return output_srt


def _to_readable_words(raw_value: str) -> str:
    cleaned = raw_value.replace("_", " ").replace("-", " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _collect_video_details(clips_dir: Path, video_id: str) -> str:
    details_parts: list[str] = []

    if video_id:
        details_parts.append(_to_readable_words(video_id))
    details_parts.append(_to_readable_words(clips_dir.name))

    prompt_dirs = [
        clips_dir.parent / "prompts",
        clips_dir.parent.parent / "prompts",
    ]
    prompt_files: list[Path] = []
    for prompt_dir in prompt_dirs:
        if prompt_dir.exists():
            prompt_files.extend(sorted(prompt_dir.glob("scene_prompts_*.txt")))

    if prompt_files:
        latest_prompt = prompt_files[-1]
        prompt_lines = latest_prompt.read_text(encoding="utf-8").splitlines()
        useful_lines = [line.strip() for line in prompt_lines if line.strip()]
        details_parts.extend(useful_lines[:12])

    return " ".join(part for part in details_parts if part).strip()


def _sanitize_for_originality(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9']+", text.lower())
    kept_words = [word for word in words if word not in COPYRIGHT_SENSITIVE_TERMS]
    return " ".join(kept_words).strip()


def _generate_hashtags(details_text: str) -> str:
    words = re.findall(r"[a-z0-9]+", details_text.lower())
    keywords: list[str] = []
    for word in words:
        if len(word) < 4 or word in STOPWORDS:
            continue
        if word in COPYRIGHT_SENSITIVE_TERMS:
            continue
        if word not in keywords:
            keywords.append(word)
        if len(keywords) >= 7:
            break

    if not keywords:
        keywords = ["originalcontent", "storytime", "creator"]

    hashtags = [f"#{keyword}" for keyword in keywords]
    hashtags.extend(["#originalcontent", "#nocopyright", "#shortvideo"])
    deduped: list[str] = []
    for tag in hashtags:
        if tag not in deduped:
            deduped.append(tag)
    return " ".join(deduped[:10])


def _generate_video_copy_from_details(video_details: str) -> tuple[str, str, str]:
    cleaned_details = _sanitize_for_originality(video_details)
    detail_words = [word for word in cleaned_details.split() if word]
    title_core = " ".join(detail_words[:8]).title() if detail_words else "Everyday Moments Story"
    title = f"{title_core} | Original Story"

    hashtags = _generate_hashtags(cleaned_details)
    description = (
        f"{title_core} told through original scenes and editing. "
        "This video is created with unique storytelling to avoid copyright issues. "
        f"{hashtags}"
    )
    return title, description, hashtags


def _write_video_metadata_file(
    output_video_path: Path,
    *,
    title: str,
    description: str,
    hashtags: str,
) -> Path:
    metadata_path = output_video_path.with_name(f"{output_video_path.stem}_metadata.txt")
    metadata_content = (
        f"Title: {title}\n\n"
        f"Description:\n{description}\n\n"
        f"Hashtags:\n{hashtags}\n"
    )
    metadata_path.write_text(metadata_content, encoding="utf-8")
    return metadata_path


def join_clips(
    clips_dir: Path,
    output_path: Path,
    lyrics_file: Path | None = None,
    transcribe_lyrics: bool = False,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    lyrics_font: str = DEFAULT_LYRICS_FONT,
    lyrics_size: int = DEFAULT_LYRICS_SIZE,
    lyrics_color: str = DEFAULT_LYRICS_COLOR,
    lyrics_outline_color: str = DEFAULT_LYRICS_OUTLINE_COLOR,
    lyrics_outline: int = DEFAULT_LYRICS_OUTLINE,
    lyrics_shadow: int = DEFAULT_LYRICS_SHADOW,
    lyrics_bold: int = DEFAULT_LYRICS_BOLD,
    lyrics_alignment: int = DEFAULT_LYRICS_ALIGNMENT,
    lyrics_margin_v: int = DEFAULT_LYRICS_MARGIN_V,
) -> Path:
    clip_paths = sorted(clips_dir.glob(CLIP_PATTERN), key=_scene_number_from_name)
    if not clip_paths:
        raise FileNotFoundError(f"No clips found in {clips_dir} matching {CLIP_PATTERN}")

    # Subtitle support is intentionally disabled; keep this join path video-only.
    lyrics_file = None
    transcribe_lyrics = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = _write_concat_file(clip_paths)

    print(f"Clips dir : {clips_dir.as_posix()}")
    print(f"Output    : {output_path.as_posix()}")
    print(f"Clips     : {len(clip_paths)}")
    print("Lyrics    : disabled")

    try:
        if transcribe_lyrics and lyrics_file is None:
            with tempfile.NamedTemporaryFile(suffix=".mp4", prefix="joined_for_lyrics_", delete=False) as tmp:
                temp_joined_video = Path(tmp.name)
            try:
                print("Transcribing lyrics from merged clip audio...")
                _concat_copy_or_reencode(concat_file, temp_joined_video)
                auto_lyrics_path = clips_dir / "lyrics_auto.srt"
                lyrics_file = _generate_lyrics_srt_from_video(
                    video_path=temp_joined_video,
                    output_srt=auto_lyrics_path,
                    whisper_model=whisper_model,
                )
                print(f"Lyrics SRT: {lyrics_file.as_posix()}")
            finally:
                temp_joined_video.unlink(missing_ok=True)

        if lyrics_file:
            subtitles_filter = _build_subtitles_filter(
                lyrics_file,
                lyrics_font=lyrics_font,
                lyrics_size=lyrics_size,
                lyrics_color=lyrics_color,
                lyrics_outline_color=lyrics_outline_color,
                lyrics_outline=lyrics_outline,
                lyrics_shadow=lyrics_shadow,
                lyrics_bold=lyrics_bold,
                lyrics_alignment=lyrics_alignment,
                lyrics_margin_v=lyrics_margin_v,
            )
            # Burning subtitles requires video re-encode.
            reencode_cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-vf",
                subtitles_filter,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-c:a",
                "copy",
                str(output_path),
            ]
            _run_ffmpeg(reencode_cmd)
        else:
            # Fast path: stream copy without re-encoding.
            _concat_copy_or_reencode(concat_file, output_path)
    finally:
        concat_file.unlink(missing_ok=True)

    print("Done.")
    return output_path


def finalize_outputs(video_id: str, output_video_path: Path) -> Path:
    workspace_paths = get_video_workspace_paths(video_id=video_id)
    music_track_path = workspace_paths["audio"] / "musicful_track.mp3"
    music_video_path = output_video_path.with_name(f"{output_video_path.stem}_musicful.mp4")
    generated_track = _generate_musicful_track(
        clips_dir=workspace_paths["clips"],
        output_video_path=output_video_path,
        output_audio_path=music_track_path,
    )
    print(f"Music track: {generated_track.as_posix()}")
    replaced_video = _replace_video_audio_with_music(
        video_path=output_video_path,
        music_audio_path=generated_track,
        output_path=music_video_path,
    )
    replaced_video.replace(output_video_path)
    print(f"Audio replaced video: {output_video_path.as_posix()}")

    full_audio_path = workspace_paths["full_audio"]
    _extract_full_audio(video_path=output_video_path, audio_output_path=full_audio_path)
    print(f"Full audio: {full_audio_path.as_posix()}")
    return full_audio_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join clip_scene_*.mp4 files into one final video using ffmpeg.",
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default="",
        help="Video ID used to resolve title-based workspace clip folder.",
    )
    parser.add_argument(
        "--clips-dir",
        type=str,
        default="",
        help="Directory containing clip_scene_*.mp4. Overrides --video-id.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output video path (default: <clips-dir>/full_video.mp4).",
    )
    parser.add_argument(
        "--lyrics-file",
        type=str,
        default="",
        help="Optional path to .srt lyrics/subtitles file to burn into the final video.",
    )
    parser.add_argument(
        "--transcribe-lyrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-generate lyrics/subtitles .srt from merged clip audio using local Whisper, "
            "then burn into video (default: enabled; use --no-transcribe-lyrics to disable)."
        ),
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=DEFAULT_WHISPER_MODEL,
        help=f"Whisper model for transcription (default: {DEFAULT_WHISPER_MODEL}).",
    )
    parser.add_argument(
        "--lyrics-font",
        type=str,
        default=DEFAULT_LYRICS_FONT,
        help=f"Subtitle font name (default: {DEFAULT_LYRICS_FONT}).",
    )
    parser.add_argument(
        "--lyrics-size",
        type=int,
        default=DEFAULT_LYRICS_SIZE,
        help=f"Subtitle font size in points (default: {DEFAULT_LYRICS_SIZE}).",
    )
    parser.add_argument(
        "--lyrics-color",
        type=str,
        default=DEFAULT_LYRICS_COLOR,
        help=f"Primary subtitle color in ASS format (default: {DEFAULT_LYRICS_COLOR}).",
    )
    parser.add_argument(
        "--lyrics-outline-color",
        type=str,
        default=DEFAULT_LYRICS_OUTLINE_COLOR,
        help=f"Subtitle outline color in ASS format (default: {DEFAULT_LYRICS_OUTLINE_COLOR}).",
    )
    parser.add_argument(
        "--lyrics-outline",
        type=int,
        default=DEFAULT_LYRICS_OUTLINE,
        help=f"Subtitle outline thickness (default: {DEFAULT_LYRICS_OUTLINE}).",
    )
    parser.add_argument(
        "--lyrics-shadow",
        type=int,
        default=DEFAULT_LYRICS_SHADOW,
        help=f"Subtitle shadow size (default: {DEFAULT_LYRICS_SHADOW}).",
    )
    parser.add_argument(
        "--lyrics-bold",
        type=int,
        default=DEFAULT_LYRICS_BOLD,
        help=f"Subtitle bold style: 1=bold, 0=normal (default: {DEFAULT_LYRICS_BOLD}).",
    )
    parser.add_argument(
        "--lyrics-alignment",
        type=int,
        default=DEFAULT_LYRICS_ALIGNMENT,
        help=f"ASS alignment 1-9 (default: {DEFAULT_LYRICS_ALIGNMENT}, bottom-center).",
    )
    parser.add_argument(
        "--lyrics-margin-v",
        type=int,
        default=DEFAULT_LYRICS_MARGIN_V,
        help=f"Vertical subtitle margin from screen edge (default: {DEFAULT_LYRICS_MARGIN_V}).",
    )
    args = parser.parse_args()
    if not SUBTITLE_SUPPORT_ENABLED:
        if args.lyrics_file:
            print("Subtitle support is disabled; ignoring --lyrics-file.")
        if args.transcribe_lyrics:
            print("Subtitle support is disabled; ignoring --transcribe-lyrics.")

    video_id = args.video_id.strip()
    if not args.clips_dir and not video_id:
        video_id = input("Enter videoID: ").strip()

    if args.clips_dir:
        clips_dir = Path(args.clips_dir)
    elif video_id:
        clips_dir = get_video_workspace_paths(video_id=video_id)["clips"]
    else:
        clips_dir = _find_latest_clips_dir(DEFAULT_CLIPS_ROOT)

    if not clips_dir.exists():
        raise FileNotFoundError(f"Clips directory not found: {clips_dir}")

    if args.output:
        output_path = Path(args.output)
    else:
        if video_id:
            output_path = get_video_workspace_paths(video_id=video_id)["full_video"]
        else:
            output_path = clips_dir / "full_video.mp4"

    # Add timestamp only if default output already exists, so reruns don't overwrite by accident.
    if not args.output and output_path.exists():
        stamped = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = clips_dir / f"full_video_{stamped}.mp4"

    if SUBTITLE_SUPPORT_ENABLED:
        lyrics_file = Path(args.lyrics_file) if args.lyrics_file else _auto_detect_lyrics_file(clips_dir)
        if lyrics_file and not lyrics_file.exists():
            raise FileNotFoundError(f"Lyrics file not found: {lyrics_file}")
        if lyrics_file and lyrics_file.suffix.lower() != ".srt":
            raise ValueError("Lyrics file must be an .srt file.")
    else:
        lyrics_file = None
    if args.lyrics_alignment < 1 or args.lyrics_alignment > 9:
        raise ValueError("--lyrics-alignment must be between 1 and 9.")
    if args.lyrics_size <= 0:
        raise ValueError("--lyrics-size must be greater than 0.")
    if args.lyrics_outline < 0 or args.lyrics_shadow < 0 or args.lyrics_margin_v < 0:
        raise ValueError("--lyrics-outline, --lyrics-shadow, and --lyrics-margin-v must be >= 0.")
    if args.lyrics_bold not in (0, 1):
        raise ValueError("--lyrics-bold must be 0 or 1.")

    joined_path = join_clips(
        clips_dir=clips_dir,
        output_path=output_path,
        lyrics_file=lyrics_file,
        transcribe_lyrics=args.transcribe_lyrics,
        whisper_model=args.whisper_model,
        lyrics_font=args.lyrics_font,
        lyrics_size=args.lyrics_size,
        lyrics_color=args.lyrics_color,
        lyrics_outline_color=args.lyrics_outline_color,
        lyrics_outline=args.lyrics_outline,
        lyrics_shadow=args.lyrics_shadow,
        lyrics_bold=args.lyrics_bold,
        lyrics_alignment=args.lyrics_alignment,
        lyrics_margin_v=args.lyrics_margin_v,
    )

    video_details = _collect_video_details(clips_dir=clips_dir, video_id=video_id)
    video_title, video_description, video_hashtags = _generate_video_copy_from_details(video_details)
    metadata_txt_path = _write_video_metadata_file(
        output_video_path=joined_path,
        title=video_title,
        description=video_description,
        hashtags=video_hashtags,
    )
    print(f"Video metadata: {metadata_txt_path.as_posix()}")

    if video_id:
        finalize_outputs(video_id=video_id, output_video_path=joined_path)


if __name__ == "__main__":
    main()

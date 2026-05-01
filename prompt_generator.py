#!/usr/bin/env python3
"""
Generate scene-wise image prompts from a processed video description.

Flow:
1) Accept a video ID from CLI or interactive input.
2) Find the newest pipeline output JSON containing that video ID.
3) Build a concise creative brief from the video's analysis fields.
4) Ask OpenAI to produce scene-wise frame prompts and a thumbnail prompt.
5) Save prompts to a timestamped .txt file in prompts/.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TypeVar

import openai

from config import Config
from video_workspace import get_video_workspace_paths

RETRY_ATTEMPTS = 3
RETRY_SLEEP_MIN_SECONDS = 4.0
RETRY_SLEEP_MAX_SECONDS = 5.0
T = TypeVar("T")


def _run_with_retries(
    operation_name: str,
    operation: Callable[[], T],
    *,
    max_attempts: int = RETRY_ATTEMPTS,
    retry_exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """
    Execute an operation with retry logic and a 4-5 second randomized backoff.
    """
    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except retry_exceptions as exc:
            last_error = exc
            if attempt >= max_attempts:
                break

            sleep_seconds = random.uniform(
                RETRY_SLEEP_MIN_SECONDS, RETRY_SLEEP_MAX_SECONDS
            )
            print(
                f"[retry] {operation_name} failed on attempt {attempt}/{max_attempts}: "
                f"{exc}. Retrying in {sleep_seconds:.1f}s..."
            )
            time.sleep(sleep_seconds)

    assert last_error is not None
    raise last_error


def _estimate_scene_targets(video_data: dict[str, Any]) -> tuple[int, int, int]:
    """
    Estimate an aggressive scene count window for short-form kids content.
    Returns (min_scenes, max_scenes, target_scenes).
    """
    analysis = video_data.get("detailed_video_analysis") or {}
    visual_timeline = analysis.get("visual_timeline") or []
    if not isinstance(visual_timeline, list):
        visual_timeline = []

    transcript = str(video_data.get("transcript") or "").strip()
    transcript_words = len(re.findall(r"\w+", transcript))

    # Build a dense storyboard target:
    # - timeline beats can expand into multiple micro-scenes
    # - transcript words approximate lyrical/beat changes
    timeline_target = len(visual_timeline) * 2
    transcript_target = max(0, transcript_words // 10)
    baseline_target = max(12, timeline_target, transcript_target)

    target = min(32, baseline_target)
    min_scenes = max(8, min(target, 24))
    max_scenes = min(40, max(target + 8, min_scenes + 4))
    return min_scenes, max_scenes, target


def _collect_video_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []

    processed = payload.get("processed_shorts", [])
    if isinstance(processed, list):
        candidates.extend([item for item in processed if isinstance(item, dict)])

    ranked_top = payload.get("ranked", {}).get("top_shorts", [])
    if isinstance(ranked_top, list):
        candidates.extend([item for item in ranked_top if isinstance(item, dict)])

    return candidates


def _find_video_in_outputs(video_id: str) -> tuple[dict[str, Any], Path]:
    output_dir = Path(Config.JSON_OUTPUT_DIR)
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    output_files = sorted(
        output_dir.glob("pipeline_output_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not output_files:
        raise FileNotFoundError(f"No pipeline output files found in: {output_dir}")

    for output_file in output_files:
        with output_file.open("r", encoding="utf-8") as file_obj:
            payload = json.load(file_obj)
        for candidate in _collect_video_candidates(payload):
            if candidate.get("video_id") == video_id:
                return candidate, output_file

    raise ValueError(
        f"Video ID '{video_id}' was not found in any pipeline output JSON file."
    )


def _build_video_brief(video_data: dict[str, Any]) -> str:
    analysis = video_data.get("detailed_video_analysis") or {}
    visual_timeline = analysis.get("visual_timeline") or []
    if not isinstance(visual_timeline, list):
        visual_timeline = []

    timeline_text = "\n".join(f"- {beat}" for beat in visual_timeline) or "- Not available"
    recreation_blueprint = analysis.get("recreation_blueprint")
    if isinstance(recreation_blueprint, list):
        recreation_blueprint_text = (
            "\n".join(f"- {step}" for step in recreation_blueprint) or "- Not available"
        )
    else:
        recreation_blueprint_text = str(recreation_blueprint or "").strip() or "- Not available"

    scene_description = video_data.get("scene_description") or ""
    transcript = (video_data.get("transcript") or "").strip()
    transcript_excerpt = transcript[:2000] if transcript else "Not available"
    transcript_lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    transcript_line_hints = (
        "\n".join(
            f"- Line {idx}: {line[:150]}"
            for idx, line in enumerate(transcript_lines, start=1)
        )
        if transcript_lines
        else "- Not available"
    )

    return f"""
Video ID: {video_data.get("video_id", "")}
Title: {video_data.get("title", "")}
Channel: {video_data.get("channel", "")}
Format: {video_data.get("format", "")}
Niche: {video_data.get("niche", "")}
Primary emotion: {video_data.get("primary_emotion", "")}
Pacing: {video_data.get("pacing", "")}
Hook: {video_data.get("hook", "")}
Hook style: {video_data.get("hook_style", "")}

Scene description:
{scene_description or "Not available"}

Story arc:
{analysis.get("story_arc", "Not available")}

Visual timeline:
{timeline_text}

Shot composition:
{analysis.get("shot_composition", "Not available")}

Editing and pacing:
{analysis.get("editing_and_pacing", "Not available")}

On-screen text and graphics:
{analysis.get("on_screen_text_and_graphics", "Not available")}

Audio and voice pattern:
{analysis.get("audio_and_voice_pattern", "Not available")}

Recreation blueprint:
{recreation_blueprint_text}

Transcript excerpt:
{transcript_excerpt}

Transcript/rhyme lines (for scene-wise cue mapping):
{transcript_line_hints}
""".strip()


def _generate_scene_prompts(video_brief: str, video_data: dict[str, Any]) -> dict[str, Any]:
    if not Config.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it in your .env file.")

    client = openai.OpenAI(api_key=Config.OPENAI_API_KEY, timeout=90)

    system_prompt = (
        "You are an expert kids-content writer and prompt engineer. "
        "You create original nursery rhymes and scene prompts for reference-conditioned image generation. "
        "The main character is fixed by a reference image (name: Liya), so never redefine "
        "or alter character identity details in text prompts. "
        "Create energetic preschool music-video scenes with frequent micro-beat changes. "
        "Prioritize cinematic specificity, clear lyrical progression, and vivid visual direction. "
        "Output must be valid JSON only."
    )

    min_scenes, max_scenes, target_scenes = _estimate_scene_targets(video_data)

    user_prompt = f"""
Create an original kids rhyme package and scene-wise prompts for image generation from this video brief.
The workflow is:
- Scene 1 uses Liya reference image from /reference.
- Scene 2 uses previous generated scene image as continuity reference.
- Continue chaining in this way for all scenes.

Creative direction:
- Emulate a cheerful preschool 3D nursery-rhyme aesthetic similar to top kids sing-along channels.
- Keep visuals highly colorful, safe, friendly, and emotionally expressive.
- Use fast visual progression: each scene should represent a distinct micro-beat.
- Treat transcript/rhyme/script cues in the video brief as canon source material for scene ideas.
- Cover the full script/rhyme progression across all scenes in order, not just the opening lines.

Rules:
1) Return ONLY JSON (no markdown, no explanation).
2) Use this exact schema:
{{
  "rhyme_title": "Short catchy rhyme title.",
  "rhyme_lyrics": "Original multi-line nursery rhyme lyrics (8-20 short lines) suitable for song generation.",
  "music_style": "One compact style string for music generation (genre + tempo + mood + instruments + vocal direction).",
  "style_lock": "One short line describing visual style that should remain consistent.",
  "global_negative_constraints": "One short line of things to avoid globally.",
  "thumbnail_prompt": "One concise, production-ready YouTube Shorts thumbnail prompt using Liya in the same visual world, including exactly one specific 2-5 word catchy headline text to render on the thumbnail (and no other text).",
  "scenes": [
    {{
      "scene_number": 1,
      "title": "Opening",
      "time_range": "0s-10s",
      "prompt": "Final image prompt text for this scene."
    }}
  ]
}}
3) Create between {min_scenes} and {max_scenes} scenes, targeting around {target_scenes} scenes.
4) Prioritize MAXIMUM useful scene coverage: break the timeline into many short visual beats.
5) Do NOT describe Liya's face/body/outfit specifics; character identity comes from reference images.
6) Each scene `prompt` must mention scene action, setting, mood, camera framing, lighting, color direction, key props/background elements, continuity cues, and one script/rhyme/transcript cue when available.
7) Make each scene `prompt` highly detailed, production-ready, and 80-140 words.
8) Maintain one coherent world/style progression across all scenes.
9) Vary framing and motion across scenes (wide, medium, close-up, tracking, overhead when suitable).
10) Use simple kid-friendly actions, props, and environments.
11) Align each scene to the provided story arc + visual timeline beats in order, and weave in matching transcript/rhyme lines scene-wise (exact phrase or a clean adaptation).
12) Ensure full rhyme coverage scene-wise: distribute your generated rhyme lines across the full scene list in chronological order so no major lyric section is skipped.
13) Inside every scene `prompt`, include a clearly labeled cue sentence in natural flow, like: Script cue: "<exact lyric line or clean adaptation>".
14) If transcript is sparse or missing, derive script-like cues from scene description, hook, and audio pattern while keeping scene-wise progression clear.
15) `rhyme_lyrics` must be fully original, kid-safe, singable, and easy to pronounce by children.
16) `music_style` must be concise and production-ready for an external music API input (rhyme + style).
17) Also provide `thumbnail_prompt` for a highly clickable YouTube Shorts thumbnail:
    - Keep Liya identity reference-based (do not redefine face/body details).
    - Include one strong emotion, one clear focal action, and bold color contrast.
    - Include exactly one specific 2-5 word headline text that should appear on the thumbnail and match the video topic.
    - Do not include any other text besides that single headline (no subtitle, label, logo text, or extra words).
    - Request vertical 9:16 composition and place text where it stays readable and does not cover the face.
    - Include camera framing, lighting direction, background simplicity, and focal hierarchy.
    - Keep it detailed, production-ready, and 55-95 words.

Video brief:
{video_brief}
""".strip()

    response = client.chat.completions.create(
        model=Config.OPENAI_MODEL,
        temperature=0.4,
        max_tokens=3500,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_content = (response.choices[0].message.content or "").strip()
    cleaned = re.sub(r"^```json\s*|```$", "", raw_content, flags=re.MULTILINE).strip()

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("OpenAI response is not a JSON object.")

    rhyme_title = data.get("rhyme_title")
    rhyme_lyrics = data.get("rhyme_lyrics")
    music_style = data.get("music_style")
    style_lock = data.get("style_lock")
    global_negative_constraints = data.get("global_negative_constraints")
    thumbnail_prompt = data.get("thumbnail_prompt")
    scenes = data.get("scenes")
    if not isinstance(rhyme_title, str) or not rhyme_title.strip():
        raise ValueError("Response missing rhyme_title.")
    if not isinstance(rhyme_lyrics, str) or not rhyme_lyrics.strip():
        raise ValueError("Response missing rhyme_lyrics.")
    if not isinstance(music_style, str) or not music_style.strip():
        raise ValueError("Response missing music_style.")
    if not isinstance(style_lock, str) or not style_lock.strip():
        raise ValueError("Response missing style_lock.")
    if not isinstance(global_negative_constraints, str):
        raise ValueError("Response missing global_negative_constraints.")
    if thumbnail_prompt is None:
        thumbnail_prompt = ""
    if not isinstance(thumbnail_prompt, str):
        raise ValueError("Response has invalid thumbnail_prompt.")
    if not isinstance(scenes, list):
        raise ValueError("Response missing scenes list.")

    normalized_scenes: list[dict[str, str]] = []
    for scene_index, item in enumerate(scenes[:max_scenes], start=1):
        if not isinstance(item, dict):
            continue
        raw_scene_number = str(item.get("scene_number", "")).strip()
        scene_number = raw_scene_number if raw_scene_number else str(scene_index)
        normalized_scenes.append(
            {
                "scene_number": scene_number,
                "title": str(item.get("title", "")).strip(),
                "time_range": str(item.get("time_range", "")).strip(),
                "prompt": str(item.get("prompt", "")).strip(),
            }
        )

    if not normalized_scenes:
        raise ValueError("No valid scenes were returned by OpenAI.")

    normalized: dict[str, Any] = {
        "rhyme_title": rhyme_title.strip(),
        "rhyme_lyrics": rhyme_lyrics.strip(),
        "music_style": music_style.strip(),
        "style_lock": style_lock.strip(),
        "global_negative_constraints": global_negative_constraints.strip(),
        "thumbnail_prompt": thumbnail_prompt.strip(),
        "scenes": normalized_scenes,
    }

    return normalized


def _save_scene_prompts(
    video_id: str,
    source_json: Path,
    video_data: dict[str, Any],
    scene_prompt_bundle: dict[str, Any],
) -> Path:
    workspace_paths = get_video_workspace_paths(video_id=video_id)
    prompts_dir = workspace_paths["prompts"]
    prompts_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = prompts_dir / f"scene_prompts_{timestamp}.txt"

    rhyme_title = str(scene_prompt_bundle.get("rhyme_title", "")).strip()
    rhyme_lyrics = str(scene_prompt_bundle.get("rhyme_lyrics", "")).strip()
    music_style = str(scene_prompt_bundle.get("music_style", "")).strip()
    style_lock = str(scene_prompt_bundle.get("style_lock", "")).strip()
    global_negative_constraints = str(
        scene_prompt_bundle.get("global_negative_constraints", "")
    ).strip()
    thumbnail_prompt = str(scene_prompt_bundle.get("thumbnail_prompt", "")).strip()
    scenes = scene_prompt_bundle.get("scenes", [])
    if not isinstance(scenes, list):
        scenes = []

    lines: list[str] = [
        f"Video ID: {video_id}",
        f"Title: {video_data.get('title', '')}",
        f"Source JSON: {source_json.as_posix()}",
        f"Generated At: {datetime.now().isoformat()}",
        "Character: Liya (fixed via reference image chaining)",
        "Chaining: Scene 1 uses master reference image; Scene N uses Scene N-1 output as reference",
        "",
        "[RHYME_TITLE]",
        rhyme_title or "Untitled Kids Rhyme",
        "",
        "[RHYME]",
        rhyme_lyrics or "Not available",
        "",
        "[MUSIC_STYLE]",
        music_style
        or "Kids nursery rhyme pop, upbeat 120 BPM, playful percussion, soft synths, warm child-friendly vocal.",
        "",
        f"Style Lock: {style_lock}",
        f"Global Negative Constraints: {global_negative_constraints}",
        "",
        "Scene-wise prompts:",
        "",
    ]

    for idx, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            continue
        scene_number = str(scene.get("scene_number", "")).strip() or str(idx)
        scene_prompt_text = str(scene.get("prompt", "")).strip()
        if not scene_prompt_text:
            continue

        lines.extend(
            [
                f"[SCENE {scene_number}]",
                (f"Title: {str(scene.get('title', '')).strip()}").rstrip(),
                (f"Time Range: {str(scene.get('time_range', '')).strip()}").rstrip(),
                (
                    f"{scene_prompt_text} "
                    f"Style continuity: {style_lock}. "
                    f"Avoid: {global_negative_constraints}."
                ).strip(),
                "",
            ]
        )

    if not thumbnail_prompt:
        first_scene = scenes[0] if scenes and isinstance(scenes[0], dict) else {}
        fallback_scene_prompt = str(first_scene.get("prompt", "")).strip()
        thumbnail_prompt = (
            "Create a highly clickable YouTube Shorts thumbnail featuring Liya in the same "
            "visual world, with strong emotion, bold color contrast, vertical framing, and "
            "large readable 2-5 word headline text matching the video topic. "
            "Only include that one headline and no other text elements. "
            f"Scene concept: {fallback_scene_prompt or 'Cheerful preschool music micro-beat moment.'}"
        ).strip()

    lines.extend(
        [
            "[THUMBNAIL]",
            (
                f"{thumbnail_prompt} "
                f"Style continuity: {style_lock}. "
                f"Avoid: {global_negative_constraints}."
            ).strip(),
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate scene-wise image prompts for a video ID."
    )
    parser.add_argument(
        "--video-id",
        type=str,
        help="YouTube video ID from pipeline output JSON.",
    )
    args = parser.parse_args()

    video_id = (args.video_id or "").strip()
    if not video_id:
        video_id = input("Enter video ID: ").strip()
    if not video_id:
        raise ValueError("videoID is required.")

    video_data, source_json = _run_with_retries(
        operation_name="find video in pipeline outputs",
        operation=lambda: _find_video_in_outputs(video_id),
        retry_exceptions=(FileNotFoundError, ValueError, OSError, json.JSONDecodeError),
    )
    brief = _build_video_brief(video_data)
    scene_prompt_bundle = _run_with_retries(
        operation_name="generate scene prompts",
        operation=lambda: _generate_scene_prompts(brief, video_data),
        retry_exceptions=(
            openai.OpenAIError,
            TimeoutError,
            ConnectionError,
            json.JSONDecodeError,
            ValueError,
        ),
    )
    saved_path = _run_with_retries(
        operation_name="save scene prompts file",
        operation=lambda: _save_scene_prompts(
            video_id, source_json, video_data, scene_prompt_bundle
        ),
        retry_exceptions=(OSError,),
    )

    print(f"Prompt file saved: {saved_path.as_posix()}")


if __name__ == "__main__":
    main()



import os
import re
import base64
import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import openai
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
from video_workspace import get_video_workspace_paths

load_dotenv()

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_IMAGE_FALLBACK_MODEL = os.getenv("OPENAI_IMAGE_FALLBACK_MODEL", "gpt-image-1")
PROMPTS_DIR     = Path(r"D:\niche-generation\prompts")
REFERENCE_IMAGE = r"D:\niche-generation\reference\Liya.jpeg"
MODEL           = "gemini-2.5-flash-image"  
FALLBACK_MODELS = (
    "gemini-3.1-flash-image-preview",
)
MAX_SCENES      = 5
PROCESS_DELAY_SECONDS = 5

# ──────────────────────────────────────────────
# INIT
# ──────────────────────────────────────────────
if not GEMINI_API_KEY and not OPENAI_API_KEY:
    raise ValueError("No image model API key found. Add GEMINI_API_KEY and/or OPENAI_API_KEY in .env")

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
openai_client = openai.OpenAI(api_key=OPENAI_API_KEY, timeout=90) if OPENAI_API_KEY else None


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    # Prevent Windows cp1252 console crashes on emoji output.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _unicode_ok() -> bool:
    try:
        "🎀".encode(sys.stdout.encoding or "utf-8")
        return True
    except Exception:
        return False


UNICODE_OK = _unicode_ok()
ICONS = {
    "error": "❌" if UNICODE_OK else "[ERROR]",
    "ok": "✅" if UNICODE_OK else "[OK]",
    "prompt": "💬" if UNICODE_OK else "[PROMPT]",
    "refs": "🖼️" if UNICODE_OK else "[REFS]",
    "folder": "📁" if UNICODE_OK else "[DIR]",
    "log": "📋" if UNICODE_OK else "[LOG]",
}


def load_image(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def save_image(data: bytes, path: Path):
    Image.open(BytesIO(data)).save(path, "PNG")

def setup_output_dir(video_id: str) -> Path:
    out = get_video_workspace_paths(video_id=video_id)["scenes"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def detect_mime_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"

def resolve_prompts_file(video_id: str) -> Path:
    workspace_prompts_dir = get_video_workspace_paths(video_id=video_id)["prompts"]
    candidates = sorted(
        workspace_prompts_dir.glob("scene_prompts_*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    candidates = sorted(
        PROMPTS_DIR.glob(f"scene_prompts_{video_id}_*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        f"No prompts file found for videoID '{video_id}'. "
        f"Expected files like scene_prompts_*.txt in '{get_video_workspace_paths(video_id=video_id)['prompts']}' "
        f"or legacy files like scene_prompts_{video_id}_*.txt in '{PROMPTS_DIR}'."
    )

def get_video_id() -> str:
    parser = argparse.ArgumentParser(
        description="Generate chained scene images from prompt file by videoID."
    )
    parser.add_argument(
        "--video-id",
        dest="video_id",
        help="YouTube video ID used in prompt filename (e.g. poWI4n59mwc).",
    )
    args = parser.parse_args()

    video_id = (args.video_id or "").strip()
    if not video_id:
        video_id = input("Enter videoID (e.g. poWI4n59mwc): ").strip()

    if not video_id:
        raise ValueError("videoID is required. Provide --video-id or enter it when prompted.")

    return video_id


def _build_model_candidates(primary_model: str) -> list[str]:
    candidates: list[str] = []
    for model_name in (primary_model, *FALLBACK_MODELS):
        normalized = str(model_name).strip()
        if normalized and normalized not in candidates:
            candidates.append(normalized)
    return candidates


def _generate_content_with_model_fallback(
    *,
    parts: list[types.Part],
    context_label: str,
) -> object:
    if gemini_client is None:
        raise RuntimeError("Gemini image client is not configured.")

    model_candidates = _build_model_candidates(MODEL)
    per_model_attempts = 3
    last_error: Exception | None = None

    for model_index, active_model in enumerate(model_candidates):
        for attempt in range(1, per_model_attempts + 1):
            try:
                return gemini_client.models.generate_content(
                    model=active_model,
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_modalities=["TEXT", "IMAGE"]
                    ),
                )
            except Exception as exc:
                last_error = exc
                if attempt < per_model_attempts:
                    time.sleep(1.2 * attempt)
                    continue
                if model_index < len(model_candidates) - 1:
                    next_model = model_candidates[model_index + 1]
                    print(
                        f"  {ICONS['error']} {context_label} failed with model '{active_model}': {exc}. "
                        f"Retrying with fallback model '{next_model}'."
                    )

    raise RuntimeError(
        f"{context_label} failed across models {', '.join(model_candidates)}: {last_error}"
    )


def _extract_first_image_bytes_from_gemini_response(response: object) -> bytes:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts_list = getattr(content, "parts", None) if content is not None else None
        if not parts_list:
            continue
        for part in parts_list:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is not None and getattr(inline_data, "data", None):
                return inline_data.data

    finish_reasons = [str(getattr(c, "finish_reason", "unknown")) for c in candidates] or ["none"]
    raise RuntimeError(
        f"Gemini model returned no image parts (finish_reasons={','.join(finish_reasons)})"
    )


def _extract_prompt_text(parts: list[types.Part]) -> str:
    prompt_chunks: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            prompt_chunks.append(text.strip())
    return "\n\n".join(prompt_chunks).strip()


def _generate_image_with_openai_fallback(parts: list[types.Part], context_label: str) -> bytes:
    if openai_client is None:
        raise RuntimeError("OpenAI image fallback is not configured (OPENAI_API_KEY missing).")

    prompt_text = _extract_prompt_text(parts)
    if not prompt_text:
        prompt_text = f"{context_label}: generate a high quality image."

    response = openai_client.images.generate(
        model=OPENAI_IMAGE_FALLBACK_MODEL,
        prompt=prompt_text,
        size="1024x1536",
        quality="high",
    )
    images = getattr(response, "data", None) or []
    if not images:
        raise RuntimeError("OpenAI image fallback returned no images.")

    b64_image = getattr(images[0], "b64_json", None)
    if not b64_image:
        raise RuntimeError("OpenAI image fallback returned image payload without b64_json.")

    try:
        return base64.b64decode(b64_image)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode OpenAI image payload: {exc}") from exc


def _generate_image_bytes(parts: list[types.Part], context_label: str) -> bytes:
    gemini_error: Exception | None = None
    if gemini_client is not None:
        try:
            gemini_response = _generate_content_with_model_fallback(
                parts=parts,
                context_label=context_label,
            )
            return _extract_first_image_bytes_from_gemini_response(gemini_response)
        except Exception as exc:
            gemini_error = exc
            if openai_client is not None:
                print(
                    f"  {ICONS['error']} {context_label} Gemini pipeline failed: {exc}. "
                    f"Retrying with OpenAI fallback model '{OPENAI_IMAGE_FALLBACK_MODEL}'."
                )

    if openai_client is not None:
        return _generate_image_with_openai_fallback(parts, context_label)

    if gemini_error is not None:
        raise RuntimeError(f"{context_label} failed and OpenAI fallback is unavailable: {gemini_error}")
    raise RuntimeError(f"{context_label} failed: no image generation client is configured.")


# ──────────────────────────────────────────────
# PROMPT PARSER
# Supports 3 formats:
#   Format A — numbered:       1. Liya sings in a garden...
#   Format B — scene labels:   [SCENE 1] Liya sings...
#   Format C — plain lines:    one prompt per line
# ──────────────────────────────────────────────
def parse_prompts(filepath: str) -> tuple[list[dict], str]:
    text = Path(filepath).read_text(encoding="utf-8")
    scenes = []
    thumbnail_prompt = ""

    thumbnail_match = re.search(
        r"\[THUMBNAIL\]\s*(.+?)(?=\n\[[A-Z ]+\]|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if thumbnail_match:
        thumbnail_prompt = thumbnail_match.group(1).strip()

    # Format A
    numbered = re.findall(r'(\d+)[.)]\s+(.+?)(?=\n\d+[.)]|\Z)', text, re.DOTALL)
    if numbered:
        for i, (num, prompt) in enumerate(numbered):
            scenes.append({"index": i + 1, "label": f"scene_{int(num):03d}", "prompt": prompt.strip()})
        return scenes, thumbnail_prompt

    # Format B
    labeled = re.findall(
        r'\[SCENE\s*(\d+)\]\s*(.+?)(?=\[SCENE|\[THUMBNAIL\]|\[RHYME\]|\[MUSIC_STYLE\]|\[RHYME_TITLE\]|\Z)',
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if labeled:
        for i, (num, prompt) in enumerate(labeled):
            scenes.append({"index": i + 1, "label": f"scene_{int(num):03d}", "prompt": prompt.strip()})
        return scenes, thumbnail_prompt

    # Format C — plain lines
    for i, line in enumerate(l.strip() for l in text.splitlines() if l.strip()):
        if line.startswith("[") and line.endswith("]"):
            continue
        scenes.append({"index": i + 1, "label": f"scene_{i+1:03d}", "prompt": line})

    return scenes, thumbnail_prompt


# ──────────────────────────────────────────────
# GENERATE ONE SCENE
# ──────────────────────────────────────────────
def generate_scene(
    prompt: str,
    master_bytes: bytes,
    master_mime_type: str,
    prev_bytes: bytes | None,
) -> bytes:
    """
    Sends to Nano Banana:
      - master reference image  (always — visual DNA anchor)
      - previous scene image    (from scene 2 onwards — chain reference)
      - scene prompt text

    Character identity comes entirely from the images — no text description.
    """

    if prev_bytes is None:
        # Scene 1 — master reference only
        parts = [
            types.Part.from_bytes(data=master_bytes, mime_type=master_mime_type),
            types.Part.from_text(
                text=(
                    f"Using the character shown in this reference image exactly as-is "
                    f"(same face, hair, skin, outfit can be changed but not the character itself — do not change anything about the character), "
                    f"generate this new scene: {prompt}"
                )
            ),
        ]
    else:
        # Scene 2+ — master ref + previous scene output
        parts = [
            types.Part.from_bytes(data=master_bytes, mime_type=master_mime_type),
            types.Part.from_bytes(data=prev_bytes,   mime_type="image/png"),
            types.Part.from_text(
                text=(
                    f"Image 1 is the master character reference. "
                    f"Image 2 is the previous scene (match its exact visual style and lighting). "
                    f"Keep the character identical to both reference images without any changes. "
                    f"Generate this new scene: {prompt}"
                )
            ),
        ]

    return _generate_image_bytes(parts, "Scene generation")


def generate_thumbnail(
    thumbnail_prompt: str,
    master_bytes: bytes,
    master_mime_type: str,
    reference_scene_bytes: bytes | None,
) -> bytes:
    """
    Generate a YouTube Shorts thumbnail image in the same visual world as the scenes.
    """
    thumbnail_instruction = (
        "Create one highly clickable YouTube Shorts thumbnail in the same world and style as the scene sequence. "
        "Keep the character identity locked to the reference image exactly; do not redesign face/body identity details. "
        "Use strong focal hierarchy, vertical 9:16 composition, bold color contrast, and readable subject silhouette. "
        "Add attractive on-image headline text that clearly matches the video topic in 2-5 words "
        "(for example: 'Belly Button Dance'). "
        "Make the text large, high-contrast, and easy to read on mobile, with clean placement that does not cover the face. "
        "Render only this single headline on the image; do not add subtitles, extra words, labels, logos, badges, stickers, or any other text. "
        f"Thumbnail concept prompt: {thumbnail_prompt}"
    )

    parts = [types.Part.from_bytes(data=master_bytes, mime_type=master_mime_type)]
    if reference_scene_bytes is not None:
        parts.append(types.Part.from_bytes(data=reference_scene_bytes, mime_type="image/png"))

    parts.append(types.Part.from_text(text=thumbnail_instruction))

    return _generate_image_bytes(parts, "Thumbnail generation")


# ──────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────
def run():
    try:
        video_id = get_video_id()
    except ValueError as exc:
        print(f"{ICONS['error']} {exc}")
        return

    try:
        prompts_path = resolve_prompts_file(video_id)
    except FileNotFoundError as exc:
        print(f"{ICONS['error']} {exc}")
        return

    print("\n" + "=" * 55)
    print("  LIYA - NANO BANANA CHAINING PIPELINE")
    print("=" * 55)
    print(f"  videoID   : {video_id}")
    print(f"  Model     : {MODEL}")
    print(f"  Prompts   : {prompts_path.name}")
    print(f"  Reference : {Path(REFERENCE_IMAGE).name}")
    print("=" * 55 + "\n")

    # Validate paths
    for label, path in [("Prompts file", prompts_path), ("Reference image", REFERENCE_IMAGE)]:
        if not Path(path).exists():
            print(f"{ICONS['error']} {label} not found:\n   {path}")
            return

    parsed_scenes, parsed_thumbnail_prompt = parse_prompts(str(prompts_path))
    scenes = parsed_scenes[:MAX_SCENES]
    out_dir      = setup_output_dir(video_id)
    master_bytes = load_image(REFERENCE_IMAGE)
    master_mime_type = detect_mime_type(REFERENCE_IMAGE)

    print(f"{ICONS['ok']} {len(scenes)} scenes loaded")
    print(f"{ICONS['folder']} Output -> {out_dir}\n")

    log = [
        f"Run     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model   : {MODEL}",
        f"Scenes  : {len(scenes)}",
        "-" * 40,
    ]

    prev_bytes = None   # starts empty, fills after each successful scene
    success    = 0
    thumbnail_prompt = (
        parsed_thumbnail_prompt
        if parsed_thumbnail_prompt
        else (
            scenes[0]["prompt"]
            if scenes
            else (
                "Cheerful kids short with strong visual hook, strong emotion, high contrast colors, "
                "and a bold 2-5 word thumbnail headline text."
            )
        )
    )

    for scene_idx, scene in enumerate(scenes, start=1):
        idx    = scene["index"]
        label  = scene["label"]
        prompt = scene["prompt"]
        out    = out_dir / f"{label}.png"

        print(f"[{idx:02d}/{len(scenes)}] {label}")
        print(f"  {ICONS['prompt']} {prompt[:85]}{'...' if len(prompt) > 85 else ''}")
        print(f"  {ICONS['refs']} Refs: master" + (" + prev scene" if prev_bytes else " only (scene 1)"))

        try:
            img_bytes  = generate_scene(prompt, master_bytes, master_mime_type, prev_bytes)
            save_image(img_bytes, out)

            prev_bytes = img_bytes   # ← this output becomes next scene's chain reference
            success   += 1

            print(f"  {ICONS['ok']} Saved -> {out.name}\n")
            log.append(f"{ICONS['ok']} {label} -> {out.name}")

        except Exception as e:
            print(f"  {ICONS['error']} Failed: {e}\n")
            log.append(f"{ICONS['error']} {label} -> {e}")
            # prev_bytes unchanged — chain continues from last good image

        if scene_idx < len(scenes):
            print(f"  Sleeping {PROCESS_DELAY_SECONDS}s before next scene...")
            time.sleep(PROCESS_DELAY_SECONDS)

    # Generate YouTube Shorts thumbnail from the same run context
    thumbnail_path = out_dir / "thumbnail_youtube_shorts.png"
    print("[THUMBNAIL] Generating YouTube Shorts thumbnail")
    print(f"  {ICONS['refs']} Refs: master" + (" + last generated scene" if prev_bytes else " only"))
    try:
        thumbnail_bytes = generate_thumbnail(
            thumbnail_prompt=thumbnail_prompt,
            master_bytes=master_bytes,
            master_mime_type=master_mime_type,
            reference_scene_bytes=prev_bytes,
        )
        save_image(thumbnail_bytes, thumbnail_path)
        print(f"  {ICONS['ok']} Saved -> {thumbnail_path.name}\n")
        log.append(f"{ICONS['ok']} thumbnail -> {thumbnail_path.name}")
    except Exception as e:
        print(f"  {ICONS['error']} Failed thumbnail: {e}\n")
        log.append(f"{ICONS['error']} thumbnail -> {e}")

    # Save run log
    log_path = out_dir / "run_log.txt"
    log_path.write_text("\n".join(log), encoding="utf-8")

    print("=" * 55)
    print(f"  {ICONS['ok']} Done  : {success}/{len(scenes)} scenes generated")
    print(f"  {ICONS['folder']} Output: {out_dir}")
    print(f"  {ICONS['log']} Log   : {log_path.name}")
    print("=" * 55)


if __name__ == "__main__":
    run()
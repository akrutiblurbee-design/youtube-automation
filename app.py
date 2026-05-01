import os
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import numpy as np
import torch
from PIL import Image


MODEL_DIR = Path(os.getenv("WAN_MODEL_DIR", "Wan2.2-S2V-14B")).resolve()
WAN_REPO_DIR = Path(os.getenv("WAN_REPO_DIR", "Wan2.2")).resolve()
DEFAULT_PROMPT = "A natural cinematic talking-head video with realistic lip sync."
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, artifacts, distorted face"
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 5.0
DEFAULT_HEIGHT = 704
DEFAULT_WIDTH = 1024
DEFAULT_NUM_FRAMES_PER_CHUNK = 80
DEFAULT_FPS = 16
DEFAULT_AUDIO_SAMPLING_RATE = 16000

_PIPE = None
_PIPE_KIND = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_TORCH_DTYPE = torch.bfloat16 if _DEVICE == "cuda" else torch.float32


def _is_native_wan_checkpoint_layout(model_dir: Path) -> bool:
    return (model_dir / "Wan2.1_VAE.pth").exists() or (model_dir / "models_t5_umt5-xxl-enc-bf16.pth").exists()


def _lazy_import_diffusers():
    import diffusers
    from diffusers import AutoencoderKLWan
    from transformers import Wav2Vec2ForCTC
    from diffusers.utils import export_to_video

    # Wan speech-to-video exists only in newer/nightly diffusers builds.
    pipeline_cls = getattr(diffusers, "WanSpeechToVideoPipeline", None)
    pipeline_kind = "s2v"
    if pipeline_cls is None:
        try:
            from diffusers.pipelines.wan import WanSpeechToVideoPipeline as _WanSpeechToVideoPipeline

            pipeline_cls = _WanSpeechToVideoPipeline
        except Exception as import_exc:
            try:
                from diffusers.pipelines.wan import WanImageToVideoPipeline as _WanImageToVideoPipeline

                pipeline_cls = _WanImageToVideoPipeline
                pipeline_kind = "i2v"
            except Exception:
                raise ImportError(
                    "Neither WanSpeechToVideoPipeline nor WanImageToVideoPipeline is available "
                    f"in your installed diffusers ({diffusers.__version__})."
                ) from import_exc

    return AutoencoderKLWan, pipeline_cls, pipeline_kind, Wav2Vec2ForCTC, export_to_video


def _load_audio(audio_path: Path, sampling_rate: int = DEFAULT_AUDIO_SAMPLING_RATE) -> tuple[np.ndarray, int]:
    # `diffusers.utils.load_audio` is unavailable in some releases (e.g. 0.37.1),
    # so we decode + resample via transformers' ffmpeg helper.
    from transformers.pipelines.audio_utils import ffmpeg_read

    audio_bytes = audio_path.read_bytes()
    audio = ffmpeg_read(audio_bytes, sampling_rate=sampling_rate)
    if audio is None or len(audio) == 0:
        raise ValueError(f"Could not decode audio file: {audio_path}")
    return audio, sampling_rate


def _build_pipeline():
    global _PIPE, _PIPE_KIND
    if _PIPE is not None:
        return _PIPE

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}. "
            "Set WAN_MODEL_DIR env var to your local Wan2.2-S2V model folder."
        )
    if not (MODEL_DIR / "vae").exists():
        # Native Wan2.2 checkpoints (e.g. Wan2.2-S2V-14B) are not laid out like
        # Diffusers repos and cannot be loaded with `from_pretrained` here.
        if _is_native_wan_checkpoint_layout(MODEL_DIR):
            raise ValueError(
                "Detected native Wan2.2 checkpoint layout in WAN_MODEL_DIR. "
                "This app uses Diffusers `from_pretrained`, which requires a Diffusers-formatted model directory "
                "(with subfolders like `vae`, `transformer`, `scheduler`, etc.). "
                "Use one of these options:\n"
                "1) Point WAN_MODEL_DIR to a Diffusers model repo (example: Wan2.2-I2V-A14B-Diffusers), or\n"
                "2) Run native S2V inference via Wan's official `generate.py --task s2v-14B` codebase."
            )
        raise FileNotFoundError(
            f"Model directory appears incomplete for Diffusers: {MODEL_DIR}. "
            "Expected at least a `vae` subfolder."
        )

    AutoencoderKLWan, pipeline_cls, pipeline_kind, Wav2Vec2ForCTC, _ = _lazy_import_diffusers()

    vae = AutoencoderKLWan.from_pretrained(
        str(MODEL_DIR),
        subfolder="vae",
        torch_dtype=torch.float32,
    )

    if pipeline_kind == "s2v":
        audio_encoder = Wav2Vec2ForCTC.from_pretrained(
            str(MODEL_DIR),
            subfolder="audio_encoder",
            torch_dtype=torch.float32,
        )
        _PIPE = pipeline_cls.from_pretrained(
            str(MODEL_DIR),
            vae=vae,
            audio_encoder=audio_encoder,
            torch_dtype=_TORCH_DTYPE,
        )
    else:
        _PIPE = pipeline_cls.from_pretrained(
            str(MODEL_DIR),
            vae=vae,
            torch_dtype=_TORCH_DTYPE,
        )
    _PIPE_KIND = pipeline_kind

    if _DEVICE == "cuda":
        _PIPE.enable_model_cpu_offload()
    else:
        _PIPE.to("cpu")

    return _PIPE


def _run_native_wan_s2v(
    image_file: Path,
    audio_file: Path,
    prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    height: int,
    width: int,
    num_frames_per_chunk: int,
    seed: int,
) -> Path:
    if torch.version.cuda is None:
        raise RuntimeError(
            "Native Wan2.2 S2V requires a CUDA-enabled PyTorch build, but current torch is CPU-only. "
            "Install CUDA torch in this venv, then retry."
        )
    if not WAN_REPO_DIR.exists():
        raise FileNotFoundError(
            f"WAN_REPO_DIR not found: {WAN_REPO_DIR}. Clone https://github.com/Wan-Video/Wan2.2 and/or set WAN_REPO_DIR."
        )
    generate_script = WAN_REPO_DIR / "generate.py"
    if not generate_script.exists():
        raise FileNotFoundError(f"generate.py not found in WAN_REPO_DIR: {WAN_REPO_DIR}")

    out_dir = Path(tempfile.mkdtemp(prefix="wan_native_s2v_"))
    out_video = out_dir / "output_native_s2v.mp4"
    cmd = [
        str(Path("venv") / "Scripts" / "python.exe"),
        str(generate_script),
        "--task",
        "s2v-14B",
        "--size",
        f"{int(width)}*{int(height)}",
        "--ckpt_dir",
        str(MODEL_DIR),
        "--offload_model",
        "True",
        "--convert_model_dtype",
        "--prompt",
        prompt or DEFAULT_PROMPT,
        "--image",
        str(image_file),
        "--audio",
        str(audio_file),
        "--sample_steps",
        str(int(num_inference_steps)),
        "--sample_guide_scale",
        str(float(guidance_scale)),
        "--base_seed",
        str(int(seed)),
        "--infer_frames",
        str(int(num_frames_per_chunk)),
        "--save_file",
        str(out_video),
    ]
    run = subprocess.run(cmd, cwd=str(WAN_REPO_DIR), capture_output=True, text=True)
    if run.returncode != 0:
        err = (run.stderr or run.stdout or "").strip()
        raise RuntimeError(
            "Native Wan S2V generation failed. "
            "If this is a missing dependency error, install Wan requirements in your venv with:\n"
            "  venv\\Scripts\\python.exe -m pip install -r Wan2.2\\requirements.txt\n"
            f"Details:\n{err[-2000:]}"
        )
    if not out_video.exists():
        raise RuntimeError("Native Wan S2V run finished but output video file was not created.")
    return out_video


def _mux_audio_to_video(video_path: Path, audio_path: Path) -> Path:
    merged_path = video_path.with_name(f"{video_path.stem}_with_audio.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(merged_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return merged_path
    except Exception:
        return video_path


def generate_video(
    image_path: str,
    audio_path: str,
    prompt: str,
    negative_prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    height: int,
    width: int,
    num_frames_per_chunk: int,
    fps: int,
    seed: int,
) -> Tuple[Optional[str], str]:
    if not image_path:
        return None, "Please upload an image."
    if not audio_path:
        return None, "Please upload an audio file."

    image_file = Path(image_path)
    audio_file = Path(audio_path)
    if not image_file.exists():
        return None, f"Image file not found: {image_file}"
    if not audio_file.exists():
        return None, f"Audio file not found: {audio_file}"

    try:
        if _is_native_wan_checkpoint_layout(MODEL_DIR):
            final_video_path = _run_native_wan_s2v(
                image_file=image_file,
                audio_file=audio_file,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                num_frames_per_chunk=num_frames_per_chunk,
                seed=seed,
            )
            msg = (
                f"Success. Video saved to: {final_video_path}\n"
                f"Mode: native Wan2.2 S2V | Model: {MODEL_DIR} | Repo: {WAN_REPO_DIR}"
            )
            return str(final_video_path), msg

        _, _, _, _, export_to_video = _lazy_import_diffusers()
        pipe = _build_pipeline()

        image = Image.open(image_file).convert("RGB")
        audio, sampling_rate = _load_audio(audio_file)
        generator = torch.Generator(device=_DEVICE).manual_seed(int(seed))

        if _PIPE_KIND == "s2v":
            output_frames = pipe(
                image=image,
                audio=audio,
                sampling_rate=sampling_rate,
                prompt=prompt or DEFAULT_PROMPT,
                negative_prompt=negative_prompt or None,
                height=int(height),
                width=int(width),
                num_inference_steps=int(num_inference_steps),
                guidance_scale=float(guidance_scale),
                num_frames_per_chunk=int(num_frames_per_chunk),
                generator=generator,
            ).frames[0]
        else:
            audio_seconds = max(0.0, len(audio) / float(sampling_rate))
            estimated_frames = int(round(audio_seconds * int(fps)))
            num_frames = min(161, max(41, estimated_frames if estimated_frames > 0 else int(num_frames_per_chunk) + 1))
            output_frames = pipe(
                image=image,
                prompt=prompt or DEFAULT_PROMPT,
                negative_prompt=negative_prompt or None,
                height=int(height),
                width=int(width),
                num_frames=int(num_frames),
                num_inference_steps=int(num_inference_steps),
                guidance_scale=float(guidance_scale),
                generator=generator,
            ).frames[0]

        out_dir = Path(tempfile.mkdtemp(prefix="wan_s2v_"))
        raw_video_path = out_dir / "output_video.mp4"
        export_to_video(output_frames, str(raw_video_path), fps=int(fps))
        final_video_path = _mux_audio_to_video(raw_video_path, audio_file)

        msg = (
            f"Success. Video saved to: {final_video_path}\n"
            f"Device: {_DEVICE}, DType: {_TORCH_DTYPE}, Model: {MODEL_DIR}"
        )
        if _PIPE_KIND != "s2v":
            msg += (
                "\nWarning: Running in WanImageToVideo fallback mode because WanSpeechToVideoPipeline "
                "is unavailable in this diffusers build. Audio is muxed, but lip-sync conditioning is not applied."
            )
        return str(final_video_path), msg
    except Exception as exc:
        return None, f"Generation failed: {exc}"


def build_ui():
    with gr.Blocks(title="Wan2.2 S2V Local App") as demo:
        gr.Markdown("## Wan2.2 Speech-to-Video (Local)\nUpload one image + one audio file to generate video.")
        gr.Markdown(
            f"Model directory: `{MODEL_DIR}`  \n"
            f"Device: `{_DEVICE}` (CUDA strongly recommended for speed)"
        )

        with gr.Row():
            image_in = gr.Image(type="filepath", label="Input Image")
            audio_in = gr.Audio(type="filepath", label="Input Audio")

        prompt_in = gr.Textbox(label="Prompt", value=DEFAULT_PROMPT)
        negative_prompt_in = gr.Textbox(label="Negative Prompt", value=DEFAULT_NEGATIVE_PROMPT)

        with gr.Row():
            steps_in = gr.Slider(10, 60, value=DEFAULT_STEPS, step=1, label="Inference Steps")
            guidance_in = gr.Slider(1.0, 10.0, value=DEFAULT_GUIDANCE, step=0.1, label="Guidance Scale")

        with gr.Row():
            height_in = gr.Dropdown(choices=[448, 704], value=DEFAULT_HEIGHT, label="Height")
            width_in = gr.Dropdown(choices=[832, 1024], value=DEFAULT_WIDTH, label="Width")
            chunk_in = gr.Slider(40, 120, value=DEFAULT_NUM_FRAMES_PER_CHUNK, step=4, label="Frames per Chunk")

        with gr.Row():
            fps_in = gr.Slider(8, 30, value=DEFAULT_FPS, step=1, label="FPS")
            seed_in = gr.Number(value=42, precision=0, label="Seed")

        run_btn = gr.Button("Generate Video", variant="primary")
        video_out = gr.Video(label="Output Video")
        status_out = gr.Textbox(label="Status", lines=4)

        run_btn.click(
            fn=generate_video,
            inputs=[
                image_in,
                audio_in,
                prompt_in,
                negative_prompt_in,
                steps_in,
                guidance_in,
                height_in,
                width_in,
                chunk_in,
                fps_in,
                seed_in,
            ],
            outputs=[video_out, status_out],
        )
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860)

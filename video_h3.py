"""Local H3 graphs derived from the four installed workflows. Never submit arbitrary graphs."""

import asyncio, json, logging, math, os, secrets, shutil, subprocess, time
from datetime import datetime
from pathlib import Path
from typing import Literal
from PIL import Image, ImageOps
import asset_core as core
import studio as s
import config
import video_runtime as runtime
import video_batch
import video_review
import video_preflight
import video_monitor
import video_lora

MODELS = {
    "fl2va": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "ref2va": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video": "minimax_h3_video_vae_fp16.safetensors",
    "audio": "minimax_h3_audio_vae_fp32.safetensors",
    "turbo": "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors",
}
VIDEO = (".mp4", ".webm", ".mkv", ".mov")
FPS = 24
MAX_SECONDS = 15
MAX_FRAMES = 362


def frames_for(seconds):
    if type(seconds) not in (float, int) or not 0.25 <= seconds <= MAX_SECONDS or not math.isfinite(seconds):
        raise ValueError("Use 0.25–15 seconds per H3 shot. Longer projects need a storyboard.")
    count = max(5, round(seconds * FPS))
    return count + (5 - count % 17) % 17


def resolve_lora(mode, quality, lora, lora_strength):
    root = Path(config.COMFYUI_MAIN).parent / "models"
    return video_lora.select(root, MODELS, mode, quality, lora, lora_strength)


def check_plan(plan):
    """Recheck persisted plans, including retries, before reserving the GPU."""
    count = frames_for(plan.get("requested_seconds"))
    if type(plan.get("frames")) is not int or plan["frames"] != count or count > MAX_FRAMES:
        raise ValueError("Saved frame count differs from the H3 duration. Re-plan this shot.")
    if plan.get("mode") not in ("image","text","reference") or plan.get("quality") not in ("draft","final"):
        raise ValueError("Invalid saved video mode or quality")
    reference = plan["mode"] == "reference"
    steps = 20 if plan["quality"] == "final" else (12 if reference else 4)
    if plan.get("steps") != steps or plan.get("model") != ("ref2va" if reference else "fl2va"):
        raise ValueError("Saved model or steps differ from the selected quality. Re-plan this shot.")
    w,h = plan.get("width"),plan.get("height")
    if not all(type(v) is int and 128 <= v <= 1920 and v % 32 == 0 for v in (w,h)) or w*h > 1344*768:
        raise ValueError("Saved dimensions outside H3 limits")
    selection = resolve_lora(plan["mode"], plan["quality"], plan.get("lora", ""), plan.get("lora_strength", 1.0))
    if selection != {k: plan[k] for k in ("lora", "lora_strength", "lora_stamp") if k in plan}:
        raise ValueError("Saved LoRA changed. Re-plan this shot.")


def prepare(
    prompt,
    mode="text",
    quality="draft",
    width=864,
    height=480,
    seconds=3,
    seed=None,
    first_frame="",
    last_frame="",
    references=None,
    reference_video="",
    audio=False,
    lora="",
    lora_strength=1.0,
):
    if mode not in ("text", "image", "reference") or quality not in ("draft", "final") or not prompt.strip():
        raise ValueError("Supply a scene description, text/image/reference mode and draft/final quality")
    frames = frames_for(seconds)
    if len(prompt) > 12000:
        raise ValueError("Use up to 12000 characters per shot")
    if (
        not all(type(a) == int and 128 <= a <= 1920 and a % 32 == 0 for a in (width, height))
        or width * height > 1344 * 768
    ):
        raise ValueError("Choose multiples of 32 up to 1344x768 total pixels per shot")
    if seed is None:
        seed = secrets.randbits(63)
    if type(seed) != int or not 0 <= seed < 2**63:
        raise ValueError("Seed outside 0..2^63-1")
    refs = references or []
    if not isinstance(refs, list) or len(refs) > 9:
        raise ValueError("Use up to nine reference images")
    if (
        (mode == "image") != bool(first_frame)
        or (last_frame and not first_frame)
        or (mode == "reference") != bool(refs or reference_video)
    ):
        raise ValueError(
            "Text takes no images. Image mode needs first_frame. Reference mode needs references or a reference_video."
        )
    paths = {
        name: str(core.local(v, s.IMAGES))
        for name, v in [
            ("first_frame", first_frame),
            ("last_frame", last_frame),
            *[(f"ref_images.ref_image_{i}", r) for i, r in enumerate(refs)],
        ]
        if v
    }
    if reference_video:
        movie = core.local(reference_video, VIDEO)
        meta = probe(movie)
        if not 2 <= meta["seconds"] <= 15:
            raise ValueError("Reference video must be 2–15 seconds")
        paths["ref_videos.ref_video_0"] = str(movie)
    isref = mode == "reference"
    return dict(
        prompt=prompt,
        mode=mode,
        quality=quality,
        width=width,
        height=height,
        frames=frames,
        requested_seconds=seconds,
        seed=seed,
        inputs=paths,
        hashes={k: core.digest(v) for k, v in paths.items()},
        audio=audio,
        steps=20 if quality == "final" else (12 if isref else 4),
        model="ref2va" if isref else "fl2va",
        **resolve_lora(mode, quality, lora, lora_strength),
    )


def graph(plan, names, key, sage=True):
    data = {}

    def node(name, kind, **params):
        data[name] = dict(class_type=kind, inputs=params)
        return [name, 0]

    model = node("1", "UNETLoader", unet_name=MODELS[plan["model"]], weight_dtype="default")
    clip = node("2", "CLIPLoader", clip_name=MODELS["encoder"], type="minimax")
    vae = node("3", "VAELoader", vae_name=MODELS["video"])
    if sage:
        model = node("20", "PathchSageAttentionKJ", model=model, sage_attention="auto", allow_compile=False)
    if plan["steps"] == 4 and plan.get("lora") != MODELS["turbo"]:
        model = node("21", "LoraLoaderModelOnly", model=model, lora_name=MODELS["turbo"], strength_model=1.0)
    if plan.get("lora"):
        model = node(
            "23", "LoraLoaderModelOnly", model=model,
            lora_name=plan["lora"], strength_model=plan["lora_strength"],
        )
    model = node("22", "MiniMaxH3SigmaShift", model=model, shift_video=12.0, shift_audio=3.0)
    args = dict(
        clip=clip,
        vae=vae,
        prompt=plan["prompt"],
        length=plan["frames"],
        width=plan["width"],
        height=plan["height"],
    )
    for number, (field, filename) in enumerate(names.items(), 40):
        if field.startswith("ref_videos."):
            vid = node(str(number), "LoadVideo", file=filename)
            args[field] = node("60", "GetVideoComponents", video=vid)
        else:
            args[field] = node(str(number), "LoadImage", image=filename)
    if plan["mode"] == "reference":
        args["ref_image_size"] = "match"
        cond = node("4", "MiniMaxH3ReferenceToVideo", **args)
    else:
        cond = node("4", "MiniMaxH3ImageToVideo", **args)
    guider = node("5", "BasicGuider", model=model, conditioning=cond)
    noise = node("6", "RandomNoise", noise_seed=plan["seed"])
    sigmas = node("7", "BasicScheduler", model=model, scheduler="simple", steps=plan["steps"], denoise=1.0)
    sampler = node("8", "KSamplerSelect", sampler_name="res_multistep")
    latent = node(
        "9",
        "SamplerCustomAdvanced",
        noise=noise,
        guider=guider,
        sampler=sampler,
        sigmas=sigmas,
        latent_image=["4", 1],
    )
    frames = node("10", "VAEDecode", samples=latent, vae=vae)
    opts = {}
    if plan["audio"]:
        av = node("13", "VAELoader", vae_name=MODELS["audio"])
        opts["audio"] = node("14", "VAEDecodeAudio", samples=latent, vae=av)
    video = node("11", "CreateVideo", images=frames, fps=float(FPS), bit_depth=8, **opts)
    node("12", "SaveVideo", video=video, filename_prefix="video/Studio/" + key, format="auto", codec="auto")
    return data


def command(args, timeout=180):
    result = subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf8", "replace")[-520:])
    return result.stdout


def probe(file):
    obj = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration:format=duration",
                "-of",
                "json",
                str(file),
            ]
        )
    )
    video = next(i for i in obj["streams"] if i["codec_type"] == "video")
    a, b = map(int, video["avg_frame_rate"].split("/"))
    frames = int(video["nb_read_frames"])
    if frames <= 0 or not a or not b:
        raise ValueError("Unreadable video")
    return dict(
        width=video["width"],
        height=video["height"],
        fps=a / b,
        frames=frames,
        seconds=round(frames * b / a, 4),
        codec=video["codec_name"],
        audio=any(i["codec_type"] == "audio" for i in obj["streams"]),
    )


def inputs(plan, folder):
    result = {}
    for i, (field, path) in enumerate(plan["inputs"].items()):
        if core.digest(path) != plan["hashes"][field]:
            raise ValueError("Input changed, plan again")
        name = f"studio_{folder.name}_{i}"
        if field.startswith("ref_videos."):
            dest = folder / (name + ".mp4")
            command(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-an",
                    "-vf",
                    "fps=24,scale=864:480:force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    str(dest),
                ]
            )
        else:
            dest = folder / (name + ".png")
            with Image.open(path) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
                if field.startswith("ref_images."):
                    img.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                else:
                    img = ImageOps.fit(img, (plan["width"], plan["height"]), Image.Resampling.LANCZOS)
                img.save(dest)
        result[field] = dest
    return result


def publish_clip(source, info):
    """Index ComfyUI's original without linking the verified project copy."""
    library = os.environ.get("GLIMMER_VIDEO_DIR")
    if not library:
        return
    try:
        when = datetime.fromtimestamp(source.stat().st_mtime)
        month = Path(library) / when.strftime("%Y-%m")
        month.mkdir(parents=True, exist_ok=True)
        name = (
            f"{when:%Y-%m-%d %H.%M.%S} - {info['width']}x{info['height']} - "
            f"{info['seconds']:.2f}s - {source.stem[:12]}.mp4"
        )
        entry = month / name
        if not entry.exists() or not entry.samefile(source):
            entry.hardlink_to(source)
        return str(entry)
    except OSError as error:
        logging.warning("Could not link the finished video in the library: %s", error)


def save_result(folder, output, plan):
    paths = list((output / "video" / "Studio").glob(folder.name + "_*.mp4"))
    if len(paths) != 1:
        raise ValueError("No unique saved video for " + folder.name)
    source = paths[0].resolve(strict=True)
    if not source.is_relative_to(output.resolve()):
        raise ValueError("Unexpected video path")
    actual = probe(source)
    for k in ("width", "height", "frames", "audio"):
        if actual[k] != plan[k]:
            raise ValueError(f"Video {k} differs from plan: {actual[k]} vs {plan[k]}")
    if abs(actual["fps"] - FPS) > 0.001:
        raise ValueError("Frame rate differs from plan")
    dest = folder / "clip.mp4"
    if not dest.exists():
        shutil.copyfile(source, dest)
    if core.digest(source) != core.digest(dest):
        raise ValueError("Clip copy changed")
    published = publish_clip(source, actual)
    if published:
        actual["library_file"] = published
    return dict(file=str(dest), source=str(source), sha256=core.digest(dest), **actual)


def spec(key):
    return s.folder("videos", key)


def prompt_guide():
    p = Path(config.MASTER_PROMPT_DIR) / "minimax_prompt.txt"
    return dict(path=str(p), available=p.exists(), sha256=core.digest(p) if p.exists() else None)


class Engine:
    def __init__(self, client, handoff, queue, output, input_dir):
        self.client, self.handoff, self.queue, self.output, self.input_dir = (
            client,
            handoff,
            queue,
            Path(output),
            Path(input_dir),
        )

    async def shot(self, plan, key=None):
        check_plan(plan)
        key = key or s.uid()
        folder = spec(key)
        folder.mkdir(parents=True)
        start = time.monotonic()
        state = dict(key=key, status="preparing", created=time.time(), plan=plan, guide=prompt_guide())

        def update(**data):
            state.update(data, updated=time.time())
            core.atomic(folder / "job.json", state)

        update()
        stop, rows = asyncio.Event(), []
        meter = asyncio.create_task(runtime.trace(folder, stop, rows))
        try:
            sources = await asyncio.to_thread(inputs, plan, folder)
            names = {}
            for field, f in sources.items():
                dest = self.input_dir / f.name
                with dest.open("xb") as out, f.open("rb") as src:
                    shutil.copyfileobj(src, out)
                names[field] = dest.name
            info = await self.client.get_object_info()
            flow = graph(plan, names, key, "PathchSageAttentionKJ" in info)
            missing = {n["class_type"] for n in flow.values()} - info.keys()
            if missing:
                raise RuntimeError("Missing ComfyUI nodes " + str(sorted(missing)))
            update(preflight=video_preflight.validate(flow, plan, info, key))
            core.atomic(folder / "graph.json", flow)
            update(status="submitting", graph_hash=core.digest(folder / "graph.json"))
            async with video_monitor.Watch(self, folder) as progress:
                history = await self.client.run_workflow_and_wait(
                    flow, progress_callback=progress, timeout=video_monitor.WINDOW
                )
            if not history:
                raise RuntimeError("Check ComfyUI history for " + key)
            update(
                status="validating",
                job_id=history.get("_job_id"),
                prompt_id=history.get("_prompt_id"),
                node_timing_s=history.get("_node_timing_s"),
            )
            output = await asyncio.to_thread(save_result, folder, self.output, plan)
            stop.set()
            await meter
            try:
                check = await asyncio.to_thread(
                    video_review.describe,
                    Path(output["file"]),
                    folder / "review",
                    next((v for k, v in plan["inputs"].items() if not k.startswith("ref_videos.")), ""),
                    8 if any(not k.startswith("ref_videos.") for k in plan["inputs"]) else 9,
                )
                output.update(
                    sheet=check["sheet"], motion=check["mean_change"], review_warnings=check["warnings"]
                )
            except Exception as error:
                output["review_warning"] = str(error)[:260]
            update(
                status="complete",
                elapsed_s=round(time.monotonic() - start, 2),
                vram=runtime.metrics(rows),
                **output,
            )
            return {k: v for k, v in state.items() if k not in ("plan", "guide")} | {
                "steps": plan["steps"],
                "seed": plan["seed"],
                "mode": plan["mode"],
                **video_lora.summary(plan),
            }
        except BaseException as exc:
            stop.set()
            await meter
            oom = any(
                t in str(exc).lower()
                for t in ("out of memory", "outofmemoryerror", "cuda error: memory allocation")
            )
            update(
                status="oom"
                if oom
                else "check"
                if state["status"] in ("submitting", "validating")
                else "failed",
                failure=type(exc).__name__,
                vram=runtime.metrics(rows),
                advice="Offer a smaller draft with permission."
                if oom
                else "Check video_job before retrying.",
            )
            if isinstance(exc, Exception):
                raise RuntimeError(f"Video {key}: {str(exc)[:650]}") from exc
            raise

    async def generate(self, plan):
        check_plan(plan)
        async with runtime.reservation(self) as stats:
            data = await self.shot(plan)
        return runtime.record_stats(data, stats)


def register(app, client, handoff, queue, output, input_dir):
    engine = Engine(client, handoff, queue, output, input_dir)
    engine.progress_context = app.get_context

    @app.tool()
    async def generate_video(
        prompt: str,
        mode: Literal["text", "image", "reference"] = "text",
        quality: Literal["draft", "final"] = "draft",
        width: int = 864,
        height: int = 480,
        seconds: float = 3,
        seed: int | None = None,
        first_frame: str = "",
        last_frame: str = "",
        references: list[str] | None = None,
        reference_video: str = "",
        audio: bool = False,
        lora: str = "",
        lora_strength: float = 1.0,
    ) -> dict:
        """Generate one local MiniMax H3 video, 24fps, at most 15 requested seconds (362 native frames). Use storyboard_video for longer projects. Image mode fits first_frame and optional last_frame to size. Reference mode uses ordered pictures or silent 2–15s reference_video. Optional native sound for speech/effects. For a requested LoRA use lora with the exact filename from video_status.loras and lora_strength (default 1.0, zero bypasses). Match its modes. Check job before retrying."""
        return await engine.generate(
            prepare(
                prompt,
                mode,
                quality,
                width,
                height,
                seconds,
                seed,
                first_frame,
                last_frame,
                references,
                reference_video,
                audio,
                lora=lora,
                lora_strength=lora_strength,
            )
        )

    @app.tool()
    async def video_status(include_prompt_guide: bool = False) -> dict:
        """List compatible H3 LoRA filenames and modes in loras. Check local H3 models, video prompt guide, GPU handoff and ffmpeg without starting a model. Use include_prompt_guide for the full video guide."""
        import gpu_handoff

        guide = prompt_guide()
        guide["scope"] = (
            "Writing reference only. Its interview and prompt-only instructions describe the standalone writer. "
            "For rendering use the user's request and the actual MCP capabilities."
        )
        if include_prompt_guide and guide["available"]:
            guide["text"] = Path(guide["path"]).read_text("utf-8-sig")
        root = Path(config.COMFYUI_MAIN).parent / "models"
        folders = dict(
            fl2va="diffusion_models",
            ref2va="diffusion_models",
            video="vae",
            audio="vae",
            encoder="text_encoders",
            turbo="loras",
        )
        weights = {key: (root / folders[key] / name).is_file() for key, name in MODELS.items()}
        return dict(
            models=weights,
            loras=await asyncio.to_thread(video_lora.catalog, root, MODELS),
            video_guide=guide,
            ffmpeg=bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            gpu=await asyncio.to_thread(gpu_handoff.gpu_status),
            handoff_enabled=handoff.enabled,
            fps=FPS,
            frames="5 + 17k",
            max_seconds_per_shot=MAX_SECONDS,
            max_native_frames=MAX_FRAMES,
            managed_video_only=True,
            monitoring_window_s=video_monitor.WINDOW,
            draft_steps={"text": 4, "image": 4, "reference": 12},
            final_steps=20,
        )

    runtime.register(app, engine)
    video_batch.register(app, engine)
    video_review.register(app, engine)
    import video_story, video_gemma

    video_gemma.register(app, engine)

    video_story.register(app, engine)
    return engine

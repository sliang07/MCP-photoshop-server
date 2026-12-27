"""Reference-guided editing with ComfyUI core nodes and MCP image previews."""

import base64
import io
import json
import secrets
from pathlib import Path
from typing import Literal

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from mcp.types import ImageContent, TextContent

from config import (MODEL_ANIMA, MODEL_ANIMA_TEXT_ENCODER, MODEL_ANIMA_VAE,
                    MODEL_KREA2, MODEL_KREA2_STYLE_LORA, MODEL_KREA2_TEXT_ENCODER, MODEL_KREA2_VAE)
from gpu_handoff import NEED_MB
from prompt_rules import unwrap_prompt, with_prompt_rules


MAX_STYLE_REFERENCES = 3  # image inputs on the encoder node


def model_options(info, loader, field):
    """Support both legacy combo lists and current ComfyUI COMBO schemas."""
    spec = info.get(loader, {}).get("input", {}).get("required", {}).get(field, [])
    if spec and isinstance(spec[0], list):
        return spec[0]
    if len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options", [])
    return []


def resolve_model(options, *basenames):
    for basename in basenames:
        for option in options:
            if option.replace("\\", "/").split("/")[-1] == basename:
                return option
    return None


def edit_profiles(info):
    return model_profiles(info, "editing")


def model_profiles(info, task):
    """Resolve installed weights and check the nodes needed for this task."""
    if task not in ("generation", "editing", "outpaint"):
        raise ValueError(f"Unknown model task: {task}")
    unets = model_options(info, "UNETLoader", "unet_name")
    clips = model_options(info, "CLIPLoader", "clip_name")
    vaes = model_options(info, "VAELoader", "vae_name")
    profiles = {}
    for name, model_names, clip_names, vae_name, refs, steps, cfg, use_for in (
        ("krea2", (MODEL_KREA2, "krea2_turbo_nvfp4.safetensors", "krea2_turbo_int8_convrot.safetensors",
                   "krea2_turbo_bf16.safetensors"),
          (MODEL_KREA2_TEXT_ENCODER, "qwen3vl_4b_bf16.safetensors", "qwen3vl_4b_int8_convrot.safetensors"),
          MODEL_KREA2_VAE, None, 8, 1.0,
          "Aesthetic-first text-to-image (Krea 2 Turbo FP8, 12B DiT, 8 steps, er_sde/simple, CFG off). "
          "Generation only: instruction edits, subject references and outpainting use qwen21. "
          "style_reference_paths copies the look of up to 3 images."),
        ("qwen21", ("qwen_image_2.1_int8_convrot.safetensors", "qwen_image_2.1_bf16.safetensors"),
          ("qwen3vl_8b_int8_convrot.safetensors", "qwen3vl_8b_w4a8.safetensors", "qwen3vl_8b_bf16.safetensors"),
          "qwen_image_2.1_vae_bf16.safetensors", 15, *((40, 1.0) if task == "generation" else (30, 3.0)),
          "Detailed generation, typography, transparent output, instruction and reference-guided edits."),
        ("anima", (MODEL_ANIMA, "anima-base-v1.0.safetensors"),
         (MODEL_ANIMA_TEXT_ENCODER,), MODEL_ANIMA_VAE, 0, 30, 4.0,
         "Anime and illustration text-to-image only; not instruction editing or typography."),
        ("minimax_h3", ("minimax_h3_fl2va_pruned_int8_convrot.safetensors" if task == "generation"
                        else "minimax_h3_ref2va_pruned_int8_convrot.safetensors",),
         ("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
         "minimax_h3_video_vae_fp16.safetensors", None, 20, 1.0,
         "Experimental H3 still images and reference edits: sample 5 frames and save the first. RGB output."),
    ):
        if name in ("anima", "krea2") and task != "generation":
            continue
        if name == "minimax_h3" and task == "outpaint":
            continue
        profile = {
            "model": resolve_model(unets, *model_names),
            "clip": resolve_model(clips, *clip_names),
            "vae": resolve_model(vaes, vae_name),
            "default_steps": steps, "default_cfg": cfg, "use_for": use_for,
            "sampler": "er_sde" if name in ("anima", "krea2") else "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        }
        if name == "krea2":
            profile["guidance_type"] = "Turbo is CFG-distilled (cfg 1.0 default); raising cfg runs true classifier-free guidance"
            profile["negative_prompt_supported"] = False
            profile["negative_prompt_supported"] = False
        if name == "minimax_h3":
            profile.update(sampler="res_multistep", scheduler="simple",
                           guidance_type="BasicGuider (cfg unused)", negative_prompt_supported=False,
                           frames=5, saved_frame=0, ref_image_size="match",
                           conditioning_node="MiniMaxH3ImageToVideo" if task == "generation" else "MiniMaxH3ReferenceToVideo")
        if task != "generation":
            profile["max_additional_references"] = refs
        missing = [key for key in ("model", "clip", "vae") if not profile[key]]
        if not missing:
            if task == "generation":
                graph = build_generation_workflow(name, profile, "check", width=512, height=512, seed=1)
            else:
                graph = build_edit_workflow(name, profile, "check", ["check.png"], 512, 512, steps, 1)
            missing = sorted({n["class_type"] for n in graph.values()} - info.keys())
        profile["missing"] = missing
        profile["available"] = not missing
        if name == "krea2":
            lora = resolve_model(model_options(info, "LoraLoaderModelOnly", "lora_name"), MODEL_KREA2_STYLE_LORA)
            graph = build_krea2_style_workflow({**profile, "style_lora": lora}, "check", ["check.png"], 1.0, 512, 512, steps, cfg, 1)
            style_missing = ([] if lora else [MODEL_KREA2_STYLE_LORA]) + sorted({n["class_type"] for n in graph.values()} - info.keys())
            profile["style_lora"] = lora
            profile["style_reference"] = {"available": profile["available"] and not style_missing, "missing": style_missing,
                                          "max_images": MAX_STYLE_REFERENCES, "default_strength": 1.0, "sampler": "euler"}
        profiles[name] = profile
    return profiles


def build_generation_workflow(backend, profile, prompt, negative_prompt="", width=1024, height=1024,
                              steps=None, cfg=None, seed=None, style_images=None, style_strength=1.0):
    """Native ComfyUI text-to-image graphs, with per-model sampling defaults."""
    if backend not in ("krea2", "qwen21", "anima", "minimax_h3"):
        raise ValueError("model must be krea2, qwen21, anima or minimax_h3")
    steps = profile["default_steps"] if steps is None else steps
    cfg = profile["default_cfg"] if cfg is None else cfg
    seed = secrets.randbits(63) if seed is None else seed
    if backend == "minimax_h3":
        return build_h3_image_workflow(profile, prompt, width, height, steps, seed)
    if style_images:
        return build_krea2_style_workflow(profile, prompt, style_images, style_strength, width, height, steps, cfg, seed)
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    model = node("UNETLoader", unet_name=profile["model"], weight_dtype="default")
    clip_type = {"krea2": "krea2", "qwen21": "qwen_image", "anima": "stable_diffusion"}[backend]
    clip = node("CLIPLoader", clip_name=profile["clip"], type=clip_type)
    vae = node("VAELoader", vae_name=profile["vae"])
    if backend == "qwen21":
        encoded = node("TextEncodeQwenImage21", clip=clip, prompt=prompt,
                       negative_prompt=negative_prompt, resolution=1024)
        positive, negative = encoded, [encoded[0], 1]
    else:
        positive = node("CLIPTextEncode", clip=clip, text=prompt)
        negative = node("CLIPTextEncode", clip=clip, text=negative_prompt)
    latent = node("EmptyLatentImage", width=width, height=height, batch_size=1)
    sampled = node("KSampler", model=model, positive=positive, negative=negative,
                   latent_image=latent, seed=seed, steps=steps, cfg=cfg,
                   sampler_name=profile["sampler"],
                   scheduler=profile["scheduler"], denoise=profile["denoise"])
    decoded = node("VAEDecode", samples=sampled, vae=vae)
    node("SaveImage", images=decoded, filename_prefix=f"mcp_{backend}")
    return graph


def build_krea2_style_workflow(profile, prompt, images, strength, width, height, steps, cfg, seed):
    """Krea 2 with a style LoRA and 1-3 style images, following ComfyUI's own template (euler, not er_sde)."""
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    model = node("UNETLoader", unet_name=profile["model"], weight_dtype="default")
    model = node("LoraLoaderModelOnly", model=model, lora_name=profile["style_lora"], strength_model=strength)
    model = node("ModelSamplingFlux", model=model, max_shift=1.15, base_shift=0.5, width=width, height=height)
    clip = node("CLIPLoader", clip_name=profile["clip"], type="krea2")
    vae = node("VAELoader", vae_name=profile["vae"])
    loaded = {f"image{i}": node("LoadImage", image=name) for i, name in enumerate(images, 1)}
    positive = node("TextEncodeQwenImageEditPlus", clip=clip, vae=vae, prompt=prompt, **loaded)
    positive = node("FluxKontextMultiReferenceLatentMethod", conditioning=positive,
                    reference_latents_method="index_timestep_zero")
    negative = node("ConditioningZeroOut", conditioning=positive)
    latent = node("EmptyLatentImage", width=width, height=height, batch_size=1)
    sampled = node("KSampler", model=model, positive=positive, negative=negative, latent_image=latent,
                   seed=seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple", denoise=1.0)
    decoded = node("VAEDecode", samples=sampled, vae=vae)
    node("SaveImage", images=decoded, filename_prefix="mcp_krea2_style")
    return graph


def load_style_references(model, paths=None, strength=None):
    """Check the style options and return (PNG bytes per image, strength) without starting ComfyUI."""
    paths = [paths] if isinstance(paths, str) else list(paths or [])
    if not paths:
        if strength is not None:
            raise ValueError("style_strength needs style_reference_paths")
        return [], 1.0
    if model != "krea2":
        raise ValueError("style_reference_paths works with model='krea2' only; for qwen21 or minimax_h3 "
                         "open an image and use edit_image with reference_paths")
    if len(paths) > MAX_STYLE_REFERENCES:
        raise ValueError(f"style_reference_paths accepts at most {MAX_STYLE_REFERENCES} images")
    strength = 1.0 if strength is None else float(strength)
    if not 0 < strength <= 2:
        raise ValueError("style_strength must be above 0 and at most 2 (1.0 default, 0.7 for crisper lines)")
    images = []
    for path in paths:
        try:
            with Image.open(Path(path)) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGBA")
        except OSError as error:
            raise ValueError(f"Cannot read style reference {path}: {error}") from error
        # The encoder has no alpha input: flatten on white. It scales to about 1 MP itself.
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
        image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        images.append(png_bytes(image))
    return images, strength


async def upload_style_references(comfy, profile, images):
    """Upload checked style images; report a missing LoRA or node instead of ignoring the reference."""
    if not images:
        return []
    if not profile["style_reference"]["available"]:
        raise ValueError(f"Krea 2 style references are unavailable: {profile['style_reference']['missing']}. "
                         "Call get_editing_capabilities.")
    return [await comfy.upload_image(image, f"mcp_style_{secrets.token_hex(12)}.png") for image in images]


def build_edit_workflow(backend, profile, prompt, images, width, height, steps, seed, resolution=0, cfg=None):
    """Use reference conditioning, separate from the sampled output latent."""
    if backend not in ("qwen21", "minimax_h3"):
        raise ValueError("Instruction editing requires qwen21 or minimax_h3; Krea 2 and Anima support generation only")
    if backend == "minimax_h3":
        return build_h3_image_workflow(profile, prompt, width, height, steps, seed, images)
    cfg = profile["default_cfg"] if cfg is None else cfg
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    model = node("UNETLoader", unet_name=profile["model"], weight_dtype="default")
    clip = node("CLIPLoader", clip_name=profile["clip"], type="qwen_image")
    vae = node("VAELoader", vae_name=profile["vae"])
    loaded = []
    for filename in images:
        image = node("LoadImage", image=filename)
        if backend == "qwen21":
            image = node("JoinImageWithAlpha", image=image, alpha=[image[0], 1])
        loaded.append(image)
    model = node("QwenImage21Cache", model=model, device="auto", dtype="default")
    encoder = node("TextEncodeQwenImage21", clip=clip, vae=vae, prompt=prompt,
                   negative_prompt="", resolution=resolution,
                   **{f"images.image_{i + 1}": image for i, image in enumerate(loaded)})
    positive, negative, latent = encoder, [encoder[0], 1], [encoder[0], 2]
    sampled = node("KSampler", model=model, positive=positive, negative=negative,
                   latent_image=latent, seed=seed, steps=steps, cfg=cfg,
                   sampler_name=profile["sampler"], scheduler=profile["scheduler"], denoise=profile["denoise"])
    decoded = node("VAEDecode", samples=sampled, vae=vae)
    node("SaveImage", images=decoded, filename_prefix="mcp_instruction_edit")
    return graph


def build_h3_image_workflow(profile, prompt, width, height, steps, seed, images=()):
    """Use task-specific H3 conditioning and keep one decoded frame."""
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    model = node("UNETLoader", unet_name=profile["model"], weight_dtype="default")
    clip = node("CLIPLoader", clip_name=profile["clip"], type="minimax")
    vae = node("VAELoader", vae_name=profile["vae"])
    inputs = {"clip": clip, "vae": vae, "prompt": prompt,
              "width": max(32, (width + 31) // 32 * 32),
              "height": max(32, (height + 31) // 32 * 32), "length": 5}
    if profile["conditioning_node"] == "MiniMaxH3ReferenceToVideo":
        inputs["ref_image_size"] = profile["ref_image_size"]
        inputs.update({f"ref_images.ref_image_{i}": node("LoadImage", image=filename)
                       for i, filename in enumerate(images)})
    encoded = node(profile["conditioning_node"], **inputs)
    guider = node("BasicGuider", model=model, conditioning=encoded)
    noise = node("RandomNoise", noise_seed=seed)
    sigmas = node("BasicScheduler", model=model, scheduler=profile["scheduler"], steps=steps, denoise=1.0)
    sampler = node("KSamplerSelect", sampler_name=profile["sampler"])
    sampled = node("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler,
                   sigmas=sigmas, latent_image=[encoded[0], 1])
    decoded = node("VAEDecode", samples=sampled, vae=vae)
    still = node("ImageFromBatch", image=decoded, batch_index=0, length=1)
    node("SaveImage", images=still, filename_prefix="mcp_minimax_h3")
    return graph


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def solid_alpha(image):
    """Qwen 2.1 decodes opaque areas a few alpha levels short of 255. Round those up; keep real transparency."""
    if "A" in image.getbands():
        image.putalpha(image.getchannel("A").point(lambda value: 255 if value >= 240 else value))
    return image


def preview_content(image, max_size=1024):
    if not 64 <= max_size <= 2048:
        raise ValueError("max_size must be between 64 and 2048")
    image = image.copy()
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return ImageContent(type="image", mimeType="image/png",
                        data=base64.b64encode(png_bytes(image)).decode("ascii"))


def make_edit_mask(size, mask_path=None, region=None, feather=0):
    """A separate edit mask never changes layer visibility. White means edit."""
    if mask_path and region is not None:
        raise ValueError("Use either mask_path or region, not both")
    if not 0 <= feather <= 128:
        raise ValueError("feather must be between 0 and 128 pixels")
    if mask_path:
        with Image.open(mask_path) as opened:
            mask = ImageOps.exif_transpose(opened).convert("L")
        if mask.size != size:
            raise ValueError("Mask dimensions must match the canvas")
    elif region is not None:
        if len(region) != 4 or any(type(v) is not int for v in region):
            raise ValueError("region must be [x, y, width, height] in canvas pixels")
        x, y, w, h = region
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
            raise ValueError("region must fit inside the canvas")
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rectangle((x, y, x + w - 1, y + h - 1), fill=255)
    else:
        if feather:
            raise ValueError("feather requires mask_path or region")
        return None
    if mask.getbbox() is None:
        raise ValueError("Edit mask is empty")
    if feather:
        # Inward feathering keeps all originally black pixels untouched.
        mask = ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(feather)))
    return mask


def prepare_image(image, max_side, multiple=32):
    image = image.convert("RGBA")
    scale = min(1.0, max_side / max(image.size))
    size = tuple(max(multiple, round(v * scale / multiple) * multiple) for v in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


SAM3_CHECKPOINT = "sam3.pt"
SAM3_1_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"


def sam3_capabilities(info):
    """Report SAM 3 readiness from live node info without starting it or loading GPU models."""
    ckpt = resolve_model(model_options(info, "ImageOnlyCheckpointLoader", "ckpt_name"), SAM3_CHECKPOINT)
    ckpt_1 = resolve_model(model_options(info, "CheckpointLoaderSimple", "ckpt_name"), SAM3_1_CHECKPOINT)
    node_present = "SAM3_Detect" in info
    return {
        "available": bool(ckpt) and node_present,
        "checkpoint": ckpt,
        "sam3_1": ckpt_1,
        "text_prompt_available": bool(ckpt_1) and node_present,
        "node_present": node_present,
    }


def count_selection_regions(mask, max_side=256):
    """Approximate object count: connected components of a downsampled binary mask."""
    if mask.getbbox() is None:
        return 0
    small = mask.copy()
    small.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    w, h = small.size
    data = small.load()
    seen = bytearray(w * h)
    count = 0
    for y in range(h):
        for x in range(w):
            idx = y * w + x
            if seen[idx] or data[x, y] < 128:
                continue
            count += 1
            seen[idx] = 1
            stack = [(x, y)]
            while stack:
                cx, cy = stack.pop()
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if not seen[nidx] and data[nx, ny] >= 128:
                            seen[nidx] = 1
                            stack.append((nx, ny))
    return count


def build_semantic_select_workflow(ckpt, image, point=None, box=None, prompt=None, threshold=0.5, refine=2):
    """SAM3 text/point/box detection -> union mask saved as an image (via MaskToImage).

    Without a text prompt the model loads through ImageOnlyCheckpointLoader
    (original sam3.pt). With a text prompt it loads through CheckpointLoaderSimple
    (SAM 3.1 checkpoint - its text-encoder shape is what the 0.33.0 clip wrapper
    expects) and the prompt is encoded via CLIPTextEncode into the node's optional
    ``conditioning`` input. Point/box prompts can combine with either path.
    """
    graph = {}

    def node(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    source = node("LoadImage", image=image)
    detect_inputs = {
        "image": source, "threshold": threshold,
        "refine_iterations": refine, "individual_masks": False,
    }
    if prompt is not None:
        loader = node("CheckpointLoaderSimple", ckpt_name=ckpt)
        text = node("CLIPTextEncode", clip=[loader[0], 1], text=prompt)
        detect_inputs["model"] = [loader[0], 0]
        detect_inputs["conditioning"] = text
    else:
        detect_inputs["model"] = node("ImageOnlyCheckpointLoader", ckpt_name=ckpt)
    if point is not None:
        detect_inputs["positive_coords"] = json.dumps([{"x": int(point[0]), "y": int(point[1])}])
    if box is not None:
        x, y, w, h = (int(v) for v in box)
        detect_inputs["bboxes"] = {"x": x, "y": y, "width": w, "height": h}
    mask = node("SAM3_Detect", **detect_inputs)
    visual = node("MaskToImage", mask=mask)
    node("SaveImage", images=visual, filename_prefix="mcp_semantic_select")
    return graph


def register_editing_tools(app, comfy, sessions, run_workflow, gpu_tool=lambda need: lambda function: function):
    """gpu_tool(need_mb) wraps tools that run models on the GPU (see gpu_handoff.py)."""
    @app.tool("preview_canvas")
    async def preview_canvas(max_size: int = 1024, session_id: str = "default"):
        """See the current canvas as an MCP image. Use before editing and to inspect results."""
        canvas = sessions.get_or_create(session_id)
        return [TextContent(type="text", text=json.dumps(canvas.get_info())),
                preview_content(canvas.composite(), max_size)]

    @app.tool("get_editing_capabilities")
    async def get_editing_capabilities(start_if_needed: bool = True):
        """Check installed models for generation, editing and outpainting. Automatically starts ComfyUI when needed.

        No manual startup is required. This check does not load generation models.
        Set start_if_needed=False only for a passive check; offline does not mean editing is unavailable.
        Choose qwen21 for detail/text/alpha and reference-guided rendering, krea2 for aesthetic-first
        text-to-image, anima for anime generation, or minimax_h3 for experimental H3 stills.
        Anima is generation-only; upscaling and semantic selection use their dedicated models.
        """
        try:
            if start_if_needed:
                await comfy.start_comfyui()
            info = await comfy.get_object_info()
            stats = await comfy.get_system_stats()
        except Exception as error:
            message = ("Automatic startup or capability check failed; inspect the error and ComfyUI startup configuration."
                       if start_if_needed else
                       "ComfyUI is stopped or unreachable. Call this tool with start_if_needed=True, or call the requested editing tool; it automatically starts ComfyUI.")
            return [TextContent(type="text", text=json.dumps({"connected": False,
                    "auto_start_attempted": start_if_needed, "error": str(error), "message": message}))]
        report = {
            "connected": True, "comfyui_version": stats.get("system", {}).get("comfyui_version"),
            "devices": stats.get("devices", []), "editing": edit_profiles(info),
            "generation": model_profiles(info, "generation"),
            "outpaint": model_profiles(info, "outpaint"),
            "default_edit_backend": "qwen21",
            "default_generation_model": "krea2", "default_outpaint_backend": "qwen21",
            "prompt_guidance": {"tool": "get_prompt_guidance", "models": ["krea2", "qwen21", "anima", "minimax_h3"],
                                "note": "Essential master rules are in tool descriptions; full applicable sources are available without GPU startup."},
            "models": {"diffusion_models": model_options(info, "UNETLoader", "unet_name"),
                       "text_encoders": model_options(info, "CLIPLoader", "clip_name"),
                       "vae": model_options(info, "VAELoader", "vae_name"),
                       "upscalers": model_options(info, "UpscaleModelLoader", "model_name")},
            "sam3": sam3_capabilities(info),
            "notes": ["Availability checks files and nodes; it does not benchmark generation or guarantee VRAM fit.",
                      "semantic_select runs SAM 3 text/point/box prompts on the canvas (point/box use sam3.pt; text prompts use sam3.1_multiplex_fp16.safetensors, both in models/checkpoints). select_object stays the fast color-heuristic fallback.",
                      "edit_image supports independent white-to-edit masks. Default composite edits add a replacement layer; layer_index edits only that layer's pixels; output_mode=extract adds a Qwen 2.1 subject layer. Inspect the preview and reported has_transparency.",
                      "export_mask copies a layer selection to a reusable edit-mask PNG without changing the document; supports invert, expand/shrink and feather.",
                      "Legacy select_object uses color heuristics, not semantic object segmentation.",
                      "outpaint supports qwen21 reference conditioning; original pixels are restored after generation. Style/identity guidance uses edit_image reference_paths.",
                      "batch_generate queues a whole job list, awaits completion, then exports. submit_generation_job returns an ID and exports between images; use get_job_status/list_jobs for progress and cancel_job to stop after the current image.",
                      "Background jobs survive HTTP client disconnect only while the same MCP server process runs. Server restart or closing stdio loses workers/status; exported files remain.",
                      "The GPU may be shared with the host LLM container (OpenAI-compatible API on :11434). With LLM_HANDOFF=1, tools that need its memory pause and restart it automatically; never stop or start that container yourself without explicit approval.",
                      "Full GPU batching procedure: MEMORY.md, section 'GPU Contention & Batching Rule'."],
        }
        return [TextContent(type="text", text=json.dumps(report, indent=2))]

    @app.tool("edit_image")
    @with_prompt_rules("editing", ("qwen21", "minimax_h3"))
    @gpu_tool(lambda args: NEED_MB.get(args["backend"], 0))
    async def edit_image(prompt: str, backend: Literal["qwen21", "minimax_h3"] = "qwen21", reference_paths: list[str] | None = None,
                         mask_path: str | None = None, region: list[int] | None = None,
                         feather: int = 0, steps: int | None = None, seed: int | None = None,
                         max_side: int = 1024, session_id: str = "default", timeout: int | None = None, cfg: float | None = None,
                         layer_index: int | None = None, output_mode: Literal["replace", "extract"] = "replace",
                         h3_reference_detail: Literal["match", "max"] = "match"):
        """Instruction-edit the canvas: remove objects, replace backgrounds, restyle, or use identity references.

        Automatically starts ComfyUI when needed; no manual startup is required.

        backend: qwen21 (default, Qwen Image 2.1, custom 30 steps/CFG 3, RGBA)
        or minimax_h3 (installed ref2va model, 20 steps/res_multistep/simple, saving frame 0 of 5).
        Krea 2 and Anima are generation-only: they have no instruction or reference editing.
        H3 is experimental for stills, outputs RGB, and ignores cfg (BasicGuider); allow 3600 seconds.
        H3 references use <Picture 1> for the canvas, <Picture 2> onward for references, then the mask.
        h3_reference_detail='match' keeps the existing faster reference sizing. 'max' sends original-resolution
        H3 references to its native encoder (up to a 2048px short edge), preserving more detail at higher cost.
        max_side still controls the H3 output's working size independently of reference detail.
        These backends support object removal, background replacement, restyling and references.
        Choose qwen21 for typography/alpha and reference-guided rendering; Krea 2 and Anima are generation-only.
        Qwen 2511 and the original Qwen editor have been retired. Open the source image first.
        Image 1 is the canvas or the specified layer; images 2 onward are reference_paths, in order. For Qwen use
        <image1>, <image2>, etc. with multiple inputs (including a mask); for a lone canvas
        use 'the image' without tags. Describe the change and the identity/features to preserve.
        Qwen recommends at most 10 total images; this ComfyUI node accepts 16 including the mask.
        max_side limits working resolution (1024 default; use 2048 for fine detail), rounded to the model grid.
        Optional mask_path is grayscale, white=edit, black=preserve; or region=[x,y,width,height].
        The mask is sent to the model last. Replace mode preserves outside pixels exactly;
        extraction makes outside pixels transparent.
        Layer visibility masks/selections are not edit masks: pass mask_path or region explicitly.
        By default, returns one undoable replacement layer and a preview; original layers remain hidden.
        With layer_index, replaces only that layer's image. With output_mode='extract' (qwen21 only),
        requests a transparent cutout in a new layer while leaving originals intact.
        has_transparency reports the result's actual alpha; inspect the returned layer preview.
        Inspect the returned preview before retrying; undo a failed attempt before another edit.
        timeout defaults to 1800 seconds, or 3600 for H3. Identity preservation is model-dependent.
        Optional cfg overrides Qwen CFG; H3 uses BasicGuider.
        """
        prompt = unwrap_prompt(prompt)
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if backend not in ("qwen21", "minimax_h3"):
            raise ValueError("backend must be qwen21 or minimax_h3; qwen, qwen2511 and flux2 are retired")
        if max_side < 32:
            raise ValueError("max_side must be at least 32")
        if h3_reference_detail not in ("match", "max"):
            raise ValueError("h3_reference_detail must be match or max")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        if seed is None:
            seed = secrets.randbits(63)
        if not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if output_mode not in ("replace", "extract"):
            raise ValueError("output_mode must be 'replace' or 'extract'")
        if output_mode == "extract" and backend != "qwen21":
            raise ValueError("output_mode='extract' requires backend='qwen21'")
        canvas = sessions.get(session_id)
        if canvas is None:
            raise ValueError("Open an image or create a canvas in this session before calling edit_image")
        original_state = canvas.undo_stack[-1]
        if layer_index is not None:
            if layer_index < 0 or layer_index >= len(canvas.layers):
                raise ValueError(f"layer_index {layer_index} out of bounds (0-{len(canvas.layers)-1})")
            source = canvas.layers[layer_index].image.copy()
        else:
            source = canvas.composite()
        mask = make_edit_mask(source.size, mask_path, region, feather)
        references = reference_paths or []
        limit = (15 - int(mask is not None)) if backend == "qwen21" else None
        if limit is not None and len(references) > limit:
            raise ValueError(f"{backend} supports at most {limit} additional references")
        multiple = 32
        working = prepare_image(source, max_side, multiple)
        width, height = working.size
        full_h3_references = backend == "minimax_h3" and h3_reference_detail == "max"
        images = [source.convert("RGBA") if full_h3_references else working]
        for path in references:
            with Image.open(Path(path)) as reference:
                reference = ImageOps.exif_transpose(reference)
                images.append(reference.convert("RGBA") if full_h3_references else prepare_image(reference, max_side, multiple))
        if backend == "qwen21":
            image_name = (lambda i: f"<image{i}>") if references or mask is not None else (lambda i: "the image")
        else:
            image_name = lambda i: f"<Picture {i}>"
        if output_mode == "extract":
            instruction = f"Extract the subject from {image_name(1)}. {prompt.strip()} Place the subject on a transparent background. Preserve the subject's appearance, position, and size exactly."
            if references:
                instruction += " Use the reference images only for the requested subject features."
            if mask is not None:
                images.append(mask.resize(images[0].size, Image.Resampling.NEAREST).convert("RGBA"))
                instruction += (f" {image_name(len(images))} is an extraction mask for {image_name(1)}: "
                                "white marks the area to extract, black marks the area to make transparent. "
                                "Do not render the mask in the result.")
        else:
            instruction = f"Edit {image_name(1)}. {prompt.strip()} Preserve content and identity not affected by the requested change."
            if references:
                instruction += " Use the reference images only for the features requested; keep the canvas as the base image."
            if mask is not None:
                images.append(mask.resize(images[0].size, Image.Resampling.NEAREST).convert("RGBA"))
                instruction += (f" {image_name(len(images))} is an edit mask for {image_name(1)}: "
                                "white marks the area to change, black marks the area to preserve. "
                                "Apply the requested change only in the white area. Do not render the mask in the result.")
        # Readiness checks happen before uploads and expensive inference.
        await comfy.start_comfyui()
        info = await comfy.get_object_info()
        profile = edit_profiles(info)[backend]
        if not profile["available"]:
            raise ValueError(f"{backend} is unavailable: {profile['missing']}. Call get_editing_capabilities.")
        if backend == "minimax_h3":
            profile["ref_image_size"] = h3_reference_detail
        steps = profile["default_steps"] if steps is None else steps
        if steps < 1:
            raise ValueError("steps must be positive")
        files = []
        for image in images:
            name = f"mcp_edit_{secrets.token_hex(12)}.png"
            files.append(await comfy.upload_image(png_bytes(image), name))
        effective_cfg = profile["default_cfg"] if cfg is None else cfg
        if backend == "minimax_h3":
            effective_cfg = 1.0
        workflow = build_edit_workflow(backend, profile, instruction, files, width, height, steps, seed, cfg=effective_cfg)
        result = await run_workflow(workflow, timeout=timeout or (3600 if backend == "minimax_h3" else 1800))
        if not result:
            raise RuntimeError("ComfyUI returned no image; the canvas was not modified")
        with Image.open(io.BytesIO(result)) as opened:
            edited = solid_alpha(opened.convert("RGBA"))
        if edited.size != source.size:
            edited = edited.resize(source.size, Image.Resampling.LANCZOS)
        if sessions.get(session_id) is not canvas or canvas.undo_stack[-1] is not original_state:
            raise RuntimeError("Canvas changed during generation; result was not applied. It remains in ComfyUI output.")
        if mask is not None:
            outside = Image.new("RGBA", source.size) if output_mode == "extract" else source
            edited = Image.composite(edited, outside, mask)
        has_transparency = edited.getchannel("A").getextrema()[0] < 255
        if output_mode == "extract":
            index = canvas.add_layer(name=f"Extract ({backend}, seed {seed}): {prompt[:40]}", image=edited)
            preview_img = canvas.layers[index].image
        elif layer_index is not None:
            canvas.layers[layer_index].image = edited
            canvas._save_state()
            index = layer_index
            preview_img = canvas.layers[layer_index].image
        else:
            for layer in canvas.layers:
                layer.visible = False
            index = canvas.add_layer(name=f"Edit ({backend}, seed {seed}): {prompt[:40]}", image=edited)
            preview_img = canvas.composite()
        report = {"layer": index, "backend": backend, "model": profile["model"], "seed": seed,
                  "steps": steps, "cfg": effective_cfg,
                  "sampler": profile["sampler"], "scheduler": profile["scheduler"],
                  "reference_count": len(references), "masked": mask is not None,
                  "generation_size": [width, height], "canvas_size": list(source.size),
                  "effective_prompt": instruction, "output_mode": output_mode,
                  "source_layer": layer_index, "has_transparency": has_transparency}
        if backend == "minimax_h3":
            report.update(frames=5, saved_frame=0, guidance_type=profile["guidance_type"],
                          reference_detail=h3_reference_detail, reference_sizes=[list(image.size) for image in images])
            if cfg is not None and cfg != 1.0:
                report["sampling_note"] = "H3 uses BasicGuider; the supplied cfg is unused"
        return [TextContent(type="text", text=json.dumps(report)), preview_content(preview_img)]

    @app.tool("export_mask")
    async def export_mask(path: str, index: int | None = None, invert: bool = False, expand: int = 0,
                          feather: float = 0, session_id: str = "default"):
        """Export the active layer's selection mask as a standalone PNG file.

        Takes the current visibility selection and exports an independent white-to-edit mask for use with edit_image(mask_path=returned_path).
        Black pixels are preserved; white pixels are edited. Gaussian feather softens both sides of the boundary.
        The exported file is independent of later layer changes.

        path: absolute or relative file path where the PNG will be written (overwrites existing files).
        index: layer index to export (defaults to active layer). Negative or out-of-range values raise errors.
        invert: if True, invert the mask before other operations.
        expand: signed pixel expansion (positive grows white areas via MaxFilter, negative shrinks via MinFilter).
        feather: Gaussian blur radius in pixels (non-negative) applied last to soften boundaries.
        session_id: canvas session identifier.

        Returns JSON with absolute path, size, source_layer, operations, and a preview image."""
        canvas = sessions.get(session_id)
        if canvas is None:
            raise ValueError(f"Session '{session_id}' not found")
        if index is None:
            index = canvas.active_layer_index
        if index < 0 or index >= len(canvas.layers):
            raise IndexError(f"Layer index {index} out of range")
        layer = canvas.layers[index]
        if layer.mask is None:
            raise ValueError(f"Layer at index {index} has no mask to export")
        if feather < 0:
            raise ValueError("feather must be non-negative")
        mask = layer.mask.convert("L")
        if invert:
            mask = ImageChops.invert(mask)
        if expand != 0:
            kernel_size = 2 * abs(expand) + 1
            if expand > 0:
                mask = mask.filter(ImageFilter.MaxFilter(kernel_size))
            else:
                mask = mask.filter(ImageFilter.MinFilter(kernel_size))
        if feather > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
        target_path = Path(path).resolve()
        png_data = png_bytes(mask)
        target_path.write_bytes(png_data)
        report = {
            "path": str(target_path),
            "size": list(mask.size),
            "source_layer": index,
            "operations": [op for op, enabled in [("invert", invert), ("expand", expand != 0), ("feather", feather > 0)] if enabled],
        }
        return [TextContent(type="text", text=json.dumps(report)), preview_content(mask)]

    @app.tool("semantic_select")
    @gpu_tool(NEED_MB["sam3"])
    async def semantic_select(prompt: str | None = None, point: list[int] | None = None, box: list[int] | None = None,
                              threshold: float = 0.5, refine: int = 2, timeout: int | None = None,
                              session_id: str = "default"):
        """Select a semantic object on the active layer using SAM 3 (text, point, and/or box prompts).

        Automatically starts ComfyUI when needed; no manual startup is required.

        prompt: text description of the object (e.g. "red circle") - runs the SAM 3.1
        checkpoint's text encoder (needs sam3.1_multiplex_fp16.safetensors in
        models/checkpoints). point: [x, y] pixel on the target object. box: [x, y,
        width, height] in canvas pixels. Provide at least one (any combination is
        allowed; point/box alone use sam3.pt). Runs SAM3_Detect on the current
        canvas, sets the resulting union mask as the active layer's selection, and
        returns a mask preview plus coverage/bbox/object-count info. Slower than
        select_object (loads a ~3.4GB model; CPU inference takes minutes).
        """
        if prompt is not None and not prompt.strip():
            raise ValueError("prompt must be a non-empty text description")
        if point is None and box is None and not prompt:
            raise ValueError("Provide a text prompt, a point [x, y], a box [x, y, width, height], or a combination")
        if point is not None and (len(point) != 2 or any(type(v) is not int for v in point)):
            raise ValueError("point must be [x, y] integers in canvas pixels")
        if box is not None and (len(box) != 4 or any(type(v) is not int for v in box)):
            raise ValueError("box must be [x, y, width, height] integers in canvas pixels")
        canvas = sessions.get_or_create(session_id)
        original_state = canvas.undo_stack[-1]
        source = canvas.composite()
        width, height = source.size
        if point is not None and not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError(f"point {point} is outside the {width}x{height} canvas")
        if box is not None:
            bx, by, bw, bh = box
            if min(bx, by) < 0 or min(bw, bh) <= 0 or bx + bw > width or by + bh > height:
                raise ValueError(f"box {box} must fit inside the {width}x{height} canvas")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        if not 0 <= refine <= 5:
            raise ValueError("refine must be between 0 and 5")
        # Readiness checks happen before uploads and expensive inference.
        await comfy.start_comfyui()
        info = await comfy.get_object_info()
        caps = sam3_capabilities(info)
        if not caps["node_present"]:
            raise ValueError("SAM 3 is unavailable: missing the SAM3_Detect node. Call get_editing_capabilities.")
        if prompt:
            if not caps["sam3_1"]:
                raise ValueError(f"SAM 3.1 text prompting is unavailable: missing checkpoint {SAM3_1_CHECKPOINT} in "
                                 f"models/checkpoints. Call get_editing_capabilities.")
            ckpt = caps["sam3_1"]
        else:
            if not caps["checkpoint"]:
                raise ValueError(f"SAM 3 is unavailable: missing checkpoint {SAM3_CHECKPOINT} in models/checkpoints. "
                                 f"Call get_editing_capabilities.")
            ckpt = caps["checkpoint"]
        filename = await comfy.upload_image(png_bytes(source.convert("RGB")), f"mcp_semantic_{secrets.token_hex(12)}.png")
        workflow = build_semantic_select_workflow(ckpt, filename, point, box, prompt, threshold, refine)
        result = await run_workflow(workflow, timeout=timeout)
        if not result:
            raise RuntimeError("ComfyUI returned no mask; the canvas was not modified")
        with Image.open(io.BytesIO(result)) as opened:
            mask = opened.convert("L")
        if mask.size != source.size:
            mask = mask.resize(source.size, Image.Resampling.LANCZOS)
        if sessions.get_or_create(session_id) is not canvas or canvas.undo_stack[-1] is not original_state:
            raise RuntimeError("Canvas changed during detection; result was not applied.")
        bbox = mask.getbbox()
        if bbox is None:
            report = {"tool": "semantic_select", "selected": False, "checkpoint": ckpt,
                      "prompt": {"text": prompt, "point": point, "box": box},
                      "message": "No object detected for the given prompt; the active layer was not changed."}
            return [TextContent(type="text", text=json.dumps(report)), preview_content(mask)]
        layer = canvas.layers[canvas.active_layer_index]
        layer.mask = mask
        canvas._save_state()
        white = sum(mask.histogram()[128:])
        report = {"tool": "semantic_select", "selected": True, "checkpoint": ckpt,
                  "prompt": {"text": prompt, "point": point, "box": box, "threshold": threshold, "refine": refine},
                  "layer": canvas.active_layer_index, "mask_size": [width, height],
                  "bbox": list(bbox), "selected_pixels": white,
                  "coverage": round(white / (width * height), 4),
                  "objects": count_selection_regions(mask)}
        return [TextContent(type="text", text=json.dumps(report)), preview_content(mask)]

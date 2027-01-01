# MCP Photoshop Server

A local MCP (Model Context Protocol) server that combines **Photoshop-style image editing** with **AI image generation** powered by ComfyUI.

This is a standalone editor; it does not control the Adobe Photoshop application.

This repository ships **two MCP servers** that share one ComfyUI install, one GPU-handoff lifecycle and one `.env`:

| Entry point | Server name | What it does |
|---|---|---|
| `server.py` | `photoshop` | Canvas/layer editor, AI generation and instruction editing (Krea 2, Qwen Image 2.1, Anima, MiniMax H3 stills). 50 tools. |
| `pixal3d_server.py` | `pixal3d` | Pixal3D image-to-3D, verified asset revisions/reviews, Glimmer Studio, and local MiniMax H3 **video** (`generate_video`, batches, storyboards, Blender camera shots). 28 tools. |

Register both in your MCP client (see [Configure MCP Client](#configure-mcp-client)). The `pixal3d` server reuses the `photoshop` server's ComfyUI and GPU code — it does not need a separate ComfyUI. Export a Photoshop canvas with `export` first, then pass the PNG to `image_to_3d`.

> **Primarily designed for [Claude Code](https://claude.com/claude-code)** (stdio transport; the `pixal3d` server, Glimmer Studio and H3 video tools are Claude Code workflows — see [STUDIO.md](STUDIO.md) and [VIDEO.md](VIDEO.md)) — **also usable with [Cline](https://github.com/cline/cline)** (stdio transport) **and Open WebUI** (MCP streamable-HTTP transport). This server integrates as an MCP tool provider to enable image generation and editing directly from your Claude Code, Cline or Open WebUI chat.

## Instruction editing upgrade

- `preview_canvas` returns an image the assistant can inspect.
- `get_editing_capabilities` starts ComfyUI if needed and reports live model/node availability without loading generation models.
- `edit_image` defaults to Qwen Image 2.1 with reference guidance, model-visible edit masks, protected outside pixels, and RGBA previews. Composite edits hide originals beneath a new replacement layer; use `set_layer_visibility` or undo to restore them. Pass `layer_index` to edit one layer, or `output_mode="extract"` to add an extracted subject while retaining originals.
- `upscale` now honors its size factor and preserves layer/mask alignment and transparency.

The legacy Flux.1-era tools (`img2img`, `character_transform`, `inpaint`, `controlnet_generate`, `style_transfer`) were removed 2026-09-20 — their models (Flux Kontext, ControlNet, Redux/CLIPVision) are no longer installed. Masked fills, restyling, and style/identity guidance all go through `edit_image` (`region`/`mask_path` for local edits, `reference_paths` for style/identity).

Reconnect the MCP server after saving any in-memory work to load the new tools.

With `COMFYUI_AUTO_KILL=1`, idle shutdown starts after a backend availability check or the end of a workflow or upload. The configured servers stop only a backend they started (or a verified adopted process). A busy or unknown queue defers idle shutdown and re-checks after another `COMFYUI_IDLE_TIMEOUT` interval.

The timer lives in the MCP process: keep that process running through the idle interval. The configured Photoshop and Pixal3D servers leave externally started sessions running. To check whether ComfyUI stayed off, use `get_comfyui_status(start_if_needed=False)`; the default status check starts it again.

ComfyUI does not need to be running beforehand. Call the requested generation/editing tool directly; it starts ComfyUI and waits for readiness. `get_comfyui_status` and `get_editing_capabilities` also start it by default. Pass `start_if_needed=False` only for a passive check. A stopped backend is normal with `COMFYUI_AUTO_KILL=1` (default idle timeout 60s, 120s recommended — a five-second idle timeout was only a live-test setting); it does not mean the tools are unavailable. Startup messages stay out of the MCP protocol stream.

## Features

### Canvas Management
- `new_canvas` — Create a blank canvas with custom dimensions and background color
- `open_image` — Load an existing image file
- `save_project`, `open_project` — Save/reopen layers, masks, names, opacity, blend modes, visibility, dimensions, and the active layer in a local `.mcpproj` file
- `export` — Save to file (PNG/JPG/WEBP); auto-named when `path` is omitted
- `get_info` — View canvas dimensions, layers, undo/redo state

Projects are versioned JSON plus lossless PNGs in a ZIP archive, not PSD files. Saving replaces the target atomically; a failed load leaves the current document intact. Opening starts a fresh undo history. Supply a path in an existing directory.

### AI Image Generation & Editing
- `generate_image` — Text-to-image with `model="krea2"`, `"qwen21"`, `"anima"`, or `"minimax_h3"`
- `outpaint` — Extend left/right/top/bottom with `backend="qwen21"` (Krea 2 and Anima are generation-only); restores the original pixels exactly after generating the new margin

| Model | Generate / batch | Edit / masked edit / references | Outpaint | Default steps / guidance | Sampler | Scheduler |
|---|---|---|---|---|---|---|
| `krea2` (Krea 2 Turbo FP8, 12B DiT) | Yes | No | No | 8 / 1.0 (CFG-distilled, CFG off) | `er_sde` | Simple |
| `qwen21` (Qwen Image 2.1; custom preset) | Yes; detail, typography, alpha | Yes | Yes | Generation 40 / 1; editing and outpaint 30 / 3 | Euler | Simple |
| `anima` (installed Aesthetic v1.1) | Yes; anime/illustration | No | No | 30 / 4 | `er_sde` | Simple |
| `minimax_h3` (FL2VA generation / REF2VA editing, INT8) | Yes; experimental stills | Yes; RGB | No | 20 / BasicGuider | `res_multistep` | Simple |

H3 is available through `generate_image`, `batch_generate`, `submit_generation_job` and `edit_image(backend="minimax_h3")`. It generates the minimum five-frame block and saves frame 0. Editing uses `<Picture 1>` for the canvas, subsequent pictures for references, and the final picture for an optional edit mask; the MCP restores outside-mask pixels afterward. `cfg` and `negative_prompt` are unused and reported when supplied with non-default values. Dimensions round up to multiples of 32 for generation; edits return the original canvas size. H3 allows 3600 seconds per image and does not provide transparent extraction or outpaint.

This adapts `minimax_h3_ref2img_single.json` to installed weights: `minimax_h3_fl2va_pruned_int8_convrot.safetensors` for text generation and `minimax_h3_ref2va_pruned_int8_convrot.safetensors` for reference edits, with `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` and `minimax_h3_video_vae_fp16.safetensors`. Task-specific model/node availability is checked independently. The supplied file's hybrid model, Turbo LoRA and custom speed patches are not required or substituted silently. Five-frame still quality remains experimental. User-supplied examples show usable generation/global edits and a clean anime local redo. The realistic local retry removes a white-out, but the requested armchair replacement is not clearly verified. See both rounds in the [visual review](workflows/README.md#supplied-h3-quality-benchmark).

For H3 edits, `h3_reference_detail="max"` retains original reference detail up to the native encoder's 2048px short-edge limit, at higher memory and sampling cost. The default `"match"` preserves the previous sizing behavior. `max_side` independently controls working output resolution; results return to the original canvas dimensions and retain exact outside-mask protection. Standalone H3 reference workflows follow the first image's proportions, with a configurable output area.

MCP working dimensions use `max_side` and nearest-32 rounding; standalone ComfyUI reference presets use `ImageScaleToTotalPixels` at 0.75MP and save the generated size without resizing back. The native 768-short-edge `adapt_canvas` rule handles reference-video frames only. Assess masked edits for both seamless integration and the requested content change; source preservation alone is insufficient.

[Eight ready-to-open image workflows](workflows/README.md) include H3 text-to-image, one-reference edits, two-reference composition, Krea 2 and Qwen generation, Qwen instruction editing, Anima generation, and general 4x upscaling. Each has a UI and an API JSON version. UI copies are installed under ComfyUI's **MCP Image Presets** folder. Two further API-only graphs in `workflows/api/` — `pixal3d_image_to_model.json` and `pixal3d_multiview.json` — are used by the `pixal3d` server and have no UI copies in the repo. Save in-memory MCP work and reconnect the server to load new tool options.

These are the active MCP presets for the installed models. Qwen generation uses **40 steps / CFG 1**; editing and outpainting use **30 steps / CFG 3**. Both come from blind side-by-side tests on this machine (December 2026, ten image pairs each): CFG 1 won most text, graphics and illustration prompts, while CFG 3 won five edits (four ties, one loss) and both street photos with people. Pass `steps=30, cfg=3` to generate with the old preset, which is also needed for `negative_prompt`: at CFG 1 Qwen ignores it, so the MCP drops it and reports that. ComfyUI's current 2.1 templates use **25 steps / CFG 1 / Euler / Simple**. Older Qwen base and Lightning/Flash recipes do not define the 2.1 defaults; no Lightning LoRA or AuraFlow shift is applied.

All generation paths use a full denoising schedule (`denoise=1.0` on KSampler). Text-to-image defaults to 1024x1024; Anima also suits approximately 1MP portrait/landscape sizes such as 896x1152 and 1152x896. Anima Aesthetic's documented tuning range is 30–50 steps/CFG 4–5; the preset uses the lower end. Anima Turbo and Qwen Lightning/Flash are not active backends.

Krea 2 Turbo uses `krea2_turbo_fp8_scaled.safetensors` (12B DiT, FP8), `qwen3vl_4b_fp8_scaled.safetensors` with CLIP type `krea2`, and `qwen_image_vae.safetensors`. The preset is 8 steps, `er_sde`/simple, denoise 1.0, with CFG distilled off (`cfg` 1.0); raising `cfg` runs true classifier-free guidance and rarely helps. Negative prompts are unused and disclosed when supplied; express desired constraints positively. Krea 2 is generation-only — instruction edits, reference conditioning and outpainting use Qwen 2.1. FP8 scales weights; it does not change the eight-step recipe.

**Krea 2 style references:** `generate_image(style_reference_paths=[...], style_strength=1.0)` copies the look of one to three images (medium, line, color, texture) onto the prompt's subject. `batch_generate` and `submit_generation_job` accept the same two fields per job. Describe only the subject and scene, and pick images without lettering, because text in them comes back as gibberish. `style_strength` 1.0 stays closest to the reference; 0.7 gives bolder, crisper lines. It uses the `krea2_style_reference` LoRA (a style LoRA, not a step-cutting one) at the usual 8 steps/CFG 1 with Euler/simple, as in ComfyUI's template. An image takes about 15 seconds instead of 6 on an RTX 5090. It does not keep a person or object from the reference; use `edit_image` with `reference_paths` for that. Without the LoRA the call returns an error and `get_editing_capabilities` lists what is missing; ordinary Krea 2 generation still works.

Model selection is per call; batch jobs can each choose a different model. Omit `steps`/`cfg` to use the selected model's defaults; explicit values are preserved. `get_editing_capabilities` reports readiness separately for generation, editing and outpainting, including missing files/nodes. Missing or unsupported choices return an error without substituting another model. Defaults remain Krea 2 for generation and Qwen for editing/outpaint. Upscaling and semantic selection retain their dedicated models.

Generation uses native ComfyUI nodes, including `KSampler`/`EmptyLatentImage` for Krea 2 and `TextEncodeQwenImage21` for Qwen. Krea 2/Qwen generation, editing and outpaint default to 1800-second timeouts; batch defaults allocate that time for each Krea 2/Qwen job, including jobs with an omitted model. PNG exports preserve generated alpha; existing visible canvas layers still composite normally. Outpainting uses Qwen reference-guided editing, with original pixels restored by the server rather than relying on the model to preserve them.

Qwen outpaint uses an opaque white margin and the guide's approximately 1-megapixel editing resolution before returning to the requested canvas size. Low-resolution transparent-margin tests produced blank/noisy borders; ordinary `edit_image` retains its existing resolution handling.

References: [Krea 2 (krea.ai)](https://krea.ai), [Qwen 2.1 guide](https://docs.comfy.org/tutorials/image/qwen/qwen-image-2-1), [Anima model settings](https://huggingface.co/circlestone-labs/Anima#generation-settings).

Three saved Krea 2 character-sheet ComfyUI workflows replace the former FLUX.2 Dev sheets. They live only in the local `krea2-setup` folder on the author's machine — they are **not shipped in this repo**. All use the Krea 2 Turbo model/encoder/VAE with 8-step `er_sde`/simple sampling (CFG 1.0) and shared width/height controls. Krea 2 is generation-only, so view consistency is carried by the repeated character description in each prompt rather than a reference latent. The text-to-image sheet renders one 1536x1024 three-view sheet; the multiview workflow generates three 960x1440 views (front/side/back) and stitches them into a 2880x1440 combined sheet; the i2i-style workflow generates three 1024x1024 views into a 3072x1024 combined sheet, with its `LoadImage` kept for reference display only — for true i2i identity locking use `edit_image` (Qwen 2.1). Select your own source in the i2i workflow's LoadImage node.

### Master prompt integration

The image tools apply the relevant rules from the master files in `MASTER_PROMPT_DIR` (set it in `.env` or the environment; when unset, or when it does not point to an existing directory, the repository-local `masters/` folder is the fallback, holding blank example templates of the five expected filenames):

| Tool/model | Source and application |
|---|---|
| Krea 2 generation | `krea2prompt.txt`: aesthetic-first connected prose (usually 20–60 words), concrete style language, exact quoted lettering, positive desired outcomes — Krea 2 is generation-only, so no edit/outpaint master applies |
| Anima generation and batch jobs | `anima_prompt.txt`: hybrid tags/prose, explicit character-to-attribute binding, separate compatible negatives, no score tags for Aesthetic |
| Qwen generation and batch jobs | `qwen_image_2.1_system_prompt_t2i.txt`: detailed English observer prose (roughly 400–500 words), spatial layout, lighting, exact lettering in its original script |
| Qwen edits and outpaint | `qwen_image_2.1_system_prompt_edit.txt`: clear requested changes with untargeted content preserved, separate prose/lettering language rules, correct reference roles |
| H3 generation, batches and edits | `minimax_h3_pseudo_image_master.txt`: one completed still composition, medium-aware prose, spatial layouts, exact lettering/data and explicit `<Picture N>` reference roles |
| `add_text` | Preserve exact supplied lettering; do not paraphrase or add image-prompt tags |

`get_prompt_guidance(model="anima", task="generation")` reads the applicable full master on demand, with its source path and SHA-256. It works through both MCP transports without accessing ComfyUI or the GPU. Essential rules are also included directly in `generate_image`, `edit_image`, `outpaint` and `batch_generate` descriptions, because some clients ignore initialize instructions. Reading the full guide is optional, not an extra prerequisite for every image.

For Qwen, use `get_prompt_guidance(model="qwen21", task="generation")` for the t2i master, or `task="editing"` / `"outpaint"` for the edit master. Pass the master's `rewritten_prompt` text as `prompt`, not its JSON wrapper. Map `wh_ratio` to generation `width`/`height`; `ratio_follow` identifies which image to open as the editing canvas. `edit_image` returns the canvas's dimensions, and `max_side` controls working detail, not aspect ratio. Use outpaint `direction`/`amount` or an explicit canvas operation for framing changes. The guides do not silently change the 1024 defaults, outpaint's internal resolution, or active sampling presets; `max_side=2048` remains available for detailed edits.

Qwen generation descriptions are English; edit descriptions are Chinese for Chinese instructions and English otherwise. Exact rendered text keeps the requested spelling/language. For edits without a specified text language, use the input's dominant text language, then the user's instruction language if the input has no text. Single-image edits/outpaint use natural image references; edits with references or an appended mask use numbered `<imageN>` tags.

H3 uses the full master through `get_prompt_guidance(model="minimax_h3", task="generation")` or `task="editing"`. The H3 master lives in the configured `MASTER_PROMPT_DIR`; the repository's `masters/` folder holds a blank example template of that filename, not the master itself. Its standalone output has three fields: `rewritten_prompt`, `wh_ratio`, and `ratio_follow`. Pass only the decoded prompt string into MCP or ComfyUI. Generation ratios map to width/height; ordinary edits follow `<Picture 1>`, and requested reframing needs a canvas operation. These metadata fields are not new tool arguments. The master is an original still-image adaptation informed by the [community pseudo-image workflow](https://huggingface.co/reverentelusarca/minimax-h3-comfyui-workflows/blob/main/MiniMax-H3-Pseudo-Image-Generation-Workflow.json), its author's layout examples and official H3 guides; it does not impose the video/audio output format or change sampling presets.

The server removes a single surrounding prompt code fence. For Anima Aesthetic/unknown checkpoints, it removes standalone comma-separated `score_*` tags from both positive and negative prompts, while preserving quoted text verbatim; known Anima base checkpoints retain scores. Generation/batch results disclose any normalization. It does not truncate prompts to editorial word targets or automatically append negative tags that could conflict with the request.

Semantic requirements—intent, lighting, composition, character identity, suitable negatives and inspecting results—remain instructions for the calling LLM, not a guaranteed visual validator. The compact rules bundled in tool descriptions (`prompt_rules.py`) are a snapshot; full-guide reads always return the current master file contents. If a master changes, refresh the corresponding compact rules in `prompt_rules.py` and restart/reconnect the server. H3 video, audio/music, historical review and backup files do not override active MCP sampling presets.

### Instruction Editing
- `edit_image` — Qwen Image 2.1 (`qwen21`, default, custom 30 steps/CFG 3) or experimental MiniMax H3 (`minimax_h3`, 20 steps/BasicGuider); Krea 2 and Anima are generation-only. Qwen 2511 and the original Qwen backend are retired. For multiple Qwen inputs, the canvas is `<image1>` and references follow in order; a lone canvas uses natural wording without a tag. An optional white-to-edit mask is appended last and also preserves outside pixels exactly. Layer visibility masks are separate; supply `mask_path` or `region=[x,y,width,height]` explicitly. `max_side=1024` controls working resolution; use 2048 for more detail. Qwen accepts up to 16 total images in the installed node (10 recommended), including canvas and mask. Qwen defaults to a 1800-second timeout; H3 uses 3600 seconds.
- `get_editing_capabilities` — Live ComfyUI model/node availability per task (generation, editing, outpaint; notes also carry the GPU batching rule)
- `preview_canvas` — Render the current canvas so the assistant can inspect results

### Sessions & Batch (multi-document)
- Every canvas tool accepts an optional `session_id` (default `"default"`), so multiple documents can be edited independently in one server process
- `list_sessions` — List open sessions with size, layer count, and undo depth
- `close_session` — Close a session by `session_id`, freeing its canvas
- `batch_generate` — Queue a whole job list on ComfyUI in one pass (single WebSocket connection), await full batch completion, then export results to disk. Existing files are preserved using numeric suffixes such as `_1`.
- `submit_generation_job` — Return a job ID immediately; process images one at a time and export each result before starting the next
- `get_job_status`, `list_jobs` — Read completed-image counts, current item, results, and exported paths
- `cancel_job` — Let the current image finish and export, then skip remaining images; other jobs are unaffected

Background jobs run serially in the submitting MCP process. A restart stops the worker. The job ID still retrieves the last saved status, seeds and exported paths when the local job journal is enabled. If status is `check`, reconcile pending work using the Pixal3D `recover_job` tool before submitting anything else.

### Deterministic Editing (Pillow — no GPU needed)
- `crop`, `resize` — Transform every layer and mask; aspect-preserving resize centers the fitted document in transparent padding
- `rotate`, `flip` — Transform the active layer and mask; expanded rotation pads the other layers without rotating them
- `adjust` — Brightness, contrast, saturation, hue in degrees, sharpness; hue preserves alpha
- `levels` — Black point, mid point (gamma), white point adjustment
- `curves` — Per-channel tone curves (R/G/B) with control points
- `apply_filter` — 17 filters: blur, gaussian_blur, sharpen, contour, detail, edge_enhance, edge_enhance_more, find_edges, smooth, smooth_more, emboss, pixelate, posterize, solarize, invert, grayscale, sepia
- `add_text` — Text overlay with font, color, stroke support. The default font honors `font_size` (Pillow 10.1+); supply a font file for scripts outside its limited glyph coverage.

`apply_filter` accepts optional `radius` (Gaussian blur, default 2), `size` (pixelate, default 8), and `levels` (posterize, default 4). Color-only filters preserve alpha.

### Upscaling
- `upscale` — AI upscaling via ComfyUI: `general` uses `RealESRGAN_x4plus.pth`, `anime` and `face` retain their existing models. An installed model filename is also accepted; the default remains `anime`.

### Layer System
- `add_layer`, `select_layer`, `delete_layer`, `merge_down`, `reorder_layer`
- `set_blend_mode` — 12 modes: normal, multiply, screen, overlay, darken, lighten, color_dodge, color_burn, hard_light, soft_light, difference, exclusion
- `set_layer_opacity` — Per-layer transparency
- `set_layer_visibility`, `rename_layer` — Show/hide or rename an addressed layer
- `duplicate_layer` — Copy pixels, mask, and settings into an independent layer immediately above the original, and select it
- `translate_layer` — Move a layer and its mask by relative pixel offsets, clipping at the canvas edges

These layer operations accept an optional `index` (defaults to the active layer), preserve document dimensions, and are undoable.

Merge-down applies both layers' opacity, masks, and visibility once. Normal blends may have small 8-bit rounding differences. Combinations whose blend depends on deeper layers return an error without changing the document; keep those layers separate or explicitly flatten the document. Undo restores the original layers.

`edit_image` accepts optional `cfg`: it overrides the Qwen CFG (omitted = the current Qwen 30-step/CFG-3 preset). H3 ignores `cfg` — its BasicGuider path forces 1.0. With `layer_index`, the source is that layer's raw pixels and replacement preserves its mask and other settings. With `output_mode="extract"` (Qwen only), the result becomes a new layer while originals retain their pixels and visibility. Inspect the returned preview and `has_transparency`; actual extraction quality depends on the model output. Qwen Image 2.1 already provides the required RGBA capability, so no separate Layered download is needed.

### Selections & Masks
- `select_rect` — Rectangular mask
- `select_ellipse` — Elliptical mask
- `select_object` — Heuristic color/region selection (red, blue, sky, dark, etc.)
- `semantic_select` — SAM 3 semantic object selection (text prompt via SAM 3.1, or point/box) — sets the active layer's mask
- `clear_mask` — Remove layer mask
- `export_mask` — Copy a layer mask to an independent grayscale PNG, optionally invert, grow/shrink with signed `expand`, then `feather`; leaves the document and history unchanged

For reusable AI masks: create a selection, call `export_mask(path="selection.png")`, then pass that path to `edit_image(mask_path="selection.png")`. White permits editing and black protects original pixels. The layer visibility mask remains separate; call `clear_mask` after export if it should no longer hide pixels. Mask export needs no GPU and replaces the explicitly named output file.

### History
- `undo` / `redo` — Full operation history (up to 20 steps)

### System
- `get_comfyui_status` — Check ComfyUI connection (starts it by default; `start_if_needed=False` for a passive check)
- `clear_vram` — Free GPU memory

### Pixal3D, Glimmer Studio and H3 video (`pixal3d_server.py`)

The second server in this repo (`pixal3d`) is stdio-only and local-first:

- **Image to 3D (5 tools)** — `image_to_3d` turns one local image into a textured GLB (draft: 1024 shape / 2K textures; high: graph defaults, 1536 shape / 4K textures), optionally saving a packed Blender project and a verified checkpoint revision. `pixal3d_status` / `gpu_status_local` check readiness without starting a GPU job. `live_import_code` prepares safe `bpy` code for the separate Blender MCP. `concept_to_draft` is the opt-in one-pause image-batch-then-Pixal3D-draft path.
- **Asset revisions & finishing (9 tools)** — `asset_revision` (checkpoint / restore / accept / history), `inspect_asset`, `review_asset` (six views, PBR/CPU-Cycles reviews, turntables), `prepare_asset` (PBR, retopology, reduce, UV unwrap), `export_asset` (godot/web/desktop GLB presets, optional LODs and box proxy), `rig_character` (local biped starting rig), `assemble_scene` (packed scene from accepted props), `asset_library` and `creative_memory` (explicit preferences kept separate from verified techniques/failures).
- **H3 video (7 tools)** — `generate_video` (text / first-frame / reference modes, draft and final, optional native audio and local LoRAs), `video_batch`, `storyboard_video`, `blender_to_video`, plus `video_status`, `video_job` and `draft_with_gemma` (on-request local Gemma 4 prose/shot-prompt drafts). Video submissions require `LLM_HANDOFF=1` and a managed GPU lease: at least 29,000 MiB free, a verified pause, and a re-check before anything is submitted. Jobs are journaled so a disconnect never causes a second submission, and OOM retries need explicit consent.
- **Recovery, sources & approvals (5 tools)** — `recover_job` (reconcile image/video jobs without resubmitting), `orbit_references` (fixed-scale front/left/back/right references from a verified revision), `select_sources` (rank candidate images), and `studio_approval` (stage exact generation arguments for one-use dashboard approval before expensive `image_to_3d` / `concept_to_draft` runs). `review_loop` coordinates local vs. advisor review of a revision.
- **Creative writing (1 tool)** — `write_with_glimmer` sends stories, scenes, and image or video prompts to the running local Glimmer as a separate request, with the reasoning effort chosen per task (see [VIDEO.md](VIDEO.md)).
- **Glimmer Studio** — the local workflow tying Pixal3D, Photoshop, Blender and (optionally, only when permitted) an Opus advisor together: checkpoints, reviews, a loopback dashboard (`Glimmer-Studio.cmd`) and one-use generation approvals. Personal project data lives under `CREATIVE_ROOT` (default `%USERPROFILE%\Documents\Glimmer Studio`) and is kept private.

**Works in tandem with [mcp-for-blender](https://github.com/ahujasid/mcp-for-blender)** (run via `uvx mcp-for-blender`, e.g. `mcp-for-blender@2.7.0`, with its Blender add-on connected): `pixal3d` generates and checkpoints the GLB, then `live_import_code` prepares safe `bpy` code that you pass unchanged to the Blender MCP's `execute_blender_code` to import it into the live scene — the open Blender scene is never touched by `pixal3d` itself. `blender_to_video` can also render a trusted `.blend` camera shot on a separate factory-startup Blender and feed it to H3 as a video input. `pixal3d` needs Blender only for this offline import/review work; `image_to_3d` alone does not.

Start with [STUDIO.md](STUDIO.md) for the 3D workflow, [VIDEO.md](VIDEO.md) for H3 video, and [H3-OPERATIONS.md](H3-OPERATIONS.md) for LoRAs, GPU admission and rollback. Finished H3 clips can also be indexed as hard links by month under `GLIMMER_VIDEO_DIR` (see VIDEO.md).

### GPU handoff with a local LLM

A local LLM container usually fills the GPU, which makes generation very slow. With `LLM_HANDOFF=1`, the generation, editing, outpaint, upscale and semantic selection tools handle this themselves:

1. The LLM client waits for the tool result, so its LLM is idle. The server waits until no other client has used the LLM for 6 seconds, then stops the GPU container publishing `LLM_HANDOFF_PORT`.
2. ComfyUI runs with the whole GPU. One `batch_generate` call or background job uses a single pause for all its images.
3. The server closes ComfyUI, restarts the same container and waits until it answers. Only then does the tool return.

Nothing is stopped when enough GPU memory is free, when a request is invalid, or while the LLM is answering someone else. A detached watchdog restarts the LLM if this server crashes or its client closes. Its log is `.handoff/watchdog.log`.

Set the client's tool timeout to cover generation plus the LLM restart. Clients with short limits (Cline and Open WebUI use about 5 minutes) should use `submit_generation_job` and end the reply; the job starts once the LLM has been quiet for 20 seconds (background jobs use a fixed 1800s busy-wait; foreground tools use `LLM_HANDOFF_BUSY_WAIT`, default 120s). A background job stops if its MCP server process closes.

The free-VRAM admission thresholds (`gpu_handoff.NEED_MB`) are: Krea 2 18,000 MiB, Qwen 2.1 24,000 MiB, Anima 10,000 MiB, MiniMax H3 (stills and video) 29,000 MiB, upscale and SAM 3 6,000 MiB. If enough memory is already free, the LLM is left running.

With `LLM_HANDOFF=0`, the server never touches the container, and an LLM must ask before stopping it. `searxng` is CPU-only and never needs stopping.

## Installation

### Prerequisites
- **Python 3.10+**
- **ComfyUI** installed (auto-start supported — the server automatically launches ComfyUI when needed via `COMFYUI_PYTHON` + `COMFYUI_MAIN` env vars. You can also start ComfyUI manually on port 8188 if preferred.)
- **⚠️ VRAM Warning:** Running ComfyUI without auto-kill causes major OOM on shared GPUs (e.g., 32GB GPU with vLLM). Set `COMFYUI_AUTO_KILL=1` (recommended) so ComfyUI closes when idle. If a local LLM container shares the GPU, also set `LLM_HANDOFF=1` (see [GPU handoff](#gpu-handoff-with-a-local-llm)).
- Required models installed in ComfyUI:

  **Krea 2 Turbo (generation):**
  - `krea2_turbo_fp8_scaled.safetensors` (diffusion_models) — 12B DiT, FP8; 8 steps, `er_sde`/simple, CFG 1.0 (distilled, CFG off)
  - `qwen3vl_4b_fp8_scaled.safetensors` (text_encoders) — Qwen3-VL 4B, CLIP type `krea2`
  - `krea2_style_reference.safetensors` (loras, 0.46 GB, optional) — style references, from [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2)
  - `qwen_image_vae.safetensors` (vae, shared with ANIMA)

  **ANIMA (anime generation):**
  - `anima-aesthetic-v1.1.safetensors` (diffusion_models)
  - `qwen_3_06b_base.safetensors` (text_encoders)
  - `qwen_image_vae.safetensors` (vae)

  **Qwen Image 2.1 (generation and default instruction editor):**
  - `qwen_image_2.1_int8_convrot.safetensors` (diffusion_models)
  - `qwen3vl_8b_int8_convrot.safetensors` (text_encoders)
  - `qwen_image_2.1_vae_bf16.safetensors` (vae)
  - Requires native `TextEncodeQwenImage21`, `QwenImage21Cache`, and `JoinImageWithAlpha` nodes. The old Qwen VAE remains necessary for ANIMA; Qwen 2511 models and Lightning adapters are not used by the editor.

  **Upscaling:**
  - `RealESRGAN_x4plus.pth` (upscale_models) — General/photo upscaling
  - `RealESRGAN_x4plus_anime_6B.pth` (upscale_models) — Anime upscaling
  - `4xFaceUpDAT.pth` (upscale_models) — Face upscaling

  **Semantic Selection (`semantic_select`):**
  - `sam3.pt` (checkpoints) — SAM 3 point/box prompts via `ImageOnlyCheckpointLoader`
  - `sam3.1_multiplex_fp16.safetensors` (checkpoints) — SAM 3.1 text prompts via `CheckpointLoaderSimple` + `CLIPTextEncode`

  **MiniMax H3 (experimental stills, `minimax_h3`; video uses the same FL2VA/REF2VA weights):**
  - `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (diffusion_models) — text generation / first-frame video
  - `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (diffusion_models) — reference editing / reference video
  - `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (text_encoders) — required for video. Stills also accept `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
  - `minimax_h3_video_vae_fp16.safetensors` (vae)
  - `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors` (loras) — video only, added automatically to text and first-frame drafts (4 steps). Reference drafts and final clips do not use it
  - `minimax_h3_audio_vae_fp32.safetensors` (vae) — video only, for clips with sound (`audio=true`)
  - `minimax_prompt.txt` in `MASTER_PROMPT_DIR` — video prompt guide, not included in this repo. `write_with_glimmer` needs it for video prompts; rendering works without it
  - Video additionally needs `ffmpeg`, `ffprobe` and `nvidia-smi` on `PATH`, and `LLM_HANDOFF=1` (see [Pixal3D, Glimmer Studio and H3 video](#pixal3d-glimmer-studio-and-h3-video-pixal3d_serverpy)). Optional H3 video LoRAs go in ComfyUI's `models/loras`; `video_status` lists the compatible ones.

  **Pixal3D (`pixal3d` server; `pixal3d_status` reports any missing file):**
  - `pixal3d_int8_convrot.safetensors` (diffusion_models)
  - `trellis_2_shape_vae_bf16.safetensors` and `trellis_2_texture_vae_bf16.safetensors` (vae)
  - `dino_v3_L_naf_fp32.safetensors` (clip_vision)
  - `moge_2_vitl_normal_fp16.safetensors` (geometry_estimation)
  - `birefnet.safetensors` (background_removal)

  **Blender (`PIXAL3D_BLENDER`):** used for `.blend` projects, asset reviews, revisions and camera shots. Tested with Blender 5.3.1. `image_to_3d` alone does not need it.

  **Optional ComfyUI add-ons:** Pixal3D and H3 video use ComfyUI's built-in nodes (tested with ComfyUI 0.41.0). If ComfyUI-KJNodes is installed, H3 video also uses its SageAttention patch. `checks/install_video_gate.py` installs `glimmer_studio_gate`, which blocks H3 video jobs sent outside the managed tools.

  `get_editing_capabilities` / `pixal3d_status` also accept several fallback weight names for Krea 2, Qwen 2.1 and Anima (e.g. `bf16` / `nvfp4` variants in `editing.model_profiles`); the names above are the ones this install uses.

### Install Dependencies
```bash
cd mcp-photoshop-server
pip install -r requirements.txt
```

### Configure MCP Client
Add to your MCP client configuration — Claude Code (`~/.claude.json` or a project `.mcp.json`), Cline, or Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "photoshop": {
      "command": "python",
      "args": ["<path-to-server>/server.py"],
      "env": {
        "COMFYUI_URL": "http://127.0.0.1:8188",
        "COMFYUI_PYTHON": "<path-to-comfyui>/python_embeded/python.exe",
        "COMFYUI_MAIN": "<path-to-comfyui>/ComfyUI/main.py",
        "COMFYUI_AUTO_KILL": "1",
        "COMFYUI_IDLE_TIMEOUT": "120"
      }
    },
    "pixal3d": {
      "command": "python",
      "args": ["-B", "-u", "<path-to-server>/pixal3d_server.py"],
      "env": {
        "COMFYUI_URL": "http://127.0.0.1:8188",
        "COMFYUI_PYTHON": "<path-to-comfyui>/python_embeded/python.exe",
        "COMFYUI_MAIN": "<path-to-comfyui>/ComfyUI/main.py",
        "COMFYUI_AUTO_KILL": "1",
        "LLM_HANDOFF": "1",
        "PIXAL3D_BLENDER": "blender.exe",
        "CREATIVE_ROOT": "<path-to-private-Glimmer-Studio-folder>"
      }
    }
  }
}
```

The `pixal3d` entry shares the same `COMFYUI_*` values as `photoshop` (both servers manage the same ComfyUI process and must not start a second one). It is stdio-only: Open WebUI uses the `photoshop` server above. Set `PIXAL3D_BLENDER` to a Blender executable path if `blender.exe` is not on `PATH`; offline revision work needs Blender, while `image_to_3d` alone does not.

> **Local artifacts (gitignored):** `.env`, `mcp_http.log`, `unittest_run.txt`, `batch_output/` and `verification/` hold machine-specific paths and runtime outputs (e.g. `.env` points at this machine's ComfyUI install and carries the tailnet `MCP_HTTP_ALLOWED_HOSTS` values; verification status JSONs contain local file paths). They are excluded by `.gitignore` — never commit or share them.

### Using with Open WebUI

The server can also serve Open WebUI over MCP **streamable-HTTP** — it registers as an **external tool server**, so it appears in chat as the **"Mcp Photoshop" tool** (enabled per-chat via the Tools panel, which requires the "Direct Tool Servers" user permission). Each client gets its own server process, so stdio clients (Claude Code, Cline) are unaffected.

1. Double-click `run_openwebui.bat` in this folder. It sets `MCP_TRANSPORT=streamable-http` and `MCP_HTTP_HOST=0.0.0.0` (endpoint `/mcp`); the transport allowlist admits local/Docker clients by default and tailnet peers configured in `.env` (`MCP_HTTP_ALLOWED_HOSTS`), keeping the LAN itself blocked; logs append to `mcp_http.log`.
2. Register the tool server in Open WebUI — admin only, the personal Integrations page accepts OpenAPI servers only. Two ways:
   - **UI (current `open-webui:main` builds):** Settings → **Admin** → **Integrations** → **External Tool Servers** → **Manage Direct Connections** → **Add Connection** → click the **OpenAPI** toggle to switch it to **MCP** (badge shows "MCP Streamable HTTP") → URL `http://host.docker.internal:8000/mcp`, API key left blank (optional), Name `Mcp Photoshop` → Save.
   - **Direct DB (required on v0.11.3 — its connection dialog was type-locked to OpenAPI and could not create an MCP connection):** stop the container, upsert this entry into the SQLite config (`/app/backend/data/webui.db`, table `config`, key `tool_server.connections`), then start it:
     ```json
     [{
       "url": "http://host.docker.internal:8000/mcp",
       "path": "",
       "type": "mcp",
       "auth_type": "none",
       "config": { "enable": true },
       "info": {
         "id": "mcp-photoshop",
         "name": "Mcp Photoshop",
         "description": "Photoshop MCP server (Streamable HTTP): canvas, layers, text, effects, AI generation via ComfyUI"
       }
     }]
     ```

Known limitations (details in `MEMORY.md`):

- Open WebUI discards the MCP `initialize` instructions, so the GPU batching rule never reaches the OWUI model. Compensate in the OWUI model's system prompt: use a distinct `session_id` per chat and include a summary of the GPU batching rule. Claude Code and Cline receive the instructions natively.
- OWUI caps tool calls at `AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER` (default 300 s). Long Krea 2/Qwen edits (up to 1800 s server-side) fail unless the container is run with `AIOHTTP_CLIENT_TIMEOUT_TOOL_SERVER=1800`; include that env var whenever you (re)create the container.
- OWUI chat uploads land in OWUI storage, not Windows paths — `open_image` cannot see them directly. Use `export` to a shared folder, then `open_image` with that path.

### Environment Variables
See [`.env_example`](.env_example) for a complete reference. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MCP_TRANSPORT` | `stdio` | MCP transport: `stdio` (default, e.g. Claude Code or Cline) or `streamable-http` (Open WebUI; served at `/mcp`) |
| `MCP_HTTP_HOST` | `127.0.0.1` | Bind address for the streamable-HTTP server; `0.0.0.0` (set by `run_openwebui.bat`) also admits tailnet peers via the allowlist |
| `MCP_HTTP_ALLOWED_HOSTS` | *(empty)* | Optional comma-separated `host:port` patterns (e.g. a tailnet IP and MagicDNS name) admitted as Host + `http://` Origin; machine-specific, belongs in `.env` |
| `MASTER_PROMPT_DIR` | `masters/` fallback (repository-local, next to `server.py`; blank example templates) | Directory containing the current Krea 2, Anima, Qwen and H3 master files; used when it points to an existing directory, read by `get_prompt_guidance` |
| `COMFYUI_URL` | `http://127.0.0.1:8188` | ComfyUI API endpoint |
| `COMFYUI_START_CMD` | *(optional)* | Path to ComfyUI start .bat (alternative to COMFYUI_PYTHON + COMFYUI_MAIN) |
| `COMFYUI_PYTHON` | *(required for auto-start)* | Path to ComfyUI's embedded `python.exe` |
| `COMFYUI_MAIN` | *(required for auto-start)* | Path to ComfyUI's `main.py` |
| `COMFYUI_ARGS` | `--windows-standalone-build` | Extra startup arguments |
| `COMFYUI_AUTO_KILL` | code default `0`; `1` recommended | `1` = idle-kill ComfyUI after `COMFYUI_IDLE_TIMEOUT` (queue-guarded). `0` = ComfyUI stays up; workflows only call `free_memory()` afterwards |
| `COMFYUI_IDLE_TIMEOUT` | code default `60`; `120` recommended | Seconds of inactivity before idle-kill (only when AUTO_KILL=1). Short values force a cold start for almost every image |
| `COMFYUI_INPUT_DIR` / `COMFYUI_OUTPUT_DIR` | auto-detected | Override ComfyUI `input` / `output` folders (used by the `pixal3d` server and job recovery) |
| `LLM_HANDOFF` | `0` | `1` pauses the local LLM container while a generation tool needs its GPU memory. **Required** for H3 video submissions |
| `LLM_HANDOFF_PORT` | `11434` | Host port that identifies the LLM container |
| `LLM_HANDOFF_BUSY_WAIT` | `120` | Foreground: seconds to wait for other LLM requests before giving up. Background jobs use a fixed 1800s busy-wait instead |
| `LLM_HANDOFF_LOCK_WAIT` | `1800` | Seconds to wait for another MCP session that is generating |
| `LLM_HANDOFF_READY_TIMEOUT` | `420` | Seconds to wait for the restarted LLM to answer |
| `LLM_API_KEY_FILE` | unset | Text file holding the local LLM server key, used by `write_with_glimmer` |
| `COMFYUI_START_TIMEOUT` | `180` | Seconds to wait for ComfyUI to start |
| `WEBSOCKET_TIMEOUT` | `600` | Seconds to wait for workflow completion (fallback when a tool does not set its own timeout, e.g. Anima generation) |
| `MAX_UNDO_STEPS` | `20` | Maximum undo history entries |
| `MAX_UNDO_MEMORY_MB` | `1024` | Uncompressed undo history kept per document; older steps beyond it are compressed, not dropped |
| `LOG_LEVEL` | `WARNING` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `PIXAL3D_BLENDER` | `blender.exe` | Blender executable used by the `pixal3d` server for offline revision/review work |
| `CREATIVE_ROOT` | `%USERPROFILE%\Documents\Glimmer Studio` | Private folder for Glimmer Studio project data (revisions, jobs, dashboard state). Set it to the same absolute folder in every shell that launches the `pixal3d` server or the dashboard. Keep it private. |
| `GLIMMER_VIDEO_DIR` | *(empty)* | When set, finished H3 MP4s are also hard-linked into a `YYYY-MM` library under this folder (same NTFS volume as ComfyUI output). Deleting a library entry leaves the original; editing one in place edits the original. Unset disables indexing. |
| `MCP_DEBUG_LOG` | `0` | Set to a file path to enable ComfyUI debug logging (`comfy_client.py`); `0` disables it |
| `MCP_LOG_LEVEL` | `INFO` | Log level for the streamable-HTTP (`run_openwebui.bat`) entry point; stdio uses `LOG_LEVEL` |
| `STUDIO_CHECKPOINTS` / `STUDIO_JOBS` / `STUDIO_EDITS` / `STUDIO_MULTIVIEW` / `STUDIO_COMBINED` | `1` | Set any of these to `0` to disable that `pixal3d` feature (checkpointing, job journal, finishing edits, orbit multiview, combined concept drafts). Internal only: `GLIMMER_VIDEO_PERMITS` is set by the server for its Claude Code hook, not by the user. |

## Architecture

```
mcp-photoshop-server/
├── server.py           # MCP server; 50 tools including editing registrations (canvas tools accept session_id)
├── editing.py          # Generation + instruction editing backends (krea2 / qwen21 / minimax_h3) + semantic selection + live capabilities
├── prompt_rules.py     # Tool-level master guidance, source reader and conservative prompt normalization
├── config.py           # Configuration & model names
├── comfy_client.py     # ComfyUI API client (REST + WebSocket)
├── canvas.py           # Layered document with blend modes + undo/redo
├── session.py          # Per-session document management
├── project.py          # Atomic layered-project save/load (versioned ZIP, JSON and PNG)
├── jobs.py             # Process-owned background generation, progress and graceful cancellation
├── gpu_handoff.py      # Pauses the local LLM container during generation; includes the restart watchdog
├── pixal3d_server.py   # Second MCP server (`pixal3d`): Pixal3D image-to-3D, asset revisions/reviews, H3 video; reuses comfy_client + gpu_handoff
├── studio*.py, asset_*.py, blender_*.py, finishing.py, assembly.py, review.py, critique.py, sources.py, joblog.py
│                       # Glimmer Studio: revisions, catalog, PBR/retopology, rigging, scene assembly, review loops, job journal
├── video_*.py          # H3 video: generate_video / batch / storyboard / Blender shots, GPU admission, job journal, LoRA checks, Gemma review
├── dashboard.html, dashboard_video.py, studio_dashboard.py, advisor_guard.py, studio_prompt_gate.py
│                       # Loopback Glimmer Studio dashboard, Opus-advisor privacy hook, one-use video permits
├── checks/             # Local verification / installation scripts (not MCP tools)
├── workflows/          # ComfyUI UI + API graphs, incl. pixal3d_image_to_model and pixal3d_multiview
├── requirements.txt    # Python dependencies
├── masters/            # Fallback master folder: blank example templates of the five expected files (the active directory comes from MASTER_PROMPT_DIR in .env)
├── run_openwebui.bat   # Streamable-HTTP launcher for Open WebUI (sets MCP_TRANSPORT=streamable-http)
├── Glimmer-Studio.cmd  # Loopback dashboard launcher for the `pixal3d` server
├── STUDIO.md, VIDEO.md, H3-OPERATIONS.md  # Glimmer Studio, H3 video and operations guides
├── MEMORY.md           # Project memory bank
├── tests/              # Regression suite (unittest; run via run_tests.bat)
├── .env_example        # Environment variable template
├── .gitignore          # Git ignore rules
└── README.md
```

### Design Philosophy
- **AI operations** (generation, outpainting, upscaling, instruction editing) → routed through ComfyUI
- **Deterministic edits** (crop, resize, adjustments, filters) → executed locally with Pillow (fast, no GPU)
- **Layered document model** → mirrors Photoshop's mental model with blend modes, masks, and undo history

## Usage Examples

### Generate and Edit
```
1. generate_image(prompt="a cat wearing sunglasses on a beach")
2. adjust(brightness=1.2, saturation=1.3)
3. apply_filter(name="sharpen")
4. export(path="output/cat.png")
```

### Layer Compositing
```
1. open_image(path="background.jpg")
2. add_layer(name="overlay", source_path="overlay.png")
3. set_blend_mode(mode="multiply")
4. set_layer_opacity(opacity=0.7)
5. export(path="output/composite.png")
```

### AI Edit Workflow
```
1. open_image(path="portrait.jpg")
2. edit_image(prompt="change background to a forest at sunset; preserve the person")
3. undo  # if not satisfied
4. edit_image(prompt="match the jacket color in <image1> to <image2>; preserve the face and pose", reference_paths=["ref.jpg"])
5. preview_canvas()
6. adjust(contrast=1.1)
7. export(path="output/edited.jpg", format="JPG")
# Inspect the returned preview. Undo a failed attempt before editing again.
```

### Masked Fill (inpaint-style)
```
1. open_image(path="photo.jpg")
2. edit_image(prompt="fill with a red rose bouquet", region=[100, 50, 200, 150])
3. preview_canvas()   # inspect before keeping
4. export(path="output/filled.png")
```

### Upscaling
```
1. open_image(path="small_photo.jpg")
2. upscale(factor=2, model="anime")
3. export(path="output/upscaled.png")
```

### Style / Identity Guidance (reference images)
```
1. open_image(path="photo.jpg")
2. edit_image(prompt="restyle <image1> in the style of <image2>: watercolor, muted palette", reference_paths=["C:/refs/painting.jpg"])
3. export(path="output/styled.png")
```

### Multi-Document & Batch
```
1. new_canvas(width=1024, height=1024, session_id="doc_a")
2. open_image(path="photo.jpg", session_id="doc_b")
3. edit_image(prompt="...", session_id="doc_a")   # doc_b stays untouched
4. batch_generate(jobs=[{"prompt": "a lighthouse", "model": "krea2"},
                         {"prompt": "a poster reading HELLO", "model": "qwen21"},
                         {"prompt": "an anime paper crane illustration", "model": "anima"}],
                  export_dir="output/batch")
5. list_sessions()
6. close_session(session_id="doc_b")
```

## Future Work
- [x] Layer controls, local layered projects, reusable edit masks, selected-layer edits, and Qwen extraction (2026-09-22; CPU coverage plus real Qwen extraction/masked-layer smoke checks)
- [x] Background generation with progress, graceful cancellation, and per-image exports (2026-09-22; survives HTTP disconnect while the MCP process runs)
- [x] SAM-based semantic selection — delivered via the `semantic_select` tool (SAM 3 text/point/box prompts, live-verified 2026-09-17)
- [x] Multi-session support — all canvas tools accept `session_id`; `list_sessions`/`close_session` manage multiple open documents (2026-09-18)
- [x] Batch processing — `batch_generate` queues a whole job list on one WebSocket connection, awaits completion, and exports all results (live-verified 2026-09-18)
- [x] Legacy ControlNet/Redux workflow repair — Flux2 pixel-dim latents, `ControlNetApply.conditioning`, `CLIPVisionLoader` + `crop`/`strength_type`, plus live capability pre-checks in `get_editing_capabilities` (2026-09-18)
- [x] Image to 3D — delivered via the `pixal3d` server's `image_to_3d` (Pixal3D, Dec 2026; see [STUDIO.md](STUDIO.md)). A Trellis 2 backend remains a possible alternative.
- [x] MiniMax H3 video generations — delivered via the `pixal3d` server's `generate_video` / `video_batch` / `storyboard_video` / `blender_to_video` (Dec 2026; see [VIDEO.md](VIDEO.md) and [H3-OPERATIONS.md](H3-OPERATIONS.md))
- [ ] Music and sound generation additions (H3 video can already produce native sound effects/dialogue when `audio=true`)
- [ ] Additional ComfyUI custom nodes integration (beyond ControlNet/Redux/SAM3 — e.g. new node packs)
 

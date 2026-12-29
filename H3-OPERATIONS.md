# Running H3 videos through Glimmer

Start a fresh interactive `claude-local` session to pick up the new MCP code and hooks. A terminal already open before these changes can still have the old MCP process. Close it normally after its current work is done. Your profile and Claude Code history stay in place.

> Local-only. Use the managed Pixal3D video tools. Make one 15-second H3 final from my reference at 768 by 1344, 24 fps. Keep the sound setting I specify. Verify the saved movie and report the video key. Do not run a separate submission script.

## Using a LoRA

> Use my attached image as a reference. Make one silent 576 by 320 H3 draft, 1.5 seconds, with the AfterMidnight LoRA at strength 0.75. The bird turns toward the window. Tell me which LoRA and strength you used.

`video_status.loras` lists local model-only adapters with matching H3 weight shapes and their modes. Use one exact relative filename from the list in `lora`, with `lora_strength` defaulting to 1.0. Zero bypasses the selected adapter. Omit both fields for normal generation. The automatic four-step Turbo loader stays in text and image drafts. Selecting Turbo explicitly adjusts that loader once. Reference shots require at least one reference picture or a short video. Supplying only a first frame selects a different model.

New files go in ComfyUI’s `models/loras` directory or a subfolder. Use standard linear LoRA weights in local `.safetensors` format. The check uses model dimensions and REF2VA or FL2VA labels to filter choices. It cannot predict how a given strength affects the scene. Refresh `video_status` after installing a file. If the fields are missing, start a fresh `claude-local` session.

Use the same fields per shot in `video_batch`, per scene in `storyboard_video`, or with `blender_to_video` when `render_only=false`. For a REF2VA storyboard scene use a cut with its own references. Continued shots use the previous frame and FL2VA. The job record retains the chosen name and strength.

## How generation works

1. Glimmer uses `generate_video`, `video_batch`, `storyboard_video` or `blender_to_video`. If a requested workflow option is unavailable, Glimmer should stop and explain. The Claude Code hook checks direct posting commands and referenced helper scripts. Standalone ComfyUI that you start yourself stays independent.
2. The managed server checks the queue and reserves the GPU. If a recognized model is running, the server waits for idle, pauses it and verifies the pause again before submission. If no model is loaded, the same lock and memory check apply. The threshold is 29,000 MiB of free VRAM before starting ComfyUI.
3. The workflow is checked against live node definitions, including model names, references, ports, video settings and the save node. A failed preflight returns an error before sampling. The managed ComfyUI extension verifies the one-use graph permit before queueing. Other image workflows remain independent.
4. The launcher refuses to start or stop a second model during this reservation. Glimmer's prompt hook also asks you to wait during a reservation. The temporary container can remain visible in Docker while its inference process is stopped. Avoid using other GPU applications until generation finishes.
5. The monitor updates the local job during sampling and sends progress when the MCP client supplies a progress token. It watches the same ID through lost or stalled WebSockets. ComfyUI history and queue checks handle long shots. The local client's Pixal3D timeout is two hours. The server rechecks a still-active queue after that window. If a client disconnects, check `video_job` and the queue before doing anything else. A timeout alone does not mean the job stopped. Never retry a pending or uncertain job.
6. Each new or resumed shot supports up to 15 requested seconds. H3 accepts a frame count of 5 plus a multiple of 17. A 15-second request uses 362 frames, about 15.083 seconds, at 24 fps. Use several shots for longer projects. Studio keeps the draft and final step counts, resolution and sound choices. A shorter retry needs your consent.

Open `Glimmer-Studio.cmd` for local progress. The video key identifies the directory under your Studio project's `videos` folder. The original project file, review sheet, graph, timings and VRAM measurements stay local. The metadata in the original file can contain prompts or source paths. Use a metadata-stripped copy for sharing.

## What the controls cover

The checks address accidental submissions by the local Claude Code workflow. They do not act as a network firewall or control unrelated applications. The ComfyUI extension only activates for an MCP-started server. Opening that managed server manually and trying a direct H3 video submission can produce a missing-prompt rejection. Use the video tools for that server. The hooks are installed in the two Glimmer profiles. A regular subscription session does not inherit Glimmer's profile hooks.

## Installation and rollback

The Studio code is in the existing Photoshop MCP repository. Use each Glimmer profile’s backup from immediately before this update. The verification report identifies the backup directories for this installation. Keep later unrelated changes when restoring. The launcher backup is beside the installed PowerShell file. The managed ComfyUI extension is in `custom_nodes/glimmer_studio_gate`. Its activation depends on the MCP startup environment. No changes were made to ComfyUI core or your four workflow files.

For rollback, wait for an empty queue and a restored local model, then close the launcher. Revert the six Studio changes in reverse order, restore the Studio-specific hooks and rule from the first backup, and restore the pre-lock launcher. Remove only the added extension if you no longer want that check. Keep your models, project files and existing video library.

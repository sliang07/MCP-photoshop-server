# H3 video in Claude Code

Start a new interactive `claude-local` session or use normal Claude Code. Video tools are part of the existing `pixal3d` MCP. In Claude Code, use `/mcp` to check the server. The local launcher's `-Check` and `-Prompt` modes omit MCP. If your conversation must stay local, use the local launcher, start the request with **Local-only**, and avoid cloud reviewers. Ordinary Claude Code can send the conversation and visible tool results to its provider.

## Start with one inexpensive test

> Local-only. Check video_status, use the H3 video prompt guide and make one 576 by 320 silent draft, 1.5 seconds. A mechanical brass bird turns and opens its wings in a clockmaker's studio. Use seed 724. Review the motion and show me the MP4. Stop after this draft.

The server exposes `video_status` including available models, memory, handoff, utilities and the installed video guide. The full guide is available with `include_prompt_guide=true`. A silent draft is the default. Set `audio=true` for requested native effects or dialogue. The video master is `minimax_prompt.txt`. The existing H3 illustration tools continue to use their own master.

| Mode | Inputs | Draft | Final |
|---|---|---|---|
| text | Description of action, setting and camera | 4 steps, turbo | 20 steps |
| image | First frame plus optional last frame | 4 steps, turbo | 20 steps |
| reference | Ordered images, a short reference video or both | 12 steps, separate REF2VA model | 20 steps |

Use `generate_video` with local absolute input paths. Dimensions must be multiples of 32 with a maximum area of 1344 × 768. Start at 576 × 320 for experiments or 864 × 480 for a larger shot. The 24 fps model takes frame counts of 5 plus a multiple of 17. A 1.5 second request yields 39 frames. Three seconds yields 73 and five yields 124. The first and last images are center-cropped to fill the frame. Use matching aspect ratios to protect important details. Reference images keep their proportions. Reference video is resampled to 24 fps with audio removed and must be 2–15 seconds long. Each shot stores its actual settings, source hashes, graph, MP4, measurements and sampled memory in the project.

## GPU handoff

Keep one local model active at a time. Both the usual shared server on port 11434 and supervised private sessions can pause. An older temporary session needs to be closed and reopened once. Interactive private sessions keep their Docker container, loopback port and private configuration throughout the pause. The launcher still removes its own container on exit. A file lock, saved state and watchdog protect restoration.

While H3 uses the GPU, the paused language model is unavailable for other prompts. Follow the dashboard while generation runs. New jobs require 29,000 MiB free before video startup. This admission check cannot guarantee a fit. Applications sharing the GPU can reduce headroom. A busy external ComfyUI queue defers new video work. After a video finishes, the tools can release idle cached models while keeping a separately started ComfyUI process open.

Use `video_job` with no key for recent jobs, or with a key after any disconnect. Recovery checks published MP4s and the local queue. Wait when the submission is uncertain. A confirmed out-of-memory failure can offer one `smaller_draft` with explicit consent. The retry gets a new key. No automatic reduction is made.

## Several takes and local review

> Make a list of two H3 draft shots with the same character reference. Use one video_batch call. Review each shot and stop before any finals.

Use `video_batch` with a `shots` list containing the same arguments as `generate_video`. It validates the whole list before GPU use, keeps the model loaded for consecutive compatible shots and releases memory when switching model families. The `status` and `resume` actions take the list key. A completed shot is hash-checked and reused. Resolve uncertain items through `video_job`. Repeating a fresh run makes new clips.

Each new clip gets a local frame analysis. `review_video` also accepts an absolute path or a generated video key, optional reference image and four to 24 samples. The contact sheet and full-resolution keyframes are saved in the project. Motion, near-still intervals, abrupt changes, color similarity and matching local features are diagnostic cues. A camera move can look like subject motion. Changing viewpoint can reduce the feature score. Inspect identity and requested action visually.

> Use review_video with ask_gemma enabled. Compare this clip against the reference and check whether the bird opens its wings. Keep the review local.

With `ask_gemma=true`, the tool uses the installed Gemma 4 vision model in a separate private Docker worker on a loopback port. Only the contact sheet and supplied `brief` go to that local reviewer. Glimmer releases its GPU memory first and returns after the worker exits. The Gemma image and read-only weight volume are pinned to this installation. The review needs Docker and available VRAM. A failed second opinion leaves the generated clip and measurements intact. If Gemma is already your lead model, review the sheet directly with that session. Sampling cannot rule out single-frame defects.

## Connected shots and longer videos

> Plan a three-shot storyboard for H3. Open with a brass bird on the workbench. Continue with a slow wing lift. Finish on the bird holding the pose. Keep the camera still and save the plan before rendering the first shot. Use max_new=1, then stop for my review.

Use `storyboard_video` with `action="plan"`, a shared visual `brief`, and one to 24 ordered `scenes`. Each scene has a prompt, duration in `seconds` and a `transition`. Use a cut for the first shot, a new subject or a change of reference. Use continue to start with the previous clip’s exact decoded last frame. Give an existing video key as `opening_key` to reuse a verified shot with matching dimensions and audio. Keep width, height, audio and quality at storyboard level.

Use the plan key with `run`, `status` or `resume`. Limit new shots with `max_new` to stop for review. With all shots complete the tool trims repeated anchor frames and assembles the cut. `assemble` can recover an unfinished assembly. Check the join sheet, timestamped timeline and motion review. Hard cuts and intentional changes can trigger a warning. Frame anchoring can drift over time. It does not retain the long template's internal latent context. For manual edits to that graph, keep using your original ComfyUI workflow.

## From Blender

> Use blender_to_video to render frame 1 from the active camera in my saved workshop .blend. Keep the original file unchanged. Use that frame for a 3 second silent draft with flickering flames and drifting embers. Review the movement.

Supply one trusted absolute `scene_path` or a saved asset `revision`. Camera renders use CPU Blender on the saved scene. Give a named scene, camera or frame when needed. Revision views include beauty, front, left, right, back, top and underside. Default `render_only=true` produces a PNG for inspection. Reuse that PNG with `generate_video` to avoid rendering twice. For a single uninterrupted run pass `render_only=false`, the motion prompt and either image or reference mode. Save unsaved edits to a new file first. H3 returns a movie. Its changes are visual and do not alter the Blender animation or geometry.

## Watch progress

To browse finished H3 clips by month, set `GLIMMER_VIDEO_DIR` to a folder on the same NTFS volume as ComfyUI output. The library uses hard links to ComfyUI's MP4s. Deleting a library entry leaves the original in place. Editing one in place changes the original, so save edits under a new name. The verified project copy stays separate.

Open `Glimmer-Studio.cmd` in the output folder, in the server repository or under `%USERPROFILE%\.local\bin`. Use the same `CREATIVE_ROOT` as the MCP. It defaults to `Documents\Glimmer Studio`. The dashboard shows the local model, GPU, recent jobs and H3 clips. Choose a clip or a completed sequence to play or seek. The dashboard polls for progress. The first load and decode stages may have no step counter. Remaining time uses the median of completed shots with the same mode, size, frame count and step count. Startup, model reloads and other GPU users can change the total. Press **Stop dashboard** to close the local listener.

The player verifies each source hash before creating a local playback copy with container metadata stripped. Originals may contain private prompts or paths. Check files before sharing. Keep the project, model files and ComfyUI directories local. Do not expose the dashboard or ComfyUI ports to the network.

## How Glimmer and Gemma divide the work

Glimmer writes and operates the tools by default. The persistent video instructions are in both local Glimmer profiles. Start a fresh session to load them. They are guidance, so Claude Code can still request tool permission. The regular Claude Code configuration points to the same server. The Glimmer-specific rule is separate from a regular Claude Code profile.

For an optional second creative pass, say this before rendering.

> Ask Gemma for an alternate shot prompt for my bird. One clear gesture, both feet planted, one locked camera, hold the final second. Compare it to yours. Do not render.

`draft_with_gemma` accepts a text `brief` and either `kind="shot_prompt"` or `kind="prose"`. It returns text without triggering a render. Check its ideas against the brief. For a whole brainstorming session, use `claude-local -Model Gemma` on its own. Repeatedly switching between Glimmer and Gemma is expensive. Glimmer can use the same local reviewer for frames when an extra check has a specific purpose.

The original video guide includes a standalone interview. Glimmer uses it for prompt craft and reference labels. The MCP currently supports one 2–15 second reference video and up to nine pictures. There is no arbitrary source-video editor or last-frame-only mode. Do not invent missing assets. For complex shots test a short draft first.

`write_with_glimmer` writes with the running Glimmer and picks the reasoning effort from the task: `low` for short scenes, characters, dialogue, image prompts and video prompts, `high` for short mysteries, and `xhigh` for whole stories, continuations, plans and checks. Pass `effort` to override it. Set `LLM_API_KEY_FILE` in `.env` if the shared server needs a key. It only ever connects to 127.0.0.1.

## Recovery and removal

If a tool disconnects, check the job key and the ComfyUI queue before any new generation. When recovering a uniquely saved MP4 the server checks dimensions, frame count, frame rate and audio. For jobs already marked complete it verifies the saved hash. If a batch or storyboard is paused, resume by its existing key. For an uncertain submission keep the logs and clip directory intact.

The launcher installer saves its previous file beside `Start-LocalClaude.ps1` with a `.before-video-<timestamp>.bak` suffix. Each local profile has a `backups\studio-<timestamp>` folder with prior rules and settings. To roll back, close the local session after all jobs are idle, restore the old launcher and the previous rule from the matching backups and revert the video changes in reverse order in Git. Keep any newer unrelated changes. Rollback does not require deleting your workflows or projects.

# Glimmer Studio

For long jobs, see [Glimmer video handoff and monitoring](H3-OPERATIONS.md). See [H3 video in Claude Code](VIDEO.md) for local generation, GPU handoff, optional Gemma writing and review, storyboards and playback.

Glimmer uses the existing Pixal3D, Photoshop, Blender and advisor MCPs. Start a fresh interactive `claude-local` session. The launcher’s one-shot prompt and check modes omit MCP. Personal data lives under `%USERPROFILE%\Documents\Glimmer Studio` by default. To separate a project, set `CREATIVE_ROOT` to the same absolute local folder in the shells that launch Claude Code and the optional dashboard. Keep this folder private.

## A first request

> Local-only. Take my saved GLB, checkpoint it, inspect it as a display prop, and give me a six-view review and a 24-frame turntable. Leave my open Blender scene and the original bytes alone.

Use absolute local paths in the prompt or attach the local reference. For an existing file with several scenes, specify the scene. In a mixed scene supply one exact object name or tagged ID. An explicit `*` includes all scene meshes, including scenery.

| Step | MCP call and expected result |
|---|---|
| 1 | `pixal3d_status` checks files and prompt sources. `gpu_status_local` reports available VRAM and Docker mode. Both work without starting generation. |
| 2 | `asset_revision(action="checkpoint", path=...)` creates a verified packed project with a new revision. Check any unpacked image warnings. |
| 3 | `inspect_asset(revision=...)` summarizes mesh, maps, bounds, components and evidence. `intersections=true` performs a slower within-mesh check. UV centroids identify some forms of stacking. An open edge can be intentional. |
| 4 | `review_asset(revision=..., turntable_steps=24)` writes PNGs, labeled sheets and an animated WebP. Use `style="solid"` for shape, `"texture"` for speed or `"pbr"` for a CPU Cycles check. The selected camera rig is recorded in `review.json`. |
| 5 | `asset_revision(action="restore", revision=...)` verifies the hash and creates an editable `working_file`. Never edit `checkpoint.blend`. For a changed project, checkpoint the edited file with its parent revision. Use `before_revision` for matching cameras. |
| 6 | `asset_revision(action="accept", revision=...)` moves only the accepted pointer. `history` follows parents. Keep prior versions when the comparison is uncertain. |

To import in a running Blender session, pass the code from `live_import_code` through the existing Blender MCP with the original user request. The snippet tags imported objects and checks for previous imports. It reuses matching objects after renames and reports ambiguity. Safe mode remains enabled. Offline operations use a separate factory-startup Blender with automatic execution disabled. Open only trusted local projects.

## Review policy

Glimmer decides whether review would help. Local-only, offline or declined requests stay local. In both Glimmer profiles a Claude Code hook watches for explicit English privacy instructions such as `local-only`, `no cloud` or `do not use Opus`. It denies `mcp__opus-advisor__ask_opus` for that session until an explicit `Allow Opus` at the beginning of a prompt. Use the direct phrase `local-only` for a private session. The hook targets this advisor. It does not control the network or other applications.

For a permitted final critique, call `review_loop(action="prepare", quality="final", revision=..., review_id=..., findings=...)` with local observations. Review the proposed paths. Pass the returned request once to the advisor if appropriate. That tool uses the Claude Team login and sends selected text and attachments to Anthropic. Log the result with `review_loop(action="log", ...)`. Local-only users can prepare a local baseline with `local_only=true`. Review actions `ground`, `center` and `normals` require a specific finding and an authorized edit. Each creates a new child, inspects it and returns matched views. Each finding has one attempt per review. Other edits use Blender on a working copy. Only accept a verified improvement.

## New assets and recovery

- Use `select_sources` on one to eight candidates. Pass visual judgments by zero-based index. A supplied reference, front silhouette, detail, margin and backdrop risk inform the ranking. Similarity assumes matching angles. Glimmer checks identity, accessories and whether the subject actually matches the description.
- `concept_to_draft` can generate one to four images under one GPU reservation. It stops at a candidate sheet by default. Explicit `allow_automatic_selection=true` allows a framing-based choice and a 3D draft inside that reservation. Keep this off for identity-sensitive work.
- For a single reference, `image_to_3d` still defaults to its established graph. Draft shape resolution is 1024 with 2K textures. High uses 1536 with 4K color and packed material maps. The smoothing default is 20 and the component threshold is 3% of the largest component. Test small accessories at 0 or 1%. Leveling writes a derivative. Successful `save_blend=true` also registers an initial checkpoint unless `STUDIO_CHECKPOINTS=0`. A neighboring recipe records hashes, seed offsets, sampler seeds, stage outcomes and actual paths.
- For known Blender assets, `orbit_references` creates a named, square set and a contact sheet from a verified revision. For multiple references, set `image_path` to front and `extra_views` to a dictionary keyed by `left`, `back` and/or `right`. Match the Blender sheet labels, square crop, viewing height, lighting, scale and field of view. Use transparent or black backgrounds. Verify the identity visually before setting `identity_checked=true`. In this installation the node’s left camera is at +X, so the graph adapter converts Blender’s side labels automatically. Use the separate multi-view graph only after checking the installed node convention on upgrades.
- Check `recover_job` after an interrupted tool call. With no ID it lists recent jobs. With an ID it reconciles queue, history and saved files. A background notification may mean the original job is still running. The `preview`, `level` and `blend` recovery actions use a fresh copy of an existing GLB. They never submit a second graph. Batch workers stop on restart. Use `get_job_status` for retained results and pending prompt references.
- Set `STUDIO_JOBS=0`, `STUDIO_COMBINED=0` or `STUDIO_MULTIVIEW=0` to disable the corresponding feature for new sessions. The local launcher’s normal shared model on port 11434 supports pause and restart. Private disposable servers require enough free memory alongside ComfyUI. No model is silently downgraded.

## Reuse a prop or start a scene

> Local-only. Find my workshop anvil in the library. Inspect the accepted revision and make a 24-frame turntable. Leave the original and best version unchanged.

- Search `asset_library` by name, tags, category or description. The installed sample library has **Forged iron anvil**, **Rune axe** and **Copper-faced hammer** in category `workshop demo`. `open` verifies the exact file. `recipe` retrieves settings and child operations. Confirm that the reference, graph and models are still available before spending GPU time on a replay. A seed alone does not guarantee identical output.
- Use `publish` only when a version is ready to become the accepted one. It records measurements, thumbnail, sheet and title. `rebuild` regenerates the index from project records. Acceptance changes a pointer and retains prior checkpoints.
- `creative_memory` separates confirmed preferences, observations about accepted assets and failures. Use `recall` to look them up or `retire` with a note ID. Personal preferences require explicit user confirmation. A retired note stays in the local project history.
- Ask for a blacksmith workshop at dusk with the anvil, hammer and axe. `assemble_scene` matches titles in the accepted library and creates a fresh packed Blender file, a PNG, layout and report. Choose `workshop` or `stage`. For a more precise brief, Glimmer should supply up to twelve placements with revision IDs, base position in meters, longest dimension after rotation in meters (`width`) and XYZ degrees (`rotation`). The base is the center of the bottom of the world bounding box. Use unparented static meshes with the intended front toward -Y and up along Z. The workshop shades the demo hammer on the scene copy. Default placements fit these three samples. Check other assets manually. The report measures base height and checks bounding boxes between props. It cannot verify every contact with set dressing or physical stability.

## Optional dashboard and approvals

Open `Glimmer-Studio.cmd` from the output folder, repository or `%USERPROFILE%\.local\bin`. It runs on 127.0.0.1 with a new port at launch. It shows model and VRAM status, local Blender bridge, ComfyUI queue, recent jobs, project, accepted assets and recorded advisor calls for this project. An offline Blender bridge can coexist with working background Blender tools. **Restore a copy** verifies the checkpoint, creates a child and returns an editable file. Click **Stop dashboard** when finished. Closing the tab alone can leave the listener running.

> Stage one Krea 2 concept for a bronze compass for dashboard approval. Wait for me to approve it before generating.

`studio_approval` can stage `image_to_3d` or `concept_to_draft`. Choose a short nonprivate label. The dashboard shows the label and job settings. The exact arguments stay in the local project. After approval, Glimmer checks `status` and runs `execute` with that key once. Changed image bytes require a fresh request. A failed or interrupted execution needs a job check. Direct tool calls are still possible. This optional flow applies when requested, and the approval button by itself never submits a graph.

## Materials, rig and delivery

- Start with `inspect_asset`. Use `prepare_asset` to adjust PBR parameters or derive a new static mesh. For one prepared mesh without modifiers, shape keys or a rig, `reduce`, `retopology` and `unwrap` create new UVs and bake base color, roughness, metallic and tangent normals. QuadriFlow is approximate and may fail on open or non-manifold meshes. Inspect the child against its parent, particularly undercuts, narrow details and UV seams. Accept only if it improves the required feature.
- `rig_character` makes a local 19-bone draft for one prepared upright humanoid facing -Y in A or T pose. It checks normalized weights and motion. Compare frames 1, 16 and 32. Adjust bone placement, armor, garments, shoulders and hands before production use. It uses no external rigging provider.
- Choose a destination before `export_asset`. Export static GLBs in meters, Y up, with limits per texture and a halved triangle budget for each additional level. Set overrides for a specific project. Each package includes a manifest. Review all reimport checks and test in the intended engine. The collision file is a separate box proxy requiring engine setup.

| Preset | Base triangle limit | Texture edge | Additional levels | Collision |
|---|---:|---:|---:|---|
| `godot_prop` | 20,000 | 2,048 | 1 | box |
| `web_prop` | 10,000 | 1,024 | 0 | none |
| `desktop_prop` | 60,000 | 4,096 | 2 | box |

## Recover or disable a feature

Keep the project folder and source files backed up. Set `STUDIO_EDITS=0` in the launching environment to disable review corrections, preparation and rigging. The job, checkpoint, combined and multi-view switches above are independent. Restart the interactive session after changes. These switches cover the named Studio operations. Blender's editing tools remain available separately.

Job timing groups include queue, preparation, GPU pause, generation, restoration, Blender and checkpoint time. On a full ComfyUI WebSocket event stream the nested node breakdown records loader intervals separately. It includes overhead and cannot isolate lazy loading inside samplers. Missing node events leave the estimate unavailable.

The Glimmer profile installer backs up settings and any prior workflow rules in each profile under `backups\studio-<timestamp>`. To remove the integration, restore only the Studio hook entries and rule from the appropriate backup, retaining later personal settings and the pre-existing `opus-advisor.md`. If the rule did not exist then, remove only `rules\glimmer-studio.md`. Disable the hooks before removing the code they invoke. Use Git history to revert the related changes in reverse dependency order without discarding later work or deleting revisions.

## Tests

`python -B -m unittest discover tests` runs the offline tests. Live scripts in `checks` take explicit paths and are separate from discovery. Use a fresh `CREATIVE_ROOT` for fixtures. `import_baseline.py` compares Blender import modes. `inspection.py` and `revisions.py` test target identity and recovery. `reviews.py` compares six cameras on the restored revision. `local_routing.py` requires a local NInfer instance, an ephemeral token file and a review directory. Its only configured MCP is a test double. `handoff_live.py` needs an explicit running test container ID prefix. `experiment.py` renders the asymmetric hammer and validates graph inputs. Its live reconstruction trials require `--execute`. `compare_drafts.py` summarizes the resulting files.

For integration checks, `checks/stdio_studio.py` verifies tool registration, the five prompt sources on this installation, a known revision and the job list. `checks/finishing.py` exercises a closed test mesh with QuadriFlow, UV projection and baking. Keep all test inputs in a separate `CREATIVE_ROOT` and pass only trusted paths.

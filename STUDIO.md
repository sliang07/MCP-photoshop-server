# Glimmer Studio

Glimmer uses the existing Pixal3D, Photoshop, Blender and advisor MCPs. Start a fresh interactive `claude-local` session. The launcher’s one-shot prompt and check modes omit MCP. Personal data lives under `%USERPROFILE%\Documents\Glimmer Studio` by default. To separate a project, set `CREATIVE_ROOT` to the same absolute local folder in the shells that launch Claude Code and the optional dashboard. Keep this folder private.

## A first request

> Local-only. Take my saved GLB, checkpoint it, inspect it as a display prop, and give me a six-view review and a 24-frame turntable. Leave my open Blender scene and the original bytes alone.

Use real paths in the prompt or attach the local reference. For an existing file with several scenes, specify the scene. In a mixed scene supply one exact object name or tagged ID. An explicit `*` includes all scene meshes, including scenery.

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

## Tests

`python -B -m unittest discover tests` runs the offline tests. Live scripts in `checks` take explicit paths and are separate from discovery. Use a fresh `CREATIVE_ROOT` for fixtures. `import_baseline.py` compares Blender import modes. `inspection.py` and `revisions.py` test target identity and recovery. `reviews.py` compares six cameras on the restored revision. `local_routing.py` requires a local NInfer instance, an ephemeral token file and a review directory. Its only configured MCP is a test double. `handoff_live.py` needs an explicit running test container ID prefix. `experiment.py` renders the asymmetric hammer and validates graph inputs. Live GPU jobs require `--execute`. `compare_drafts.py` summarizes the resulting files.

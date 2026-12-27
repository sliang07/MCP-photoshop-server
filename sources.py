"""Controlled multiview inputs and source selection."""

import hashlib
import io
import json
from urllib.parse import urlsplit
import os
from PIL import Image, ImageOps
import numpy as np
import asset_core as core
import studio as s


def multi(graph_file, front, others, fov, checked):
    if not checked or os.getenv("STUDIO_MULTIVIEW", "1") == "0":
        raise ValueError("Verify identity and view direction before using multi-view")
    if not 1 <= fov <= 170 or set(others) - {"left", "right", "back"}:
        raise ValueError("Use named left, back or right angles and 1–170 degree horizontal FOV")
    graph = s.read(graph_file)
    inputs = graph["298"]["inputs"]
    inputs["fov"] = fov
    views, seen = {}, set()
    # In this ComfyUI build the node's "left" camera is +90 degrees from
    # (0,-1,0), i.e. +X. Blender preview labels +X "right". Public keys
    # always match our review sheets. Verify named axes on upgrades.
    for angle in ("front", "left", "back", "right"):
        socket = {"left": "right", "right": "left"}.get(angle, angle)
        node = inputs[socket][0]
        path = front if angle == "front" else others.get(angle)
        if not path:
            del inputs[socket], graph[node]
            continue
        src = core.local(path, s.IMAGES)
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGBA")
            if im.width != im.height:
                raise ValueError("Square views required. Preserve the same framing in each view.")
            bg = Image.new("RGB", im.size, "black")
            bg.paste(im, mask=im.getchannel("A"))
            a = np.array(bg.resize((128, 128))).max(axis=2)
            if np.percentile(np.r_[a[0], a[-1], a[:, 0], a[:, -1]], 98) > 20 or a.max() < 8:
                raise ValueError("Use non-empty, uncropped views on transparent or black backgrounds")
            buf = io.BytesIO()
            bg.save(buf, format="PNG")
            payload = buf.getvalue()
        h = hashlib.sha256(payload).digest()
        if h in seen:
            raise ValueError("Duplicate view")
        seen.add(h)
        views[angle] = (node, payload)
    return graph, views


def features(src):
    with Image.open(src) as image:
        img = ImageOps.exif_transpose(image).convert("RGBA")
        img.thumbnail((384, 384))
        a = np.asarray(img, dtype=float)
    rgb = a[:, :, :3]
    edges = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    alpha = a[:, :, 3]
    clear = (alpha < 128).mean()
    color = np.median(edges, axis=0)
    distance = np.linalg.norm(rgb - color, axis=2)
    mask = alpha >= 128 if clear >= 0.05 else distance > 40
    if min(mask.shape) < 16 or mask.sum() < 64:
        return {"reject": "Empty or too small", "score": -1}, None
    y, x = np.where(mask)
    margins = np.array(
        (
            x.min() / mask.shape[1],
            y.min() / mask.shape[0],
            (mask.shape[1] - 1 - x.max()) / mask.shape[1],
            (mask.shape[0] - 1 - y.max()) / mask.shape[0],
        )
    )
    crop = bool(margins.min() < 0.012)
    detail = np.mean(np.abs(np.gradient(rgb.mean(axis=2), axis=1))[mask])
    risk = 0 if clear >= 0.05 else float(np.mean(np.linalg.norm(edges - color, axis=1) > 40))
    fill = float(1 - min(margins[:2] + margins[2:]))
    area = float(mask.mean())
    score = 80 - abs(fill - 0.85) * 100 - risk * 50 + min(float(detail), 12) + min(20, area * 85)
    thumb = Image.fromarray(mask.astype("uint8") * 255).resize((64, 64))
    palette = np.mean(rgb[mask], axis=0)
    return dict(
        score=round(score, 2),
        silhouette_fraction=round(area, 3),
        border_risk=round(risk, 3),
        margins=margins.round(3).tolist(),
        detail=round(float(detail), 2),
        reject="Possible crop or complex backdrop" if crop else None,
    ), (np.array(thumb) > 128, palette)


def select(paths, reference="", judgments=None):
    if not 1 <= len(paths) <= 8:
        raise ValueError("Use one to eight local candidates")
    ref = features(core.local(reference, s.IMAGES))[1] if reference else None
    ranked = []
    for i, path in enumerate(paths):
        f = core.local(path, s.IMAGES)
        evidence, feat = features(f)
        notes = (judgments or {}).get(str(i), {})
        if notes.get("stand") or notes.get("cropped") or notes.get("occluded") or notes.get("wrong_subject"):
            evidence["reject"] = "Visual check failed"
        if ref and feat:
            overlap = np.logical_and(ref[0], feat[0]).sum() / max(1, np.logical_or(ref[0], feat[0]).sum())
            color_delta = np.linalg.norm(ref[1] - feat[1]) / 442
            evidence["similarity"] = round(float(0.7 * overlap + 0.3 * (1 - color_delta)), 3)
            evidence["score"] += round(45 * (evidence["similarity"] - 1), 2)
        evidence["score"] += min(1, max(0, float(notes.get("brief_fit", 0)))) * 40
        ranked.append(dict(index=i, path=str(f), **evidence))
    reference_path = str(core.local(reference, s.IMAGES)) if reference else ""
    ranked.sort(key=lambda x: (not x["reject"], x["path"] == reference_path, x["score"]), reverse=True)
    return ranked


def recommend(intent, reference):
    if reference or intent in ("detail", "edit", "identity"):
        return "qwen21"
    return {"illustration": "anima", "experimental": "minimax_h3"}.get(intent, "krea2")


def register(app, comfy, handoff, convert, run=None):
    from typing import Literal
    import review
    import secrets
    import time
    import editing
    import prompt_rules
    from gpu_handoff import NEED_MB
    from mcp.types import TextContent

    @app.tool()
    def orbit_references(revision: str, fov: float = 20.0, pixels: int = 1024):
        """Make square fixed-scale Pixal3D front/left/back/right references from a verified revision. Inspect the sheet before confirming identity."""
        if not 5 <= fov <= 90 or not 256 <= pixels <= 1536:
            raise ValueError("Use a 5–90 degree FOV and 256–1536 pixels")
        folder = s.folder("orbits", s.uid())
        folder.mkdir(parents=True)
        info = core.blender(
            run, "views", **s.source(revision=revision), rig=True, output=str(folder), pixels=pixels, fov=fov
        )
        core.atomic(folder / "cameras.json", info)
        paths = {v: str(folder / (v + ".png")) for v in ("front", "left", "back", "right")}
        sheet = review.sheet([(f, v.title()) for v, f in paths.items()], folder / "orbit.jpg", 2, 448)
        args = dict(image_path=paths.pop("front"), extra_views=paths, fov=fov, identity_checked=False)
        return review.content(dict(sheet=sheet, review_before_use=args), sheet)

    @app.tool()
    async def select_sources(
        paths: list[str],
        reference: str = "",
        intent: str = "concept",
        judgments: dict[str, dict] | None = None,
    ):
        """Rank up to 8 images. For each zero-based index give visual judgments brief_fit (0–1), cropped, occluded, stand, wrong_subject. Check the sheet visually. Supplied references take priority."""
        ranked = select(paths, reference, judgments)
        folder = s.folder("candidates", s.uid())
        folder.mkdir(parents=True)
        panels = [
            (r["path"], f"{r['index']}    " + ("Check" if r["reject"] else f"{r['score']:.1f}"))
            for r in ranked
        ]
        picture = review.sheet(panels, folder / "candidates.jpg", min(3, len(paths)), 360)
        model = recommend(intent, reference)
        availability = {}
        try:
            if await comfy.is_running():
                profiles = editing.model_profiles(await comfy.get_object_info(), "generation")
                availability = {m: p["available"] for m, p in profiles.items()}
        except Exception as error:
            availability = {"status": "offline", "error": type(error).__name__}
        return review.content(
            dict(
                model=model,
                availability=availability or {"status": "offline"},
                workflow="edit_image" if reference else "generate_image",
                ranked=ranked,
                reference=reference,
                contact_sheet=picture,
                caution="Check identity, text, occlusion and stands visually. Similarity assumes matching views.",
            ),
            picture,
        )

    @app.tool()
    async def concept_to_draft(
        prompt: str,
        candidates: int = 1,
        model: Literal["krea2", "qwen21", "anima", "minimax_h3"] = "krea2",
        seed: int | None = None,
        allow_automatic_selection: bool = False,
    ):
        """Opt-in one-pause local image batch then a Pixal3D draft. CPU selects by framing only. Without allow_automatic_selection, stop at the sheet for visual selection. No references."""
        if not prompt.strip() or not 1 <= candidates <= 4 or os.getenv("STUDIO_COMBINED", "1") == "0":
            raise ValueError("Use 1–4 candidates and a description with combined generation enabled")
        if urlsplit(comfy.base_url).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Local ComfyUI required")
        start = time.monotonic()
        directory = s.folder("candidates", s.uid())
        directory.mkdir(parents=True)
        seed = secrets.randbits(63) if seed is None else seed
        files = []
        master = prompt_rules.master_health()["generation" if model == "qwen21" else model]
        async with handoff.scope(max(16000, NEED_MB[model])) as reservation:
            await comfy.start_comfyui()
            profile = editing.model_profiles(await comfy.get_object_info(), "generation")[model]
            if not profile["available"]:
                raise ValueError(str(profile["missing"]))
            effective, negative, _ = prompt_rules.prepare_prompts(
                model, profile["model"], prompt, "", profile["default_cfg"]
            )
            for i in range(candidates):
                graph = editing.build_generation_workflow(
                    model, profile, effective, negative, seed=(seed + i) % 2**63
                )
                history = await comfy.run_workflow_and_wait(graph, timeout=3600)
                data = history.get("_cached_file_bytes") or await comfy.retrieve_result(history)
                f = directory / f"candidate-{i}.png"
                with Image.open(io.BytesIO(data)) as image:
                    editing.solid_alpha(image.convert("RGBA")).save(f)
                files.append(str(f))
                core.atomic(
                    f.with_suffix(".generation.json"),
                    dict(
                        model=model,
                        prompt=effective,
                        master=master,
                        seed=(seed + i) % 2**63,
                        job=history.get("_job_id"),
                    ),
                )
            ranked = select(files)
            best = ranked[0]
            result = await select_sources(
                files,
                intent={"anima": "illustration", "minimax_h3": "experimental", "qwen21": "detail"}.get(
                    model, "concept"
                ),
            )
            if allow_automatic_selection and not best["reject"]:
                if comfy._comfyui_process is not None:
                    await comfy.free_memory()
                result += await convert(best["path"], quality="draft", seed=seed)
            finished = time.monotonic()
        restored = time.monotonic()
        result.append(
            TextContent(
                type="text",
                text=json.dumps(
                    dict(
                        total_seconds=round(restored - start, 2),
                        pause_s=getattr(reservation, "pause_s", 0),
                        restoration_s=round(restored - finished, 3),
                        gpu_handoff=getattr(reservation, "report", None),
                        model=model,
                        seed=seed,
                        selected=best["path"] if not best["reject"] else None,
                    )
                ),
            )
        )
        return result

    return concept_to_draft

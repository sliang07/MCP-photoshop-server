"""Project revisions. Immutable checkpoints, replaceable pointers and disposable working files."""

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Literal

import asset_core as core

ROOT = Path(os.environ.get("CREATIVE_ROOT", Path.home() / "Documents" / "Glimmer Studio")).resolve()
IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")


def uid():
    return uuid.uuid4().hex


def read(path):
    return json.loads(path.read_text("utf-8"))


def folder(kind, key):
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Supply a studio ID")
    p = (ROOT / kind / key).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError("Invalid project location")
    return p


def record(key, verify=True):
    directory = folder("revisions", key)
    data = read(directory / "revision.json")
    path = directory / "checkpoint.blend"
    if data["revision"] != key or data["state"] != "verified":
        raise ValueError("Checkpoint unavailable")
    if verify and core.digest(path) != data["sha256"]:
        raise ValueError("Modified checkpoint. Recover from an intact revision.")
    return {**data, "file": str(path)}


def save_revision(run, path, parent="", target="", scene="", note="", reference="", operation=None):
    old = record(parent) if parent else {}
    src = core.local(path)
    key = uid()
    directory = folder("revisions", key)
    directory.mkdir(parents=True)
    target = target or old.get("target", "")
    scene = scene or old.get("scene", "")
    asset = old.get("asset", uid())
    info = dict(
        asset=asset,
        revision=key,
        parent=parent,
        note=note,
        created=time.time(),
        target=target,
        scene=scene,
        source=str(src),
        source_hash=core.digest(src),
        operation=operation,
        state="building",
    )
    meta = directory / "revision.json"
    core.atomic(meta, info)
    try:
        if src.suffix.lower() == ".glb":
            shutil.copyfile(src, directory / "input.glb")
            recipe = src.with_suffix(".recipe.json")
            if recipe.exists():
                info["recipe"] = read(recipe)
                raw = info["recipe"].get("raw_glb_path")
                if (
                    raw
                    and Path(raw).parent.resolve() == src.parent
                    and Path(raw).suffix == ".glb"
                    and Path(raw) != src
                ):
                    shutil.copyfile(core.local(raw, (".glb",)), directory / "raw.glb")
        if reference:
            ref = core.local(reference, IMAGES)
            info["reference_hash"] = core.digest(ref)
            if old.get("reference_hash", info["reference_hash"]) != info["reference_hash"]:
                raise ValueError("New reference requires a separate asset")
            dest = directory / ("source" + ref.suffix.lower())
            shutil.copyfile(ref, dest)
            info["reference"] = str(dest)
            if ref.with_suffix(".generation.json").exists():
                info["image_recipe"] = read(ref.with_suffix(".generation.json"))
        for field in ("reference", "reference_hash", "recipe", "image_recipe"):
            if field in old:
                info.setdefault(field, old[field])
        dest = directory / "checkpoint.blend"
        saved = core.blender(
            run,
            "checkpoint",
            path=str(src),
            target=target,
            scene=scene,
            asset=asset,
            revision=key,
            output=str(dest),
            operation=operation,
        )
        if core.digest(src) != info["source_hash"]:
            raise ValueError("Input changed during checkpoint")
        info.update(state="verified", sha256=core.digest(dest), **saved)
    except Exception as error:
        info.update(state="failed", error=str(error))
        raise
    finally:
        core.atomic(meta, info)
    return record(key)


def restore(run, revision):
    old = record(revision)
    restored = save_revision(run, old["file"], parent=revision, note="Restored working version")
    work = folder("working", restored["revision"]) / "edit.blend"
    work.parent.mkdir(parents=True)
    shutil.copyfile(restored["file"], work)
    return {**restored, "working_file": str(work)}


def promote(revision):
    data = record(revision)
    core.atomic(folder("assets", data["asset"]) / "best.json", {"revision": revision})
    return data


def source(path="", revision="", scene="", target=""):
    if revision:
        if path:
            raise ValueError("Supply a revision or path separately")
        info = record(revision)
        return dict(path=info["file"], scene=info["scene"], target=info["target"])
    return dict(path=str(core.local(path)), scene=scene, target=target)


def measure(run, src, **kwargs):
    sha = core.digest(src["path"])
    report = core.blender(run, "inspect", **src, **kwargs)
    return dict(report, file=src["path"], sha256=sha)


def register(app, run):
    from mcp.types import ToolAnnotations

    @app.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def inspect_asset(
        path: str = "",
        revision: str = "",
        scene: str = "",
        target: str = "",
        purpose: Literal["display", "game", "rigged"] = "display",
        height_m: float | None = None,
        reference_dimensions: list[float] | None = None,
        intersections: bool = False,
    ) -> dict:
        """Inspect trusted local GLB or Blender file, or a revision. For mixed files specify scene and target name/ID or * for all meshes. Counts are evidence, never repair instructions."""
        return measure(
            run,
            source(path, revision, scene, target),
            purpose=purpose,
            height_m=height_m,
            reference_dimensions=reference_dimensions,
            intersections=intersections,
        )

    @app.tool()
    def asset_revision(
        action: Literal["checkpoint", "restore", "accept", "show", "history"],
        revision: str = "",
        path: str = "",
        target: str = "",
        scene: str = "",
        note: str = "",
        reference: str = "",
    ) -> dict:
        """Checkpoint a trusted GLB/Blender file. For child checkpoints give parent revision. Restore creates a working_file. Only accept verified improvements. Never edit checkpoint.blend directly."""
        if action == "checkpoint":
            return save_revision(run, path, revision, target, scene, note, reference)
        if action == "restore":
            return restore(run, revision)
        if action == "accept":
            return promote(revision)
        info = record(revision)
        if action == "history":
            lineage = []
            while info:
                lineage.append({k: info[k] for k in ("revision", "parent", "note", "file", "created")})
                info = record(info["parent"], False) if info["parent"] else None
            return {"lineage": lineage}
        return info

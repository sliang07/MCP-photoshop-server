"""Studio tools for measured edits, static GLBs and rigging."""

import os
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
import asset_core as core
import studio as s
import review

PRESETS = {
    "godot_prop": (20000, 2048, 1, True),
    "web_prop": (10000, 1024, 0, False),
    "desktop_prop": (60000, 4096, 2, True),
}


def edit(run, revision, operation):
    if os.getenv("STUDIO_EDITS", "1") == "0":
        raise ValueError("Studio edits disabled")
    prev = s.record(revision)
    before = s.measure(run, s.source(revision=revision))
    if before["state"] == "error":
        raise ValueError("Resolve missing assets before this operation")
    new = s.save_revision(run, prev["file"], parent=revision, note=operation["kind"], operation=operation)
    report = s.measure(run, s.source(revision=new["revision"]))
    core.atomic(s.folder("revisions", new["revision"]) / "inspection.json", report)
    return {
        "revision": new["revision"],
        "file": new["file"],
        "details": new["details"],
        "before": before["summary"],
        "after": report["summary"],
        "accepted": False,
        "instruction": "Use review_asset with before_revision before accepting a change.",
    }


def channels(report):
    return {
        key for o in report["meshes"] for m in o["materials"] for key, links in m["links"].items() if links
    }


def has_images(report):
    return any(m["textures"] for o in report["meshes"] for m in o["materials"])


def compare_export(run, src, path):
    result = review.render(run, s.source(path), before=src, pixels=320, style="texture", beauty=False)
    similarity = []
    for name in review.VIEWS:
        images = [
            np.asarray(
                Image.open(Path(result["directory"], part, name + ".png")).convert("RGBA"), dtype=float
            )
            for part in ("before", "after")
        ]
        left, right = [img[:, :, 3] > 127 for img in images]
        score = (left & right).sum() / max((left | right).sum(), 1)
        err = (
            np.mean(abs(images[0][:, :, :3] - images[1][:, :, :3])[left & right])
            if (left & right).any()
            else 255
        )
        similarity.append(dict(view=name, iou=round(float(score), 4), mean_pixel_delta=round(float(err), 2)))
    return dict(comparison=result["comparison"], views=similarity, possible_crop=result["possible_crop"])


def export_checked(run, revision, preset, budget=None, texture=None, lods=None, collision=None):
    opts = PRESETS[preset]
    budget, texture, lods, collision = [
        default if value is None else value
        for value, default in zip((budget, texture, lods, collision), opts)
    ]
    if (
        not 256 <= budget <= 2000000
        or texture not in (256, 512, 1024, 2048, 4096, 8192)
        or not 0 <= lods <= 3
    ):
        raise ValueError("Choose a valid triangle budget, power-of-two texture size and 0–3 LODs")
    src = s.source(revision=revision)
    before = s.measure(run, src, purpose="game")
    if before["state"] == "error":
        raise ValueError("Resolve missing textures or UVs before static export")
    path = s.folder("exports", s.uid())
    path.mkdir(parents=True)
    output = core.blender(
        run, "export", **src, output=str(path), budget=budget, texture=texture, lods=lods, collision=collision
    )
    output.update(preset=preset, texture_limit=texture, revision=revision)
    for item in output["files"]:
        collision_file = Path(item["path"]).stem == "collision"
        report = s.measure(run, s.source(item["path"]), purpose="display" if collision_file else "game")
        core.atomic(Path(item["path"]).with_suffix(".inspection.json"), report)
        sides = report["dimensions_m"]
        drift = max(abs(a - b) for a, b in zip(output["source_size"], sides)) / max(output["source_size"])
        maps = [tex for o in report["meshes"] for m in o["materials"] for tex in m["textures"]]
        item.update(
            reimported=report["triangles"],
            max_extent_error=round(drift, 5),
            maps=len(maps),
            uv=all(m["uv"].get("valid") for m in report["meshes"]),
            checks_passed=report["triangles"] <= item["budget"]
            and drift < 0.05
            and (
                collision_file
                or (
                    report["state"] != "error"
                    and all(not m["missing"] and max(m["size"]) <= texture for m in maps)
                )
            ),
        )
        if not collision_file:
            item["missing_links"] = sorted(channels(before) - channels(report))
            item.update(compare_export(run, src, item["path"]))
            item["checks_passed"] = bool(
                item["checks_passed"]
                and item["uv"]
                and not item["missing_links"]
                and (not has_images(before) or maps)
                and not item["possible_crop"]
                and all(i["iou"] > 0.9 and i["mean_pixel_delta"] < 35 for i in item["views"])
            )
    output.update(
        comparison=output["files"][0]["comparison"],
        views=output["files"][0]["views"],
        checks_passed=all(i["checks_passed"] for i in output["files"]),
        note="Check seams, PBR and target engine import before shipping. LOD and collision files are separate.",
    )
    core.atomic(path / "manifest.json", output)
    return output


def register(app, run):
    @app.tool()
    def prepare_asset(
        revision: str,
        operation: Literal["pbr", "reduce", "retopology", "unwrap"],
        triangle_budget: int = 20000,
        texture: int = 1024,
        roughness_factor: float = 1.0,
        normal_strength: float = 1.0,
        metallic: float | None = None,
    ) -> dict:
        """Make a verified child. PBR adjusts maps. For one static mesh, reduce, QuadriFlow retopology or UV unwrap also bakes base color, roughness, metallic and normals. Review the child before acceptance."""
        if not 256 <= triangle_budget <= 1000000 or texture not in (256, 512, 1024, 2048, 4096):
            raise ValueError("Check triangle or texture budget")
        if not (
            0 <= roughness_factor <= 3
            and 0 <= normal_strength <= 3
            and (metallic is None or 0 <= metallic <= 1)
        ):
            raise ValueError("Invalid PBR adjustment")
        return edit(
            run,
            revision,
            dict(
                kind=operation,
                budget=triangle_budget,
                texture=texture,
                roughness_factor=roughness_factor,
                normal_strength=normal_strength,
                metallic=metallic,
            ),
        )

    @app.tool()
    def export_asset(
        revision: str,
        preset: Literal["godot_prop", "web_prop", "desktop_prop"],
        triangle_budget: int | None = None,
        texture: int | None = None,
        lods: int | None = None,
        collision: bool | None = None,
    ):
        """Static GLB in meters, Y up. Export optional LODs and a box proxy separately, reimport and compare. Choose the target before calling."""
        result = export_checked(run, revision, preset, triangle_budget, texture, lods, collision)
        return review.content(result, result["comparison"])

    @app.tool()
    def rig_character(revision: str, pose: Literal["A", "T"] = "A"):
        """Local starting rig for one standing static humanoid, Z up, facing -Y. Creates a new weighted revision and a test action. Check garments and joints before animation."""
        data = edit(run, revision, dict(kind="rig", pose=pose))
        src = s.source(revision=data["revision"])
        root = s.folder("reviews", s.uid())
        panels = []
        for frame in (1, 16):
            sub = root / str(frame)
            sub.mkdir(parents=True)
            core.blender(run, "views", **src, output=str(sub), pixels=512, pose_frame=frame, beauty=False)
            panels.extend([(sub / (side + ".png"), f"Frame {frame} / {side}") for side in ("front", "right")])
        data["poses"] = review.sheet(panels, root / "rig.jpg", 2, 448)
        return review.content(data, data["poses"])

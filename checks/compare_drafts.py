"""Measure the live experiment, including the fixture's rendered shape from each side."""

from pathlib import Path
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pixal3d_server as p
import asset_core as core
import studio as s
import review


def mask(file):
    with Image.open(file) as im:
        return np.asarray(im.convert("RGBA").resize((320, 320)))[:, :, 3] >= 128


def compare(root, dest):
    axis = ["front", "left", "back", "right"]
    panels = [(root / (v + ".png"), "Original / " + v) for v in axis]
    results = []
    for k, label in [
        ("front", "Front only"),
        ("pair", "Pair, original labels"),
        ("pair_calibrated", "Front and side"),
        ("four", "Four views"),
        ("smooth3", "Axe / 3"),
        ("smooth20", "Axe / 20"),
        ("parts0", "Character / 0%"),
        ("parts1", "Character / 1%"),
        ("parts3", "Character / 3%"),
    ]:
        if not (root / (k + ".json")).exists():
            continue
        job = s.read(root / (k + ".json"))
        row = dict(
            label=label,
            triangles=job["triangles"],
            seconds=job["timing_s"]["total"],
            parts=job["parts"],
            largest_pct=job["largest_part_percent"],
            min_free_mib=job["min_free_mib"],
            file=job["glb_path"],
            recipe=job["recipe"],
        )
        folder = root / ("eval-" + k)
        folder.mkdir(exist_ok=True)
        if k in ["front", "pair", "pair_calibrated", "four"]:
            if not (folder / "right.png").exists():
                core.blender(
                    p.run_blender, "views", **s.source(row["file"]), rig=True, pixels=512, output=str(folder)
                )
            scores = {}
            for v in axis:
                a, b = mask(root / (v + ".png")), mask(folder / (v + ".png"))
                scores[v] = round(float((a & b).sum() / (a | b).sum()), 3)
                panels.append((folder / (v + ".png"), label + " / " + v))
            row.update(silhouette_iou=scores, mean_overlap=round(sum(scores.values()) / 4, 3))
        metrics = folder / "inspection.json"
        if not metrics.exists():
            core.atomic(metrics, s.measure(p.run_blender, s.source(row["file"])))
        measured = s.read(metrics)
        mesh = measured["meshes"][0]["geometry"]
        row.update(
            boundary_edges=mesh["boundary_edges"],
            overused_edges=mesh["overused_edges"],
            degenerate=mesh["degenerate_faces"],
            largest_components=mesh["largest"][:3],
            dimensions_m=measured["dimensions_m"],
        )
        results.append(row)
        print(k, row.get("mean_overlap", ""), row["seconds"], row["parts"], flush=True)
    review.sheet(panels, dest / "Hammer-view-comparison.jpg", 4, 320)
    core.atomic(dest / "Pixal3D-measurements.json", results)
    for settings, key, out in [
        (("smooth3", "smooth20"), "smooth_iters", "Axe-smoothing.jpg"),
        (("parts0", "parts1", "parts3"), "drop_parts_below", "Character-parts.jpg"),
    ]:
        if not all((root / (k + ".json")).exists() for k in settings):
            continue
        jobs = [s.read(root / (k + ".json")) for k in settings]
        recipes = [s.read(Path(j["recipe"])) for j in jobs]
        assert all(
            r["source_hash"] == recipes[0]["source_hash"] and r["seeds"] == recipes[0]["seeds"]
            for r in recipes
        )
        knobs = [r[key] for r in recipes]
        assert len(set(knobs)) == len(settings)
        panels = [(j["preview_path"], f"{key} = {v}    /    Parts {j['parts']}") for j, v in zip(jobs, knobs)]
        review.sheet(panels, dest / out, len(panels), 768)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))

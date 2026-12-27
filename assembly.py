"""Resolve a brief into verified library entries before Blender starts."""

import re
import math
from pathlib import Path
from typing import Literal
import asset_core as core
import asset_library as library
import studio as s
import review


def layout(brief, environment, placements):
    if not brief.strip():
        raise ValueError("Describe the scene")
    lower = brief.casefold()
    if environment == "auto":
        environment = "workshop" if re.search(r"forge|smith|anvil|workshop", lower) else "stage"
    if not placements:
        words = library.words(brief)
        entries = library.search("", limit=100)
        selection = [item for item in entries if words & library.words(item["title"])]
        if not selection and environment == "workshop":
            selection = [i for i in entries if i["category"] == "workshop demo"]
        if not selection:
            raise ValueError("No matching accepted prop. Search asset_library and specify revisions.")
        placements = [{"revision": it["revision"]} for it in selection]
    if len(placements) > 12:
        raise ValueError("Use up to twelve placements")
    specs = []
    for i, entry in enumerate(placements):
        key = entry["revision"]
        info = s.record(key)
        if not library.best(info):
            raise ValueError("Choose an accepted revision")
        card = s.folder("revisions", key) / "catalog.json"
        metadata = s.read(card) if card.exists() else {}
        name = metadata.get("title") or info["objects"][0]
        demo_finish = (
            environment == "workshop"
            and metadata.get("category") == "workshop demo"
            and name == "Copper-faced hammer"
        )
        label = name.lower()
        base = [(i - (len(placements) - 1) / 2) * 1.36, 0, 0]
        width = 1.1
        rot = [0, 0, 0]
        support = "floor"
        if environment == "workshop":
            if "anvil" in label:
                base = [0, -0.34, 0.79]
                width = 1.32
                rot = [0, 0, -23]
                support = "stump"
            elif "hammer" in label:
                base = [1.12, 1.1, 0.98]
                width = 0.87
                rot = [86, 0, 68]
                support = "bench"
            elif "axe" in label:
                base = [1.47, 1.945, 1.44]
                width = 1.06
                rot = [0, 0, 0]
                support = "wall rack"
            else:
                base = [-2.32 + i * 0.73, -1.12, 0]
                width = 0.65
        if entry.get("base") is not None:
            base = entry["base"]
            support = entry.get("support", "custom")
        elif environment == "stage":
            if re.search(rf"{re.escape(label.split()[-1])}(?: on the| at the)? left", lower):
                base[0] = -1.33
            if re.search(rf"{re.escape(label.split()[-1])}(?: on the| at the)? right", lower):
                base[0] = 1.33
        rot = entry.get("rotation", rot)
        width = entry.get("width", width)
        if (
            len(base) != 3
            or len(rot) != 3
            or not 0 < width <= 30
            or not all(math.isfinite(v) for v in [*rot, *base])
        ):
            raise ValueError("Use finite XYZ vectors and a positive longest dimension in meters")
        specs.append(
            dict(
                title=name,
                revision=key,
                names=info["objects"],
                path=info["file"],
                base=base,
                rotation=rot,
                demo_finish=demo_finish,
                rack_mount=(
                    environment == "workshop" and support == "wall rack" and entry.get("base") is None
                ),
                width=width,
                support=support,
            )
        )
    return environment, specs


def build(run, brief, environment="auto", placements=None, pixels=1280, samples=16):
    if not 512 <= pixels <= 2560 or not 2 <= samples <= 128:
        raise ValueError("Choose 512–2560 pixels and 2–128 samples")
    env, specs = layout(brief, environment, placements)
    directory = s.folder("scenes", s.uid())
    directory.mkdir(parents=True)
    params = dict(
        output=str(directory),
        specs=specs,
        brief=brief,
        environment=env,
        day=bool(re.search(r"day|bright|morning", brief.lower())),
        pixels=pixels,
        samples=samples,
    )
    core.atomic(directory / "layout.json", params)
    result = core.blender(run, "assemble", **params)
    if not Path(result["preview"]).is_file():
        raise ValueError("Scene was saved but rendering failed")
    result["layout"] = str(directory / "layout.json")
    result["review"] = review.sheet([(result["preview"], env.title())], directory / "review.jpg", 1, 832)
    core.atomic(directory / "result.json", result)
    return result


def register(app, run):
    @app.tool()
    def assemble_scene(
        brief: str,
        environment: Literal["auto", "workshop", "stage"] = "auto",
        placements: list[dict] | None = None,
        pixels: int = 1280,
        samples: int = 16,
    ):
        """Assemble accepted static props in a new packed, rendered Blender scene. Mention titles, workshop, day or night. For precise directions pass placements of revision, base [x,y,z] in meters, width (longest dimension), rotation [x,y,z] degrees and support. Review potential overlaps."""
        report = build(run, brief, environment, placements, pixels, samples)
        return review.content(report, report["review"])

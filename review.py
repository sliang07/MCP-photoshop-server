"""Local, reproducible review sheets with optional reference and orbit."""

import base64
import json
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont, ImageOps
from mcp.types import TextContent, ImageContent

import asset_core as core
import studio as s

VIEWS = ["front", "right", "back", "left", "top", "underside"]


def content(report, *images):
    return [TextContent(type="text", text=json.dumps(report, ensure_ascii=False))] + [
        ImageContent(
            type="image", mimeType="image/jpeg", data=base64.b64encode(Path(p).read_bytes()).decode()
        )
        for p in images
        if p
    ]


def card(path, label, width):
    bg = Image.new("RGB", (width, width + 34), "#e5e8ed")
    with Image.open(path) as im:
        pic = ImageOps.contain(im.convert("RGBA"), (width, width))
        bg.paste(pic, ((width - pic.width) // 2, (width - pic.height) // 2), pic)
    draw = ImageDraw.Draw(bg)
    draw.rectangle((0, width, width, width + 34), fill="#162836")
    draw.text((12, width + 7), label, fill="#e4f9fe", font=ImageFont.load_default(16))
    return bg


def sheet(panels, path, cols, width):
    rows = (len(panels) + cols - 1) // cols
    out = Image.new("RGB", (cols * (width + 4) - 4, rows * (width + 38) - 4), "#fefefe")
    for i, (p, label) in enumerate(panels):
        out.paste(card(p, label, width), ((i % cols) * (width + 4), (i // cols) * (width + 38)))
    out.save(path, quality=94, subsampling=0)
    return str(path)


def render(
    run,
    src,
    before=None,
    style="texture",
    pixels=512,
    steps=0,
    beauty=True,
    reference="",
    reference_view="front",
):
    if (
        not 192 <= pixels <= 1024
        or steps
        and not 8 <= steps <= 72
        or reference_view not in VIEWS + ["beauty"]
    ):
        raise ValueError("Use 192–1024 pixels, 0 or 8–72 turntable steps and a named view")
    if reference_view == "beauty" and not beauty:
        raise ValueError("Enable the beauty view")
    key = s.uid()
    root = s.folder("reviews", key)
    root.mkdir(parents=True)
    result = dict(
        review=key,
        directory=str(root),
        source=src,
        source_hash=core.digest(src["path"]),
        before=before,
        style=style,
        pixels=pixels,
    )
    frame = None
    samples = [("before", before), ("after", src)] if before else [("after", src)]
    for label, sample in samples:
        target = root / label
        target.mkdir()
        info = core.blender(
            run,
            "views",
            **sample,
            output=str(target),
            style=style,
            pixels=pixels,
            frame=frame,
            steps=steps if label == "after" else 0,
            beauty=beauty,
        )
        result[label + "_camera"] = info
        frame = info["frame"]
    if before and info["possible_crop"]:
        # Reframe the pair together when a placement edit leaves the old frame.
        boxes = [result[k + "_camera"]["bounds"] for k, _ in samples]
        low = [min(b[0][i] for b in boxes) for i in range(3)]
        high = [max(b[1][i] for b in boxes) for i in range(3)]
        spans = [b - a for a, b in zip(low, high)]
        frame = dict(
            center=[(a + b) / 2 for a, b in zip(low, high)],
            scale=max(spans) * 1.12,
            orbit_scale=sum(x * x for x in spans) ** 0.5 * 1.06,
        )
        for label, sample in samples:
            info = core.blender(
                run,
                "views",
                **sample,
                output=str(root / label),
                style=style,
                pixels=pixels,
                frame=frame,
                steps=steps if label == "after" else 0,
                beauty=beauty,
            )
            result[label + "_camera"] = info
    current = root / "after"
    panels = [(current / (k + ".png"), k.title()) for k in VIEWS]
    result["sheet"] = sheet(panels, root / "angles.jpg", 3, min(512, pixels))
    if beauty:
        result["beauty"] = str(current / "beauty.png")
    if before:
        result["before_hash"] = core.digest(before["path"])
        panels = [
            (root / label / (v + ".png"), label.title() + " / " + v) for v in VIEWS for label, _ in samples
        ]
        result["comparison"] = sheet(panels, root / "comparison.jpg", 4, min(432, pixels))
    if reference:
        ref = core.local(reference, s.IMAGES)
        result["reference"] = sheet(
            [(ref, "Reference"), (current / (reference_view + ".png"), reference_view.title())],
            root / "match.jpg",
            2,
            min(720, pixels),
        )
        result["reference_hash"] = core.digest(ref)
    if steps:
        frames = [
            card(current / f"turn{i:03}.png", f"Orbit   {i * 360 / steps:05.1f} degrees", min(pixels, 640))
            for i in range(steps)
        ]
        turn = root / "turntable.webp"
        frames[0].save(
            turn, save_all=True, append_images=frames[1:], duration=max(70, 4000 // steps), loop=0, quality=90
        )
        result["turntable"] = str(turn)
    result["possible_crop"] = info["possible_crop"]
    result["check"] = (
        "Compare shape, identity, colors, seams and accessory count. Label invisible surfaces uncertain."
    )
    core.atomic(root / "review.json", result)
    return result


def register(app, run):
    @app.tool()
    def review_asset(
        path: str = "",
        revision: str = "",
        target: str = "",
        scene: str = "",
        before_revision: str = "",
        style: Literal["texture", "solid", "pbr"] = "texture",
        pixels: int = 512,
        turntable_steps: int = 0,
        beauty: bool = True,
        reference: str = "",
        reference_view: str = "front",
    ):
        """Render 6 isolated views. Supply before_revision to lock framing, a reference image to compare and 8–72 steps for a WebP orbit. PBR uses CPU Cycles."""
        src = s.source(path, revision, scene, target)
        before = s.source(revision=before_revision) if before_revision else None
        if revision:
            reference = reference or s.record(revision, False).get("reference", "")
        result = render(run, src, before, style, pixels, turntable_steps, beauty, reference, reference_view)
        brief = {k: v for k, v in result.items() if not k.endswith("_camera")}
        return content(brief, result.get("comparison", result["sheet"]), result.get("reference"))

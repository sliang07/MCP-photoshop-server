"""Render trusted camera scenes and immutable revisions into H3 conditioning frames."""

import asyncio
from pathlib import Path
from typing import Literal
from PIL import Image
import studio as s
import asset_core as core

CAMERA = """
import bpy,sys
source,destination,scene,camera,frame,w,h,samples=sys.argv[-8:]
bpy.ops.wm.open_mainfile(filepath=source,load_ui=False,use_scripts=False)
if not scene and len(bpy.data.scenes)>1:
    raise ValueError("Choose a scene "+str(list(bpy.data.scenes.keys())))
sc=bpy.data.scenes[scene] if scene else bpy.context.scene
bpy.context.window.scene=sc
sc.frame_set(int(frame))
if camera:
    sc.camera=sc.objects[camera]
if not sc.camera or sc.camera.type!="CAMERA": raise ValueError("Scene needs a camera")
sc.render.engine="CYCLES"
sc.cycles.device="CPU"
sc.cycles.samples=int(samples)
sc.cycles.use_denoising=True
sc.render.use_compositing=False
sc.render.use_sequencer=False
sc.render.use_border=False
sc.render.film_transparent=False
sc.render.resolution_x=int(w)
sc.render.resolution_y=int(h)
sc.render.resolution_percentage=100
sc.render.pixel_aspect_x=sc.render.pixel_aspect_y=1
sc.render.image_settings.file_format="PNG"
sc.render.image_settings.color_mode="RGB"
sc.render.filepath=destination
bpy.ops.render.render(write_still=True)
"""


def render(
    run,
    scene_path="",
    revision="",
    view="beauty",
    scene="",
    camera="",
    frame=1,
    width=864,
    height=480,
    samples=12,
):
    if bool(scene_path) == bool(revision):
        raise ValueError("Select a camera project or a verified revision")
    if view not in ("beauty", "front", "left", "right", "back", "top", "underside"):
        raise ValueError("Select a supported view")
    if not 2 <= samples <= 128 or not -1048574 <= frame <= 1048574:
        raise ValueError("Check frame or samples")
    if any(not 128 <= n <= 1920 or n % 32 for n in (width, height)) or width * height > 1344 * 768:
        raise ValueError("Use a valid video resolution")
    folder = s.folder("video_inputs", s.uid())
    folder.mkdir(parents=True)
    dest = folder / "render.png"
    if scene_path:
        path = core.local(scene_path, (".blend",))
        sha = core.digest(path)
        run(CAMERA, path, dest, scene, camera, frame, width, height, samples)
    else:
        src = s.source(revision=revision)
        path = Path(src["path"])
        sha = core.digest(path)
        settings = core.blender(
            run,
            "views",
            **src,
            pose_frame=frame,
            style="pbr",
            output=str(folder),
            pixels=max(width, height),
            beauty=True,
        )
        core.atomic(folder / "cameras.json", settings)
        with Image.open(folder / (view + ".png")) as im:
            pic = im.convert("RGBA")
            rect = pic.getbbox()
            if not rect:
                raise ValueError("Empty object")
            pic = pic.crop(rect)
            pic.thumbnail((round(width * 0.86), round(height * 0.86)), Image.Resampling.LANCZOS)
            bg = Image.new("RGB", (width, height), (38, 43, 49))
            bg.paste(pic, ((width - pic.width) // 2, (height - pic.height) // 2), pic)
            bg.save(dest)
    if sha != core.digest(path):
        raise ValueError("Source changed during rendering")
    with Image.open(dest) as image:
        if image.size != (width, height):
            raise ValueError("Blender returned an unexpected frame size")
        image.verify()
    result = dict(
        render=str(dest),
        source=str(path),
        source_hash=sha,
        render_hash=core.digest(dest),
        revision=revision,
        scene=scene,
        camera=camera,
        frame=frame,
        width=width,
        height=height,
        view=view if revision else "camera",
    )
    core.atomic(folder / "input.json", result)
    return result


def register(app, engine, run):
    @app.tool()
    async def blender_to_video(
        scene_path: str = "",
        revision: str = "",
        prompt: str = "",
        scene: str = "",
        camera: str = "",
        frame: int = 1,
        view: Literal["beauty", "front", "left", "right", "back", "top", "underside"] = "beauty",
        render_only: bool = True,
        mode: Literal["image", "reference"] = "image",
        quality: Literal["draft", "final"] = "draft",
        width: int = 864,
        height: int = 480,
        seconds: float = 3,
        seed: int | None = None,
        samples: int = 12,
        audio: bool = False,
        lora: str = "",
        lora_strength: float = 1.0,
    ) -> dict:
        """Render a trusted .blend camera or a selected library revision on the CPU. Defaults to render_only for inspection. Set false with a prompt to run H3, optionally with lora and lora_strength from generate_video. Never saves over a scene."""
        from video_h3 import prepare, resolve_lora

        if render_only and (lora or lora_strength != 1.0):
            raise ValueError("LoRA requires render_only=false to run H3")
        if not render_only:
            resolve_lora(mode, quality, lora, lora_strength)
            prepare(prompt, width=width, height=height, seconds=seconds, quality=quality, seed=seed)
        data = await asyncio.to_thread(
            render, run, scene_path, revision, view, scene, camera, frame, width, height, samples
        )
        if render_only:
            return data
        controls = {"first_frame": data["render"]} if mode == "image" else {"references": [data["render"]]}
        plan = prepare(
            prompt, mode, quality, width, height, seconds, seed, audio=audio,
            lora=lora, lora_strength=lora_strength, **controls,
        )
        plan["blender"] = data
        return dict(await engine.generate(plan), blender=data)

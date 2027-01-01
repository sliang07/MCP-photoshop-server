"""Claude Code's local Pixal3D tools. Reuse the Photoshop server's ComfyUI and GPU lifecycle."""
import asyncio
import asset_core as core
import studio
import review
import critique
import joblog
import asset_library
import studio_requests
import finishing
import assembly
import video_h3
import video_blender
import sources
import creative_glimmer
import shutil
from prompt_rules import master_health
import base64
import hashlib
import io
import json
import logging
import os
import struct
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from mcp.server.fastmcp import FastMCP
from mcp.types import ImageContent, TextContent, ToolAnnotations
from PIL import Image, ImageDraw, ImageFont, ImageOps

from comfy_client import ComfyUIClient
from config import (COMFYUI_MAIN, COMFYUI_PYTHON, COMFYUI_URL, COMFYUI_INPUT_DIR,
                    COMFYUI_OUTPUT_DIR, COMFYUI_AUTO_KILL, LLM_HANDOFF)
from gpu_handoff import GpuHandoff, gpu_status

GRAPH = Path(__file__).parent / "workflows/api/pixal3d_image_to_model.json"
COMFY = Path(COMFYUI_MAIN).parent
INPUT = Path(COMFYUI_INPUT_DIR or COMFY / "input")
OUTPUT = Path(COMFYUI_OUTPUT_DIR or COMFY / "output")
BLENDER = Path(os.environ.get("PIXAL3D_BLENDER", "blender.exe"))
DEST = Path("3d/Pixal3D")


class LocalBackend(ComfyUIClient):
    def _get_process_identity(self, pid):
        # Never adopt a ComfyUI that the user or another client started.
        return None


comfy = LocalBackend(COMFYUI_URL)
comfy.studio_jobs = True
comfy.protect_external = True
handoff = GpuHandoff(comfy)
queue = asyncio.Lock()


@asynccontextmanager
async def lifespan(_):
    try:
        yield {}
    finally:
        if COMFYUI_AUTO_KILL and comfy._comfyui_process is not None:
            await comfy._idle_kill_guarded()
        await comfy.close()


app = FastMCP(
    "pixal3d",
    instructions="Use image_to_3d for a textured 3D model from a local image. "
                 "For a Photoshop canvas, first export it as a PNG. The tool starts ComfyUI "
                 "as needed. Pass save_blend=true for a separate Blender project. "
                 "Look at the returned preview and any warning before you report the file paths. "
                 "Do not resubmit while generation runs. "
                 "If claude-local reports insufficient GPU memory, use the normal Glimmer "
                 "server on port 11434 before starting a new claude-local session. "
                 "On local Glimmer, call write_with_glimmer for every story, scene, dialogue, image prompt and video prompt, "
                 "which picks the reasoning effort for each task.",
    lifespan=lifespan,
)


def load_graph():
    return json.loads(GRAPH.read_text(encoding="utf-8"))


def missing_files(graph):
    files = [Path(COMFYUI_MAIN), Path(COMFYUI_PYTHON)]
    for node in graph.values():
        for key, folder in (("unet_name", "diffusion_models"), ("vae_name", "vae"),
                            ("clip_name", "clip_vision"), ("bg_removal_name", "background_removal"),
                            ("model_name", "geometry_estimation")):
            if key in node["inputs"]:
                files.append(COMFY / "models" / folder / node["inputs"][key])
    return [str(p) for p in files if not p.is_file() or not p.stat().st_size]


@app.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def pixal3d_status() -> dict:
    """Check installed Pixal3D files, output location and Blender without starting a GPU job."""
    missing = missing_files(load_graph())
    return {"ready": not missing, "prompt_sources": master_health(), "missing_files": missing, "blender_available": BLENDER.is_file(),
            "output_folder": str(OUTPUT / DEST), "example_image": str(INPUT / "viking_wolf_rune_axe.png"),
            "quality": {"high": "1536 shape, 4K textures", "draft": "1024 shape, 2K textures"}}


@app.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def gpu_status_local() -> dict:
    """Check local VRAM and Docker handoff mode without starting anything."""
    return gpu_status()


@app.tool()
def live_import_code(glb_path: str) -> dict:
    """Prepare safe bpy code. Pass it unchanged to Blender execute_blender_code with the user's own prompt. Reuses an exact tagged import."""
    return {"code": core.import_code(glb_path)}


def prepare_image(path, background):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find the local image at {path}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        alpha = image.getchannel("A").histogram()
        if alpha[0] == sum(alpha):
            raise ValueError("Image is entirely transparent.")
        # Generated images can have a few alpha levels missing everywhere. That is not a cut-out,
        # and skipping removal would build the backdrop into the model.
        clear = sum(alpha[:128]) / sum(alpha)
        if background == "alpha" and not clear:
            raise ValueError("The image has no transparency. Use background='auto' for a photo.")
        cutout = background == "remove" or (background == "auto" and clear < 0.05)
        # Reuse a ComfyUI input directly. Otherwise upload a lossless local copy without metadata.
        if path.parent == INPUT.resolve() and source.format in ("PNG", "JPEG", "WEBP"):
            return path.name, None, cutout
        buf = io.BytesIO()
        image.info.clear()
        image.save(buf, format="PNG")
    data = buf.getvalue()
    return "pixal3d_" + hashlib.sha256(data).hexdigest()[:20] + ".png", data, cutout


def configure(graph, name, cutout, quality, seed, drop_parts_below=3):
    if "122" in graph:
        graph["122"]["inputs"]["image"] = name
        graph["248"]["inputs"]["switch"] = cutout
    graph["241"]["inputs"]["drop_small_components"] = drop_parts_below / 100
    if quality == "draft":
        graph["94"]["inputs"]["target_resolution"] = 1024
        graph["241"]["inputs"].update({"resolution": 512, "sign_mode.drop_inverted_components": False})
        graph["186"]["inputs"]["target_face_count"] = 200000
        graph["288"]["inputs"]["value"] = 2048
    if seed is not None:
        for node in graph.values():
            if node["class_type"] == "KSampler":
                node["inputs"]["seed"] = (node["inputs"]["seed"] + seed) % (2**63)
    # A unique prefix avoids overlapping outputs and a cached save on an identical repeat.
    graph["322"]["inputs"]["filename_prefix"] = f"{DEST.as_posix()}/Pixal3D_{time.time_ns()}"


def read_result(history, prefix):
    files = (history or {}).get("outputs", {}).get("322", {}).get("3d", [])
    if len(files) != 1 or files[0].get("type") != "output":
        raise RuntimeError("ComfyUI did not return a saved Pixal3D model.")
    item = files[0]
    path = (OUTPUT / item.get("subfolder", "") / item["filename"]).resolve()
    if (path.parent != (OUTPUT / DEST).resolve() or path.suffix.lower() != ".glb"
            or not path.name.startswith(Path(prefix).name + "_")):
        raise ValueError("Unexpected ComfyUI output path.")
    with path.open("rb") as file:
        magic, version, total, size, kind = struct.unpack("<4s4I", file.read(20))
        if (magic, version, total, kind) != (b"glTF", 2, path.stat().st_size, 0x4E4F534A) or size > total - 20:
            raise ValueError("Invalid GLB header.")
        doc = json.loads(file.read(size))
    tris = sum(doc["accessors"][p["indices"]]["count"] // 3
               for mesh in doc["meshes"] for p in mesh["primitives"])
    if not tris or not doc.get("images"):
        raise ValueError("Expected a textured mesh in the GLB.")
    return path, tris


def run_blender(code, *args):
    done = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--disable-autoexec",
                           "--python-exit-code", "1", "--python-expr", code, "--", *map(str, args)],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=900 if "blender_asset.dispatch" in code else 240, creationflags=subprocess.CREATE_NO_WINDOW)
    output = done.stdout.decode("utf-8", "replace")
    if done.returncode:
        raise RuntimeError(output[-600:])
    return output


def save_project(glb):
    blend = glb.with_suffix(".blend")
    if blend.exists():
        raise FileExistsError(blend)
    code = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
""" + core.import_code(glb) + """
mesh = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
assert mesh.data.uv_layers and mesh.data.materials and mesh.data.polygons
for image in bpy.data.images:
    if image.source == 'FILE' and not image.packed_file:
        image.pack()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], compress=True)
"""
    output = run_blender(code, glb, blend)
    if not blend.is_file() or not blend.stat().st_size:
        raise RuntimeError(output[-600:])
    return blend


def rotate_glb(glb, rotation):
    """Set the rotation of the model's only node. The mesh and textures stay byte for byte the same."""
    data = glb.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + size])
    if doc["nodes"] != [{"mesh": 0}]:
        raise ValueError("Unexpected GLB layout, so the model was not leveled.")
    doc["nodes"][0]["rotation"] = rotation
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + size:]
    leveled = glb.with_suffix(".tmp")
    leveled.write_bytes(struct.pack("<4s4I", b"glTF", 2, 20 + len(text) + len(rest), len(text), 0x4E4F534A)
                        + text + rest)
    leveled.replace(glb)


def preview_model(glb, level):
    """Save one picture of the model from four sides, standing level if asked and possible.
    Return its path and Blender's report: faces per separate part, and any leveling turn."""
    # Merging matters: a GLB splits vertices at texture seams, which would count as thousands of parts.
    # Leveling looks for the flat base in the convex hull, which is the surface the model would rest on.
    # A base under 5% of the hull is no real base (the example axe has 0.4%, helmets 8% and up).
    code = """
import bmesh, bpy, json, math, os, sys
import numpy as np
from collections import Counter
from mathutils import Vector
glb, folder, level = sys.argv[-3:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb, merge_vertices=True, import_pack_images=True)
scene = bpy.context.scene
obj = next(o for o in scene.objects if o.type == 'MESH')
root = list(range(len(obj.data.vertices)))
def find(i):
    while root[i] != i:
        root[i] = root[root[i]]
        i = root[i]
    return i
for edge in obj.data.edges:
    a, b = edge.vertices
    root[find(a)] = find(b)
faces = obj.data.polygons
owner = np.array([find(face.vertices[0]) for face in faces])
parts = Counter(owner.tolist())
report = {'faces': sorted(parts.values(), reverse=True)}
def measure(name):
    values = np.empty(len(faces) * 3, np.float32)
    faces.foreach_get(name, values)
    return (values.reshape(-1, 3) @ np.array(obj.matrix_world.to_3x3()).T)[owner == biggest]
if level == 'True':
    biggest = max(parts, key=parts.get)
    normals, centers = measure('normal'), measure('center')
    areas = np.array([face.area for face in faces])[owner == biggest]
    hull = bmesh.new()
    for center in centers:
        hull.verts.new(center)
    bmesh.ops.convex_hull(hull, input=hull.verts)
    hull.normal_update()
    middle = Vector(centers.mean(axis=0))
    sides = np.array([f.normal if f.normal.dot(f.calc_center_median() - middle) > 0 else -f.normal
                      for f in hull.faces])
    sizes = np.array([f.calc_area() for f in hull.faces])
    close = math.cos(math.radians(5))
    largest, base = 0, None
    for side in sides[sides[:, 2] < -math.cos(math.radians(25))]:
        flat = sides @ side > close
        if sizes[flat].sum() > largest:
            largest, base = sizes[flat].sum(), sizes[flat] @ sides[flat]
    if largest >= 0.05 * sizes.sum():
        # Small bits sticking out below tip the hull, so settle on the real surface around it.
        base /= np.linalg.norm(base)
        depth = centers @ base
        low = depth > depth.max() - 0.1 * np.ptp(depth)
        for _ in range(10):
            flat = low & (normals @ base > close)
            if flat.any():
                base = areas[flat] @ normals[flat]
                base /= np.linalg.norm(base)
        turn = Vector(base).rotation_difference(Vector((0, 0, -1)))
        if math.degrees(turn.angle) >= 0.5:
            obj.matrix_world = turn.to_matrix().to_4x4() @ obj.matrix_world
            bpy.context.view_layer.update()
            report['degrees'] = round(math.degrees(turn.angle), 1)
            report['rotation'] = [turn.x, turn.z, -turn.y, turn.w]   # Blender's Z up to glTF's Y up
with open(os.path.join(folder, 'metrics.json'), 'w') as report_file:
    json.dump(report, report_file)
corners = [obj.matrix_world @ v.co for v in obj.data.vertices]
low, high = (Vector([pick(c[i] for c in corners) for i in range(3)]) for pick in (min, max))
data = bpy.data.cameras.new('preview')
data.type, data.ortho_scale = 'ORTHO', max(high - low) * 1.08
camera = scene.camera = bpy.data.objects.new('preview', data)
scene.collection.objects.link(camera)
scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light, scene.display.shading.color_type = 'STUDIO', 'TEXTURE'
scene.view_settings.view_transform = 'Standard'
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 512
for name, angle in (('front', -90), ('right', 0), ('back', 90), ('left', 180)):
    side = Vector((math.cos(math.radians(angle)), math.sin(math.radians(angle)), 0))
    camera.location = (low + high) / 2 + side * 10
    camera.rotation_euler = (-side).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(folder, name + '.png')
    bpy.ops.render.render(write_still=True)
"""
    preview = glb.with_name(glb.stem + "_preview.jpg")
    with tempfile.TemporaryDirectory() as folder:
        output = run_blender(code, glb, folder, level)
        sheet = Image.new("RGB", (1024, 1024), (225, 225, 225))
        draw = ImageDraw.Draw(sheet)
        for i, name in enumerate(("front", "right", "back", "left")):
            corner = (i % 2 * 512, i // 2 * 512)
            with Image.open(Path(folder, name + ".png")) as view:
                view = view.convert("RGBA")
            sheet.paste(view, corner, view)
            draw.text((corner[0] + 12, corner[1] + 8), name, (40, 40, 40), ImageFont.load_default(22))
        sheet.save(preview, quality=88)
        metrics = Path(folder, "metrics.json")
        if metrics.exists():
            return preview, json.loads(metrics.read_text("utf-8"))
    line = next((line for line in output.splitlines() if line.startswith("PIXAL3D_REPORT ")), None)
    if line is None:
        raise RuntimeError(output[-600:])
    return preview, json.loads(line.split(" ", 1)[1])


def describe_parts(faces):
    report = {"parts": len(faces), "largest_part_percent": round(100 * faces[0] / sum(faces), 1)}
    large = sum(count >= 0.01 * sum(faces) for count in faces)
    if large > 1:
        report["warning"] = (f"The model is in {large} large separate pieces. Check the preview for a "
                             "leftover backdrop or a floating part before using it.")
    return report


@app.tool(annotations=ToolAnnotations(destructiveHint=False, openWorldHint=False))
async def image_to_3d(image_path: str, quality: Literal["high", "draft"] = "high",
                      background: Literal["auto", "remove", "alpha"] = "auto",
                      save_blend: bool = False, seed: int | None = None, level: bool = True,
                      drop_parts_below: float = 3, smooth_iters: int = 20,
                      extra_views: dict[str,str] | None = None, fov: float = 20.0,
                      identity_checked: bool = False):
    """Generate a textured GLB mesh from one local image using Pixal3D in ComfyUI.
    Supply an absolute Windows path. High uses 4K textures, draft uses 2K.
    Auto keeps the transparency of a real cut-out and removes the background of anything else.
    Returns a picture of the model from four sides. Look at it for a leftover backdrop, holes, broken
    or floating pieces, and tell the user what you see. Set save_blend for a separate
    packed Blender project without changing an open scene. A different seed varies the result.
    level turns a model with a clear flat base upright. drop_parts_below removes loose pieces smaller
    than this percentage of the main one (0 to 50). Lower it, or use 0, if a small separate part goes missing.
    Optional extra_views maps left/back/right to square, equal-scale views matching image_path (front).
    Use Blender preview labels (left is the camera at -X, right at +X). The node sockets are translated internally.
    Confirm identity_checked only after visual comparison. Use alpha or black backgrounds and matching FOV.
    Wait several minutes for the returned paths. Uses the same GPU handoff settings as Photoshop.
    """
    if not 0 <= smooth_iters <= 20:
        raise ValueError("Smoothing must be within 0 to 20")
    if urlsplit(COMFYUI_URL).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Pixal3D needs the local ComfyUI server.")
    path = Path(image_path).expanduser()
    if not path.is_absolute() or str(path).startswith("\\\\"):
        raise ValueError("Supply an absolute local image path.")
    if not 0 <= drop_parts_below <= 50:
        raise ValueError("drop_parts_below must be between 0 and 50 percent.")
    if save_blend and not BLENDER.is_file():
        raise FileNotFoundError("Blender is missing. Check PIXAL3D_BLENDER or set save_blend=false.")
    graph_file = GRAPH
    views = {}
    if extra_views:
        graph_file = GRAPH.with_name("pixal3d_multiview.json")
        graph, views = sources.multi(graph_file,path,extra_views,fov,identity_checked)
    else:
        graph = load_graph()
    graph["241"]["inputs"]["smooth_iters"] = smooth_iters
    missing = missing_files(graph)
    if missing:
        raise FileNotFoundError("Missing Pixal3D files: " + ", ".join(missing))
    queued_at = time.monotonic()
    async with queue:
        dequeued = time.monotonic()
        source_hash = core.digest(path)
        name, data, cutout = ("", None, False) if views else await asyncio.to_thread(prepare_image, path.resolve(), background)
        start = time.monotonic()
        async with handoff.scope(20000 if quality == "high" else 16000) as session:
            if views:
                await comfy.start_comfyui()
                info=await comfy.get_object_info()
                schema=info.get("Pixal3DMultiViewConditioning",{}).get("input",{}).get("optional",{})
                if not set(views).issubset(schema):
                    raise RuntimeError("Multi-view schema unavailable. Use the single-image graph.")
                for view,(node,payload) in views.items():
                    filename="orbit_"+hashlib.sha256(payload).hexdigest()[:24]+".png"
                    graph[node]["inputs"]["image"] = await comfy.upload_image(payload, filename)
            elif data is not None:
                name = await comfy.upload_image(data, name)
            configure(graph, name, cutout, quality, seed, drop_parts_below)
            history = await comfy.run_workflow_and_wait(graph, timeout=1800)
            glb, tris = read_result(history, graph["322"]["inputs"]["filename_prefix"])
            workflow_end = time.monotonic()
        restored = time.monotonic()
        raw = glb
        result = {"glb_path": str(glb), "raw_glb_path": str(raw), "triangles": tris, "quality": quality,
                  "background": "multi_black" if views else "remove" if cutout else "alpha", "elapsed_seconds": round(time.monotonic()-start, 1)}
        if session and session.report:
            result["gpu_handoff"] = session.report
        picture = []
        try:
            preview, report = await asyncio.to_thread(preview_model, glb, level)
            if "rotation" in report:
                derived = raw.with_name(raw.stem + "_leveled.glb")
                with raw.open("rb") as src, derived.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                await asyncio.to_thread(rotate_glb, derived, report["rotation"])
                glb = derived
                result.update(glb_path=str(glb), rotation=report["rotation"])
                result["leveled_degrees"] = report["degrees"]
            result.update(preview_path=str(preview), **describe_parts(report["faces"]))
            picture = [ImageContent(type="image", mimeType="image/jpeg",
                                    data=base64.b64encode(preview.read_bytes()).decode("ascii"))]
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            result["preview_error"] = f"GLB saved, preview or leveling failed: {exc}"
        if save_blend:
            try:
                result["blend_path"] = str(await asyncio.to_thread(save_project, glb))
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                result["blender_error"] = f"GLB saved, Blender import failed: {exc}"
        key = history.get("_job_id") if isinstance(history,dict) else None
        pause = getattr(session, "pause_s", 0)
        timing = dict(pause=pause, queue=round(dequeued-queued_at,3), prepare=round(start-dequeued,3),
                      generation=round(max(0, workflow_end-start-pause),3),
                      nodes=history.get("_node_timing_s") if isinstance(history, dict) else None,
                      restoration=round(restored-workflow_end,3), blender=round(time.monotonic()-restored,3),
                      total=round(time.monotonic()-queued_at,3))
        result.update(job_id=key, timing_s=timing)
        joblog.update(key,status="partial" if "preview_error" in result or "blender_error" in result else "complete",
                      **{k:v for k,v in result.items() if k.endswith("_path") or k=="timing_s"})
        recipe = dict(result, source=str(path), source_hash=source_hash, model="Pixal3D",
                      graph_hash=hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
                      graph_file_hash=core.digest(graph_file), views=extra_views, level_requested=level,
                      view_hashes={k: hashlib.sha256(v[1]).hexdigest() for k,v in views.items()},
                      view_nodes={k:v[0] for k,v in views.items()}, fov=fov if views else None,
                      seed_offset=seed, drop_parts_below=drop_parts_below,
                      smooth_iters=graph["241"]["inputs"]["smooth_iters"],
                      seeds={k:v["inputs"]["seed"] for k,v in graph.items() if v["class_type"]=="KSampler"},
                      prompt_id=history.get("_prompt_id") if isinstance(history,dict) else None,
                      importer=dict(merge_vertices=True, import_pack_images=True),
                      stages=dict(generation="done", preview="preview_path" in result,
                                  leveling="rotation" in result, blender="blend_path" in result))
        try:
            core.atomic(glb.with_suffix(".recipe.json"), recipe)
            result["recipe"] = str(glb.with_suffix(".recipe.json"))
        except OSError as error:
            result["recipe_error"] = str(error)
        checkpoint_start = time.monotonic()
        if save_blend and result.get("blend_path") and os.getenv("STUDIO_CHECKPOINTS","1")!="0":
            try:
                if core.digest(path) != source_hash:
                    raise ValueError("Source changed during generation")
                registered = await asyncio.to_thread(studio.save_revision, run_blender, glb,
                                                      note="Initial Pixal3D import", reference=str(path))
                result.update(revision=registered["revision"], checkpoint=registered["file"])
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                result["checkpoint_error"]=str(error)
        result["timing_s"]["checkpoint"] = round(time.monotonic()-checkpoint_start,3)
        result["timing_s"]["total"] = round(time.monotonic()-queued_at,3)
        recipe["stages"]["checkpoint"] = "checkpoint" in result
        joblog.update(key, status="partial" if any(k.endswith("_error") for k in result) else "complete",
                      timing_s=timing, stages=recipe["stages"], revision=result.get("revision"))
        if "recipe" in result:
            try:
                core.atomic(Path(result["recipe"]), recipe)
            except OSError as error:
                result["recipe_error"] = str(error)
        return [TextContent(type="text", text=json.dumps(result)), *picture]


studio.register(app, run_blender)
asset_library.register(app, run_blender)
finishing.register(app, run_blender)
assembly.register(app, run_blender)
video_engine = video_h3.register(app, comfy, handoff, queue, OUTPUT, INPUT)
video_blender.register(app,video_engine,run_blender)
review.register(app, run_blender)
critique.register(app, run_blender)
joblog.register(app, comfy, OUTPUT, read_result, preview_model, rotate_glb, save_project)
concept_to_draft = sources.register(app, comfy, handoff, image_to_3d, run_blender)
studio_requests.register(app, image_to_3d, concept_to_draft)
creative_glimmer.register(app)


if __name__ == "__main__":
    # The shared client checks for a SaveImage node. This server writes only Save3D outputs.
    logging.getLogger("comfy_client").addFilter(
        lambda record: record.msg != "no SaveImage outputs found in this workflow.")
    handoff.enabled = LLM_HANDOFF
    app.run(transport="stdio")

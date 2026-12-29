"""Validate Studio's generated API graph against this server's live ComfyUI schema before /prompt."""

import math
import re


def _spec(declared, name):
    if name in declared:
        return declared[name]
    parent, _, leaf = name.partition(".")
    group = declared.get(parent, ())
    if group and group[0] == "COMFY_AUTOGROW_V3":
        tpl = group[1]["template"]
        match = re.fullmatch(re.escape(tpl["prefix"]) + r"([0-9]+)", leaf)
        if match and int(match[1]) < tpl["max"]:
            return next(iter(tpl["input"]["required"].values()))
    raise ValueError("Unknown input " + name)


def _literal(spec, value):
    t = spec[0]
    props = spec[1] if len(spec) > 1 else {}
    if isinstance(t, list):
        return type(value) in (str, int, float) and value in t
    if t in ("COMFY_DYNAMICCOMBO_V3", "COMBO"):
        opts = [x["key"] if isinstance(x, dict) else x for x in props.get("options", [])]
        return type(value) in (str, int, float) and value in opts
    if t == "BOOLEAN":
        return type(value) is bool
    if t == "STRING":
        return isinstance(value, str)
    if t not in ("INT", "FLOAT"):
        return False
    if type(value) is not int and not (t == "FLOAT" and type(value) is float):
        return False
    return math.isfinite(value) and props.get("min", -math.inf) <= value <= props.get("max", math.inf)


def validate(flow, plan, info, key):
    saves = [node for node in flow.values() if node["class_type"] == "SaveVideo"]
    if len(saves) != 1:
        raise ValueError("Expected exactly one SaveVideo output")
    save = saves[0]["inputs"]
    # Dynamic combo descriptors from /object_info are schema, never API input values.
    for field in ("format", "codec"):
        if save.get(field) != "auto":
            raise ValueError(f"SaveVideo.{field} needs the scalar automatic choice")
    if save.get("filename_prefix") != "video/Studio/" + key:
        raise ValueError("Unexpected video output prefix")
    if not info.get("SaveVideo", {}).get("output_node"):
        raise ValueError("SaveVideo is unavailable as an output")
    links = {k: [] for k in flow}
    for node_id, node in flow.items():
        kind, inputs = node["class_type"], node["inputs"]
        schema = info.get(kind, {}).get("input")
        if not isinstance(schema, dict) or not isinstance(schema.get("required"), dict):
            raise ValueError("Missing live input schema for " + kind)
        missing = set(schema["required"]) - inputs.keys()
        if missing:
            raise ValueError(f"{kind} missing inputs {sorted(missing)}")
        declared = {**schema["required"], **schema.get("optional", {})}
        for name, value in inputs.items():
            spec = _spec(declared, name)
            if isinstance(value, list):
                if (
                    len(value) != 2
                    or not isinstance(value[0], str)
                    or value[0] not in flow
                    or type(value[1]) != int
                ):
                    raise ValueError(f"Invalid link at {kind}.{name}")
                origin, port = value
                outputs = info.get(flow[origin]["class_type"], {}).get("output", [])
                if not 0 <= port < len(outputs) or outputs[port] != spec[0]:
                    raise ValueError(f"Incompatible output at {kind}.{name}")
                links[node_id].append(origin)
            elif not _literal(spec, value):
                raise ValueError(f"Invalid value or missing model/file for {kind}.{name}")

    def visit(n, active):
        if n in active:
            raise ValueError("Cycle in video graph")
        if n in seen:
            return
        seen.add(n)
        for k in links[n]:
            visit(k, active | {n})

    seen = set()
    visit(next(n for n in flow if flow[n] is saves[0]), set())
    if len(seen) != len(flow):
        raise ValueError("Unconnected video nodes")
    for kind, expected in {
        ("MiniMaxH3ReferenceToVideo" if plan["mode"] == "reference" else "MiniMaxH3ImageToVideo"): dict(
            width=plan["width"], height=plan["height"], length=plan["frames"]
        ),
        "CreateVideo": dict(fps=24.0),
        "BasicScheduler": dict(steps=plan["steps"]),
    }.items():
        nodes = [v["inputs"] for v in flow.values() if v["class_type"] == kind]
        if len(nodes) != 1 or any(nodes[0].get(k) != v for k, v in expected.items()):
            raise ValueError("Video plan mismatch at " + kind)
        if kind == "CreateVideo" and ("audio" in nodes[0]) != plan["audio"]:
            raise ValueError("Audio does not match plan")
    if plan.get("lora"):
        for kind in ("BasicGuider", "BasicScheduler"):
            consumers = [v["inputs"] for v in flow.values() if v["class_type"] == kind]
            if len(consumers) != 1:
                raise ValueError("Expected a single " + kind)
            shift = flow[consumers[0]["model"][0]]
            if shift["class_type"] != "MiniMaxH3SigmaShift":
                raise ValueError("Missing H3 sigma shift after LoRA")
            loader = flow[shift["inputs"]["model"][0]]
            if (
                loader["class_type"] != "LoraLoaderModelOnly"
                or loader["inputs"]["lora_name"] != plan["lora"]
                or loader["inputs"]["strength_model"] != plan["lora_strength"]
            ):
                raise ValueError("LoRA or strength differs from the video plan")
    return dict(nodes=len(flow), valid=True, format=save["format"], codec=save["codec"])

"""Select a local H3 model-only LoRA by the filename ComfyUI exposes."""

from safetensors import safe_open, SafetensorError

# ComfyUI accepts several spellings for the two matrices of a linear LoRA.
PAIRS = (
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora.down.weight", ".lora.up.weight"),
    ("_lora.down.weight", "_lora.up.weight"),
    (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"),
    (".lora_A", ".lora_B"),
)
UP_SUFFIXES = tuple(up for _, up in PAIRS)


def _targets(path):
    # Read shapes only. The H3 diffusion weights are around 20 GB each.
    out = {}
    with safe_open(path, framework="np") as f:
        for key in f.keys():
            if key.endswith(".weight"):
                base = key.removesuffix(".weight").removeprefix("diffusion_model.")
                shape = f.get_slice(key).get_shape()
                out[base] = shape
                out["diffusion_model." + base] = shape
                out["lora_unet_" + base.replace(".", "_")] = shape
    return out


def _layers(path):
    with safe_open(path, framework="np") as f:
        keys = set(f.keys())
        tags = (path.stem + " " + (f.metadata() or {}).get("ss_sd_model_name", "")).lower()
        layers = {}
        for key in keys:
            for down, up in PAIRS:
                if not key.endswith(down):
                    continue
                base = key.removesuffix(down)
                if base + up not in keys:
                    raise ValueError("Missing LoRA matrix")
                a, b = f.get_slice(key).get_shape(), f.get_slice(base + up).get_shape()
                if len(a) != 2 or len(b) != 2 or not a[0] or a[0] != b[1]:
                    raise ValueError("Invalid LoRA matrix dimensions")
                layers[base] = [b[0], a[1]]
                break
        if not layers or sum(k.endswith(UP_SUFFIXES) for k in keys) != len(layers):
            raise ValueError("Expected paired LoRA weights")
        return tags, layers


def _files(root):
    folder = root / "loras"
    if not folder.is_dir():
        return
    base = folder.resolve()
    for path in sorted(folder.rglob("*.safetensors")):
        if path.is_file() and path.resolve().is_relative_to(base):
            yield str(path.relative_to(folder)), path


def _modes(path, root, models, targets):
    try:
        tags, layers = _layers(path)
        modes = []
        for family, choices, excluded in (
            ("ref2va", ["reference"], "fl2v"),
            ("fl2va", ["text", "image"], "ref2v"),
        ):
            model = root / "diffusion_models" / models[family]
            if excluded in tags or not model.is_file():
                continue
            if family not in targets:
                targets[family] = _targets(model)
            if all(targets[family].get(k) == dims for k, dims in layers.items()):
                modes.extend(choices)
        return modes
    except (OSError, ValueError, SafetensorError):
        return []


def catalog(root, models):
    targets, rows = {}, []
    for name, path in _files(root):
        modes = _modes(path, root, models, targets)
        if modes:
            rows.append(dict(name=name, modes=modes, automatic_draft_only=name == models["turbo"]))
    return rows


def select(root, models, mode, quality, name="", strength=1.0):
    if not isinstance(name, str):
        raise ValueError("Use a LoRA filename from video_status.loras")
    if type(strength) not in (float, int) or not -100 <= strength <= 100:
        raise ValueError("lora_strength must be a finite number from -100 to 100")
    if not name:
        if strength != 1.0:
            raise ValueError("Specify lora when setting lora_strength")
        return {}
    wanted = name.replace("\\", "/").casefold()
    for filename, path in _files(root):
        if filename.replace("\\", "/").casefold() != wanted:
            continue
        modes = _modes(path, root, models, {})
        if not modes:
            raise ValueError(
                "Cannot match this LoRA to the installed H3 weights. Check video_status.loras."
            )
        if mode not in modes:
            hint = (
                "reference mode with references or reference_video"
                if modes == ["reference"]
                else "text or image mode"
            )
            raise ValueError("This H3 LoRA requires " + hint)
        if filename == models["turbo"] and quality != "draft":
            raise ValueError("The built-in four-step Turbo LoRA requires draft quality")
        stamp = path.stat()
        return dict(
            lora=filename, lora_strength=float(strength), lora_stamp=[stamp.st_size, stamp.st_mtime_ns]
        )
    raise ValueError("Unknown LoRA. Use a relative filename from video_status.loras.")


def summary(plan):
    return {k: plan[k] for k in ("lora", "lora_strength") if k in plan}

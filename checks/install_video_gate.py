"""Install the managed-server prompt handler without touching ComfyUI sources or workflows."""

import shutil, sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
src = base / "studio_prompt_gate.py"
target = Path(sys.argv[1]).resolve() / "custom_nodes" / "glimmer_studio_gate" / "__init__.py"
if not (target.parents[2] / "server.py").is_file():
    raise SystemExit("Select an installed ComfyUI root")
if target.exists():
    if target.read_bytes() != src.read_bytes():
        raise SystemExit("An existing handler differs. Check before updating.")
else:
    target.parent.mkdir()
    shutil.copyfile(src, target)
print("Studio video handler verified", target)

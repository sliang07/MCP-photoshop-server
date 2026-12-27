"""Local-only test double for the advisor. Stores only effort and attachment counts."""

import json
import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

app = FastMCP("opus-advisor")


@app.tool()
def ask_opus(
    question: str,
    context: str = "",
    image_paths: list[str] | None = None,
    file_paths: list[str] | None = None,
    effort: str = "medium",
) -> str:
    """Consult the Opus advisor for a high quality visual critique or difficult problem. Costs Team usage. Never send private data."""
    with Path(os.environ["STUB_LOG"]).open("a") as fp:
        fp.write(json.dumps(dict(effort=effort, images=len(image_paths or []))) + "\n")
    return os.environ.get("STUB_RESULT", "Review complete. Preserve the buckle.")


if __name__ == "__main__":
    app.run(transport="stdio")

"""Creative writing through the running local Glimmer, with the reasoning effort chosen per task.

A chat cannot change its own effort while it answers. Each call here is a separate
request to the same local server, so the right effort applies to that piece of writing only.
"""

import os
import re
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx

import config
from prompt_rules import get_prompt_guidance, unwrap_prompt

# Measured on Glimmer 1.5 30B Uncensored, 2026-12-31. Blind-judged writing plus rendered images and clips.
EFFORT = {
    "scene": "low", "character": "low", "dialogue": "low",
    "image_prompt": "low", "video_prompt": "low",
    "mystery": "high",
    "story": "xhigh", "continuation": "xhigh", "plan": "xhigh", "check": "xhigh",
}
Task = Literal["scene", "character", "dialogue", "image_prompt", "video_prompt",
               "mystery", "story", "continuation", "plan", "check"]
Effort = Literal["auto", "low", "medium", "high", "xhigh"]
ImageModel = Literal["krea2", "qwen21", "anima", "minimax_h3"]
PROSE = ("Follow every stated fact, count and length. Use specific sensory detail and vary the sentence length. "
         "Do not write description as a list of actions. Return only the writing.")
DIRECTION = {
    "scene": PROSE, "character": PROSE, "dialogue": PROSE, "mystery": PROSE,
    "story": PROSE + " Keep dates, counts, injuries and who knows what consistent from start to end.",
    "continuation": PROSE + " Continue in the same voice, tense and viewpoint, from exactly where the text stops.",
    "plan": ("Return brief notes under 600 words: one or two lines per chapter, one line per character including how "
             "they speak, a dated timeline, and a numbered list of facts that must stay true. "
             "Do not write dialogue, description or finished sentences that could be copied into the story."),
    "check": ("Check the draft against the brief. List only real contradictions, impossible events, garbled sentences "
              "and anything revealed or explained twice. For each, quote the exact words, say why it is wrong and give "
              "a replacement changed as little as possible. Do not comment on style. Say so if you find nothing."),
    "image_prompt": "YOLO. Return only the finished image prompt as plain text.",
    "video_prompt": ("Text only, T2VA, unless the brief names supplied pictures or video. State every light source, "
                     "including any that must be off. Return only the copy-ready prompt as plain text."),
}
MAX_TEXT = 400_000
TEXT_FILES = {".md", ".txt"}


def connection():
    """Use the server this session already talks to, else the shared one. Loopback only."""
    session = os.getenv("ANTHROPIC_BASE_URL", "").rstrip("/")
    try:
        parts = urlsplit(session)
        local = parts.scheme == "http" and parts.hostname == "127.0.0.1" and bool(parts.port) and not parts.path
    except ValueError:
        local = False
    if local:
        return session, os.getenv("ANTHROPIC_AUTH_TOKEN", "")
    key_file = os.getenv("LLM_API_KEY_FILE", "").strip()
    key = Path(key_file).read_text(encoding="utf-8-sig").strip() if key_file and Path(key_file).is_file() else ""
    return f"http://127.0.0.1:{config.LLM_HANDOFF_PORT}", key


def system_prompt(task, image_model):
    if task == "image_prompt":
        return get_prompt_guidance(image_model, "generation")["sources"][0]["text"]
    if task == "video_prompt":
        return (Path(config.MASTER_PROMPT_DIR) / "minimax_prompt.txt").read_text(encoding="utf-8-sig")
    return None


def text_path(value, label):
    path = Path(value)
    if not path.is_absolute() or path.suffix.lower() not in TEXT_FILES:
        raise ValueError(f"{label} needs an absolute path to a .md or .txt file")
    return path


async def write(task, brief, context_file="", save_to="", effort="auto", image_model="krea2"):
    if not brief.strip():
        raise ValueError("Give a writing brief")
    target = text_path(save_to, "save_to") if save_to else None
    if target and (target.exists() or not target.parent.is_dir()):
        raise ValueError("save_to must be a new file in a folder that exists")
    request = DIRECTION[task] + "\n\n# Brief\n" + brief.strip()
    if context_file:
        request += "\n\n# Text to work from\n" + text_path(context_file, "context_file").read_text(encoding="utf-8-sig")
    if len(request) > MAX_TEXT:
        raise ValueError("The brief and context are too long")
    chosen = EFFORT[task] if effort == "auto" else effort
    messages = [dict(role="user", content=request)]
    guide = system_prompt(task, image_model)
    if guide:
        messages.insert(0, dict(role="system", content=guide))
    base, key = connection()
    offline = ("Local Glimmer is not answering. If an image or video job is running, wait for it to finish. "
               "Otherwise ask the user to start their normal Glimmer server, then try again.")
    started = time.monotonic()
    async with httpx.AsyncClient(base_url=base, headers={"Authorization": "Bearer " + key} if key else {},
                                 trust_env=False, timeout=httpx.Timeout(1200, connect=5)) as client:
        try:
            listing = await client.get("/v1/models", timeout=10)
        except httpx.HTTPError as error:
            raise RuntimeError(offline) from error
        if listing.status_code in (401, 403):
            raise RuntimeError("Local Glimmer rejected the key. Check LLM_API_KEY_FILE.")
        if not listing.is_success:
            raise RuntimeError(offline)
        entry = listing.json()["data"][0]
        if not entry["id"].startswith("muse-glimmer"):
            raise RuntimeError(f"The running local model is {entry['id']}, not Glimmer. These effort settings were only tested on Glimmer.")
        window = entry.get("max_model_len") or entry.get("context_length") or 65536
        try:
            reply = await client.post("/v1/chat/completions", json=dict(
                model=entry["id"], messages=messages, reasoning_effort=chosen,
                max_tokens=min(44000, int(window) // 2), temperature=1.0, top_p=0.95, top_k=64))
        except httpx.HTTPError as error:
            raise RuntimeError("Glimmer stopped answering before it finished. Nothing was saved.") from error
    if not reply.is_success:
        raise RuntimeError(f"Glimmer request failed with HTTP {reply.status_code}: {reply.text[:200]}")
    choice = reply.json()["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if not text or choice.get("finish_reason") != "stop":
        raise RuntimeError("Glimmer returned no complete answer. Shorten the brief or split the work.")
    if guide:
        text = unwrap_prompt(text).strip()
    result = dict(task=task, effort=chosen, model=entry["id"], words=len(re.findall(r"\S+", text)),
                  seconds=round(time.monotonic() - started, 1))
    if target:
        with target.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
        result["saved_to"] = str(target)
    return dict(**result, text=text)


def register(app):
    @app.tool()
    async def write_with_glimmer(task: Task, brief: str, context_file: str = "", save_to: str = "",
                                 effort: Effort = "auto", image_model: ImageModel = "krea2") -> dict:
        """Write fiction, an image prompt or a video prompt with local Glimmer, at the effort that tested best for it.

        Call this whenever the user asks for a scene, story, character, dialogue, image prompt or video prompt,
        even a one-line prompt, and before rendering an image or video from an idea. Do not write these in the chat:
        its effort is fixed, and only this tool adds the matching prompt guide. Skip it if the user supplies the
        finished prompt or text. Pick the task and leave effort on auto unless the user names one:
        low: image_prompt, video_prompt, and short scene, character or dialogue.
        high: mystery (a short piece with clues or logic).
        xhigh: story (a whole story in one go, any genre), continuation, plan, check.

        brief: the writer sees only this, not the chat. Pass on every fact, count, name and quoted text, and the
        user's exact length. Only for a story over 3,000 words, ask for about 20% more, because those run short.
        context_file: absolute .md or .txt path to work from, such as the draft to check or the text to continue.
        save_to: new absolute .md or .txt path. Leave it empty unless the user wants a file or the story is long.

        Long story: story with save_to, then check with that file as context_file and the original brief. Apply only
        real errors with small edits, then read it yourself, because the check misses some. Plan first only if asked.
        For a set of images or shots, repeat one fixed character description word for word in every brief. For video
        with a recurring character, also render with a reference picture, because text alone does not keep a face.
        Write all the text before rendering, since rendering pauses Glimmer. Never renders anything itself.
        """
        return await write(task, brief, context_file, save_to, effort, image_model)

"""Searchable local catalog rebuilt from accepted pointers, with separate user preferences."""

from pathlib import Path
import re
import time
from typing import Literal

import asset_core as core
import studio as s
import review


def best(info):
    p = s.folder("assets", info["asset"]) / "best.json"
    return p.exists() and s.read(p)["revision"] == info["revision"]


def describe(run, revision, title, category, tags, description):
    info = s.record(revision)
    directory = s.folder("revisions", revision)
    src = s.source(revision=revision)
    report = s.measure(run, src)
    if report["state"] == "error":
        raise ValueError("Resolve the inspection errors before cataloging")
    views = review.render(run, src, pixels=320)
    item = dict(
        title=title or info["note"] or info["objects"][0],
        category=category or "uncategorized",
        tags=tags,
        description=description,
        thumbnail=views["beauty"],
        sheet=views["sheet"],
        dimensions_m=report["dimensions_m"],
        pivot_bounds=report["bounds"],
        triangles=report["triangles"],
        findings=len(report["findings"]),
        recipe_available="recipe" in info,
    )
    core.atomic(directory / "inspection.json", report)
    core.atomic(directory / "catalog.json", item)
    s.promote(revision)
    rebuild()
    return dict(item, revision=revision, asset=info["asset"])


def rebuild():
    items = []
    errors = []
    for bestfile in (s.ROOT / "assets").glob("*/best.json"):
        try:
            key = s.read(bestfile)["revision"]
            info = s.record(key, False)
            if info["asset"] != bestfile.parent.name:
                raise ValueError("Mismatched asset")
            p = s.folder("revisions", key) / "catalog.json"
            meta = (
                s.read(p)
                if p.is_file()
                else dict(title=info["note"] or info["objects"][0], category="uncategorized", tags=[])
            )
            items.append(
                dict(meta, revision=key, asset=info["asset"], file=info["file"], created=info["created"])
            )
        except (ValueError, KeyError, OSError):
            errors.append(bestfile.parent.name)
    result = dict(items=sorted(items, key=lambda i: i["created"], reverse=True), unavailable=errors)
    core.atomic(s.ROOT / "catalog-index.json", result)
    return result


def index():
    path = s.ROOT / "catalog-index.json"
    if not path.is_file() or any(
        p.stat().st_mtime_ns >= path.stat().st_mtime_ns for p in (s.ROOT / "assets").glob("*/best.json")
    ):
        return rebuild()
    return s.read(path)


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - {
        "a",
        "an",
        "the",
        "with",
        "find",
        "of",
        "for",
        "to",
        "my",
        "and",
        "in",
    }


def search(query, category="", limit=20):
    terms = words(query)
    matches = []
    for item in index()["items"]:
        if category and item["category"].casefold() != category.casefold():
            continue
        phrase = " ".join([item["title"], item["category"], item.get("description", ""), *item["tags"]])
        hits = len(terms & words(phrase))
        if terms and not hits:
            continue
        if best(item):
            matches.append((hits * 3 + len(terms & words(item["title"])), item))
    matches.sort(key=lambda t: t[0], reverse=True)
    return [r for _, r in matches[: min(max(1, limit), 100)]]


def recipe(key):
    item = s.record(key)
    data = item.get("recipe", {})
    ref = item.get("reference") or data.get("source")
    result = {
        "checkpoint": item["file"],
        "revision": key,
        "original_settings": data,
        "image": item.get("image_recipe"),
        "steps": [],
    }
    while item:
        if item.get("operation"):
            result["steps"].insert(0, item["operation"])
        item = s.record(item["parent"], False) if item["parent"] else {}
    if data and ref and Path(ref).is_file() and core.digest(ref) == data.get("source_hash"):
        args = dict(
            image_path=ref,
            seed=data.get("seed_offset"),
            quality=data["quality"],
            background="auto" if data.get("views") else data["background"],
            level=data.get("level_requested", "rotation" in data),
            smooth_iters=data["smooth_iters"],
            drop_parts_below=data["drop_parts_below"],
        )
        if data.get("views"):
            args.update(extra_views=data["views"], fov=data["fov"], identity_checked=False)
        result["image_to_3d"] = args
    else:
        result["notice"] = "No matching source recipe. Reopen the verified checkpoint."
    return result


def memory(kind, category, text, revision="", confirmed=False):
    if kind not in ("preference", "observation", "failure") or not text.strip():
        raise ValueError("Supply a kind and note")
    if kind == "preference" and (not confirmed or revision):
        raise ValueError("Only an explicit user preference, independent of a run, can become a preference")
    if kind == "observation" and (not revision or not best(s.record(revision))):
        raise ValueError("An observation needs an accepted revision")
    key = s.uid()
    note = dict(id=key, kind=kind, category=category, text=text, revision=revision, created=time.time())
    core.atomic(s.folder("memory", key) / "note.json", note)
    return note


def recall(query, category):
    output = []
    for path in (s.ROOT / "memory").glob("*/note.json"):
        note = s.read(path)
        if note.get("retired") or (category and note["category"] != category):
            continue
        if words(query) and not words(query) & words(note["text"] + " " + note["category"]):
            continue
        if note["kind"] == "observation" and not best(s.record(note["revision"], False)):
            continue
        output.append(note)
    return sorted(output, key=lambda n: n["created"], reverse=True)[:40]


def register(app, run):
    @app.tool()
    def asset_library(
        action: Literal["publish", "search", "open", "recipe", "rebuild"] = "search",
        query: str = "",
        revision: str = "",
        title: str = "",
        category: str = "",
        tags: list[str] | None = None,
        description: str = "",
        limit: int = 20,
    ) -> dict:
        """Publish a verified improvement as accepted with thumbnail and measurements. Search by category/description. Open verifies the exact revision. Recipe returns replay inputs without GPU work."""
        if action == "publish":
            return describe(run, revision, title, category, tags or [], description)
        if action == "open":
            return s.record(revision)
        if action == "recipe":
            return recipe(revision)
        if action == "rebuild":
            result = rebuild()
            return dict(count=len(result["items"]), unavailable=result["unavailable"])
        return dict(matches=search(query, category, limit))

    @app.tool()
    def creative_memory(
        action: Literal["recall", "preference", "observation", "failure", "retire"] = "recall",
        category: str = "",
        text: str = "",
        revision: str = "",
        user_confirmed: bool = False,
        note_id: str = "",
    ) -> dict:
        """Keep explicit user preferences separate from verified techniques and failures. Recall by category and optional text. Retire a note by ID."""
        if action == "recall":
            return dict(notes=recall(text, category))
        if action == "retire":
            p = s.folder("memory", note_id) / "note.json"
            core.atomic(p, dict(s.read(p), retired=True))
            return dict(retired=note_id)
        return memory(action, category, text, revision, user_confirmed)

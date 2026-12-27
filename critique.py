"""Local review workflow. Only the user's separate advisor MCP can contact Anthropic."""

import hashlib
import os
import time
from typing import Literal
import asset_core as core
import studio as s
import review


def route(quality, failures, available, local_only, difficulty):
    if local_only or not available:
        return {"destination": "local", "reason": "private or unavailable"}
    if quality == "routine" and len(set(failures)) < 2:
        return {"destination": "local", "reason": "routine task"}
    effort = {"quick": "low", "ordinary": "medium", "visual": "high", "complex": "xhigh"}[difficulty]
    if quality == "final" and effort in ("low", "medium"):
        effort = "high"
    return dict(destination="ask_opus", effort=effort)


def prepare(run, revision, review_id, quality, failures, available, local_only, difficulty, findings):
    plan = route(quality, failures, available, local_only, difficulty)
    if plan["destination"] == "local" and not review_id:
        return plan
    r = s.read(s.folder("reviews", review_id) / "review.json")
    saved = s.record(revision)
    if r["source_hash"] != saved["sha256"] or r["source"]["target"] != revision:
        raise ValueError("Review a matching revision first")
    src = s.source(revision=revision)
    baseline = s.measure(run, src)
    directory = s.folder("reviews", review_id)
    core.atomic(directory / "baseline.json", baseline)
    plan.update(review=review_id, revision=revision, local_findings=findings, created=time.time())
    state = directory / "loop.json"
    if state.exists():
        return dict(
            destination="local", reason="Review already prepared. Continue from the existing assessment."
        )
    if plan["destination"] == "ask_opus":
        question = (
            "Rank visual defects. Give view, location, confidence, minimal fix and verification for each. "
            "Preserve intentional openings and accessories. State what cannot be judged."
        )
        images = [r[k] for k in ("reference", "sheet", "comparison") if k in r]
        context = (
            f"Ordered attachments: {[k for k in ('reference', 'sheet', 'comparison') if k in r]}. "
            f"{baseline['summary']}. Findings: {findings[:1200]}. Failed attempts: {failures[:4]}. "
            f"Measurements: {[f['evidence'] for f in baseline['findings'][:12]]}"
        )
        plan["request"] = dict(question=question, context=context, image_paths=images, effort=plan["effort"])
    with state.open("x", encoding="utf-8") as file:
        import json

        json.dump(plan, file)
    return plan


def correct(run, review_id, kind, finding):
    if os.getenv("STUDIO_EDITS", "1") == "0":
        raise ValueError("Studio edits disabled")
    if not finding.strip():
        raise ValueError("Give the finding to correct")
    d = s.folder("reviews", review_id)
    state = s.read(d / "loop.json")
    before = s.read(d / "baseline.json")
    r = s.read(d / "review.json")
    parent = state["revision"]
    key = hashlib.sha256(" ".join(finding.casefold().split()).encode()).hexdigest()
    with (d / (key + ".attempt")).open("x") as flag:
        flag.write(kind)
    old = s.record(parent)
    new = s.save_revision(run, old["file"], parent=parent, note=finding, operation=dict(kind=kind))
    src = s.source(revision=new["revision"])
    after = s.measure(run, src)
    images = review.render(run, src, s.source(revision=parent), style=r["style"], pixels=r["pixels"])

    def protected(report):
        return [
            (m["geometry"]["triangles"], m["geometry"]["components"], m["uv"].get("layers"), m["materials"])
            for m in report["meshes"]
        ]

    def problems(report):
        return sum(m["geometry"]["inconsistent_edges"] for m in report["meshes"])

    improved = (
        problems(after) < problems(before)
        if kind == "normals"
        else abs(after["ground_m"]) < abs(before["ground_m"])
    )
    if kind == "center":

        def drift(rep):
            return sum(abs(a + b) for a, b in zip(*rep["bounds"]))

        improved = improved or drift(after) < drift(before)
    metrics = dict(
        revision=new["revision"],
        review=images["review"],
        comparison=images["comparison"],
        improved=improved,
        protected_equal=protected(before) == protected(after),
        crop_warning=images["possible_crop"],
        status=after["state"],
        instruction="Inspect comparison. Keep prior best unless improvement and protected details are verified.",
    )
    core.atomic(d / (key + ".comparison.json"), metrics)
    core.atomic(s.folder("reviews", images["review"]) / "inspection.json", after)
    return review.content(metrics, images["comparison"])


def register(app, run):
    @app.tool()
    def review_loop(
        action: Literal["prepare", "log", "ground", "center", "normals"],
        revision: str = "",
        review_id: str = "",
        quality: Literal["routine", "final", "requested"] = "routine",
        failures: list[str] | None = None,
        available: bool = True,
        local_only: bool = False,
        difficulty: Literal["quick", "ordinary", "visual", "complex"] = "visual",
        findings: str = "",
        outcome: Literal["local", "received", "declined", "unavailable", "failed"] = "local",
        useful: int = 0,
        incorrect: int = 0,
        accepted_fixes: int = 0,
    ):
        """Prepare a local or single ask_opus request for an existing review. Log outcome. Only on authorized edits, ground/center/normals make and compare a child once per finding. No network calls or automatic promotion."""
        if action == "prepare":
            return prepare(
                run, revision, review_id, quality, failures or [], available, local_only, difficulty, findings
            )
        if action == "log":
            d = s.folder("reviews", review_id)
            state = s.read(d / "loop.json")
            metrics = dict(
                outcome=outcome,
                useful=useful,
                incorrect=incorrect,
                accepted_fixes=accepted_fixes,
                elapsed_s=round(time.time() - state["created"], 1),
                next_step="continue locally",
            )
            core.atomic(d / "outcome.json", metrics)
            return metrics
        return correct(run, review_id, action, findings)

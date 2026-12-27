"""Local video measurements, review stills and optional second opinions."""

import asyncio, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import asset_core as core
import studio as s
import review


def read_clip(path="", key=""):
    import video_h3 as video

    if bool(path) == bool(key):
        raise ValueError("Give one video key or absolute path")
    if path:
        return core.local(path, video.VIDEO)
    folder = video.spec(key)
    record = s.read(folder / "job.json")
    file = folder / "clip.mp4"
    if record.get("status") != "complete" or core.digest(file) != record["sha256"]:
        raise ValueError("Video missing or changed")
    return file


def grid(panels, path):
    cols = 3 if len(panels) >= 6 else 2
    w, h = 384, 226
    gap = 8
    head = 64
    rows = math.ceil(len(panels) / cols)
    out = Image.new("RGB", (cols * (w + gap) + gap, head + rows * (h + gap + 31) + gap), "#11171c")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(18)
    draw.text((14, 18), "GLIMMER    /    Motion review", fill="#f9c883", font=ImageFont.load_default(23))
    for i, (file, label) in enumerate(panels):
        x = gap + i % cols * (w + gap)
        y = head + i // cols * (h + gap + 31)
        with Image.open(file) as im:
            shot = ImageOps.contain(im.convert("RGB"), (w, h), Image.Resampling.LANCZOS)
        draw.rectangle((x, y, x + w, y + h + 31), fill="#222d34")
        out.paste(shot, (x + (w - shot.width) // 2, y + (h - shot.height) // 2))
        draw.text((x + 10, y + h + 4), label, fill="#f4f3ec", font=font)
    out.save(path, quality=92, subsampling=0)
    return str(path)


def describe(path, folder, reference="", count=9):
    import cv2

    if not 4 <= count <= 24:
        raise ValueError("Select 4 to 24 frames")
    folder.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(path))
    panels = []
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or fps <= 0 or total < 2 or total > 20000:
        capture.release()
        raise ValueError("Select a readable clip with 2 to 20000 frames")
    order = set(np.linspace(0, total - 1, count, dtype=int))
    detector = cv2.ORB_create(nfeatures=550)

    def features(bgr):
        thumb = cv2.resize(bgr, (384, 216), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [20, 10], [0, 180, 0, 256])
        return cv2.normalize(hist, None), detector.detectAndCompute(
            cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY), None
        )[1]

    anchor = None
    if reference:
        src = core.local(reference, s.IMAGES)
        panels.append((src, "Reference"))
        with Image.open(src) as im:
            anchor = features(np.ascontiguousarray(np.array(im.convert("RGB"))[:, :, ::-1]))
    last = None
    frames = []
    scores = []
    deltas = []
    run = longest = 0
    peak = []
    flow = []
    try:
        i = 0
        while True:
            ok, img = capture.read()
            if not ok:
                break
            small = cv2.resize(img, (192, 108), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if last is not None:
                diff = float(cv2.absdiff(last, gray).mean())
                deltas.append(diff)
                if diff > 26:
                    peak.append(round(i / fps, 3))
                run = run + 1 if diff < 0.35 else 0
                longest = max(run, longest)
                if i % max(1, total // 160) == 0:
                    vec = cv2.calcOpticalFlowFarneback(last, gray, None, 0.5, 3, 13, 2, 5, 1.2, 0)
                    flow.append(float(np.percentile(np.linalg.norm(vec, axis=2), 95)))
            last = gray
            if i in order:
                where = folder / f"frame-{i:05d}.png"
                Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(where)
                panels.append((where, f"{i / fps:.2f} s    /    {i:04d}"))
                frames.append(str(where))
                match = features(img)
                if anchor is None:
                    anchor = match
                pairs = []
                if anchor[1] is not None and match[1] is not None:
                    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(anchor[1], match[1])
                scores.append(
                    dict(
                        time=round(i / fps, 3),
                        palette=round(1 - cv2.compareHist(anchor[0], match[0], cv2.HISTCMP_BHATTACHARYYA), 3),
                        feature_matches=sum(p.distance < 48 for p in pairs),
                    )
                )
            i += 1
    finally:
        capture.release()
    if i != total or not deltas:
        raise ValueError("Incomplete decode. Check original file.")
    warnings = []
    if np.mean(deltas) < 2.0 or (flow and np.median(flow) < 0.50):
        warnings.append("Low overall movement. Check the requested action.")
    if longest / fps > 0.42:
        warnings.append("Check for a frozen interval or deliberate hold.")
    if peak:
        warnings.append("Inspect sudden changes, flashes or intentional cuts.")
    if min(t["palette"] for t in scores) < 0.5 or any(t["feature_matches"] < 10 for t in scores):
        warnings.append("Appearance or framing changed. Compare subject landmarks.")
    report = dict(
        sheet=grid(panels, folder / "motion.jpg"),
        keyframes=frames,
        sha256=core.digest(path),
        frames=i,
        fps=fps,
        seconds=round(i / fps, 4),
        mean_change=round(float(np.mean(deltas)), 3),
        motion_p95_median_px=round(float(np.median(flow)), 3) if flow else None,
        longest_still_seconds=round(longest / fps, 3),
        abrupt_at=peak[:30],
        matching="reference" if reference else "first frame",
        appearance=scores,
        warnings=warnings,
        scope="192x108 luminance and optical flow. Color and ORB matches are cues. Check identity and action visually.",
    )
    core.atomic(folder / "review.json", report)
    return report


def register(app, engine):
    @app.tool()
    async def review_video(
        key: str = "",
        path: str = "",
        reference: str = "",
        count: int = 9,
        ask_gemma: bool = False,
        brief: str = "",
    ):
        """Inspect a local clip or generated video key. Returns timestamped frames, motion, possible freezes, appearance changes and a sheet. Optional local Gemma 4 critique borrows GPU separately. Verify suggested issues by frame."""
        f = read_clip(path, key)
        dest = s.folder("video_reviews", s.uid())
        result = await asyncio.to_thread(describe, f, dest, reference, count)
        if ask_gemma:
            import video_gemma

            try:
                result["gemma"] = await video_gemma.review(engine, result, brief)
                core.atomic(dest / "critique.json", result["gemma"])
            except Exception as error:
                result["gemma_error"] = str(error)[:300]
        return review.content(result, result["sheet"])

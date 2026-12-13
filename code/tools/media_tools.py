"""Multimodal VLM media inspection tool for ad images and video creatives."""

from __future__ import annotations

import base64
import io
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
from PIL import Image, ImageDraw

from config import CACHE_DIR, DATASET_DIR, DEFAULT_VLM_MODEL
from llm_client import OpenRouterClient, extract_json_from_text


DEFAULT_CACHE_PATH = CACHE_DIR / "media_vlm_cache.json"


def encode_image_b64(image_path: Path, max_dim: int = 1024) -> str:
    im = Image.open(image_path).convert("RGB")
    im.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_video_contact_sheet_b64(video_path: Path, num_frames: int = 9) -> Tuple[str, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / fps if fps > 0 else 0.0
    if dur <= 0:
        dur = 1.0

    # Sample evenly across duration, ensuring early opening seconds are covered
    times = [dur * i / max(num_frames - 1, 1) for i in range(num_frames)]
    times[-1] = max(0.0, dur - 0.1)

    frames: List[Image.Image] = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((420, 420))
        draw = ImageDraw.Draw(im)
        mins = int(t // 60)
        rem = t - mins * 60
        label = f"{mins:02d}:{rem:04.1f}"
        draw.rectangle([4, 4, 96, 26], fill=(0, 0, 0))
        draw.text((8, 7), label, fill=(255, 255, 0))
        frames.append(im)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")

    cols = 3
    rows = (len(frames) + cols - 1) // cols
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    sheet = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for i, f in enumerate(frames):
        sheet.paste(f, ((i % cols) * w, (i // cols) * h))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii"), round(dur, 2)


class MediaInspector:
    """Inspects local image and video assets using a Vision-Language Model with disk caching."""

    def __init__(
        self,
        client: OpenRouterClient,
        model: str = DEFAULT_VLM_MODEL,
        dataset_dir: Path = DATASET_DIR,
        cache_path: Path = DEFAULT_CACHE_PATH,
    ) -> None:
        self.client = client
        self.model = model
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = Path(cache_path)
        self._cache: Dict[str, Dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _batch_analyze_images(self, rel_paths: List[str]) -> None:
        content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are analyzing marketing ad images for a performance agency.\n"
                    "For EACH image below, return a JSON array of objects, one per image in order, with keys:\n"
                    "- media_path: exact string provided\n"
                    "- media_type: \"image\"\n"
                    "- summary: concise 1-2 sentence description\n"
                    "- verbatim_text: list of ALL visible text strings, headlines, addresses, prices, offers, CTAs, badges\n"
                    "- object_counts_and_visuals: exact counts of products/cups/phones/people and visual details (e.g. flavor, color, UI screen)\n"
                    "- spatial_layout: where key text/addresses/badges sit vertically (top 50%, middle, bottom 24%, corners)\n"
                    "- compliance_and_creative_cues: any location names, addresses, bundled offers/incentives, or crop/edit cues.\n"
                    "Return ONLY valid JSON array.\n\nItems:\n"
                    + "\n".join(f"{i+1}. {p}" for i, p in enumerate(rel_paths))
                ),
            }
        ]
        for p in rel_paths:
            b64 = encode_image_b64(self.dataset_dir / p)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            stage="vlm",
            reasoning={"enabled": True},
            max_tokens=8192,
            note=f"vlm_image_batch_{len(rel_paths)}",
        )
        raw = resp["choices"][0]["message"]["content"]
        try:
            items = extract_json_from_text(raw)
        except Exception:
            if len(rel_paths) > 1:
                mid = len(rel_paths) // 2
                self._batch_analyze_images(rel_paths[:mid])
                self._batch_analyze_images(rel_paths[mid:])
                return
            raise
        if not isinstance(items, list):
            if len(rel_paths) > 1:
                mid = len(rel_paths) // 2
                self._batch_analyze_images(rel_paths[:mid])
                self._batch_analyze_images(rel_paths[mid:])
                return
            raise ValueError(f"Expected JSON list from VLM, got {type(items)}")
        for idx, p in enumerate(rel_paths):
            rec = items[idx] if idx < len(items) else {}
            if isinstance(rec, dict):
                rec["media_path"] = p
                rec["media_type"] = "image"
                self._cache[p] = rec
        self._save_cache()

    def _batch_analyze_videos(self, rel_paths: List[str]) -> None:
        encoded: List[Tuple[str, str, float]] = []
        for p in rel_paths:
            b64, dur = make_video_contact_sheet_b64(self.dataset_dir / p)
            encoded.append((p, b64, dur))

        content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are analyzing video ad contact sheets. Each contact sheet has 9 chronological frames "
                    "with yellow MM:SS.d timestamps burned into the top-left of every frame.\n"
                    "For EACH video contact sheet below, return a JSON array of objects, one per video in order, with keys:\n"
                    "- media_path: exact string provided\n"
                    "- media_type: \"video\"\n"
                    "- duration_sec: number\n"
                    "- summary: concise 1-2 sentence overview\n"
                    "- opening_shot: what happens in the opening (00:00–00:03) and any hook text\n"
                    "- verbatim_on_screen_text: list of ALL visible text overlays, UI labels, offers, prices, CTAs\n"
                    "- timeline: list of {timestamp, visual, on_screen_text} covering key scene transitions, product demos, phone/app UI, and CTAs\n"
                    "- creative_hooks_and_demo_moments: notable timestamps where demos, selectors, or CTAs appear.\n"
                    "Return ONLY valid JSON array.\n\nVideos:\n"
                    + "\n".join(f"{i+1}. {p} (duration {dur}s)" for i, (p, _, dur) in enumerate(encoded))
                ),
            }
        ]
        for _, b64, _ in encoded:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            stage="vlm",
            reasoning={"enabled": True},
            max_tokens=8192,
            note=f"vlm_video_batch_{len(rel_paths)}",
        )
        raw = resp["choices"][0]["message"]["content"]
        try:
            items = extract_json_from_text(raw)
        except Exception:
            if len(rel_paths) > 1:
                mid = len(rel_paths) // 2
                self._batch_analyze_videos(rel_paths[:mid])
                self._batch_analyze_videos(rel_paths[mid:])
                return
            raise
        if isinstance(items, dict):
            if "items" in items and isinstance(items["items"], list):
                items = items["items"]
            else:
                items = [items]
        if not isinstance(items, list):
            if len(rel_paths) > 1:
                mid = len(rel_paths) // 2
                self._batch_analyze_videos(rel_paths[:mid])
                self._batch_analyze_videos(rel_paths[mid:])
                return
            raise ValueError(f"Expected JSON list from VLM, got {type(items)}")
        for idx, (p, _, dur) in enumerate(encoded):
            rec = items[idx] if idx < len(items) else {}
            if isinstance(rec, dict):
                rec["media_path"] = p
                rec["media_type"] = "video"
                rec.setdefault("duration_sec", dur)
                self._cache[p] = rec
        self._save_cache()

    def ensure_all_catalog_media_indexed(self, image_batch_size: int = 7, video_batch_size: int = 4) -> Dict[str, Any]:
        """Inspect any uncached media files referenced in dataset/ads.sqlite using the VLM."""
        con = sqlite3.connect(f"file:{self.dataset_dir / 'ads.sqlite'}?mode=ro", uri=True)
        rows = con.execute("SELECT DISTINCT media_path FROM ads WHERE media_path != ''").fetchall()
        con.close()

        all_paths: List[str] = []
        for (mp,) in rows:
            for part in mp.splitlines():
                part = part.strip()
                if part and (self.dataset_dir / part).exists():
                    all_paths.append(part)
        all_paths = sorted(set(all_paths))

        uncached_imgs = [p for p in all_paths if p not in self._cache and not p.lower().endswith(".mp4")]
        uncached_vids = [p for p in all_paths if p not in self._cache and p.lower().endswith(".mp4")]

        for i in range(0, len(uncached_imgs), image_batch_size):
            self._batch_analyze_images(uncached_imgs[i : i + image_batch_size])
        for i in range(0, len(uncached_vids), video_batch_size):
            self._batch_analyze_videos(uncached_vids[i : i + video_batch_size])

        return {
            "total_media_files": len(all_paths),
            "newly_indexed_images": len(uncached_imgs),
            "newly_indexed_videos": len(uncached_vids),
            "cached_total": len(self._cache),
        }

    def inspect_ad_media(self, ad_id: str, focus: Optional[str] = None) -> Dict[str, Any]:
        """Return creative copy, CTA, and VLM visual inspection for an ad_id."""
        con = sqlite3.connect(f"file:{self.dataset_dir / 'ads.sqlite'}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        con.close()
        if not row:
            return {"ad_id": ad_id, "found": False}

        ad = dict(row)
        media_files = [x.strip() for x in (ad.get("media_path") or "").splitlines() if x.strip()]
        can_call_vlm = self.client is not None and not getattr(self.client, "base_url", "").startswith("http://127.0.0.1") and not getattr(self.client, "base_url", "").startswith("http://localhost")
        # Index any missing file on demand only when a VLM client is available
        if can_call_vlm:
            missing_imgs = [p for p in media_files if p not in self._cache and not p.lower().endswith(".mp4") and (self.dataset_dir / p).exists()]
            missing_vids = [p for p in media_files if p not in self._cache and p.lower().endswith(".mp4") and (self.dataset_dir / p).exists()]
            try:
                if missing_imgs:
                    self._batch_analyze_images(missing_imgs)
                if missing_vids:
                    self._batch_analyze_videos(missing_vids)
            except Exception:
                pass

        analyses = []
        for p in media_files:
            if p in self._cache:
                analyses.append(self._cache[p])
            elif (self.dataset_dir / p).exists() and p.lower().endswith(".mp4"):
                try:
                    cap = cv2.VideoCapture(str(self.dataset_dir / p))
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    dur = round(total / fps, 2) if fps > 0 else None
                    cap.release()
                except Exception:
                    dur = None
                analyses.append({"media_path": p, "media_type": "video", "duration_sec": dur, "note": "Local video metadata (rely on video_segment_metrics and ad_copy)"})

        focused_answer = None
        if focus and media_files:
            # Optional live VLM focus query if requested explicitly
            content: List[Dict[str, Any]] = [
                {"type": "text", "text": f"Inspect this ad creative ({ad_id}) to answer: {focus}\nBe concise and cite exact text, timestamps, or spatial positions."}
            ]
            for p in media_files[:4]:
                full = self.dataset_dir / p
                if not full.exists():
                    continue
                if p.lower().endswith(".mp4"):
                    b64, _ = make_video_contact_sheet_b64(full)
                else:
                    b64 = encode_image_b64(full)
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            if len(content) > 1:
                resp = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": content}],
                    stage="vlm",
                    reasoning={"enabled": True},
                    max_tokens=1500,
                    note=f"vlm_focus_{ad_id}",
                )
                focused_answer = resp["choices"][0]["message"]["content"]

        return {
            "ad_id": ad_id,
            "found": True,
            "ad_source": ad["ad_source"],
            "brand": ad["brand"],
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_files": media_files,
            "media_analyses": analyses,
            "focused_vlm_answer": focused_answer,
        }

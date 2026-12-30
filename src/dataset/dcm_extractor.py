"""
Comic Book Archive (.cbz) Downloader, Unpacker & Panel/Bubble Cropper.

Supports extracting story page subsets defined in data/pilot/pilot_manifest.json
from full-issue .cbz archives stored in data/raw/, and slicing normalized
panel/bubble bounding boxes into data/crops/.
"""

import argparse
import json
import os
import re
import zipfile
from typing import Any, Dict, List, Optional
from PIL import Image


DEFAULT_MANIFEST = os.path.join("data", "pilot", "pilot_manifest.json")
DEFAULT_RAW_DIR = os.path.join("data", "raw")
DEFAULT_PILOT_DIR = os.path.join("data", "pilot")
DEFAULT_CROPS_DIR = os.path.join("data", "crops")


def load_manifest(manifest_path: str = DEFAULT_MANIFEST) -> Dict[str, Any]:
    """Loads the pilot dataset manifest JSON."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def download_gdrive_file(file_id: str, dest_path: str) -> None:
    """Downloads a shared Google Drive file, handling large-file confirmation."""
    import requests

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0"}
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    with session.get(url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        if "text/html" in resp.headers.get("Content-Type", ""):
            m_action = re.search(r'action="([^"]+)"', resp.text)
            m_uuid = re.search(r'name="uuid" value="([^"]+)"', resp.text)
            if not (m_action and m_uuid):
                raise RuntimeError(f"Unexpected Google Drive HTML response for file {file_id}")
            dl_url = f"{m_action.group(1)}?id={file_id}&export=download&confirm=t&uuid={m_uuid.group(1)}"
            with session.get(dl_url, headers=headers, stream=True, timeout=120) as resp2:
                resp2.raise_for_status()
                _write_stream(resp2, dest_path)
        else:
            _write_stream(resp, dest_path)


def _write_stream(response: Any, dest_path: str) -> None:
    """Streams an HTTP response body to disk."""
    part_path = dest_path + ".part"  # an interrupted download must not look complete
    with open(part_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
    os.replace(part_path, dest_path)


def extract_story_pages(
    story: Dict[str, Any],
    raw_dir: str = DEFAULT_RAW_DIR,
    pilot_dir: str = DEFAULT_PILOT_DIR,
    download_missing: bool = False,
) -> List[str]:
    """
    Extracts the target scan range for a single story from its .cbz archive.

    Returns:
        List of extracted page file paths.
    """
    cbz_path = os.path.join(raw_dir, story["raw_cbz_filename"])
    if not os.path.exists(cbz_path):
        if download_missing and story.get("gdrive_file_id"):
            print(f"[Download] Fetching {story['raw_cbz_filename']} from Google Drive...")
            download_gdrive_file(story["gdrive_file_id"], cbz_path)
        else:
            raise FileNotFoundError(
                f"Archive not found: {cbz_path}. Place .cbz files in {raw_dir} or pass --download."
            )

    out_dir = os.path.join(pilot_dir, story["story_id"], "pages")
    os.makedirs(out_dir, exist_ok=True)

    scan_cfg = story["scan_range"]
    pattern = scan_cfg.get("pattern", "scan{num:02d}.jpg")
    extracted_paths: List[str] = []

    with zipfile.ZipFile(cbz_path, "r") as zf:
        entries = {os.path.basename(name): name for name in zf.namelist() if not name.endswith("/")}
        for num in range(scan_cfg["start"], scan_cfg["end"] + 1):
            scan_name = pattern.format(num=num)
            if scan_name not in entries:
                raise KeyError(f"Expected scan '{scan_name}' not found inside {cbz_path}")
            dest_path = os.path.join(out_dir, scan_name)
            with open(dest_path, "wb") as out_f:
                out_f.write(zf.read(entries[scan_name]))
            extracted_paths.append(dest_path)

    return extracted_paths


def crop_normalized_bbox(
    image_path: str,
    bbox: List[float],
    output_path: str,
) -> Optional[str]:
    """
    Crops a normalized [ymin, xmin, ymax, xmax] region from an image and saves it.
    Returns output_path if bbox is valid and non-empty, else None.
    """
    if len(bbox) != 4:
        return None
    ymin, xmin, ymax, xmax = bbox
    if ymax <= ymin or xmax <= xmin:
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with Image.open(image_path) as img:
        w, h = img.size
        left = max(0, int(round(xmin * w)))
        top = max(0, int(round(ymin * h)))
        right = min(w, int(round(xmax * w)))
        bottom = min(h, int(round(ymax * h)))
        if right <= left or bottom <= top:
            return None
        img.crop((left, top, right, bottom)).save(output_path)
    return output_path


def crop_from_annotations(annotations_path: str, crops_dir: str = DEFAULT_CROPS_DIR) -> int:
    """Slices panel and bubble crops for all units with valid bounding boxes."""
    with open(annotations_path, "r", encoding="utf-8") as f:
        units = json.load(f)

    written = 0
    for unit in units:
        src_path = unit.get("panel_image_path")
        if not src_path or not os.path.exists(src_path):
            continue
        uid = unit["unit_id"]
        panel_bbox = unit.get("panel_bbox", [])
        if panel_bbox and panel_bbox != [0.0, 0.0, 1.0, 1.0]:
            out = os.path.join(crops_dir, "panels", f"{uid}_panel.jpg")
            if crop_normalized_bbox(src_path, panel_bbox, out):
                written += 1
        bubble_bbox = unit.get("bubble_bbox", [])
        if bubble_bbox:
            out = os.path.join(crops_dir, "bubbles", f"{uid}_bubble.jpg")
            if crop_normalized_bbox(src_path, bubble_bbox, out):
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pilot comic stories from .cbz archives.")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST, help="Path to pilot manifest JSON.")
    parser.add_argument("--raw_dir", type=str, default=DEFAULT_RAW_DIR, help="Directory containing .cbz archives.")
    parser.add_argument("--pilot_dir", type=str, default=DEFAULT_PILOT_DIR, help="Output directory for pilot pages.")
    parser.add_argument("--story", type=str, default=None, help="Optional story_id filter.")
    parser.add_argument("--download", action="store_true", help="Download missing .cbz files from Google Drive.")
    parser.add_argument("--crop_annotations", type=str, default=None, help="Optional annotations JSON to crop.")
    parser.add_argument("--crops_dir", type=str, default=DEFAULT_CROPS_DIR, help="Output directory for crops.")
    args = parser.parse_args()

    if args.crop_annotations:
        count = crop_from_annotations(args.crop_annotations, args.crops_dir)
        print(f"[SUCCESS] Saved {count} crop(s) into {args.crops_dir}")
        return

    manifest = load_manifest(args.manifest)
    stories = manifest.get("stories", [])
    if args.story:
        stories = [s for s in stories if s["story_id"] == args.story]
        if not stories:
            raise ValueError(f"Story '{args.story}' not found in {args.manifest}")

    for story in stories:
        pages = extract_story_pages(
            story,
            raw_dir=args.raw_dir,
            pilot_dir=args.pilot_dir,
            download_missing=args.download,
        )
        print(f"[SUCCESS] {story['title']}: extracted {len(pages)} page(s) to {args.pilot_dir}/{story['story_id']}/pages")


if __name__ == "__main__":
    main()

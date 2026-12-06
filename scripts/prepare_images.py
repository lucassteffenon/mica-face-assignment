"""Prepare original photographs for MICA without touching the originals.

Steps (all documented in the README):
  1. apply the EXIF orientation (phones store rotation as metadata),
  2. convert to RGB and drop the remaining metadata (EXIF/GPS),
  3. downscale so the longest side is at most --max_side pixels,
  4. save as JPEG into the MICA input folder.
No cropping or alignment is done here: MICA's RetinaFace detector finds the
face and aligns it with 5 keypoints itself (saved later in demo/arcface/).

Usage:
    python scripts/prepare_images.py --src photos/original --dst photos/prepared
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p.add_argument("--max_side", type=int, default=1600)
    a = p.parse_args()
    dst = Path(a.dst); dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.src).iterdir()):
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".heic"}:
            continue
        im = Image.open(f)
        before = im.size
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((a.max_side, a.max_side), Image.Resampling.LANCZOS)
        out = dst / (f.stem + ".jpg")
        im.save(out, quality=95)
        print(f"{f.name}: {before[0]}x{before[1]} -> {im.size[0]}x{im.size[1]}  saved {out}")


if __name__ == "__main__":
    main()

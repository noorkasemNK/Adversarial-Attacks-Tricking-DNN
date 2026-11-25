#!/usr/bin/env python3
"""
Batch-apply the same halftone pipeline as recreate_figures.main() to all images
under a folder tree. Output PNGs to a results directory with stable unique names.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS))

from recreate_figures import load_image, halftone_screen  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp", ".tif", ".tiff"}


def safe_stem(rel: Path) -> str:
    s = "_".join(rel.parts)
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    return s.strip("_") or "output"


def main() -> None:
    input_root = Path("/Users/noorkasem/Desktop/test-images").resolve()
    output_root = input_root / "new_results"
    output_root.mkdir(parents=True, exist_ok=True)

    if not input_root.is_dir():
        print(f"ERROR: Input directory not found: {input_root}")
        sys.exit(1)

    paths: list[Path] = []
    for p in sorted(input_root.rglob("*")):
        if not p.is_file():
            continue
        if "new_results" in p.parts:
            continue
        suf = p.suffix.lower()
        if suf not in IMAGE_SUFFIXES:
            continue
        paths.append(p)

    print(f"Found {len(paths)} image(s) under {input_root}\n")

    ok = 0
    for src in paths:
        rel = src.relative_to(input_root)
        out_name = safe_stem(rel.with_suffix("")) + ".png"
        out_path = output_root / out_name
        print(f"Processing: {rel} -> {out_path.name}")

        img = load_image(str(src))
        if img is None:
            print(f"  SKIP: could not load")
            continue
        if img.mode != "RGB":
            img = img.convert("RGB")
        try:
            result = halftone_screen(img, screen_size=6)
            result.save(out_path)
            print(f"  OK: {out_path}")
            ok += 1
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\nDone. {ok}/{len(paths)} saved under {output_root}")


if __name__ == "__main__":
    main()

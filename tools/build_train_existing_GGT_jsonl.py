#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


PROMPTS: Dict[str, str] = {
    "generalmix": "Restore this image to a clean and clear state. The image may be degraded by noise, blurring, compression artifacts, or combinations of these.",
    "haze": "Remove the haze. Restore this image degraded by haze to a clean and clear state.",
    "low-light": "Restore this image degraded by low light to normal lighting, and make it clean and clear.",
    "oldphoto": "Restore this old photo, make it clean and clear.",
    # Keep the prompt strings exactly as provided by the user.
    "rain": "Remove the rain. Restore this image degraded by haze to a clean and clear state.",
    "snow": "Remove the snow. Restore this image degraded by haze to a clean and clear state.",
}


def iter_jsonl_lines(p: Path) -> Iterable[str]:
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                yield line


def safe_rel_path(root: Path, p: Path) -> str:
    rel = p.resolve().relative_to(root.resolve())
    return rel.as_posix()


def list_pairs_for_category(
    dataset_root: Path,
    category_dir: Path,
    prefix: str,
    prompt: str,
) -> Tuple[str, List[str]]:
    """
    category_dir:
      <train>/<Category>/
        gt/<name>.<ext>
        lq/<name>.<ext>
    """
    gt_dir = category_dir / "gt"
    lq_dir = category_dir / "lq"
    if not gt_dir.is_dir() or not lq_dir.is_dir():
        return (category_dir.name, [])

    # List GT files (single dir, no recursion) and match same-name file in LQ.
    gt_files: List[Path] = []
    with os.scandir(gt_dir) as it:
        for e in it:
            if not e.is_file():
                continue
            p = Path(e.path)
            if p.suffix.lower() in IMAGE_EXTS:
                gt_files.append(p)
    gt_files.sort()

    out_lines: List[str] = []
    for gt_path in gt_files:
        lq_path = lq_dir / gt_path.name
        if not lq_path.is_file():
            continue
        gt_rel = safe_rel_path(dataset_root, gt_path)
        lq_rel = safe_rel_path(dataset_root, lq_path)
        obj = {
            "gt": f"{prefix}/{gt_rel}",
            "lq": f"{prefix}/{lq_rel}",
            "prompt": prompt,
        }
        out_lines.append(json.dumps(obj, ensure_ascii=False))
    return (category_dir.name, out_lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build train_existing_GGT.jsonl by appending GGT train pairs to train_existing.jsonl.")
    ap.add_argument("--existing-jsonl", type=str, required=True, help="Path to train_existing.jsonl")
    ap.add_argument("--ggt-train-dir", type=str, required=True, help="Path to GGT_dataset/train (contains category subfolders).")
    ap.add_argument("--output-jsonl", type=str, required=True, help="Output path (train_existing_GGT.jsonl).")
    ap.add_argument(
        "--prefix",
        type=str,
        default="/GGT_dataset",
        help="Prefix prepended to paths relative to GGT_dataset root (default: /GGT_dataset).",
    )
    ap.add_argument("--workers", type=int, default=8, help="Thread workers for listing categories.")
    args = ap.parse_args()

    existing_jsonl = Path(args.existing_jsonl).expanduser().resolve()
    ggt_train_dir = Path(args.ggt_train_dir).expanduser().resolve()
    out_jsonl = Path(args.output_jsonl).expanduser().resolve()

    if not existing_jsonl.is_file():
        raise FileNotFoundError(f"existing jsonl not found: {existing_jsonl}")
    if not ggt_train_dir.is_dir():
        raise FileNotFoundError(f"ggt train dir not found: {ggt_train_dir}")

    dataset_root = ggt_train_dir.parent  # .../GGT_dataset
    prefix = str(args.prefix).rstrip("/")
    if not prefix:
        prefix = ""

    # Discover categories (immediate subfolders of train dir)
    categories: List[Path] = [p for p in ggt_train_dir.iterdir() if p.is_dir()]
    categories.sort(key=lambda p: p.name.lower())

    # Build GGT lines in parallel per category.
    cat_results: Dict[str, List[str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {}
        for cat_dir in categories:
            key = cat_dir.name.lower()
            prompt = PROMPTS.get(key) or PROMPTS.get(key.replace("_", "-"))
            if not prompt:
                # Skip unknown categories silently.
                continue
            fut = ex.submit(list_pairs_for_category, dataset_root, cat_dir, prefix, prompt)
            futs[fut] = cat_dir.name
        for fut in as_completed(futs):
            cat, lines = fut.result()
            cat_results[cat] = lines

    # Write output: first existing-jsonl (verbatim), then appended GGT lines (stable order).
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as w:
        for line in iter_jsonl_lines(existing_jsonl):
            w.write(line + "\n")
        for cat_dir in categories:
            lines = cat_results.get(cat_dir.name)
            if not lines:
                continue
            for line in lines:
                w.write(line + "\n")

    # Print a short summary for logs.
    total_added = sum(len(v) for v in cat_results.values())
    print(f"Wrote: {out_jsonl}")
    print(f"Appended GGT pairs: {total_added}")
    for k in sorted(cat_results.keys()):
        print(f"  - {k}: {len(cat_results[k])}")


if __name__ == "__main__":
    main()


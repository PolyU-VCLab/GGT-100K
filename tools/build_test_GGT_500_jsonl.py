#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

FOLDER_PROMPT_OVERRIDES: Dict[str, str] = {
    # Use exact prompts as specified by the user for these folders.
    "oldphoto": "Restore this old photo, make it clean and clear.",
    "low-light": "Restore this image degraded by low light to normal lighting, and make it clean and clear.",
}


def normalize_type(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace("_", "-").replace(" ", "-")
    s = re.sub(r"-+", "-", s)
    return s


def iter_jsonl(p: Path) -> Iterable[dict]:
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                obj["_line_no"] = line_no
                yield obj


def build_prompt_map_from_test_all(test_all_jsonl: Path) -> Dict[str, str]:
    """
    Build a mapping: normalized_type -> prompt.
    If multiple prompts exist for a type, the most frequent one wins.
    """
    counts: Dict[str, Dict[str, int]] = {}
    for obj in iter_jsonl(test_all_jsonl):
        t = obj.get("type")
        p = obj.get("prompt")
        if not isinstance(t, str) or not isinstance(p, str) or not p.strip():
            continue
        nt = normalize_type(t)
        counts.setdefault(nt, {})
        counts[nt][p] = counts[nt].get(p, 0) + 1

    out: Dict[str, str] = {}
    for nt, pc in counts.items():
        best = sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        out[nt] = best
    return out


def choose_prompt(folder_name: str, prompt_map: Dict[str, str], default_prompt: str) -> str:
    n0 = normalize_type(folder_name)
    if n0 in FOLDER_PROMPT_OVERRIDES:
        return FOLDER_PROMPT_OVERRIDES[n0]

    # Try exact match
    n = n0
    if n in prompt_map:
        return prompt_map[n]

    # Try matching patterns like RealLQ_haze / OpenReal_snow_nogt -> haze / snow
    tokens = re.split(r"[-_]", folder_name.lower())
    for tok in tokens:
        nt = normalize_type(tok)
        if nt in prompt_map:
            return prompt_map[nt]

    # Try substring heuristic against known keys
    for k in prompt_map.keys():
        if k and k in n:
            return prompt_map[k]
        # common case: test_all types are verbose (e.g., openreal-snow-nogt), while folder is short (snow)
        if k and n and n in k:
            return prompt_map[k]
    return default_prompt


def safe_rel_path(root: Path, p: Path) -> str:
    rel = p.resolve().relative_to(root.resolve())
    return rel.as_posix()


def list_pairs_for_folder(
    dataset_root: Path,
    folder_dir: Path,
    prefix: str,
    prompt: str,
    type_name: str,
) -> Tuple[str, List[str]]:
    gt_dir = folder_dir / "gt"
    lq_dir = folder_dir / "lq"
    if not gt_dir.is_dir() or not lq_dir.is_dir():
        return (folder_dir.name, [])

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
            "type": type_name,
            "gt": f"{prefix}/{gt_rel}",
            "lq": f"{prefix}/{lq_rel}",
            "prompt": prompt,
        }
        out_lines.append(json.dumps(obj, ensure_ascii=False))
    return (folder_dir.name, out_lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build test_GGT_500.jsonl by scanning GGT_dataset/test.")
    ap.add_argument("--test-all-jsonl", type=str, required=True, help="Reference JSONL to build type->prompt mapping (e.g. test_all.jsonl).")
    ap.add_argument("--ggt-test-dir", type=str, required=True, help="Path to GGT_dataset/test (contains category subfolders).")
    ap.add_argument("--output-jsonl", type=str, required=True, help="Output path (test_GGT_500.jsonl).")
    ap.add_argument(
        "--prefix",
        type=str,
        default="/GGT_dataset",
        help="Prefix prepended to paths relative to GGT_dataset root (default: /GGT_dataset).",
    )
    ap.add_argument("--workers", type=int, default=8, help="Thread workers for listing folders.")
    ap.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Cap total number of samples written (default: 500). If <=0, write all.",
    )
    args = ap.parse_args()

    test_all_jsonl = Path(args.test_all_jsonl).expanduser().resolve()
    ggt_test_dir = Path(args.ggt_test_dir).expanduser().resolve()
    out_jsonl = Path(args.output_jsonl).expanduser().resolve()

    if not test_all_jsonl.is_file():
        raise FileNotFoundError(f"test_all jsonl not found: {test_all_jsonl}")
    if not ggt_test_dir.is_dir():
        raise FileNotFoundError(f"ggt test dir not found: {ggt_test_dir}")

    dataset_root = ggt_test_dir.parent  # .../GGT_dataset
    prefix = str(args.prefix).rstrip("/")
    if not prefix:
        prefix = ""

    prompt_map = build_prompt_map_from_test_all(test_all_jsonl)
    default_prompt = (
        "Restore this image to a clean and clear state. The image may be degraded by noise, blurring, compression artifacts, or combinations of these."
    )

    folders: List[Path] = [p for p in ggt_test_dir.iterdir() if p.is_dir()]
    folders.sort(key=lambda p: p.name.lower())

    folder_lines: Dict[str, List[str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = {}
        for folder in folders:
            type_name = folder.name  # use folder name as type
            prompt = choose_prompt(folder.name, prompt_map, default_prompt)
            fut = ex.submit(list_pairs_for_folder, dataset_root, folder, prefix, prompt, type_name)
            futs[fut] = folder.name
        for fut in as_completed(futs):
            folder, lines = fut.result()
            folder_lines[folder] = lines

    # Flatten in stable folder order, stable filename order (already sorted).
    all_lines: List[str] = []
    for folder in folders:
        all_lines.extend(folder_lines.get(folder.name, []))

    if args.limit and int(args.limit) > 0:
        all_lines = all_lines[: int(args.limit)]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as w:
        for line in all_lines:
            w.write(line + "\n")

    by_type: Dict[str, int] = {}
    for line in all_lines:
        obj = json.loads(line)
        by_type[obj["type"]] = by_type.get(obj["type"], 0) + 1

    print(f"Wrote: {out_jsonl}")
    print(f"Total: {len(all_lines)}")
    for k in sorted(by_type.keys()):
        print(f"  - {k}: {by_type[k]}")


if __name__ == "__main__":
    main()


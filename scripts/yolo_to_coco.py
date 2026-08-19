# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Convert a YOLO-format detection dataset to RF-DETR's Roboflow-COCO layout.

The source dataset follows the standard YOLO directory convention::

    <root>/
        dataset.yaml            # `nc` + `names` (25 classes here)
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt   # one box per line: <cls> cx cy w h (normalized)

The output is written to RF-DETR's ``dataset_file: roboflow`` layout::

    <out>/
        train/{_annotations.coco.json, <img1>.jpg, ...}   # images are symlinked
        valid/{_annotations.coco.json, ...}
        test/{_annotations.coco.json, ...}

Category ids are copied verbatim from the YOLO class ids (0..24), which are already
contiguous, so RF-DETR's contiguous ``cat2label`` remap is the identity.

Usage:
    python scripts/yolo_to_coco.py --src /home/liu/fyh/yolo_split \
        --out /home/liu/fyh/data/coco
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def _load_class_names(yaml_path: Path) -> list[str]:
    """Read the ``names`` list/block from a YOLO ``dataset.yaml``."""
    try:
        import yaml

        data = yaml.safe_load(yaml_path.read_text())
    except Exception:
        data = None
    if data and isinstance(data.get("names"), list):
        names = data["names"]
    elif data and isinstance(data.get("names"), dict):
        name_map = data["names"]
        names = [name_map[i] for i in range(len(name_map))]
    else:
        raise ValueError(f"could not parse class names from {yaml_path}")
    if not names:
        raise ValueError(f"no class names found in {yaml_path}")
    return [str(n) for n in names]


def _convert_split(
    root: Path,
    split: str,
    class_names: list[str],
    out_dir: Path,
    *,
    overwrite: bool,
) -> dict[str, int]:
    """Convert one YOLO split into a COCO ``_annotations.coco.json`` + image symlinks.

    Returns:
        Counts of ``{"images": ..., "annotations": ..., "empty": ...}`` for the split.
    """
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"missing image directory {img_dir}")

    out_split = out_dir / ("valid" if split == "val" else split)
    out_split.mkdir(parents=True, exist_ok=True)

    image_id = 0
    ann_id = 0
    images: list[dict] = []
    annotations: list[dict] = []
    empty_count = 0

    label_files = sorted(lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else []

    for lbl in label_files:
        stem = lbl.stem
        # Image extension discovery (label filename == image stem).
        img = next(iter(img_dir.glob(stem + ".*")), None)
        if img is None:
            print(f"  [skip] label without image: {lbl.name}")
            continue
        with Image.open(img) as im:
            width, height = im.size

        image_id += 1
        images.append(
            {
                "id": image_id,
                "file_name": img.name,
                "width": width,
                "height": height,
            }
        )

        # Symlink the image so the COCO API can resolve it via os.path.join(folder, file_name).
        link = out_split / img.name
        if not link.exists() or overwrite:
            link.unlink(missing_ok=True)
            try:
                link.symlink_to(img.resolve())
            except OSError as exc:  # fall back to a copy when symlinks are unsupported
                print(f"  [warn] symlink failed for {img.name}, copying instead: {exc}")
                import shutil

                shutil.copy2(img, link)

        label_text = lbl.read_text() if lbl.is_file() else ""
        if label_text.strip():
            for line in label_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"malformed label line in {lbl}: {line!r}")
                cls_id, cx, cy, w, h = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                cls = int(cls_id)
                if not (0 <= cls < len(class_names)):
                    raise ValueError(f"class id {cls} out of range in {lbl}")
                x = (cx - w / 2.0) * width
                y = (cy - h / 2.0) * height
                bw = w * width
                bh = h * height
                x = min(max(x, 0.0), width)
                y = min(max(y, 0.0), height)
                bw = min(bw, width - x)
                bh = min(bh, height - y)
                if bw <= 0 or bh <= 0:
                    continue
                ann_id += 1
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cls,
                        "bbox": [round(x, 3), round(y, 3), round(bw, 3), round(bh, 3)],
                        "area": round(bw * bh, 3),
                        "iscrowd": 0,
                    }
                )
        else:
            empty_count += 1

    # Images without a label file are still registered as COCO images (no annotations).
    for img in sorted(img_dir.glob("*.*")):
        if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
            if not any(im["file_name"] == img.name for im in images):
                with Image.open(img) as im:
                    width, height = im.size
                image_id += 1
                images.append({"id": image_id, "file_name": img.name, "width": width, "height": height})
                link = out_split / img.name
                if not link.exists() or overwrite:
                    link.unlink(missing_ok=True)
                    link.symlink_to(img.resolve())
                empty_count += 1

    categories = [{"id": i, "name": name, "supercategory": "none"} for i, name in enumerate(class_names)]
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    ann_file = out_split / "_annotations.coco.json"
    ann_file.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"[{split}] images={len(images)} annotations={len(annotations)} empty={empty_count} -> {ann_file}")
    return {"images": len(images), "annotations": len(annotations), "empty": empty_count}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert a YOLO dataset to RF-DETR Roboflow-COCO layout.")
    parser.add_argument("--src", required=True, help="YOLO dataset root containing dataset.yaml + images/ + labels/")
    parser.add_argument("--out", required=True, help="Output directory (train/, valid/, test/ created inside)")
    parser.add_argument(
        "--splits", default="train,val,test", help="Comma-separated YOLO split names (default: train,val,test)"
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-link/replace existing output files")
    args = parser.parse_args(argv)

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    yaml_path = src / "dataset.yaml"
    if not yaml_path.exists():
        yaml_path = src / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"no dataset.yaml / data.yaml under {src}")
    class_names = _load_class_names(yaml_path)
    print(f"classes ({len(class_names)}): {class_names}")

    totals = {"images": 0, "annotations": 0, "empty": 0}
    for split in [s.strip() for s in args.splits.split(",")]:
        counts = _convert_split(src, split, class_names, out, overwrite=args.overwrite)
        for k in totals:
            totals[k] += counts[k]
    print(f"TOTAL images={totals['images']} annotations={totals['annotations']} empty={totals['empty']}")
    print(f"output: {out}")


if __name__ == "__main__":
    main()

"""
Dataset Organizer for ForensicLens v2.1.

Takes all raw dataset folders and produces a unified metadata CSV:
    dataset_v2/
        metadata_train.csv
        metadata_val.csv
        metadata_cal.csv   (calibration split, device-disjoint)

CSV columns: path, label, mask_path, source

Labels:
    authentic → phone photos from VISION
    copymove  → DEFACTo CM + CoMoFoD + verified CASIA CM
    splicing  → DEFACTo SP + verified CASIA SP

STRICT SUBTYPE RULES:
    - DEFACTo/CoMoFoD: verified subtypes → safe
    - CASIA v2: filename-based subtype → audit required
    - IMD2020: ambiguous subtype → excluded from cm/sp, optional binary only

Usage:
    python data/prepare_v2.py \\
        --vision ~/datasets/vision \\
        --defacto-cm ~/datasets/defacto_cm \\
        --defacto-sp ~/datasets/defacto_sp \\
        --casia ~/datasets/casia_v2 \\
        --comofod ~/datasets/comofod \\
        --output ~/dataset_v2
"""

import argparse
import csv
import os
import random
from pathlib import Path
from collections import defaultdict


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _looks_like_mask(path: Path) -> bool:
    lower = str(path).lower()
    return (
        "mask" in lower
        or "groundtruth" in lower
        or "annotation" in lower
        or path.stem.lower().endswith("_gt")
    )


def _auto_descend(directory: Path) -> Path:
    """If a directory contains exactly one subdirectory and no images,
    descend into it. Handles cases like casia_v2/CASIA2/ or comofod/CoMoFoD_small_v2/."""
    if not directory.exists():
        return directory
    children = list(directory.iterdir())
    subdirs = [c for c in children if c.is_dir()]
    has_images = any(c.suffix.lower() in IMAGE_EXTS for c in children if c.is_file())
    if len(subdirs) == 1 and not has_images:
        inner = subdirs[0]
        print(f"  [AUTO] Descending into {inner.name}/")
        return inner
    return directory


def find_images(directory, recursive=True, exclude_masks=False):
    """Find all image files in a directory."""
    images = []
    directory = Path(directory)
    if not directory.exists():
        print(f"  [WARN] Directory not found: {directory}")
        return images
    pattern = "**/*" if recursive else "*"
    for p in directory.glob(pattern):
        if (
            p.suffix.lower() in IMAGE_EXTS
            and p.is_file()
            and not (exclude_masks and _looks_like_mask(p))
        ):
            images.append(str(p))
    return sorted(images)


def find_mask(img_path, mask_dirs):
    """Try to find a corresponding mask for an image."""
    basename = Path(img_path).stem
    for mask_dir in mask_dirs:
        for ext in [".png", ".jpg", ".bmp", ".tif", ".tiff"]:
            candidates = [
                Path(mask_dir) / f"{basename}{ext}",
                Path(mask_dir) / f"{basename}_gt{ext}",
                Path(mask_dir) / f"{basename}_mask{ext}",
                Path(mask_dir) / f"probe_mask_{basename}{ext}",
            ]
            for c in candidates:
                if c.exists():
                    return str(c)
    return ""


def collect_vision(vision_dir):
    """Collect authentic phone images from VISION dataset.
    Returns list of (path, label, mask_path, source, device_id)."""
    entries = []
    vision_dir = Path(vision_dir)
    if not vision_dir.exists():
        print(f"  [WARN] VISION directory not found: {vision_dir}")
        return entries

    for device_dir in sorted(vision_dir.iterdir()):
        if not device_dir.is_dir():
            continue
        device_id = device_dir.name  # e.g., "D01_Samsung_GalaxyS3Mini"
        images = find_images(device_dir, exclude_masks=True)
        for img in images:
            entries.append({
                "path": img,
                "label": "authentic",
                "mask_path": "",
                "source": "vision",
                "device": device_id,
            })

    print(f"  VISION: {len(entries)} authentic phone images")
    return entries


def collect_defacto_cm(defacto_cm_dir):
    """Collect DEFACTo copy-move images. VERIFIED subtype.

    Handles Kaggle structure:
        defacto_cm/
            copymove_img/       ← forged images (TIF files)
            copymove_annotations/  ← masks/annotations
    """
    entries = []
    defacto_cm_dir = Path(defacto_cm_dir)
    if not defacto_cm_dir.exists():
        print(f"  [WARN] DEFACTo CM directory not found: {defacto_cm_dir}")
        return entries

    # Find image directories — look for copymove_img or probe dirs
    img_dir = defacto_cm_dir / "copymove_img"
    if not img_dir.exists():
        # Fallback: search recursively
        img_dir = defacto_cm_dir

    # Find mask/annotation directories — handle both 'mask' and 'annotation' naming
    mask_dirs = list(defacto_cm_dir.rglob("*mask*"))
    mask_dirs += list(defacto_cm_dir.rglob("*annotation*"))
    mask_dirs += list(defacto_cm_dir.rglob("*probe*"))
    mask_dirs = [d for d in mask_dirs if d.is_dir()]

    # Get all images from the image directory
    images = find_images(img_dir, exclude_masks=True)

    if not images:
        # Wider search if copymove_img had nothing
        images = find_images(defacto_cm_dir, exclude_masks=True)

    for img in images:
        mask = find_mask(img, mask_dirs)
        entries.append({
            "path": img,
            "label": "copymove",
            "mask_path": mask,
            "source": "defacto_cm",
            "device": "",
        })

    print(f"  DEFACTo CM: {len(entries)} copy-move images "
          f"({sum(1 for e in entries if e['mask_path'])} with masks)")
    return entries


def collect_defacto_sp(defacto_sp_dir):
    """Collect DEFACTo splicing images. VERIFIED subtype.

    Handles Kaggle structure:
        defacto_sp/
            splicing_1_img/       ← forged images
            splicing_1_annotations/
                donor_mask/
                graph/
                probe_mask/       ← masks for the forged region
            splicing_2_img/
            splicing_2_annotations/
            ...
    """
    entries = []
    defacto_sp_dir = Path(defacto_sp_dir)
    if not defacto_sp_dir.exists():
        print(f"  [WARN] DEFACTo SP directory not found: {defacto_sp_dir}")
        return entries

    # Collect ALL mask directories (probe_mask, donor_mask, etc.)
    mask_dirs = list(defacto_sp_dir.rglob("*probe_mask*"))
    mask_dirs += list(defacto_sp_dir.rglob("*mask*"))
    mask_dirs = [d for d in mask_dirs if d.is_dir()]
    # Deduplicate
    mask_dirs = list(set(mask_dirs))

    # Find all image directories (splicing_N_img)
    img_dirs = sorted(defacto_sp_dir.glob("splicing_*_img"))

    if img_dirs:
        # Kaggle structure with numbered parts
        for img_dir in img_dirs:
            part_name = img_dir.name  # e.g., splicing_1_img
            part_num = part_name.split("_")[1]  # e.g., "1"

            # Find corresponding annotation dir
            anno_dir = defacto_sp_dir / f"splicing_{part_num}_annotations"
            part_mask_dirs = []
            if anno_dir.exists():
                part_mask_dirs = [d for d in anno_dir.rglob("*mask*") if d.is_dir()]

            images = find_images(img_dir, exclude_masks=True)
            for img in images:
                mask = find_mask(img, part_mask_dirs if part_mask_dirs else mask_dirs)
                entries.append({
                    "path": img,
                    "label": "splicing",
                    "mask_path": mask,
                    "source": "defacto_sp",
                    "device": "",
                })

            print(f"    Part {part_num}: {len(images)} images, "
                  f"mask dirs: {[d.name for d in part_mask_dirs]}")
    else:
        # Fallback: flat structure or different naming
        images = find_images(defacto_sp_dir, exclude_masks=True)
        for img in images:
            img_lower = img.lower()
            if "probe" in img_lower or "forged" in img_lower or "tampered" in img_lower:
                mask = find_mask(img, mask_dirs)
                entries.append({
                    "path": img,
                    "label": "splicing",
                    "mask_path": mask,
                    "source": "defacto_sp",
                    "device": "",
                })

        if not entries:
            for img in images:
                entries.append({
                    "path": img,
                    "label": "splicing",
                    "mask_path": find_mask(img, mask_dirs),
                    "source": "defacto_sp",
                    "device": "",
                })

    print(f"  DEFACTo SP: {len(entries)} splicing images "
          f"({sum(1 for e in entries if e['mask_path'])} with masks)")
    return entries


def collect_comofod(comofod_dir):
    """Collect CoMoFoD copy-move images. VERIFIED subtype.

    Auto-descends into nested subdirectory (e.g., CoMoFoD_small_v2/)."""
    entries = []
    comofod_dir = Path(comofod_dir)
    if not comofod_dir.exists():
        print(f"  [WARN] CoMoFoD directory not found: {comofod_dir}")
        return entries

    # Auto-descend into nested folder like CoMoFoD_small_v2/
    comofod_dir = _auto_descend(comofod_dir)

    images = find_images(comofod_dir, exclude_masks=True)
    mask_dirs = list(comofod_dir.rglob("*mask*")) + list(comofod_dir.rglob("*bin*"))

    for img in images:
        basename = Path(img).stem.lower()
        # CoMoFoD forged images typically have "_F" or "forged" in name
        if "_f" in basename or "forged" in basename:
            entries.append({
                "path": img,
                "label": "copymove",
                "mask_path": find_mask(img, mask_dirs),
                "source": "comofod",
                "device": "",
            })

    # If naming convention not found, include all (CoMoFoD is all copy-move)
    if not entries:
        for img in images:
            entries.append({
                "path": img,
                "label": "copymove",
                "mask_path": find_mask(img, mask_dirs),
                "source": "comofod",
                "device": "",
            })

    print(f"  CoMoFoD: {len(entries)} copy-move images")
    return entries


def collect_casia(casia_dir):
    """Collect CASIA v2 images with filename-based subtype verification.

    Auto-descends into nested subdirectory (e.g., CASIA2/).

    CASIA naming convention:
        Tp_*_*_*: tampered
        Au_*: authentic
    Subtype is inferred from the filename — must be audited.
    """
    entries = []
    casia_dir = Path(casia_dir)
    if not casia_dir.exists():
        print(f"  [WARN] CASIA directory not found: {casia_dir}")
        return entries

    # Auto-descend into nested folder like CASIA2/
    casia_dir = _auto_descend(casia_dir)

    mask_dirs = [p for p in casia_dir.rglob("*Groundtruth*") if p.is_dir()]

    image_dirs = []
    for candidate in [
        casia_dir / "tampered" / "Tp",
        casia_dir / "authentic" / "Au",
        casia_dir / "Tp",
        casia_dir / "Au",
    ]:
        if candidate.exists():
            image_dirs.append(candidate)

    if image_dirs:
        all_images = []
        for directory in image_dirs:
            all_images.extend(find_images(directory, exclude_masks=True))
    else:
        all_images = find_images(casia_dir, exclude_masks=True)

    cm_count = 0
    sp_count = 0
    auth_count = 0
    skipped = 0

    for img in all_images:
        basename = Path(img).name
        if basename.startswith("Tp"):
            # CASIA tampered: try to determine subtype from path/name
            parts = basename.split("_")
            # Common CASIA v2 convention:
            #   Tp_D_*_M_* => copy-move
            #   Tp_D_*_S_* => splicing
            if len(parts) >= 4:
                subtype_hint = parts[3].upper()
                mask_path = find_mask(img, mask_dirs)
                if subtype_hint == "S":
                    entries.append({
                        "path": img, "label": "splicing",
                        "mask_path": mask_path, "source": "casia_v2", "device": "",
                    })
                    sp_count += 1
                elif subtype_hint == "M":
                    entries.append({
                        "path": img, "label": "copymove",
                        "mask_path": mask_path, "source": "casia_v2", "device": "",
                    })
                    cm_count += 1
                else:
                    # Ambiguous subtype — skip for safety
                    skipped += 1
            else:
                skipped += 1
        elif basename.startswith("Au"):
            entries.append({
                "path": img, "label": "authentic",
                "mask_path": "", "source": "casia_v2", "device": "",
            })
            auth_count += 1

    print(f"  CASIA v2: {sp_count} splicing, {cm_count} copy-move, "
          f"{auth_count} authentic, {skipped} skipped (ambiguous)")
    return entries


def split_data(all_entries, train_ratio=0.85, val_ratio=0.10, cal_ratio=0.05,
               cal_devices=None, seed=42):
    """
    Split entries into train/val/calibration.

    Calibration split is device-disjoint from training if cal_devices is provided.
    """
    rng = random.Random(seed)

    # Separate calibration by held-out device if specified
    cal_entries = []
    remaining = []

    if cal_devices:
        for entry in all_entries:
            if (
                entry.get("source") == "vision"
                and entry.get("device", "") in cal_devices
            ):
                cal_entries.append(entry)
            else:
                remaining.append(entry)
        print(f"  Calibration (device-disjoint): {len(cal_entries)} images "
              f"from devices {cal_devices}")
    else:
        remaining = list(all_entries)

    def stratify(entries, fraction):
        groups = defaultdict(list)
        for entry in entries:
            groups[(entry["label"], entry["source"])].append(entry)

        selected = []
        leftover = []
        for group_entries in groups.values():
            group_entries = list(group_entries)
            rng.shuffle(group_entries)
            if len(group_entries) <= 1:
                n_select = 0
            else:
                n_select = int(round(len(group_entries) * fraction))
                n_select = min(max(n_select, 1 if fraction > 0 else 0), len(group_entries) - 1)
            selected.extend(group_entries[:n_select])
            leftover.extend(group_entries[n_select:])

        rng.shuffle(selected)
        rng.shuffle(leftover)
        return leftover, selected

    desired_cal = int(round(len(all_entries) * cal_ratio))
    additional_cal_needed = max(0, desired_cal - len(cal_entries))
    if additional_cal_needed > 0:
        keep, extra_cal = stratify(remaining, additional_cal_needed / max(len(remaining), 1))
        cal_entries.extend(extra_cal[:additional_cal_needed])
        remaining = keep + extra_cal[additional_cal_needed:]

    val_fraction = val_ratio / max(train_ratio + val_ratio, 1e-8)
    train_entries, val_entries = stratify(remaining, val_fraction)

    return train_entries, val_entries, cal_entries


def write_csv(entries, filepath):
    """Write entries to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "mask_path", "source", "device"])
        writer.writeheader()
        writer.writerows(entries)
    print(f"  Wrote {len(entries)} entries to {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Prepare ForensicLens v2.1 dataset")
    parser.add_argument("--vision", required=True, help="Path to VISION dataset")
    parser.add_argument("--defacto-cm", default="", help="Path to DEFACTo copy-move")
    parser.add_argument("--defacto-sp", default="", help="Path to DEFACTo splicing")
    parser.add_argument("--casia", default="", help="Path to CASIA v2")
    parser.add_argument("--comofod", default="", help="Path to CoMoFoD")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--cal-devices", nargs="*",
                        default=["D30_Huawei_Honor5c", "D31_Samsung_GalaxyS4Mini",
                                 "D32_OnePlus_A3003", "D33_Huawei_Ascend",
                                 "D34_Apple_iPhone5", "D35_Samsung_GalaxyTabA"],
                        help="VISION devices to hold out for calibration")
    args = parser.parse_args()

    print("=" * 60)
    print("ForensicLens v2.1 — Dataset Preparation")
    print("=" * 60)

    # Collect all entries
    all_entries = []

    print("\nCollecting datasets...")
    all_entries.extend(collect_vision(args.vision))

    if args.defacto_cm:
        all_entries.extend(collect_defacto_cm(args.defacto_cm))
    if args.defacto_sp:
        all_entries.extend(collect_defacto_sp(args.defacto_sp))
    if args.casia:
        all_entries.extend(collect_casia(args.casia))
    if args.comofod:
        all_entries.extend(collect_comofod(args.comofod))

    print(f"\nTotal: {len(all_entries)} images")

    # Count by label
    label_counts = defaultdict(int)
    for e in all_entries:
        label_counts[e["label"]] += 1
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    # Split
    print("\nSplitting...")
    train, val, cal = split_data(
        all_entries,
        cal_devices=set(args.cal_devices) if args.cal_devices else None,
    )

    # Write CSVs
    print("\nWriting CSVs...")
    write_csv(train, os.path.join(args.output, "metadata_train.csv"))
    write_csv(val, os.path.join(args.output, "metadata_val.csv"))
    write_csv(cal, os.path.join(args.output, "metadata_cal.csv"))

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Dataset prepared in: {args.output}")
    print(f"  Train: {len(train)}")
    print(f"  Val:   {len(val)}")
    print(f"  Cal:   {len(cal)}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

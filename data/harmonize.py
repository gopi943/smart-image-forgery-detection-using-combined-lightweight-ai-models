"""
Dataset Harmonizer — CASIA v2 + IMD2020 + CoMoFoD (Train) + Columbia (Test).

Datasets used:
  Train/Val : CASIA v2  (copy-move + splicing)
              IMD2020   (splicing, in-the-wild)
              CoMoFoD   (copy-move + distortion variants)
  Test      : Columbia  (splicing, held-out)

Scans raw dataset directories, maps native labels to canonical 3-class schema,
copies images/masks to unified structure, performs stratified train/val split,
and generates metadata.csv for provenance tracking.
"""

import os
import shutil
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


# Canonical label map
LABEL_MAP = {"Authentic": 0, "CopyMove": 1, "Splicing": 2}
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_image(fname: str) -> bool:
    return Path(fname).suffix.lower() in SUPPORTED_EXT


def parse_casia_v2(dataset_dir: str) -> List[Tuple[str, str, str, str]]:
    """
    Parse CASIA v2 dataset.

    Label mapping:
        Au_* → Authentic
        Tp_*_S_* (splice) → Splicing
        Tp_*_D_* (duplicate/copy-move) → CopyMove

    Returns:
        List of (image_path, label, mask_path_or_None, dataset_source)
    """
    samples = []
    authentic_dir = os.path.join(dataset_dir, "authentic")
    tampered_dir = os.path.join(dataset_dir, "tampered")
    masks_dir = os.path.join(dataset_dir, "masks")

    # Authentic images — walk recursively to handle nested subdirs
    if os.path.isdir(authentic_dir):
        for root, _, files in os.walk(authentic_dir):
            for fname in files:
                if _is_image(fname):
                    samples.append(
                        (os.path.join(root, fname), "Authentic", None, "casia_v2")
                    )

    # Tampered images — walk recursively, parse filename for type
    if os.path.isdir(tampered_dir):
        for root, _, files in os.walk(tampered_dir):
            for fname in files:
                if not _is_image(fname):
                    continue
                fpath = os.path.join(root, fname)
                # CASIA v2 naming: Tp_<type>_<rest>
                # _S_ indicates splice, _D_ indicates duplicate (copy-move)
                upper = fname.upper()
                if "_S_" in upper:
                    label = "Splicing"
                elif "_D_" in upper:
                    label = "CopyMove"
                else:
                    label = "Splicing"  # Default for ambiguous tampered

                # Look for mask
                mask_path = _find_mask(masks_dir, fname)
                samples.append((fpath, label, mask_path, "casia_v2"))

    return samples


def parse_columbia(dataset_dir: str) -> List[Tuple[str, str, str, str]]:
    """
    Parse Columbia Image Splicing Detection dataset.

    Columbia only contains splicing forgeries (no copy-move).
    Label mapping:
        authentic/ → Authentic
        spliced/   → Splicing

    Returns:
        List of (image_path, label, mask_path_or_None, dataset_source)
    """
    samples = []
    authentic_dir = os.path.join(dataset_dir, "authentic")
    spliced_dir = os.path.join(dataset_dir, "spliced")

    # Authentic images — walk recursively to handle nested subdirs
    if os.path.isdir(authentic_dir):
        for root, _, files in os.walk(authentic_dir):
            for fname in files:
                if _is_image(fname):
                    samples.append(
                        (os.path.join(root, fname), "Authentic", None, "columbia")
                    )

    # Spliced images — walk recursively
    if os.path.isdir(spliced_dir):
        for root, _, files in os.walk(spliced_dir):
            for fname in files:
                if _is_image(fname):
                    samples.append(
                        (os.path.join(root, fname), "Splicing", None, "columbia")
                    )

    return samples


def parse_imd2020(dataset_dir: str) -> List[Tuple[str, str, str, str]]:
    """
    Parse IMD2020 (Image Manipulation Detection) dataset.

    Structure:
        Each subfolder contains:
            {folder_name}_orig.jpg  → Authentic (original image)
            {hash}_0.jpg/.png       → Manipulated (tampered image)
            {hash}_0_mask.png       → Binary tamper mask

    IMD2020 does not distinguish copy-move from splicing,
    so all manipulated images are labeled as Splicing.

    Returns:
        List of (image_path, label, mask_path_or_None, dataset_source)
    """
    samples = []
    if not os.path.isdir(dataset_dir):
        return samples

    for folder_name in os.listdir(dataset_dir):
        folder_path = os.path.join(dataset_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        for fname in os.listdir(folder_path):
            if not _is_image(fname):
                continue
            fpath = os.path.join(folder_path, fname)
            lower = fname.lower()

            # Skip mask files — they'll be paired with their manipulated image
            if "_mask" in lower:
                continue

            # Original/authentic image: {folder_name}_orig.jpg
            if "_orig" in lower:
                samples.append((fpath, "Authentic", None, "imd2020"))
            else:
                # Manipulated image: {hash}_0.jpg or {hash}_0.png
                # Look for corresponding mask: {hash}_0_mask.png
                stem = Path(fname).stem  # e.g., "c8tf5mq_0"
                mask_fname = stem + "_mask.png"
                mask_path = os.path.join(folder_path, mask_fname)
                mask_path = mask_path if os.path.exists(mask_path) else None
                samples.append((fpath, "Splicing", mask_path, "imd2020"))

    return samples


def parse_comofod(dataset_dir: str) -> List[Tuple[str, str, str, str]]:
    """
    Parse CoMoFoD (Copy-Move Forgery Detection) dataset.

    All files are flat in one directory with naming convention:
        {NNN}_O.png       → Original (Authentic)
        {NNN}_F.png       → Forged copy-move (CopyMove)
        {NNN}_B.png       → Binary forgery mask
        {NNN}_F_JC1.jpg   → Forged + JPEG compression variant
        {NNN}_O_JC1.jpg   → Original + same distortion
        (BC=brightness, CA=contrast, CR=color reduction,
         IB=image blurring, JC=JPEG compression, NA=noise adding)

    Strategy: Use ONLY base images ({NNN}_O and {NNN}_F) plus
    distortion variants to maximize data. Each forged image is
    paired with its mask {NNN}_B.png.

    Returns:
        List of (image_path, label, mask_path_or_None, dataset_source)
    """
    samples = []
    if not os.path.isdir(dataset_dir):
        return samples

    # Index all files by their ID prefix
    files = [f for f in os.listdir(dataset_dir) if _is_image(f)]

    # Build mask lookup: {NNN} -> path to {NNN}_B.png
    masks = {}
    for f in files:
        if '_B.' in f:
            img_id = f.split('_')[0]  # e.g., "001"
            masks[img_id] = os.path.join(dataset_dir, f)

    for f in files:
        fpath = os.path.join(dataset_dir, f)
        upper = f.upper()

        # Skip mask files
        if '_B.' in f or '_M.' in f:
            continue

        img_id = f.split('_')[0]  # e.g., "001"

        # Original images: {NNN}_O.png or {NNN}_O_XX#.ext
        if '_O.' in f or '_O_' in f:
            samples.append((fpath, "Authentic", None, "comofod"))
        # Forged images: {NNN}_F.png or {NNN}_F_XX#.ext
        elif '_F.' in f or '_F_' in f:
            mask_path = masks.get(img_id)
            samples.append((fpath, "CopyMove", mask_path, "comofod"))

    return samples


def _find_mask(masks_dir: str, fname: str) -> str:
    """Search for a corresponding mask file."""
    if not masks_dir or not os.path.isdir(masks_dir):
        return None
    stem = Path(fname).stem
    for ext in [".png", ".bmp", ".jpg", ".tif"]:
        for suffix in ["", "_mask", "_gt", "_groundtruth"]:
            candidate = os.path.join(masks_dir, stem + suffix + ext)
            if os.path.exists(candidate):
                return candidate
    return None


def harmonize_datasets(
    raw_data_dir: str,
    output_dir: str,
    train_split: float = 0.8,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Harmonize CASIA v2 + IMD2020 + CoMoFoD into unified directory
    structure and prepare Columbia as held-out test set.

    Steps:
        1. Parse CASIA v2, IMD2020, and CoMoFoD using their parsers
        2. Map to canonical labels (Authentic/CopyMove/Splicing)
        3. Stratified train/val split on combined data
        4. Copy images and masks to output directory
        5. Parse Columbia and copy to test/ split
        6. Generate metadata.csv

    Args:
        raw_data_dir: Path to datasets/ directory
        output_dir: Path to dataset_harmonized/ output
        train_split: Fraction for training (default 0.8)
        random_seed: For reproducible splits

    Returns:
        metadata DataFrame
    """
    all_samples = []

    # ── Parse CASIA v2 (train + val) ──────────────────────────────
    casia_dir = os.path.join(raw_data_dir, "casia_v2")
    if os.path.isdir(casia_dir):
        casia_samples = parse_casia_v2(casia_dir)
        print(f"  [OK] casia_v2: found {len(casia_samples)} images")
        all_samples.extend(casia_samples)
    else:
        print(f"  [SKIP] CASIA v2 not found at {casia_dir}")

    # ── Parse IMD2020 (train + val) ───────────────────────────────
    imd_dir = os.path.join(raw_data_dir, "imd2020")
    if os.path.isdir(imd_dir):
        imd_samples = parse_imd2020(imd_dir)
        print(f"  [OK] imd2020: found {len(imd_samples)} images")
        all_samples.extend(imd_samples)
    else:
        print(f"  [SKIP] IMD2020 not found at {imd_dir}")

    # ── Parse CoMoFoD (train + val) ───────────────────────────────
    # Try both capitalisations: users may name the folder 'Comofod' or 'comofod'
    for _comofod_name in ("Comofod", "comofod", "CoMoFoD", "COMOFOD"):
        comofod_dir = os.path.join(raw_data_dir, _comofod_name)
        if os.path.isdir(comofod_dir):
            break
    else:
        comofod_dir = os.path.join(raw_data_dir, "comofod")  # fallback for error msg
    if os.path.isdir(comofod_dir):
        comofod_samples = parse_comofod(comofod_dir)
        print(f"  [OK] comofod: found {len(comofod_samples)} images")
        all_samples.extend(comofod_samples)
    else:
        print(f"  [SKIP] CoMoFoD not found (tried Comofod/comofod/CoMoFoD under {raw_data_dir})")

    if not all_samples:
        print("\n[ERROR] No images found in any training dataset!")
        return pd.DataFrame()

    # Create output directories
    for split_name in ["train", "val", "test"]:
        for label_name in LABEL_MAP:
            os.makedirs(os.path.join(output_dir, split_name, label_name), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "masks", split_name), exist_ok=True)

    # Stratified train/val split
    metadata_rows = []
    counter = {}

    labels = [s[1] for s in all_samples]
    try:
        train_set, val_set = train_test_split(
            all_samples,
            test_size=1 - train_split,
            stratify=labels,
            random_state=random_seed,
        )
    except ValueError:
        train_set, val_set = train_test_split(
            all_samples,
            test_size=1 - train_split,
            random_state=random_seed,
        )

    for split_name, split_data in [("train", train_set), ("val", val_set)]:
        for img_path, label, mask_path, ds_source in split_data:
            key = f"{ds_source}_{label}"
            counter[key] = counter.get(key, 0) + 1
            ext = Path(img_path).suffix
            new_fname = f"{ds_source}_{counter[key]:05d}{ext}"

            # Copy image
            dst_img = os.path.join(output_dir, split_name, label, new_fname)
            shutil.copy2(img_path, dst_img)

            # Copy mask if available
            has_mask = False
            if mask_path and os.path.exists(mask_path):
                mask_fname = f"{Path(new_fname).stem}_mask.png"
                dst_mask = os.path.join(output_dir, "masks", split_name, mask_fname)
                shutil.copy2(mask_path, dst_mask)
                has_mask = True

            metadata_rows.append(
                {
                    "image_path": os.path.join(split_name, label, new_fname),
                    "label": label,
                    "dataset_source": ds_source,
                    "original_filename": os.path.basename(img_path),
                    "has_mask": has_mask,
                    "split": split_name,
                }
            )

    # ── Parse Columbia (test set) ─────────────────────────────────
    columbia_dir = os.path.join(raw_data_dir, "columbia")
    if os.path.isdir(columbia_dir):
        columbia_samples = parse_columbia(columbia_dir)
        print(f"  [OK] columbia (test): found {len(columbia_samples)} images")

        for img_path, label, mask_path, ds_source in columbia_samples:
            key = f"{ds_source}_{label}"
            counter[key] = counter.get(key, 0) + 1
            ext = Path(img_path).suffix
            new_fname = f"{ds_source}_{counter[key]:05d}{ext}"

            dst_img = os.path.join(output_dir, "test", label, new_fname)
            shutil.copy2(img_path, dst_img)

            metadata_rows.append(
                {
                    "image_path": os.path.join("test", label, new_fname),
                    "label": label,
                    "dataset_source": ds_source,
                    "original_filename": os.path.basename(img_path),
                    "has_mask": False,
                    "split": "test",
                }
            )
    else:
        print(f"  [SKIP] Columbia test set not found at {columbia_dir}")

    # Save metadata
    df = pd.DataFrame(metadata_rows)
    csv_path = os.path.join(output_dir, "metadata.csv")
    df.to_csv(csv_path, index=False)

    # Print report
    print(f"\n{'='*60}")
    print("HARMONIZATION REPORT")
    print(f"{'='*60}")
    print(f"Total images: {len(df)}")
    print(f"\nPer-split counts:")
    print(df.groupby("split")["label"].value_counts().to_string())
    print(f"\nMasks available: {df['has_mask'].sum()} / {len(df)}")
    print(f"\nMetadata saved to: {csv_path}")

    return df

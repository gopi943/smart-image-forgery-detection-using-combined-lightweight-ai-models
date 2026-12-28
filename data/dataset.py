"""
Unified Forensic Dataset.

Reads from harmonized directory structure with 3 classes (Authentic/CopyMove/Splicing).
Supports optional ground-truth masks for localization training.
Tracks dataset_source metadata for per-dataset performance analysis.
"""

import os
import random
import warnings
from typing import Optional, Tuple

import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms as T

# Allow loading truncated images instead of crashing
ImageFile.LOAD_TRUNCATED_IMAGES = True


class ForensicDataset(Dataset):
    """
    PyTorch Dataset for the harmonized multi-dataset mixture.

    Reads images from:
        dataset_harmonized/{split}/{label}/
    Masks from:
        dataset_harmonized/masks/{split}/

    Uses metadata.csv for label mapping and dataset_source tracking.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transform: Optional[T.Compose] = None,
        mask_transform: Optional[T.Compose] = None,
        use_masks: bool = False,
        metadata_csv: Optional[str] = None,
        copy_move_aug=None,
    ):
        """
        Args:
            root_dir: Path to dataset_harmonized/
            split: "train" or "val"
            transform: Image transforms
            mask_transform: Mask transforms (geometry only)
            use_masks: Whether to load ground-truth masks
            metadata_csv: Path to metadata.csv (optional, for source tracking)
            copy_move_aug: CopyMoveAugmentation instance (training only)
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.mask_transform = mask_transform
        self.use_masks = use_masks
        self.copy_move_aug = copy_move_aug

        self.label_map = {"Authentic": 0, "CopyMove": 1, "Splicing": 2}
        self.samples = []  # List of (image_path, label, mask_path_or_None, source)

        # Load metadata if available
        self.metadata = None
        if metadata_csv and os.path.exists(metadata_csv):
            self.metadata = pd.read_csv(metadata_csv)
            self.metadata = self.metadata[self.metadata["split"] == split]

        # Scan directory structure
        split_dir = os.path.join(root_dir, split)
        mask_dir = os.path.join(root_dir, "masks", split)

        for label_name, label_idx in self.label_map.items():
            class_dir = os.path.join(split_dir, label_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in sorted(os.listdir(class_dir)):
                fpath = os.path.join(class_dir, fname)
                if not os.path.isfile(fpath):
                    continue

                # Check for corresponding mask
                mask_path = None
                if self.use_masks:
                    stem = os.path.splitext(fname)[0]
                    mask_candidate = os.path.join(mask_dir, f"{stem}_mask.png")
                    if os.path.exists(mask_candidate):
                        mask_path = mask_candidate

                # Get dataset source from metadata
                source = "unknown"
                if self.metadata is not None:
                    match = self.metadata[
                        self.metadata["image_path"].str.contains(fname, na=False)
                    ]
                    if len(match) > 0:
                        source = match.iloc[0].get("dataset_source", "unknown")

                self.samples.append((fpath, label_idx, mask_path, source))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple:
        """
        Returns:
            If single-input transform:  (image_tensor, label)
            If dual-input transform:    (x_forensic, x_clip_or_none, label)
            If masks enabled:           (..., mask_tensor) appended to the above
        """
        img_path, label, mask_path, source = self.samples[idx]

        try:
            # Load image
            image = Image.open(img_path).convert("RGB")

            # Synthetic copy-move augmentation (Authentic → CopyMove)
            synth_mask = None
            if self.copy_move_aug is not None and label == 0:  # 0 = Authentic
                image, synth_mask = self.copy_move_aug(image)
                if synth_mask is not None:
                    label = 1  # Becomes CopyMove

            # Generate a shared random seed for synchronized transforms
            # This ensures image and mask get identical geometric augmentation
            seed = random.randint(0, 2**32 - 1)

            if self.transform:
                random.seed(seed)
                import torch as _torch
                _torch.manual_seed(seed)
                transformed = self.transform(image)
            else:
                transformed = image

            # Dual transform returns (x_forensic, x_clip_or_none)
            if isinstance(transformed, tuple):
                rgb_tensor, x_clip = transformed
                if self.use_masks:
                    if mask_path is not None:
                        mask = Image.open(mask_path).convert("L")
                        if self.mask_transform:
                            # Re-seed so mask gets the same geometric transforms
                            random.seed(seed)
                            _torch.manual_seed(seed)
                            mask = self.mask_transform(mask)
                    elif synth_mask is not None:
                        # Use the synthetic mask from copy-move augmentation
                        if self.mask_transform:
                            random.seed(seed)
                            _torch.manual_seed(seed)
                            mask = self.mask_transform(synth_mask)
                        else:
                            import torch
                            from torchvision import transforms as T
                            mask = T.ToTensor()(synth_mask)
                    else:
                        # No mask annotation — return zero mask
                        import torch
                        mask = torch.zeros(1, rgb_tensor.shape[1], rgb_tensor.shape[2])
                    return rgb_tensor, x_clip, label, mask
                return rgb_tensor, x_clip, label
            else:
                # Single tensor (legacy / ELA disabled)
                if self.use_masks:
                    if mask_path is not None:
                        mask = Image.open(mask_path).convert("L")
                        if self.mask_transform:
                            random.seed(seed)
                            import torch as _torch
                            _torch.manual_seed(seed)
                            mask = self.mask_transform(mask)
                    elif synth_mask is not None:
                        # Use synthetic mask from copy-move augmentation
                        if self.mask_transform:
                            random.seed(seed)
                            import torch as _torch
                            _torch.manual_seed(seed)
                            mask = self.mask_transform(synth_mask)
                        else:
                            import torch
                            from torchvision import transforms as T
                            mask = T.ToTensor()(synth_mask)
                    else:
                        import torch
                        mask = torch.zeros(1, transformed.shape[1], transformed.shape[2])
                    return transformed, label, mask
                return transformed, label

        except (OSError, IOError) as e:
            warnings.warn(f"Skipping corrupted image {img_path}: {e}")
            # Return the next valid sample instead of crashing
            return self.__getitem__((idx + 1) % len(self))

    def get_class_counts(self) -> dict:
        """Get per-class sample counts."""
        counts = {name: 0 for name in self.label_map}
        inv_map = {v: k for k, v in self.label_map.items()}
        for _, label, _, _ in self.samples:
            counts[inv_map[label]] += 1
        return counts

    def get_source_counts(self) -> dict:
        """Get per-dataset-source sample counts."""
        counts = {}
        for _, _, _, source in self.samples:
            counts[source] = counts.get(source, 0) + 1
        return counts

    def get_labels(self) -> list:
        """Get all labels for sampler construction."""
        return [label for _, label, _, _ in self.samples]

    def get_sources(self) -> list:
        """Get all dataset sources for sampler construction."""
        return [source for _, _, _, source in self.samples]

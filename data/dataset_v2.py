"""
ForensicDatasetV2 — Dataset for ForensicLens v2.1.

Returns dict with:
    x_forensic: [3, H, W] — ImageNet-normalized tensor
    x_clip:     [3, 224, 224] — CLIP-normalized tensor (or None)
    cm_target:  float (1.0 if copy-move, 0.0 otherwise)
    sp_target:  float (1.0 if splicing, 0.0 otherwise)
    mask:       [1, H, W] — segmentation mask (zeros if no mask)
    path:       str — file path (for hard-negative tracking)

Labels:
    Authentic → cm_target=0, sp_target=0
    CopyMove  → cm_target=1, sp_target=0
    Splicing  → cm_target=0, sp_target=1
"""

import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.transforms import get_train_transforms, get_val_transforms, get_mask_transforms


class ForensicDatasetV2(Dataset):
    """
    Dataset for ForensicLens v2.1 two-head architecture.

    Args:
        metadata:       List of dicts with keys: path, label, mask_path (optional)
                        label must be one of: 'authentic', 'copymove', 'splicing'
        image_size:     Target image size for forensic branch
        use_clip:       Whether to generate CLIP-preprocessed tensor
        is_train:       Use training augmentations if True
        synthetic_cm_prob: Probability of generating synthetic copy-move
    """

    # cm_target, sp_target, tamper_target, subtype_known for each label
    LABEL_TO_TARGETS = {
        "authentic": (0.0, 0.0, 0.0, 1.0),
        "copymove":  (1.0, 0.0, 1.0, 1.0),
        "splicing":  (0.0, 1.0, 1.0, 1.0),
        "tamper":    (0.0, 0.0, 1.0, 0.0),  # Ambiguous subtype: exclude from cm/sp losses
    }

    # Default source quality weights
    DEFAULT_SOURCE_WEIGHTS = {
        "vision": 1.0, "defacto_cm": 1.0, "defacto_sp": 1.0,
        "comofod": 0.9, "casia_v2": 0.7, "imd2020": 0.5, "synthetic": 0.6,
    }

    def __init__(
        self,
        metadata: list,
        image_size: int = 384,
        use_clip: bool = True,
        is_train: bool = True,
        synthetic_cm_prob: float = 0.0,
        osn_stage: int = 0,
        source_weights: dict = None,
    ):
        self.metadata = metadata
        self.image_size = image_size
        self.use_clip = use_clip
        self.is_train = is_train
        self.synthetic_cm_prob = synthetic_cm_prob
        self.source_weights = source_weights or self.DEFAULT_SOURCE_WEIGHTS

        if is_train:
            self.transform = get_train_transforms(
                image_size, use_clip=use_clip, osn_stage=osn_stage
            )
            self.mask_transform = get_mask_transforms(image_size)
        else:
            self.transform = get_val_transforms(image_size, use_clip=use_clip)
            self.mask_transform = None  # No augmentation for val masks

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        img_path = item["path"]
        label = item["label"]
        mask_path = item.get("mask_path", None)

        # Load image
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            # Fallback: return a random valid sample
            return self.__getitem__(random.randint(0, len(self) - 1))

        # ── Synthetic copy-move on-the-fly ─────────────────────────
        synth_mask_img = None
        if (
            self.is_train
            and label == "authentic"
            and self.synthetic_cm_prob > 0
            and random.random() < self.synthetic_cm_prob
        ):
            img, synth_mask_img = self._apply_synthetic_copymove(img)
            label = "copymove"
            mask_path = None

        # Get targets (cm, sp, tamper, subtype_known)
        cm_target, sp_target, tamper_target, subtype_known = self.LABEL_TO_TARGETS.get(
            label, (0.0, 0.0, 0.0, 0.0)
        )

        # ── Apply transforms ───────────────────────────────────────
        # Set seed for spatial alignment between image and mask
        seed = random.randint(0, 2**32 - 1)

        random.seed(seed)
        torch.manual_seed(seed)
        x_forensic, x_clip = self.transform(img)

        # ── Load / generate mask ───────────────────────────────────
        if synth_mask_img is not None:
            mask = self._transform_mask(synth_mask_img, seed)
        elif mask_path and os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert("L")
            mask = self._transform_mask(mask_img, seed)
        else:
            mask = torch.zeros(1, self.image_size, self.image_size)

        # Source-quality weight
        source = item.get("source", "")
        source_weight = self.source_weights.get(source, 0.8)

        return {
            "x_forensic": x_forensic,
            "x_clip": x_clip if x_clip is not None else torch.zeros(3, 224, 224),
            "cm_target": torch.tensor(cm_target, dtype=torch.float32),
            "sp_target": torch.tensor(sp_target, dtype=torch.float32),
            "tamper_target": torch.tensor(tamper_target, dtype=torch.float32),
            "subtype_known": torch.tensor(subtype_known, dtype=torch.float32),
            "mask": mask,
            "source_weight": torch.tensor(source_weight, dtype=torch.float32),
            "path": img_path,
        }

    def _transform_mask(self, mask_img: Image.Image, seed: int) -> torch.Tensor:
        """Apply the same geometry as the image branch to a binary mask."""
        if self.is_train and self.mask_transform:
            random.seed(seed)
            torch.manual_seed(seed)
            mask = self.mask_transform(mask_img)
        else:
            from torchvision import transforms as T
            mask = T.Compose([
                T.Resize(
                    int(self.image_size * 1.143),
                    interpolation=T.InterpolationMode.NEAREST,
                ),
                T.CenterCrop(self.image_size),
                T.ToTensor(),
            ])(mask_img)
        return (mask > 0.5).float()

    def _apply_synthetic_copymove(self, img: Image.Image):
        """
        Create a synthetic copy-move forgery from an authentic image.
        Copies a random patch to a different location.
        """
        w, h = img.size
        arr = np.array(img)

        # Random source patch (10-30% of image)
        patch_h = random.randint(int(h * 0.1), int(h * 0.3))
        patch_w = random.randint(int(w * 0.1), int(w * 0.3))

        src_y = random.randint(0, h - patch_h)
        src_x = random.randint(0, w - patch_w)

        # Random destination (different from source)
        dst_y = random.randint(0, h - patch_h)
        dst_x = random.randint(0, w - patch_w)

        # Ensure source and destination don't overlap too much
        attempts = 0
        while abs(dst_y - src_y) < patch_h // 2 and abs(dst_x - src_x) < patch_w // 2:
            dst_y = random.randint(0, h - patch_h)
            dst_x = random.randint(0, w - patch_w)
            attempts += 1
            if attempts > 10:
                break

        # Copy patch
        patch = arr[src_y:src_y + patch_h, src_x:src_x + patch_w].copy()
        arr[dst_y:dst_y + patch_h, dst_x:dst_x + patch_w] = patch

        # Create mask (destination region = 1)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[dst_y:dst_y + patch_h, dst_x:dst_x + patch_w] = 255

        return Image.fromarray(arr), Image.fromarray(mask, mode="L")

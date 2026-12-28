"""
Synthetic Copy-Move Augmentation for Training.

Generates realistic copy-move forgeries on-the-fly from authentic images.
For each authentic image (with configurable probability), a random patch is
copied, transformed (rotation, scaling, flipping), and pasted elsewhere
in the same image.

This provides:
    1. Infinite diversity: each epoch sees different forgeries
    2. Perfect ground-truth masks: we know exactly where we pasted
    3. Balanced classes: converts some Authentic → CopyMove samples
    4. Zero disk cost: all done in-memory during training
"""

import random
import math

import numpy as np
from PIL import Image, ImageFilter


class CopyMoveAugmentation:
    """
    Creates synthetic copy-move forgeries from authentic images.

    Usage in Dataset.__getitem__:
        if label == Authentic and random() < prob:
            image, mask = copy_move_aug(image)
            label = CopyMove

    Args:
        prob: Probability of applying to each authentic image (0.5 = 50%)
        patch_range: (min_frac, max_frac) of image dimension for patch size
        rotation_range: Max rotation angle in degrees
        scale_range: (min_scale, max_scale) for patch resizing
        jpeg_quality: JPEG compression quality range for realism
        blend_sigma: Gaussian blur sigma for edge blending (0 = hard edges)
    """

    def __init__(
        self,
        prob: float = 0.5,
        patch_range: tuple = (0.1, 0.3),
        rotation_range: float = 30.0,
        scale_range: tuple = (0.8, 1.2),
        jpeg_quality: tuple = (70, 95),
        blend_sigma: float = 1.5,
    ):
        self.prob = prob
        self.patch_range = patch_range
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.jpeg_quality = jpeg_quality
        self.blend_sigma = blend_sigma

    def __call__(self, image: Image.Image):
        """
        Apply synthetic copy-move forgery to an image.

        Args:
            image: PIL Image (RGB)

        Returns:
            (forged_image, mask) if applied, or (image, None) if not applied.
            mask is a PIL Image (mode "L") with 255 = forged region.
        """
        if random.random() > self.prob:
            return image, None

        return self._apply_copy_move(image)

    def _apply_copy_move(self, image: Image.Image):
        """Core copy-move logic."""
        W, H = image.size

        # 1. Determine patch size
        min_dim = min(W, H)
        patch_frac = random.uniform(*self.patch_range)
        patch_size = max(32, int(min_dim * patch_frac))

        # Guard: image too small for copy-move
        margin = 4
        if patch_size + 2 * margin >= min(W, H):
            return image, None

        # 2. Select source region (random position)
        src_x = random.randint(margin, W - patch_size - margin)
        src_y = random.randint(margin, H - patch_size - margin)

        # 3. Extract source patch
        src_patch = image.crop((src_x, src_y, src_x + patch_size, src_y + patch_size))

        # 4. Transform patch (rotation, scaling, optional flip)
        angle = random.uniform(-self.rotation_range, self.rotation_range)
        scale = random.uniform(*self.scale_range)
        new_size = max(16, int(patch_size * scale))

        src_patch = src_patch.resize((new_size, new_size), Image.BILINEAR)
        src_patch = src_patch.rotate(angle, expand=False, fillcolor=(0, 0, 0))

        if random.random() < 0.3:
            src_patch = src_patch.transpose(Image.FLIP_LEFT_RIGHT)

        # 5. Find non-overlapping paste location
        paste_size = src_patch.size[0]  # After transform
        if paste_size >= W - margin * 2 or paste_size >= H - margin * 2:
            return image, None  # Patch too large after transform

        dst_x, dst_y = self._find_paste_location(
            W, H, src_x, src_y, patch_size, paste_size, margin
        )
        if dst_x is None:
            return image, None  # Could not find non-overlapping location

        # 6. Create circular/soft mask for natural blending
        patch_mask = self._create_soft_mask(paste_size)

        # 7. Paste with blending
        forged = image.copy()
        forged.paste(src_patch, (dst_x, dst_y), patch_mask)

        # 8. Optional JPEG recompression for realism
        if self.jpeg_quality and random.random() < 0.5:
            import io
            quality = random.randint(*self.jpeg_quality)
            buffer = io.BytesIO()
            forged.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            forged = Image.open(buffer).convert("RGB")

        # 9. Create ground-truth binary mask
        gt_mask = Image.new("L", (W, H), 0)
        # Paste white rectangle at destination location
        white_patch = Image.new("L", (paste_size, paste_size), 255)
        gt_mask.paste(white_patch, (dst_x, dst_y))

        return forged, gt_mask

    def _find_paste_location(self, W, H, src_x, src_y, src_size, paste_size, margin):
        """Find a valid paste location that doesn't overlap with source."""
        for _ in range(20):  # Max 20 attempts
            dst_x = random.randint(margin, W - paste_size - margin)
            dst_y = random.randint(margin, H - paste_size - margin)

            # Check for sufficient separation from source
            # At least half-patch distance between source and destination
            overlap_x = abs(dst_x - src_x) < src_size * 0.7
            overlap_y = abs(dst_y - src_y) < src_size * 0.7
            if not (overlap_x and overlap_y):
                return dst_x, dst_y

        return None, None

    def _create_soft_mask(self, size):
        """Create a soft-edged circular mask for natural blending."""
        mask = Image.new("L", (size, size), 255)

        if self.blend_sigma > 0:
            # Feather edges with Gaussian blur
            # Create hard mask with black border, then blur
            border = max(2, int(size * 0.08))
            inner = Image.new("L", (size - 2 * border, size - 2 * border), 255)
            mask = Image.new("L", (size, size), 0)
            mask.paste(inner, (border, border))
            mask = mask.filter(ImageFilter.GaussianBlur(radius=self.blend_sigma))

        return mask

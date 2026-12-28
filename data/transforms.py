"""
Transforms for ForensicLens v2.1.

Key design: Shared geometric augmentation before branching into
forensic and CLIP normalization paths. Both x_forensic and x_clip
ALWAYS see the same geometric view of the image.

CLIP normalization uses OpenCLIP's specific pixel statistics, NOT ImageNet.
"""

import io
import random

from PIL import Image
from torchvision import transforms


# ImageNet normalization — for forensic streams (EfficientNet, MobileNetV3)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# OpenCLIP (OpenAI CLIP) normalization — different from ImageNet
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_SIZE = 224  # CLIP ViT-B/16 expects 224×224


class RandomJPEGCompression:
    """
    Simulate JPEG recompression at random quality levels.
    More aggressive than v1 to handle WhatsApp/Instagram re-encoding.
    """

    def __init__(self, quality_range: tuple = (30, 95), p: float = 0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

    def __repr__(self):
        return f"{self.__class__.__name__}(quality={self.quality_range}, p={self.p})"


class RealisticPostProcessing:
    """
    Simulate real-world image sharing pipeline:
    resize → JPEG compress → optional sharpen.
    Mimics what happens when an image is shared via social media.
    """

    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        w, h = img.size

        # Step 1: Resize (simulate social media downscaling)
        scale = random.uniform(0.5, 0.9)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)
        img = img.resize((w, h), Image.LANCZOS)  # Scale back

        # Step 2: JPEG recompression at lower quality
        quality = random.randint(40, 80)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        img = Image.open(buffer).convert("RGB")

        return img

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p})"


# ═══════════════════════════════════════════════════════════════
#   [ADDITION 4] OSN ROBUSTNESS CURRICULUM
# ═══════════════════════════════════════════════════════════════

class OSNCurriculum:
    """
    Progressive Online Social Network robustness augmentation.

    3 stages that ramp in difficulty:
        Stage 0 (ep 0-9):   Mild JPEG (q=60-95) + light resize
        Stage 1 (ep 10-24): Heavy social-media chains (resize→compress→resize)
        Stage 2 (ep 25+):   Double-compression + screenshot-like degradation

    This models real-world sharing: WhatsApp/Instagram/Facebook don't just
    apply "one JPEG." They resize → recompress → strip metadata → sometimes
    resave, creating compound degradation that standard detectors miss.
    """

    def __init__(self, stage: int = 0, p: float = 0.5):
        self.stage = stage
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img

        if self.stage == 0:
            return self._stage_0(img)
        elif self.stage == 1:
            return self._stage_1(img)
        else:
            return self._stage_2(img)

    def _stage_0(self, img):
        """Mild: single JPEG + optional light resize."""
        w, h = img.size

        # Light resize (90-100% of original)
        if random.random() < 0.3:
            scale = random.uniform(0.9, 1.0)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            img = img.resize((w, h), Image.LANCZOS)

        # Mild JPEG
        quality = random.randint(60, 95)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def _stage_1(self, img):
        """Heavy: social-media chain (resize → compress → resize)."""
        w, h = img.size

        # Step 1: Downscale (simulates platform resize)
        scale = random.uniform(0.5, 0.8)
        small_w, small_h = int(w * scale), int(h * scale)
        img = img.resize((small_w, small_h), Image.LANCZOS)

        # Step 2: JPEG at medium-low quality (simulates platform compression)
        quality = random.randint(40, 75)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

        # Step 3: Upscale back (simulates viewing at original window size)
        img = img.resize((w, h), Image.LANCZOS)

        # Step 4: Optional sharpening (some platforms sharpen after resize)
        if random.random() < 0.3:
            from PIL import ImageFilter
            img = img.filter(ImageFilter.SHARPEN)

        return img

    def _stage_2(self, img):
        """Extreme: double-compression + screenshot-like degradation."""
        w, h = img.size

        # First compression (original save)
        q1 = random.randint(70, 95)
        buf1 = io.BytesIO()
        img.save(buf1, format="JPEG", quality=q1)
        buf1.seek(0)
        img = Image.open(buf1).convert("RGB")

        # Resize chain (share → view → download)
        scale = random.uniform(0.4, 0.7)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        img = img.resize((w, h), Image.LANCZOS)

        # Second compression at lower quality (re-save)
        q2 = random.randint(30, 65)
        buf2 = io.BytesIO()
        img.save(buf2, format="JPEG", quality=q2)
        buf2.seek(0)
        img = Image.open(buf2).convert("RGB")

        # Screenshot-like: slight color shift + possible gamma change
        if random.random() < 0.2:
            import numpy as np
            arr = np.array(img, dtype=np.float32)
            # Slight brightness shift
            arr = arr * random.uniform(0.95, 1.05)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)

        return img


# ═══════════════════════════════════════════════════════════════
#   V2.1+ DUAL TRANSFORMS (Shared Geometry + OSN Curriculum)
# ═══════════════════════════════════════════════════════════════

class DualTransformV2:
    """
    Training transform that returns (x_forensic, x_clip) from one PIL image.

    CRITICAL: Both tensors see the SAME geometric augmentation
    (crop, flip) applied to the source image BEFORE branching.

    Pipeline:
        PIL image
            → Shared geometric (RandomResizedCrop, HorizontalFlip)
            → Branch A: forensic color augs + OSN curriculum → ImageNet normalize
            → Branch B: CLIP resize/crop → CLIP normalize
    """

    def __init__(self, forensic_size: int = 384, use_clip: bool = True,
                 osn_stage: int = 0):
        self.use_clip = use_clip
        self.osn_stage = osn_stage
        self.osn = OSNCurriculum(stage=osn_stage, p=0.5)

        # Shared geometric augmentation (applied once to PIL image)
        self.shared_geo = transforms.Compose([
            transforms.RandomResizedCrop(
                forensic_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ])

        # ── Forensic branch (color/compression, NO more geometry) ──
        self.forensic_color = transforms.Compose([
            transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02
            ),
            RandomJPEGCompression(quality_range=(30, 95), p=0.5),
            RealisticPostProcessing(p=0.2),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))],
                p=0.15,
            ),
        ])
        self.forensic_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # ── CLIP branch (resize + CLIP normalization only) ─────────
        if use_clip:
            self.clip_transform = transforms.Compose([
                transforms.Resize(CLIP_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(CLIP_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ])

    def __call__(self, img: Image.Image):
        # Step 1: Shared geometry (both branches see same crop/flip)
        img_geo = self.shared_geo(img)

        # Step 2a: Forensic branch (color augs + OSN + ImageNet normalize)
        img_forensic = self.forensic_color(img_geo)
        # Apply OSN curriculum (progressive post-processing degradation)
        img_forensic = self.osn(img_forensic)
        x_forensic = self.forensic_tensor(img_forensic)

        # Step 2b: CLIP branch (resize + CLIP normalize, no color aug, no OSN)
        if self.use_clip:
            x_clip = self.clip_transform(img_geo)
        else:
            x_clip = None

        return x_forensic, x_clip


class DualValTransformV2:
    """
    Deterministic val/test/inference transform.
    No random augmentation — deterministic resize + center crop.
    Both branches see the exact same view.
    """

    def __init__(self, forensic_size: int = 384, use_clip: bool = True):
        self.use_clip = use_clip

        # Deterministic geometry
        self.resize_crop = transforms.Compose([
            transforms.Resize(
                int(forensic_size * 1.143),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(forensic_size),
        ])
        self.forensic_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        if use_clip:
            self.clip_transform = transforms.Compose([
                transforms.Resize(CLIP_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(CLIP_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ])

    def __call__(self, img: Image.Image):
        img_geo = self.resize_crop(img)

        x_forensic = self.forensic_tensor(img_geo)

        if self.use_clip:
            x_clip = self.clip_transform(img_geo)
        else:
            x_clip = None

        return x_forensic, x_clip


# ═══════════════════════════════════════════════════════════════
#   PUBLIC API
# ═══════════════════════════════════════════════════════════════

def get_train_transforms(image_size: int = 384, use_clip: bool = True,
                         osn_stage: int = 0):
    """Training transforms for v2.1+ (shared geo → forensic + CLIP + OSN curriculum)."""
    return DualTransformV2(forensic_size=image_size, use_clip=use_clip,
                           osn_stage=osn_stage)


def get_val_transforms(image_size: int = 384, use_clip: bool = True):
    """Deterministic validation / inference transforms for v2.1."""
    return DualValTransformV2(forensic_size=image_size, use_clip=use_clip)


def get_mask_transforms(image_size: int = 384) -> transforms.Compose:
    """
    Mask transforms — same geometry as training transforms.
    Uses nearest-neighbor interpolation to preserve binary values.
    The dataset's __getitem__ re-seeds RNG to ensure spatial alignment.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
    ])


def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Reverse ImageNet normalization for visualization."""
    import torch
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean

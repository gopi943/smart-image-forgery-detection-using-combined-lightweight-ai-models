"""
Input Validation Module.

Every image entering the pipeline passes strict validation:
format check, corruption detection, RGB conversion, resolution limits, memory guards.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PIL import Image, UnidentifiedImageError


@dataclass
class ValidationResult:
    """Result of image validation."""
    valid: bool
    image: Optional[Image.Image] = None
    errors: List[str] = field(default_factory=list)
    original_size: Optional[Tuple[int, int]] = None
    format: Optional[str] = None


class ImageValidator:
    """Production-grade input validation for forensic pipeline."""

    def __init__(
        self,
        supported_formats: List[str] = None,
        max_resolution: int = 4096,
        max_memory_mb: float = 500.0,
    ):
        self.supported_formats = supported_formats or [".jpg", ".jpeg", ".png"]
        self.max_resolution = max_resolution
        self.max_memory_mb = max_memory_mb

    def validate(self, image_path: str) -> ValidationResult:
        """
        Validate an image file for the forensic pipeline.

        Checks:
            1. File exists
            2. Supported format (extension)
            3. File integrity (can be opened by Pillow)
            4. RGB conversion (RGBA, L, CMYK → RGB)
            5. Resolution limits
            6. Memory guard

        Returns:
            ValidationResult with valid flag, processed image, and any errors.
        """
        errors = []

        # 1. File exists
        if not os.path.isfile(image_path):
            return ValidationResult(valid=False, errors=[f"File not found: {image_path}"])

        # 2. Format check
        ext = os.path.splitext(image_path)[1].lower()
        if ext not in self.supported_formats:
            return ValidationResult(
                valid=False,
                errors=[f"Unsupported format '{ext}'. Supported: {self.supported_formats}"],
            )

        # 3. File integrity
        try:
            img = Image.open(image_path)
            img.load()  # Force full load to detect truncation
        except (UnidentifiedImageError, OSError, IOError) as e:
            return ValidationResult(
                valid=False, errors=[f"Corrupt or unreadable file: {e}"]
            )

        original_size = img.size  # (width, height)
        fmt = img.format

        # 4. RGB conversion
        if img.mode != "RGB":
            try:
                img = img.convert("RGB")
            except Exception as e:
                return ValidationResult(
                    valid=False,
                    errors=[f"Failed to convert from {img.mode} to RGB: {e}"],
                )

        # 5. Resolution check
        w, h = img.size
        if w > self.max_resolution or h > self.max_resolution:
            errors.append(
                f"Resolution {w}×{h} exceeds max {self.max_resolution}px. "
                "Image will be rejected."
            )
            return ValidationResult(
                valid=False, errors=errors, original_size=original_size, format=fmt
            )

        # 6. Memory guard (estimate: W × H × 3 channels × 4 bytes float32)
        estimated_mb = (w * h * 3 * 4) / (1024 * 1024)
        if estimated_mb > self.max_memory_mb:
            errors.append(
                f"Estimated tensor size {estimated_mb:.1f}MB exceeds "
                f"limit {self.max_memory_mb}MB."
            )
            return ValidationResult(
                valid=False, errors=errors, original_size=original_size, format=fmt
            )

        return ValidationResult(
            valid=True, image=img, original_size=original_size, format=fmt
        )

    def validate_batch(self, image_paths: List[str]) -> List[ValidationResult]:
        """Validate a list of image paths."""
        return [self.validate(p) for p in image_paths]

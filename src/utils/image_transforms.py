"""
Image transformation utilities for the 4 experimental visual conditions:
1. Text-Only (No image)
2. Text + Correct Image
3. Text + Mismatched Image (Adversarial control from another comic)
4. Text + Noise / Blank Image
"""

import os
import random
import zlib
from typing import List, Optional
import numpy as np
from PIL import Image


def load_image(image_path: str) -> Image.Image:
    """Safely loads an image in RGB mode."""
    return Image.open(image_path).convert("RGB")


def generate_gaussian_noise_image(reference_image: Image.Image, mean: float = 128.0, std: float = 64.0, seed: Optional[int] = None) -> Image.Image:
    """Generates an isotropic Gaussian noise image matching the dimensions of the reference image."""
    width, height = reference_image.size
    noise = np.random.default_rng(seed).normal(loc=mean, scale=std, size=(height, width, 3))
    noise = np.clip(noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noise)


def generate_blank_image(reference_image: Image.Image, color: tuple = (128, 128, 128)) -> Image.Image:
    """Generates a solid neutral gray blank image matching the reference dimensions."""
    return Image.new("RGB", reference_image.size, color=color)


def stable_seed(unit_id: str, seed: int = 42) -> int:
    """Derives a per-unit seed that is identical across runs and machines."""
    return zlib.crc32(f"{seed}:{unit_id}".encode("utf-8"))


def sample_mismatched_image(
    unit_id: str,
    current_image_path: Optional[str],
    all_image_paths: List[str],
    seed: int = 42
) -> str:
    """
    Selects a reproducible mismatched image, varying per unit.
    Prefers images from another directory (another story); otherwise uses a
    different image from the same directory. Never returns the unit's own image.
    """
    def norm(path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    current = norm(current_image_path) if current_image_path else ""
    candidates = sorted(p for p in all_image_paths if norm(p) != current)
    if not candidates:
        raise ValueError("Insufficient image candidate pool for mismatched sampling.")
    other_story = [p for p in candidates if os.path.dirname(norm(p)) != os.path.dirname(current)]
    return random.Random(stable_seed(unit_id, seed)).choice(other_story or candidates)

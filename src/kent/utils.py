"""Utility functions for KENT."""

import random

import numpy as np
import torch


def seed_experiment(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_image_from_file(image_path: str) -> torch.Tensor:
    """Load an image as an RGB float tensor of shape (C, H, W) in [0, 1]."""
    import torchvision.transforms as transforms
    from PIL import Image
    
    img = Image.open(image_path).convert("RGB")
    transform = transforms.ToTensor()
    return transform(img)

import cv2
import numpy as np
import torch
import torchvision

from PIL import Image, ImageOps
from torch import nn
from torchvision.transforms import Compose, Normalize, ToTensor
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


class FeatureExtractor:

    # Bump when weights, preprocessing, or feature extraction changes.
    CACHE_VERSION = (
        f"mobilenet-v3-small-imagenet1k-v1-letterbox-features-v2-"
        f"{torch.__version__}-{torchvision.__version__}"
    )

    def __init__(self):

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1

        model = mobilenet_v3_small(weights=weights)

        model.classifier = nn.Identity()

        self.model = model.eval()
        settings = weights.transforms()
        self.image_size = settings.crop_size[0]
        self.background = tuple(round(value * 255) for value in settings.mean)
        self.preprocess = Compose([
            ToTensor(),
            Normalize(mean=settings.mean, std=settings.std)
        ])

    @staticmethod
    def prepare_image(
            image: np.ndarray,
            size: int = 224,
            background: tuple[int, int, int] = (124, 116, 104)
    ) -> Image.Image:
        """Convert BGR to RGB and fit the whole crop without stretching/cutting it."""
        if (image is None or image.size == 0 or image.ndim != 3
                or image.shape[2] != 3):
            raise ValueError("Expected a nonempty three-channel BGR object image")
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return ImageOps.pad(
            Image.fromarray(rgb_image), (size, size),
            method=Image.Resampling.BILINEAR, color=background
        )

    def extract(
            self,
            image: np.ndarray
    ) -> np.ndarray:

        pil_image = self.prepare_image(image, self.image_size, self.background)

        tensor = self.preprocess(
            pil_image
        ).unsqueeze(0)

        with torch.inference_mode():
            features = self.model(tensor)

        vector = features.squeeze(0).cpu().numpy()

        norm = np.linalg.norm(vector)

        if norm == 0:
            raise ValueError("Empty feature vector")

        return vector / norm

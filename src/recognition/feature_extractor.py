import cv2
import numpy as np
import torch
import torchvision

from PIL import Image
from torch import nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)


class FeatureExtractor:

    # Bump when weights, preprocessing, or feature extraction changes.
    CACHE_VERSION = (
        f"mobilenet-v3-small-imagenet1k-v1-features-v1-"
        f"{torch.__version__}-{torchvision.__version__}"
    )

    def __init__(self):

        weights = MobileNet_V3_Small_Weights.DEFAULT

        model = mobilenet_v3_small(weights=weights)

        model.classifier = nn.Identity()

        self.model = model.eval()
        self.preprocess = weights.transforms()

    def extract(
            self,
            image: np.ndarray
    ) -> np.ndarray:

        if image is None or image.size == 0:
            raise ValueError("Invalid object image")

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb_image)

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

import numpy as np


class SimilarityMatcher:

    @staticmethod
    def cosine_similarity(
            first: np.ndarray,
            second: np.ndarray
    ) -> float:

        denominator = (
                np.linalg.norm(first)
                * np.linalg.norm(second)
        )

        if denominator == 0:
            return 0.0

        similarity = np.dot(first, second) / denominator

        return float(np.clip(similarity, -1.0, 1.0))

    def compare(
            self,
            detected_features: np.ndarray,
            reference_features: list[np.ndarray]
    ) -> float:

        if not reference_features:
            raise ValueError("No registered target features")

        similarities = [
            self.cosine_similarity(
                detected_features,
                reference
            )
            for reference in reference_features
        ]

        return max(similarities)

from abc import ABC, abstractmethod

import numpy as np


class CameraController(ABC):

    @abstractmethod
    def start(self) -> None:
        pass

    @abstractmethod
    def read(self) -> np.ndarray | None:
        pass

    @abstractmethod
    def close(self) -> None:
        pass

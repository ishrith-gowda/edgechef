"""hazard detector: TensorRT-based CV detector for kitchen safety events."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class HazardClass(str, Enum):
    """kitchen hazard categories output by the CV detector."""

    SMOKE = "smoke"
    FIRE = "fire"
    BOILOVER = "boilover"
    EMPTY_PAN = "empty_pan"


@dataclass
class DetectionResult:
    """result from one hazard detection inference pass."""

    hazard: HazardClass
    confidence: float
    timestamp: float


class BaseHazardDetector(ABC):
    """abstract base for hazard detectors."""

    @abstractmethod
    def detect(self, frame: Any) -> DetectionResult | None:
        """run inference on a frame and return a detection if confidence exceeds threshold.

        args:
            frame: bgr numpy ndarray from opencv

        returns:
            DetectionResult if a hazard is detected above threshold, else None
        """


class TensorRTHazardDetector(BaseHazardDetector):
    """runs a TensorRT engine exported from Edge Impulse for hazard classification.

    the engine is expected to accept a pre-processed (resized, normalised)
    float32 image tensor and output a softmax probability vector with one
    score per HazardClass (in the order defined by CLASSES).

    args:
        engine_path: path to the .engine file
        confidence_threshold: minimum confidence to report a detection
        input_size: (height, width) the engine was compiled for
    """

    CLASSES = [
        HazardClass.SMOKE,
        HazardClass.FIRE,
        HazardClass.BOILOVER,
        HazardClass.EMPTY_PAN,
    ]

    def __init__(
        self,
        engine_path: str | Path,
        confidence_threshold: float = 0.8,
        input_size: tuple[int, int] = (224, 224),
    ) -> None:
        self._engine_path = Path(engine_path)
        self._threshold = confidence_threshold
        self._input_size = input_size
        self._engine: Any = None
        self._context: Any = None
        self._initialized = False

    def _initialize(self) -> None:
        """lazy-load TensorRT runtime and deserialize the engine."""
        try:
            import tensorrt as trt  # noqa: PLC0415
            import pycuda.autoinit  # noqa: PLC0415, F401
            import pycuda.driver as cuda  # noqa: PLC0415
        except ImportError as e:
            raise RuntimeError(
                "TensorRT and pycuda are required for TensorRTHazardDetector. "
                "Ensure you are running on a Jetson with JetPack installed."
            ) from e

        if not self._engine_path.exists():
            raise FileNotFoundError(
                f"TensorRT engine not found: {self._engine_path}. "
                "Export the hazard detector engine from Edge Impulse and place it at this path."
            )

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(self._engine_path, "rb") as f:
            self._engine = runtime.deserialize_cuda_engine(f.read())
        self._context = self._engine.create_execution_context()
        self._cuda = cuda
        self._initialized = True

    def detect(self, frame: Any) -> DetectionResult | None:
        """run TensorRT inference on the frame.

        args:
            frame: bgr numpy ndarray (h, w, 3)

        returns:
            DetectionResult if a hazard exceeds confidence threshold, else None
        """
        if not self._initialized:
            self._initialize()

        import numpy as np  # noqa: PLC0415
        import cv2  # noqa: PLC0415

        # preprocess: resize + normalise to [0, 1] float32 CHW
        h, w = self._input_size
        resized = cv2.resize(frame, (w, h)).astype(np.float32) / 255.0
        # bgr → rgb, hwc → chw
        chw = resized[:, :, ::-1].transpose(2, 0, 1)
        input_tensor = np.ascontiguousarray(chw[np.newaxis])  # (1, 3, h, w)

        # allocate host/device buffers
        bindings = []
        outputs = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            dtype = self._engine.get_tensor_dtype(name)
            shape = self._engine.get_tensor_shape(name)
            size = int(np.prod(shape))
            np_dtype = np.float32 if dtype.name == "FLOAT" else np.int32
            host_buf = self._cuda.pagelocked_empty(size, np_dtype)
            dev_buf = self._cuda.mem_alloc(host_buf.nbytes)
            bindings.append(int(dev_buf))
            if self._engine.get_tensor_mode(name).name == "INPUT":
                np.copyto(host_buf, input_tensor.ravel())
                self._cuda.memcpy_htod(dev_buf, host_buf)
            else:
                outputs.append((host_buf, dev_buf))

        self._context.execute_v2(bindings)

        for host_buf, dev_buf in outputs:
            self._cuda.memcpy_dtoh(host_buf, dev_buf)

        probs = outputs[0][0]
        best_idx = int(np.argmax(probs))
        best_conf = float(probs[best_idx])

        if best_conf < self._threshold or best_idx >= len(self.CLASSES):
            return None

        return DetectionResult(
            hazard=self.CLASSES[best_idx],
            confidence=best_conf,
            timestamp=time.time(),
        )


class MockHazardDetector(BaseHazardDetector):
    """stub detector for testing and offline development.

    cycles through a user-supplied sequence of detections (or None).

    args:
        sequence: list of (HazardClass, confidence) tuples or None entries.
            None means no hazard detected on that call.
        confidence_threshold: minimum confidence to report (applied to sequence values)
    """

    def __init__(
        self,
        sequence: list[tuple[HazardClass, float] | None] | None = None,
        confidence_threshold: float = 0.8,
    ) -> None:
        self._sequence = sequence or []
        self._threshold = confidence_threshold
        self._index = 0

    def detect(self, frame: Any) -> DetectionResult | None:  # noqa: ARG002
        if not self._sequence:
            return None

        entry = self._sequence[self._index % len(self._sequence)]
        self._index += 1

        if entry is None:
            return None

        hazard, confidence = entry
        if confidence < self._threshold:
            return None

        return DetectionResult(
            hazard=hazard,
            confidence=confidence,
            timestamp=time.time(),
        )

"""OpenVINO gaze-estimation-adas-0002 adapter using MediaPipe eye crops."""

from dataclasses import dataclass
from math import atan2, degrees, isfinite
from pathlib import Path

from .eye import extract_eye_patch


@dataclass(frozen=True)
class GazeEstimate:
    """Camera-relative three-dimensional gaze direction and angular form."""

    vector_x: float
    vector_y: float
    vector_z: float
    yaw_degrees: float
    pitch_degrees: float


class OpenVINOGazeEstimator:
    """Run the official three-input Open Model Zoo gaze estimator."""

    def __init__(self, model_path: Path, device: str = "CPU"):
        if not model_path.is_file():
            raise FileNotFoundError(f"Gaze model not found: {model_path}")
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(model_path.resolve()))
        inputs = {item.any_name: item for item in model.inputs}
        required = {"left_eye_image", "right_eye_image", "head_pose_angles"}
        if set(inputs) != required:
            raise ValueError(f"Unsupported gaze model inputs: {sorted(inputs)}")
        for name in ("left_eye_image", "right_eye_image"):
            if list(inputs[name].shape) != [1, 3, 60, 60]:
                raise ValueError(f"Unsupported {name} shape: {list(inputs[name].shape)}")
        if list(inputs["head_pose_angles"].shape) != [1, 3]:
            raise ValueError("Unsupported gaze head-pose input shape")
        self.compiled = core.compile_model(model, device)
        self.output = self.compiled.output("gaze_vector")

    @staticmethod
    def _blob(patch):
        import cv2
        import numpy as np

        image = cv2.resize(patch, (60, 60), interpolation=cv2.INTER_LINEAR)
        return np.transpose(image, (2, 0, 1))[None].astype(np.float32)

    @staticmethod
    def decode(vector) -> GazeEstimate:
        """Convert the model's camera coordinate vector to yaw/pitch degrees."""
        import numpy as np

        values = np.asarray(vector, dtype=float).reshape(-1)
        if values.size != 3 or not np.isfinite(values).all():
            raise RuntimeError("Gaze model returned an invalid vector")
        x, y, z = (float(value) for value in values)
        norm = float(np.linalg.norm(values))
        if norm < 1e-6:
            raise RuntimeError("Gaze model returned a zero vector")
        x, y, z = x / norm, y / norm, z / norm
        # The OMZ forward-looking vectors point toward negative Z. Convert that
        # camera coordinate to a zero-centred forward angle before thresholding.
        # Signed values remain available for directional diagnostics.
        yaw = degrees(atan2(x, -z))
        pitch = degrees(atan2(y, (x * x + z * z) ** .5))
        if not all(isfinite(value) for value in (yaw, pitch)):
            raise RuntimeError("Gaze model returned non-finite angles")
        return GazeEstimate(x, y, z, yaw, pitch)

    def predict(self, frame, points, head_pose) -> GazeEstimate | None:
        from .vision import LEFT_EYE, RIGHT_EYE
        import numpy as np

        if points is None or head_pose is None or len(head_pose) != 3:
            return None
        if not all(isfinite(float(value)) for value in head_pose):
            return None
        left = extract_eye_patch(frame, points, LEFT_EYE, padding=2.2)
        right = extract_eye_patch(frame, points, RIGHT_EYE, padding=2.2)
        if left is None or right is None:
            return None
        inputs = {
            "left_eye_image": self._blob(left),
            "right_eye_image": self._blob(right),
            "head_pose_angles": np.asarray(head_pose, dtype=np.float32).reshape(1, 3),
        }
        return self.decode(self.compiled(inputs)[self.output])

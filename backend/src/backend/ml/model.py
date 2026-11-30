from pathlib import Path

import numpy as np
import onnxruntime as ort

# Pre-argmax class scores, exposed by scripts/add_logits_output.py
LOGITS_OUTPUT = "permute_1/transpose:0"


class FloodModel:
    def __init__(self, model_path: Path) -> None:
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        """(N, 3, 512, 512) float32 -> (N, 512, 512) float32 flood probability."""
        (logits,) = self.session.run([LOGITS_OUTPUT], {self.input_name: batch})
        shifted = logits - logits.max(axis=-1, keepdims=True)  # numerical stability
        exp = np.exp(shifted)
        return exp[..., 1] / exp.sum(axis=-1)  # class 1 = flood

    def predict(self, batch: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """(N, 3, 512, 512) -> (N, 512, 512) uint8, 1 where flood probability >= threshold."""
        return (self.predict_proba(batch) >= threshold).astype(np.uint8)
"""Create models/resnet18_logits.onnx: the same model, plus the pre-argmax class scores.

Usage: uv run python scripts/add_logits_output.py
"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from backend.core.config import PROJECT_DIR

SRC = PROJECT_DIR / "models" / "resnet18.onnx"
DST = PROJECT_DIR / "models" / "resnet18_logits.onnx"
LOGITS_TENSOR = "permute_1/transpose:0"  # the tensor that feeds ArgMax

model = onnx.load(SRC)
model.graph.output.append(
    helper.make_tensor_value_info(LOGITS_TENSOR, TensorProto.FLOAT, [None, 512, 512, 2])
)
onnx.checker.check_model(model)
onnx.save(model, DST)

# Sanity check: the new output must agree with the original argmax output.
session = ort.InferenceSession(str(DST), providers=["CPUExecutionProvider"])
dummy = np.random.default_rng(0).normal(size=(1, 3, 512, 512)).astype(np.float32)
argmax, logits = session.run(["argmax_1", LOGITS_TENSOR], {session.get_inputs()[0].name: dummy})
print("logits shape:", logits.shape)
print("agrees with argmax output:", bool((logits.argmax(axis=-1) == argmax[..., 0]).all()))
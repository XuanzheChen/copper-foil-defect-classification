"""Export the copper-foil classifier to ONNX and verify CPU numerics."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .inference import load_classifier


def export(checkpoint_path, output, class_count):
    torch.manual_seed(20261105)
    model = load_classifier(checkpoint_path, class_count)

    example = torch.randn(1, 3, 200, 200, dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        output,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(output))

    with torch.inference_mode():
        torch_output = model(example).cpu().numpy()
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    onnx_output = session.run(["logits"], {"input": example.numpy()})[0]
    max_abs_error = float(np.max(np.abs(torch_output - onnx_output)))
    if int(torch_output.argmax(1)[0]) != int(onnx_output.argmax(1)[0]):
        raise RuntimeError("ONNX verification failed: top-1 class differs from PyTorch")
    if not np.isfinite(max_abs_error) or max_abs_error > 1e-4:
        raise RuntimeError(f"ONNX verification failed: max_abs_error={max_abs_error:.8g}")

    print(f"ONNX model: {output}")
    print(f"Model size: {output.stat().st_size / (1024 * 1024):.1f} MB")
    print(f"Maximum absolute logit error: {max_abs_error:.8g}")
    print("ONNX export and CPU verification passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("class_count", type=int)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.class_count)

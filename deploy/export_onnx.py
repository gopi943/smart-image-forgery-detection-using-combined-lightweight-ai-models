"""
Export a v2.1 checkpoint to ONNX.

Exports the two evidence heads, auxiliary tamper head, and localization mask
using the exact architecture stored in the checkpoint.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.runtime_v2 import load_model_bundle


class ONNXExportWrapper(nn.Module):
    """Strip non-tensor extras from the model output for ONNX export."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, clip_image=None):
        cm_logit, sp_logit, tamper_logit, mask, _ = self.model(image, clip_image)
        if tamper_logit is None:
            tamper_logit = image.new_zeros((image.shape[0], 1))
        if mask is None:
            mask = image.new_zeros((image.shape[0], 1, image.shape[2], image.shape[3]))
        return cm_logit, sp_logit, tamper_logit, mask


def export_to_onnx(checkpoint_path: str, output_path: str):
    """Export a trained ForensicNet v2.1 checkpoint to ONNX."""
    model, cfg, _, _, resolved_checkpoint = load_model_bundle(checkpoint_path)
    wrapper = ONNXExportWrapper(model).cpu().eval()

    dummy_image = torch.randn(1, 3, cfg.image_size, cfg.image_size)
    dummy_inputs = (dummy_image,)
    input_names = ["image"]
    dynamic_axes = {
        "image": {0: "batch_size"},
        "cm_logit": {0: "batch_size"},
        "sp_logit": {0: "batch_size"},
        "tamper_logit": {0: "batch_size"},
        "mask": {0: "batch_size"},
    }

    if cfg.use_clip:
        dummy_clip = torch.randn(1, 3, 224, 224)
        dummy_inputs = (dummy_image, dummy_clip)
        input_names.append("clip_image")
        dynamic_axes["clip_image"] = {0: "batch_size"}

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy_inputs,
        output_path,
        opset_version=cfg.onnx_opset,
        input_names=input_names,
        output_names=["cm_logit", "sp_logit", "tamper_logit", "mask"],
        dynamic_axes=dynamic_axes,
    )

    model_size = os.path.getsize(output_path) / 1e6
    print(f"Exported ONNX model to {output_path} ({model_size:.1f} MB)")
    print(f"  Checkpoint: {resolved_checkpoint}")
    print(f"  Inputs: {input_names}")
    print(f"  Resolution: {cfg.image_size}")
    print(f"  CLIP enabled: {cfg.use_clip}")

    try:
        import onnx

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model validation passed")
    except ImportError:
        print("[WARN] onnx package not installed, skipping validation")

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(output_path)
        ort_inputs = {"image": dummy_image.numpy()}
        if cfg.use_clip:
            ort_inputs["clip_image"] = dummy_clip.numpy()
        ort_outputs = session.run(None, ort_inputs)

        with torch.no_grad():
            pt_outputs = wrapper(*dummy_inputs)

        output_labels = ["cm_logit", "sp_logit", "tamper_logit", "mask"]
        for idx, label in enumerate(output_labels):
            max_diff = np.abs(pt_outputs[idx].numpy() - ort_outputs[idx]).max()
            print(f"PyTorch vs ONNX max diff for {label}: {max_diff:.6f}")

        print("\nBenchmarking...")
        n_runs = 30

        t0 = time.perf_counter()
        for _ in range(n_runs):
            with torch.no_grad():
                wrapper(*dummy_inputs)
        pt_ms = (time.perf_counter() - t0) / n_runs * 1000

        t0 = time.perf_counter()
        for _ in range(n_runs):
            session.run(None, ort_inputs)
        ort_ms = (time.perf_counter() - t0) / n_runs * 1000

        print(f"PyTorch CPU:      {pt_ms:.1f}ms / inference")
        print(f"ONNX Runtime CPU: {ort_ms:.1f}ms / inference")
        print(f"Speedup:          {pt_ms / ort_ms:.2f}x")
    except ImportError:
        print("[WARN] onnxruntime not installed, skipping comparison")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export v2.1 checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
        args.output = os.path.join("exports", f"{stem}.onnx")

    export_to_onnx(args.checkpoint, args.output)


if __name__ == "__main__":
    main()

"""
ONNX quantization utilities for the v2.1 deployment path.

Supports dynamic and static INT8 quantization and auto-detects whether the
exported model expects a CLIP side input.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def quantize_dynamic(onnx_path: str, output_path: str):
    """Apply dynamic weight quantization to an ONNX model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=onnx_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
    )

    orig_size = os.path.getsize(onnx_path) / 1e6
    quant_size = os.path.getsize(output_path) / 1e6
    print("Dynamic quantization complete:")
    print(f"  Original:   {orig_size:.1f} MB")
    print(f"  Quantized:  {quant_size:.1f} MB")
    print(f"  Reduction:  {(1 - quant_size / orig_size) * 100:.1f}%")
    return output_path


def _inspect_onnx_inputs(onnx_path: str) -> List[Tuple[str, List[int | None]]]:
    import onnx

    model = onnx.load(onnx_path)
    inputs = []
    for value in model.graph.input:
        dims = []
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_value") and dim.dim_value > 0:
                dims.append(int(dim.dim_value))
            else:
                dims.append(None)
        inputs.append((value.name, dims))
    return inputs


def quantize_static_int8(
    onnx_path: str,
    output_path: str,
    calibration_data_dir: str | None = None,
    image_size: int = 384,
    max_samples: int = 100,
):
    """Apply static INT8 quantization using real images when available."""
    import numpy as np
    from PIL import Image
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from data.transforms import get_val_transforms

    input_specs = _inspect_onnx_inputs(onnx_path)
    image_name, image_shape = input_specs[0]
    clip_name = None
    clip_shape = None
    if len(input_specs) > 1:
        clip_name, clip_shape = input_specs[1]

    class ForensicCalibrationReader(CalibrationDataReader):
        def __init__(self):
            self.samples = []
            self.idx = 0
            transform = get_val_transforms(
                image_size=image_size,
                use_clip=clip_name is not None,
            )

            if calibration_data_dir and os.path.isdir(calibration_data_dir):
                count = 0
                for root, _, files in os.walk(calibration_data_dir):
                    for file_name in sorted(files):
                        if not file_name.lower().endswith(
                            (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
                        ):
                            continue
                        try:
                            image = Image.open(
                                os.path.join(root, file_name)
                            ).convert("RGB")
                            x_forensic, x_clip = transform(image)
                            sample = {image_name: x_forensic.unsqueeze(0).numpy()}
                            if clip_name is not None and x_clip is not None:
                                sample[clip_name] = x_clip.unsqueeze(0).numpy()
                            self.samples.append(sample)
                            count += 1
                            if count >= max_samples:
                                break
                        except Exception:
                            continue
                    if count >= max_samples:
                        break

            if not self.samples:
                fallback = {
                    image_name: np.random.randn(
                        1,
                        image_shape[1] or 3,
                        image_shape[2] or image_size,
                        image_shape[3] or image_size,
                    ).astype(np.float32)
                }
                if clip_name is not None:
                    fallback[clip_name] = np.random.randn(
                        1,
                        clip_shape[1] or 3,
                        clip_shape[2] or 224,
                        clip_shape[3] or 224,
                    ).astype(np.float32)
                self.samples = [fallback.copy() for _ in range(min(max_samples, 50))]

        def get_next(self) -> Dict[str, np.ndarray] | None:
            if self.idx >= len(self.samples):
                return None
            item = self.samples[self.idx]
            self.idx += 1
            return item

    reader = ForensicCalibrationReader()

    quantize_static(
        model_input=onnx_path,
        model_output=output_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    orig_size = os.path.getsize(onnx_path) / 1e6
    quant_size = os.path.getsize(output_path) / 1e6
    print("Static INT8 quantization complete:")
    print(f"  Original:   {orig_size:.1f} MB")
    print(f"  Quantized:  {quant_size:.1f} MB")
    print(f"  Reduction:  {(1 - quant_size / orig_size) * 100:.1f}%")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Quantize an ONNX model")
    parser.add_argument("--input", type=str, required=True, help="ONNX model path")
    parser.add_argument(
        "--mode",
        type=str,
        default="dynamic",
        choices=["dynamic", "static_int8"],
    )
    parser.add_argument(
        "--calibration-data",
        type=str,
        default=None,
        help="Directory of calibration images for static INT8",
    )
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        stem = os.path.splitext(args.input)[0]
        args.output = f"{stem}_{args.mode}.onnx"

    if args.mode == "dynamic":
        quantize_dynamic(args.input, args.output)
    else:
        quantize_static_int8(
            args.input,
            args.output,
            calibration_data_dir=args.calibration_data,
            image_size=args.image_size,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()

"""
TFLite Export — Convert ONNX model to TensorFlow Lite format.

For Android/iOS mobile deployment.
Supports FP16 and INT8 quantization for optimal mobile performance.

Usage:
    python deploy/export_tflite.py --input exports/forensic_net.onnx
    python deploy/export_tflite.py --input exports/student.onnx --fp16
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_tflite(onnx_path: str, output_path: str, quantize_fp16: bool = True):
    """
    Convert ONNX model → TensorFlow SavedModel → TFLite.

    Args:
        onnx_path: Path to ONNX model
        output_path: Output .tflite path
        quantize_fp16: If True, use FP16 quantization (default)
    """
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install: pip install onnx-tf tensorflow")
        return None

    print(f"Converting {onnx_path} → TFLite...")

    # Step 1: ONNX → TF SavedModel
    saved_model_dir = output_path.replace(".tflite", "_saved_model")
    onnx_model = onnx.load(onnx_path)
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(saved_model_dir)
    print(f"  ✓ TF SavedModel exported to {saved_model_dir}")

    # Step 2: TF SavedModel → TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

    if quantize_fp16:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print("  Quantization: FP16")
    else:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        print("  Quantization: Dynamic (default)")

    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"  ✓ TFLite model saved to {output_path} ({size_mb:.1f} MB)")

    # Step 3: Validate
    try:
        interpreter = tf.lite.Interpreter(model_path=output_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        print(f"\n  Input:  {input_details[0]['shape']} ({input_details[0]['dtype']})")
        print(f"  Output: {output_details[0]['shape']} ({output_details[0]['dtype']})")
        print("  TFLite validation passed ✓")
    except Exception as e:
        print(f"  [WARN] Validation failed: {e}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export ONNX to TFLite")
    parser.add_argument("--input", type=str, required=True, help="ONNX model path")
    parser.add_argument("--output", type=str, default=None, help="TFLite output path")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 quantization")
    args = parser.parse_args()

    if args.output is None:
        stem = os.path.splitext(args.input)[0]
        args.output = f"{stem}.tflite"

    export_tflite(args.input, args.output, quantize_fp16=args.fp16)


if __name__ == "__main__":
    main()

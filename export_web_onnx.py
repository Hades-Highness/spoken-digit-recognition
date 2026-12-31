"""Export the DigitSense v5.0 classifier with its shared raw-audio frontend."""

import argparse
import os
import shutil

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from frontend import (
    AudioToThreeChannelMel,
    FRONTEND_METADATA_KEY,
    FRONTEND_METADATA_VALUE,
    RawAudioDigitSenseFrontend,
    quantize_audio_to_int16,
)
from model import NUM_CLASSES, SAMPLE_RATE, SpokenDigitCNN, TARGET_LENGTH

DEFAULT_CHECKPOINT = "models/digitsense_v5.0.pth"
DEFAULT_OUTPUT = "onnx/digitsense_v5.0.onnx"
WEB_MODEL_OUTPUT = "web/public/models/DigitSense_v5.0-shared-frontend.onnx"
OPSET_VERSION = 17


class DigitSenseONNX(torch.nn.Module):
    """Package the raw-audio feature graph with the feature-input classifier."""

    def __init__(self, classifier):
        super().__init__()
        self.frontend = RawAudioDigitSenseFrontend()
        self.classifier = classifier

    def forward(self, raw_audio):
        return self.classifier(self.frontend(raw_audio))


def _check_frontend_parity(frontend):
    reference = AudioToThreeChannelMel(augment=False).eval()
    generator = torch.Generator().manual_seed(42)
    time = torch.arange(TARGET_LENGTH, dtype=torch.float32) / SAMPLE_RATE
    waveforms = []
    for index in range(8):
        noise = torch.randn(1, TARGET_LENGTH, generator=generator) * 0.1
        tone = torch.sin(2 * torch.pi * 110.0 * (index + 1) * time)
        waveforms.append((noise + 0.3 * tone).clamp(-1.0, 1.0))
    batch = torch.cat(waveforms, dim=0)
    int16_batch = quantize_audio_to_int16(batch)

    with torch.inference_mode():
        baked_features = frontend(batch)
        training_features = reference(int16_batch)
    if baked_features.shape != training_features.shape:
        raise RuntimeError(
            "ONNX frontend shape mismatch: "
            f"{tuple(baked_features.shape)} != {tuple(training_features.shape)}."
        )
    drift = (baked_features - training_features).abs().max().item()
    if drift >= 1e-4:
        raise RuntimeError(
            f"ONNX frontend differs from training frontend (max error {drift:.3g})."
        )
    print(f"Frontend parity passed (maximum absolute error {drift:.3g}).")


def _add_frontend_metadata(model_path):
    model = onnx.load(model_path)
    metadata = model.metadata_props.add()
    metadata.key = FRONTEND_METADATA_KEY
    metadata.value = FRONTEND_METADATA_VALUE
    onnx.save(model, model_path)


def export_model(
    checkpoint_path=DEFAULT_CHECKPOINT,
    output_path=DEFAULT_OUTPUT,
    web_model_output=WEB_MODEL_OUTPUT,
):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_directory = os.path.dirname(output_path) or "."
    os.makedirs(output_directory, exist_ok=True)
    quantized_path = os.path.splitext(output_path)[0] + ".int8.onnx"

    device = torch.device("cpu")
    classifier = SpokenDigitCNN(num_classes=NUM_CLASSES).to(device)
    state_dict = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    classifier.load_state_dict(state_dict)
    classifier.eval()
    wrapper = DigitSenseONNX(classifier).eval()
    _check_frontend_parity(wrapper.frontend)

    dummy_audio = torch.zeros(1, TARGET_LENGTH, dtype=torch.float32, device=device)
    torch.onnx.export(
        wrapper,
        dummy_audio,
        output_path,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
        dynamo=False,
        external_data=False,
        input_names=["audio"],
        output_names=["logits"],
        dynamic_axes={
            "audio": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    onnx.checker.check_model(output_path)
    _add_frontend_metadata(output_path)

    fp32_model = onnx.load(output_path)
    frontend_matmuls = [
        node.name
        for node in fp32_model.graph.node
        if node.op_type == "MatMul" and node.name.startswith("/frontend/")
    ]
    if not frontend_matmuls:
        raise RuntimeError(
            "Could not identify the frontend MatMul to keep in full precision."
        )
    quantize_dynamic(
        model_input=output_path,
        model_output=quantized_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=frontend_matmuls,
    )
    onnx.checker.check_model(quantized_path)
    quantized_model = onnx.load(quantized_path)
    if not any(
        node.op_type == "MatMulInteger" for node in quantized_model.graph.node
    ):
        raise RuntimeError(
            "The INT8 export contains no quantized MatMul; refusing to label "
            "a full-precision graph as INT8."
        )
    _add_frontend_metadata(quantized_path)

    if web_model_output:
        os.makedirs(os.path.dirname(web_model_output), exist_ok=True)
        shutil.copy2(output_path, web_model_output)
    print(f"Exported opset {OPSET_VERSION} model to {output_path}.")
    print(f"Exported dynamically quantized INT8 model to {quantized_path}.")
    if web_model_output:
        print(f"Updated the browser model at {web_model_output}.")
    return output_path, quantized_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    export_model(args.checkpoint, args.output)


if __name__ == "__main__":
    main()

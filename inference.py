"""Model loading and prediction for DigitSense v4.0 and the current v5.0.

The v4.0 engine keeps its ONNX-first fallback behavior. Each v5.0 backend is
selected explicitly and never falls back to a different file. Preview artifacts
are archived but are not exposed as active backends.
"""

import glob
import logging
import os
from pathlib import Path

import numpy as np
import torch

from frontend import (
    AudioToThreeChannelMel,
    FRONTEND_METADATA_KEY,
    FRONTEND_METADATA_VALUE,
    quantize_audio_to_int16,
)
from model import (
    NUM_CLASSES,
    TARGET_LENGTH,
    LegacySpokenDigitCNN,
    SpokenDigitCNN,
)

logger = logging.getLogger(__name__)

PTH_DIR = "models"
ONNX_DIR = "onnx"
PTH_PATTERN = "digitsense_v4.0.pth"
ONNX_PATTERN = "digitsense_v4.0.onnx"

CONFIDENCE_THRESHOLD = 0.60
MODEL_V4 = "v4.0 (legacy)"
MODEL_V5_PYTORCH = "v5.0 PyTorch (.pth)"
MODEL_V5_ONNX = "v5.0 ONNX (.onnx)"
MODEL_V5_INT8 = "v5.0 ONNX INT8 (.int8.onnx)"
MODEL_CHOICES = (
    MODEL_V4,
    MODEL_V5_PYTORCH,
    MODEL_V5_ONNX,
    MODEL_V5_INT8,
)
V5_CLASS_NAMES = tuple(str(digit) for digit in range(10)) + ("Silence", "Unknown")


class ModelUnavailableError(Exception):
    """Raised when no usable model (ONNX or PyTorch) can be loaded."""


class InferenceEngine:
    """Wraps whichever backend (ONNX Runtime or PyTorch) is actually usable.

    Resolution order: ONNX Runtime is tried first if a matching .onnx file
    exists; if it's missing, or its input shape doesn't match the real
    feature tensor shape, this falls back to the PyTorch .pth checkpoint.
    """

    def __init__(self):
        self.backend = None  # "onnx" | "pytorch" | None
        self.status_message = ""
        self._onnx_session = None
        self._onnx_input_name = None
        self._torch_model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _find_file(self, directory, pattern):
        exact = os.path.join(directory, pattern)
        if os.path.exists(exact):
            return exact
        matches = sorted(glob.glob(os.path.join(directory, "*" + os.path.splitext(pattern)[1])))
        return matches[-1] if matches else None

    def _load(self):
        onnx_path = self._find_file(ONNX_DIR, ONNX_PATTERN)
        pth_path = self._find_file(PTH_DIR, PTH_PATTERN)

        if onnx_path and self._try_load_onnx(onnx_path):
            return

        if pth_path and self._try_load_pytorch(pth_path):
            if onnx_path:
                logger.warning(
                    "ONNX model at %s was found but incompatible; using PyTorch instead.",
                    onnx_path,
                )
            return

        self.backend = None
        self.status_message = (
            "No model file found. Expected a checkpoint at "
            f"'{PTH_DIR}/{PTH_PATTERN}' or an ONNX export at "
            f"'{ONNX_DIR}/{ONNX_PATTERN}'. Download the v4.0 checkpoint from the "
            "V4.0.0 release, or train one with 'python train.py'."
        )
        logger.error(self.status_message)

    def _try_load_onnx(self, onnx_path):
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime not installed; skipping ONNX backend.")
            return False

        try:
            session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            input_meta = session.get_inputs()[0]
            declared_shape = input_meta.shape  # e.g. ['batch_size', 3, 64, 64]

            # The real feature tensor is [1, 3, N_MELS, 63] (see preprocessing.py).
            # If the export baked in a different static time dimension, this
            # backend is unusable — fail loudly here so we fall back to PyTorch
            # instead of feeding it a shape it will reject at inference time.
            expected_time_frames = 63
            declared_time = declared_shape[3] if len(declared_shape) == 4 else None
            if isinstance(declared_time, int) and declared_time != expected_time_frames:
                logger.warning(
                    "ONNX model '%s' declares a static input shape %s "
                    "(expects %d time frames) but the real feature pipeline "
                    "produces %d frames. This looks like a stale/mismatched "
                    "ONNX export — falling back to the PyTorch checkpoint. "
                    "This needs a re-export on the training side.",
                    onnx_path, declared_shape, declared_time, expected_time_frames,
                )
                return False

            self._onnx_session = session
            self._onnx_input_name = input_meta.name
            self.backend = "onnx"
            self.status_message = f"Loaded ONNX model: {os.path.basename(onnx_path)}"
            return True
        except Exception as exc:
            logger.warning("Failed to load ONNX model '%s': %s", onnx_path, exc)
            return False

    def _try_load_pytorch(self, pth_path):
        try:
            model = LegacySpokenDigitCNN(num_classes=10).to(self._device)
            state_dict = torch.load(pth_path, map_location=self._device)
            model.load_state_dict(state_dict)
            model.eval()

            self._torch_model = model
            self.backend = "pytorch"
            self.status_message = (
                f"ONNX unavailable — using PyTorch checkpoint: {os.path.basename(pth_path)} "
                f"(device: {self._device})"
            )
            return True
        except Exception as exc:
            logger.error("Failed to load PyTorch checkpoint '%s': %s", pth_path, exc)
            return False

    @property
    def is_ready(self):
        return self.backend is not None

    def predict(self, feature_tensor):
        """feature_tensor: torch.Tensor [3, N_MELS, time]. Returns (digit, confidence, probs)."""
        if not self.is_ready:
            raise ModelUnavailableError(self.status_message)

        batch = feature_tensor.unsqueeze(0)

        if self.backend == "onnx":
            inputs = {self._onnx_input_name: batch.numpy().astype(np.float32)}
            logits = self._onnx_session.run(None, inputs)[0]
            probs = _softmax_np(logits[0])
        else:
            with torch.no_grad():
                logits = self._torch_model(batch.to(self._device))
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        digit = int(np.argmax(probs))
        confidence = float(probs[digit])
        return digit, confidence, probs


def _softmax_np(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class V5InferenceEngine:
    """Load one explicitly selected current v5.0 backend without fallback."""

    _MODEL_FILES = {
        MODEL_V5_PYTORCH: Path("models") / "digitsense_v5.0.pth",
        MODEL_V5_ONNX: Path("onnx") / "digitsense_v5.0.onnx",
        MODEL_V5_INT8: Path("onnx") / "digitsense_v5.0.int8.onnx",
    }

    def __init__(self, model_choice):
        if model_choice not in self._MODEL_FILES:
            raise ValueError(f"Unsupported v5 model choice: {model_choice}")

        self.model_choice = model_choice
        self.backend = None
        self.status_message = ""
        self._torch_model = None
        self._feature_extractor = None
        self._onnx_session = None
        self._onnx_input_name = None
        self._onnx_output_name = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _load(self):
        model_path = Path(__file__).resolve().parent / self._MODEL_FILES[self.model_choice]
        if not model_path.is_file():
            self.status_message = f"Model file not found: {model_path.name}"
            logger.error(self.status_message)
            return

        try:
            if self.model_choice == MODEL_V5_PYTORCH:
                model = SpokenDigitCNN(num_classes=NUM_CLASSES).to(self._device)
                state_dict = torch.load(
                    model_path,
                    map_location=self._device,
                    weights_only=True,
                )
                model.load_state_dict(state_dict)
                model.eval()
                self._feature_extractor = AudioToThreeChannelMel(
                    augment=False
                ).to(self._device).eval()
                self._torch_model = model
                self.backend = "pytorch"
            else:
                import onnxruntime as ort

                session = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                )
                frontend = session.get_modelmeta().custom_metadata_map.get(
                    FRONTEND_METADATA_KEY
                )
                if frontend != FRONTEND_METADATA_VALUE:
                    raise ValueError(
                        "The ONNX model does not contain the CommandSense-compatible "
                        "DigitSense v5 frontend. Retrain and re-export the model."
                    )
                input_meta = session.get_inputs()[0]
                output_meta = session.get_outputs()[0]
                input_shape = input_meta.shape
                output_shape = output_meta.shape
                if (
                    len(input_shape) != 2
                    or input_shape[1] != TARGET_LENGTH
                    or len(output_shape) != 2
                    or output_shape[1] != NUM_CLASSES
                ):
                    raise ValueError(
                        f"Expected audio [batch, {TARGET_LENGTH}] and "
                        f"logits [batch, {NUM_CLASSES}], got "
                        f"{input_shape} and {output_shape}."
                    )

                self._onnx_session = session
                self._onnx_input_name = input_meta.name
                self._onnx_output_name = output_meta.name
                self.backend = "onnx-int8" if self.model_choice == MODEL_V5_INT8 else "onnx"

            self.status_message = (
                f"Loaded {self.model_choice} ({model_path.name}) "
                f"(device: {self._device if self.backend == 'pytorch' else 'CPU'})."
            )
            logger.info(self.status_message)
        except Exception as exc:
            self.backend = None
            self.status_message = (
                f"Could not load {model_path.name} ({type(exc).__name__}): {exc}"
            )
            logger.exception("Could not load v5 model '%s'.", model_path)

    @property
    def is_ready(self):
        return self.backend is not None

    def predict_raw(self, waveform):
        """Classify one normalized float32 waveform of exactly one second."""
        if not self.is_ready:
            raise ModelUnavailableError(self.status_message)

        audio = np.asarray(waveform, dtype=np.float32)
        if audio.shape != (TARGET_LENGTH,):
            raise ValueError(
                f"Expected a one-dimensional {TARGET_LENGTH}-sample waveform, "
                f"received shape {audio.shape}."
            )
        if not np.isfinite(audio).all():
            raise ValueError("The waveform contains invalid samples.")

        if self.backend == "pytorch":
            batch = torch.from_numpy(audio.copy()).unsqueeze(0).to(self._device)
            batch = quantize_audio_to_int16(batch)
            with torch.inference_mode():
                features = self._feature_extractor(batch)
                logits = self._torch_model(features).cpu().numpy()[0]
        else:
            batch = audio[np.newaxis, :]
            logits = self._onnx_session.run(
                [self._onnx_output_name],
                {self._onnx_input_name: batch},
            )[0][0]

        if logits.shape != (NUM_CLASSES,) or not np.isfinite(logits).all():
            raise ValueError(
                f"The selected v5 model returned invalid logits with shape "
                f"{logits.shape}."
            )

        probabilities = _softmax_np(logits)
        predicted_class = int(np.argmax(probabilities))
        return predicted_class, float(probabilities[predicted_class]), probabilities

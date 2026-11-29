"""Configuration for GigaAM models in the unified ASR node."""

from engines.gigaam_asr import (
    DEFAULT_PRECISION,
    GIGAAM_PRECISIONS,
    MULTILINGUAL_MODEL_NAME,
    V4_CTC_MODEL_NAME,
)


class GigaAMASREngineNode:
    @classmethod
    def NAME(cls):
        return "⚙️ GigaAM ASR Engine"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            # ComfyUI saves widget values by position. Keep the ONNX widgets first.
            "optional": {
                "precision": (list(GIGAAM_PRECISIONS), {
                    "default": DEFAULT_PRECISION,
                    "tooltip": (
                        "ONNX weight format. INT8 is the default. INT4 has the smallest download. "
                        "FP16 compresses the model on disk and can expand weights to FP32 in memory."
                    ),
                }),
                "model_name": ([MULTILINGUAL_MODEL_NAME, V4_CTC_MODEL_NAME], {
                    "default": MULTILINGUAL_MODEL_NAME,
                    "tooltip": "Multilingual-v2 supports 21 languages. v4 CTC supports Russian and English.",
                }),
                "backend": (["onnx", "pytorch"], {
                    "default": "onnx",
                    "tooltip": "ONNX runs on CPU. PyTorch supports CPU, CUDA, native word timings, and voice activity detection for long recordings.",
                }),
                "device": (["auto", "cuda", "cpu"], {
                    "default": "auto",
                    "tooltip": "Auto uses CUDA when available for PyTorch, or CPU otherwise. ONNX requires CPU.",
                }),
                "torch_precision": (["auto", "float32", "float16"], {
                    "default": "auto",
                    "tooltip": "PyTorch encoder precision. Auto uses float16 on CUDA and float32 on CPU. Float16 requires CUDA.",
                }),
            },
        }

    RETURN_TYPES = ("TTS_ENGINE",)
    RETURN_NAMES = ("TTS_engine",)
    FUNCTION = "create_engine_config"
    CATEGORY = "TTS Audio Suite/⚙️ Engines"
    DESCRIPTION = (
        "Connect to ASR Transcribe with task=transcribe and diarization off. "
        "Use the PyTorch backend for CUDA or word timestamps."
    )

    def create_engine_config(
        self,
        precision=DEFAULT_PRECISION,
        model_name=MULTILINGUAL_MODEL_NAME,
        backend="onnx",
        device="auto",
        torch_precision="auto",
    ):
        return ({
            "engine_type": "gigaam_asr",
            "config": {
                "engine_type": "gigaam_asr",
                "model_name": model_name,
                "precision": precision,
                "backend": backend,
                "device": "cpu" if backend == "onnx" and device == "auto" else device,
                "torch_precision": torch_precision,
            },
            "capabilities": ["asr"],
        },)

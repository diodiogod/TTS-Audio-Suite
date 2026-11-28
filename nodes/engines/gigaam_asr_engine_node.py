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
            # ComfyUI saves widget values by position. Keep precision first.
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
            },
        }

    RETURN_TYPES = ("TTS_ENGINE",)
    RETURN_NAMES = ("TTS_engine",)
    FUNCTION = "create_engine_config"
    CATEGORY = "TTS Audio Suite/⚙️ Engines"
    DESCRIPTION = (
        "GigaAM runs on CPU. Connect to ASR Transcribe and "
        "set task to transcribe, timestamps to none, and diarization off."
    )

    def create_engine_config(self, precision=DEFAULT_PRECISION, model_name=MULTILINGUAL_MODEL_NAME):
        return ({
            "engine_type": "gigaam_asr",
            "config": {
                "engine_type": "gigaam_asr",
                "model_name": model_name,
                "precision": precision,
                "device": "cpu",
            },
            "capabilities": ["asr"],
        },)

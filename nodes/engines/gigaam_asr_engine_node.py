"""Configuration for GigaAM Multilingual-v2 in the unified ASR node."""


class GigaAMASREngineNode:
    @classmethod
    def NAME(cls):
        return "⚙️ GigaAM ASR Engine"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("TTS_ENGINE",)
    RETURN_NAMES = ("TTS_engine",)
    FUNCTION = "create_engine_config"
    CATEGORY = "TTS Audio Suite/⚙️ Engines"
    DESCRIPTION = (
        "GigaAM Multilingual-v2 INT8 runs on CPU. Connect to ASR Transcribe and "
        "set task to transcribe, timestamps to none, and diarization off."
    )

    def create_engine_config(self):
        return ({
            "engine_type": "gigaam_asr",
            "config": {
                "engine_type": "gigaam_asr",
                "model_name": "gigaam-multilingual-v2",
                "device": "cpu",
            },
            "capabilities": ["asr"],
        },)

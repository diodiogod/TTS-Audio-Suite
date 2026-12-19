"""Explicit TTS model cleanup with an optional workflow dependency."""

from utils.any_type import any_typ


class ReleaseTTSModelsNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "signal": (any_typ, {
                    "tooltip": "Connect any output to release TTS models from RAM and VRAM after that step. Leave empty for standalone cleanup.",
                }),
            },
        }

    RETURN_TYPES = (any_typ,)
    RETURN_NAMES = ("signal",)
    FUNCTION = "release"
    CATEGORY = "TTS Audio Suite/🎤 Text to Speech"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Free RAM and VRAM by clearing the unified TTS model cache and closing Shared Runtime TTS workers. "
        "Audio.cpp servers have their own stop control. "
        "The next generation reloads its model. Passes the input through unchanged."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The model cache can change between identical workflow submissions.
        return float("nan")

    def release(self, signal=None):
        from utils.models.comfyui_model_wrapper.cache_utils import invalidate_all_caches
        from utils.models.unified_model_interface import unified_model_interface

        unified_model_interface.clear_model_type("tts")
        invalidate_all_caches()
        return (signal,)

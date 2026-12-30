"""Move the embedded Qwen3 recognizer and its optional forced aligner together."""
import torch

from .generic_handler import GenericHandler


class Qwen3ASRHandler(GenericHandler):
    @staticmethod
    def _move(wrapper, device):
        engine = wrapper._model_ref() if wrapper._model_ref else None
        if engine is None:
            return False
        # Both Qwen3ASRModel and Qwen3ForcedAligner wrap the actual torch module.
        for component in (engine, getattr(engine, "forced_aligner", None)):
            if component is not None:
                component.model.to(device)
                component.device = torch.device(device)
        return True

    def partially_unload(self, wrapper, device, memory_to_free):
        if not wrapper._is_loaded_on_gpu or not self._move(wrapper, "cpu"):
            return 0
        wrapper.current_device = "cpu"
        wrapper._is_loaded_on_gpu = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return wrapper._memory_size

    def partially_load(self, wrapper, device):
        return self._move(wrapper, device)

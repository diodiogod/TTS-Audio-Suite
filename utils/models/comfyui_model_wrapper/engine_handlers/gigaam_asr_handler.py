"""Release GigaAM inference resources on model unload."""

from .generic_handler import GenericHandler


class GigaAMASRHandler(GenericHandler):
    def partially_unload(self, wrapper, device, memory_to_free) -> int:
        # Let ComfyUI take its full detach path and remove the tracking entry.
        return 0

    @staticmethod
    def release(wrapper) -> bool:
        runtime = wrapper._model_ref() if wrapper._model_ref else None
        if runtime is None:
            return False

        runtime.unload()
        # Mark the wrapper dead for the next load. The lightweight runtime stays
        # referenced until ComfyUI finishes detaching its tracking finalizer.
        wrapper._model_ref = None
        print(f"🗑️ Released GigaAM ASR model on {wrapper.current_device}")
        wrapper.current_device = "cpu"
        wrapper._is_loaded_on_gpu = False
        wrapper._is_valid_for_reuse = False
        return True

    def model_unload(self, wrapper, memory_to_free=None, unpatch_weights=True) -> bool:
        return self.release(wrapper)

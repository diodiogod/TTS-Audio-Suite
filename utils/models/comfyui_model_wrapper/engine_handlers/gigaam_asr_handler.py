"""Release GigaAM ONNX sessions from host memory on model unload."""

from .generic_handler import GenericHandler


class GigaAMASRHandler(GenericHandler):
    @staticmethod
    def release(wrapper) -> bool:
        runtime = wrapper._model_ref() if wrapper._model_ref else None
        if runtime is None:
            return False

        runtime.unload()
        # Mark the wrapper dead for the next load. The lightweight runtime stays
        # referenced until ComfyUI finishes detaching its tracking finalizer.
        wrapper._model_ref = None
        print("🗑️ Released GigaAM ASR CPU sessions")
        return True

    def model_unload(self, wrapper, memory_to_free=None, unpatch_weights=True) -> bool:
        return self.release(wrapper)

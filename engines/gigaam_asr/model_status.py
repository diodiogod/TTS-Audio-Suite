"""Read-only GigaAM model status for the Suite engine widget."""

from engines.adapters.asr_gigaam_adapter import GigaAMASREngineAdapter, resolve_backend_options
from engines.gigaam_asr import V4_CTC_MODEL_NAME


def model_status(config):
    engine = GigaAMASREngineAdapter({"config": config})
    backend, precision, device = resolve_backend_options(config)
    if backend == "pytorch":
        from engines.gigaam_asr.torch_runtime import is_torch_model_installed

        installed = is_torch_model_installed(engine.model_name, precision)
    else:
        if engine.model_name == V4_CTC_MODEL_NAME:
            from engines.gigaam_asr.v4_ctc import resolve_model_dir
        else:
            from engines.gigaam_asr.runtime import resolve_model_dir

        installed = resolve_model_dir(precision, download=False) is not None
    return {"installed": installed, "backend": backend, "precision": precision, "device": device}


def register_gigaam_model_status_route(routes, web):
    @routes.get("/api/tts-audio-suite/gigaam-model-status")
    async def get_model_status(request):
        try:
            return web.json_response(model_status(request.query), headers={"Cache-Control": "no-store"})
        except (ValueError, OSError, RuntimeError) as error:
            return web.json_response({"error": str(error)}, status=400)

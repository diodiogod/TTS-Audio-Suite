"""Setup status and preference routes. No route installs or launches software."""

import asyncio
from urllib.parse import urlsplit


def register_audio_cpp_setup_routes(routes, web):
    from .setup import setup_status, save_install_preference, runtime_updates_status

    @routes.get("/api/tts-audio-suite/audio-cpp-setup")
    async def get_setup(_request):
        try:
            return web.json_response(setup_status(), headers={"Cache-Control": "no-store"})
        except (ValueError, OSError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/api/tts-audio-suite/audio-cpp-setup/updates")
    async def get_updates(_request):
        try:
            return web.json_response(await asyncio.to_thread(runtime_updates_status), headers={"Cache-Control": "no-store"})
        except (ValueError, OSError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @routes.post("/api/tts-audio-suite/audio-cpp-setup")
    async def save_preference(request):
        origin = urlsplit(request.headers.get("Origin", ""))
        if origin.scheme != request.scheme or origin.netloc != request.host:
            return web.json_response({"error": "Audio.cpp setup requires a same-origin request."}, status=403)
        try:
            save_install_preference(await request.json())
            return web.json_response(setup_status(), headers={"Cache-Control": "no-store"})
        except (ValueError, OSError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

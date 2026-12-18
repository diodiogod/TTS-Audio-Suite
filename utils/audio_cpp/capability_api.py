"""HTTP route for the audio.cpp engine capability panel."""

from __future__ import annotations

import asyncio


def register_audio_cpp_capability_routes(routes, web) -> None:
    @routes.get("/api/tts-audio-suite/audio-cpp-capabilities")
    async def get_audio_cpp_capabilities(_request):
        try:
            from .capabilities import public_capabilities

            payload = await asyncio.to_thread(public_capabilities)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

    @routes.get("/api/tts-audio-suite/audio-cpp-status")
    async def get_audio_cpp_status(request):
        try:
            from .session import audio_cpp_session_statuses

            payload = {"sessions": audio_cpp_session_statuses()}
        except Exception as exc:
            return web.json_response({"sessions": [], "error": str(exc)}, status=500)

        package_id = request.query.get("package_id")
        if package_id:
            from .resolver import AudioCppResolutionError, audio_cpp_package_on_disk

            try:
                payload["package_on_disk"] = await asyncio.to_thread(
                    audio_cpp_package_on_disk, package_id, request.query.get("connection_mode", "auto")
                )
            except (AudioCppResolutionError, OSError, ValueError):
                # File discovery problems should not disturb the server light.
                payload["package_on_disk"] = False
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    @routes.post("/api/tts-audio-suite/audio-cpp-stop")
    async def stop_audio_cpp_session(request):
        try:
            from .session import stop_owned_audio_cpp_session

            data = await request.json()
            stopped = stop_owned_audio_cpp_session(str(data.get("session_id", "")))
            if not stopped:
                return web.json_response({"error": "audio.cpp session not found"}, status=404)
            return web.json_response({"status": "stopped"})
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=403)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=500)

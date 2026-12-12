"""ComfyUI configuration node for the generic audio.cpp backend."""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlparse

from utils.voice.speaker_inputs import DynamicSpeakerInputs, SPEAKER_INPUT_PATTERN


class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


any_type = AnyType("*")


def _catalog_module():
    try:
        from utils.audio_cpp import catalog

        return catalog
    except ImportError:
        return None


def _fallback_specs() -> List[Dict[str, Any]]:
    root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "utils", "audio_cpp", "model_specs")
    )
    specs = []
    for path in glob.glob(os.path.join(root, "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                value = json.load(handle)
            if isinstance(value, dict) and value.get("family"):
                specs.append(value)
        except (OSError, json.JSONDecodeError):
            continue
    return specs


def _family_choices() -> List[str]:
    catalog = _catalog_module()
    if catalog is not None and callable(getattr(catalog, "family_choices", None)):
        choices = list(catalog.family_choices())
    else:
        choices = [spec["family"] for spec in _fallback_specs()]
    choices = sorted({str(choice) for choice in choices if str(choice).strip()})
    return choices or ["qwen3_tts"]


def _package_choices() -> List[str]:
    catalog = _catalog_module()
    if catalog is not None and callable(getattr(catalog, "package_choices", None)):
        choices = list(catalog.package_choices())
    else:
        choices = [
            package.get("id")
            for spec in _fallback_specs()
            for package in spec.get("packages", [])
            if isinstance(package, dict)
        ]
    return ["auto"] + sorted({str(choice) for choice in choices if choice})


def _recommended_package(family: str) -> str:
    catalog = _catalog_module()
    if catalog is not None and callable(getattr(catalog, "recommended_package", None)):
        value = catalog.recommended_package(family)
        if value:
            return str(value)
    for spec in _fallback_specs():
        if spec.get("family") != family:
            continue
        recommended = (spec.get("ui") or {}).get("recommended_package")
        if recommended:
            return str(recommended)
        for package in spec.get("packages", []):
            if package.get("default"):
                return str(package["id"])
    return "auto"


def _resolve_task(family: str, package_id: str, requested: str) -> str:
    requested = str(requested or "auto").lower()
    if requested in {"tts", "clon", "vdes", "vc", "s2s", "svc", "asr", "diar"}:
        return requested
    catalog = _catalog_module()
    if catalog is not None and callable(getattr(catalog, "resolve_task", None)):
        return str(catalog.resolve_task(family, package_id, requested="auto")).lower()
    package_lower = package_id.lower()
    if "voicedesign" in package_lower or "voice_design" in package_lower:
        return "vdes"
    if family in {"chatterbox", "confucius4_tts"}:
        return "clon"
    return "tts"


def _validate_package(family: str, package_id: str) -> None:
    catalog = _catalog_module()
    getter = getattr(catalog, "get_package", None) if catalog is not None else None
    if not callable(getter) or package_id == "auto":
        return
    value = getter(package_id)
    if value is None:
        raise ValueError(f"Unknown audio.cpp package: {package_id}")
    package_family = value.get("family") if isinstance(value, Mapping) else getattr(value, "family", None)
    if package_family and str(package_family) != family:
        raise ValueError(f"audio.cpp package '{package_id}' does not belong to family '{family}'")


class AudioCppEngineNode:
    """Describe either a managed audio.cpp runtime or an existing installation."""

    @classmethod
    def NAME(cls):
        return "⚙️ audio.cpp Multi-TTS Engine"

    @classmethod
    def INPUT_TYPES(cls):
        families = _family_choices()
        default_family = "qwen3_tts" if "qwen3_tts" in families else families[0]
        packages = _package_choices()
        return {
            "required": {
                "connection_mode": (
                    ["auto", "external_server", "existing_binary", "managed"],
                    {
                        "default": "auto",
                        "tooltip": (
                            "How ComfyUI connects to Audio.cpp:\n"
                            "• auto: Follow this computer's Audio.cpp settings (recommended).\n"
                            "• managed: Run a local server using the runtime prepared through Setup.\n"
                            "• existing_binary: Run your installed Audio.cpp and reuse model folders you configure.\n"
                            "• external_server: Connect to a server you run. No Suite downloads or On disk checks."
                        ),
                    },
                ),
                "family": (
                    families,
                    {
                        "default": default_family,
                        "tooltip": "audio.cpp model family. The package list and capability panel update to match this selection.",
                    },
                ),
                "package_id": (
                    packages,
                    {
                        "default": "auto",
                        "tooltip": "Auto selects the pinned recommended package for the chosen family.",
                    },
                ),
                "task": (
                    ["auto", "tts", "clon", "vdes", "vc", "s2s", "svc", "asr", "diar"],
                    {
                        "default": "auto",
                        "tooltip": "Runtime task. Auto lets the connected unified node use the family's normal task; choose an explicit task only for advanced routing or external-server matching.",
                    },
                ),
                "backend": (
                    ["auto", "cuda", "cpu", "vulkan", "metal", "hip"],
                    {
                        "default": "auto",
                        "tooltip": "Native audio.cpp compute backend. Auto selects an installed CUDA runtime when available, otherwise CPU.",
                    },
                ),
                "device": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 31,
                        "tooltip": "Zero-based native device index. Keep 0 unless using another GPU/device.",
                    },
                ),
                "threads": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 128,
                        "tooltip": "Native backend/OpenMP workers. Four matches the audio.cpp CLI default; tune for your CPU.",
                    },
                ),
                "language": (
                    "STRING",
                    {
                        "default": "auto",
                        "tooltip": "Language code passed to audio.cpp. Auto lets the selected model infer or use its default language.",
                    },
                ),
            },
            "optional": DynamicSpeakerInputs({
                "server_url": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Legacy field. Configure the external server in machine-local audio.cpp settings; leave this blank in new workflows.",
                    },
                ),
                "binary_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Legacy field. Configure existing binaries in machine-local audio.cpp settings; leave this blank to use the prepared runtime.",
                    },
                ),
                "model_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional existing audio.cpp model/package directory. Leave blank for discovery or managed download.",
                    },
                ),
                "model_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Server model identifier. Usually leave blank; required when an external server exposes multiple models.",
                    },
                ),
                "voice_id": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional built-in voice/preset ID for families such as Supertonic. Reference audio takes precedence when supported.",
                    },
                ),
                "instruct": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional natural-language voice design or style instruction. Used only by families/tasks that support instructions.",
                    },
                ),
                "speaker2": (any_type, {
                    "tooltip": "Optional Speaker 2 reference. Connect it to reveal Speaker 3.",
                }),
                "temperature": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 5.0, "step": 0.05, "tooltip": "Sampling temperature. -1 uses the selected model/package default."}),
                "top_p": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Nucleus sampling threshold. -1 uses the model default."}),
                "top_k": ("INT", {"default": -1, "min": -1, "max": 1000, "tooltip": "Top-k sampling limit. -1 uses the model default."}),
                "repetition_penalty": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 5.0, "step": 0.05, "tooltip": "Token repetition penalty. -1 uses the model default."},
                ),
                "max_tokens": ("INT", {"default": 0, "min": 0, "max": 131072, "tooltip": "Maximum generated tokens. 0 lets the model choose its normal limit."}),
                "max_steps": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Maximum generation/decoder steps where supported. 0 uses the model default."}),
                "num_inference_steps": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "Flow/diffusion inference steps where supported. 0 uses the model default."}),
                "guidance_scale": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.05, "tooltip": "Classifier-free guidance scale where supported. -1 uses the model default."},
                ),
                "advanced_json": (
                    "STRING",
                    {
                        "default": "{}",
                        "multiline": True,
                        "tooltip": "Model-specific audio.cpp request options as a JSON object.",
                    },
                ),
                "auto_download_runtime": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Legacy flag, kept for workflow compatibility. Runtime setup is requested through Audio.cpp setup and performed by Manager, never by generation.",
                    },
                ),
                "auto_download_model": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download the selected audio.cpp package into models/TTS/audio.cpp/models when it is not already available. Downloads use direct files, not the Hugging Face cache.",
                    },
                ),
                "show_server_console": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Debug only: launch a visible console for a Suite-owned audio.cpp server.",
                    },
                ),
                "speaker_mode": (
                    ["Custom Character Switching", "Native Multi-Speaker"],
                    {
                        "default": "Custom Character Switching",
                        "tooltip": "Custom generates each [Character] separately. Native sends one dialogue request for TTS Text, or one per compatible SRT cue, on a local Audio.cpp server. Cues with pauses, inline edits or per-turn settings use Custom. Use opt_narrator for Speaker 1; extra inputs override the corresponding character voices.",
                    },
                ),
            }, (any_type, {
                "tooltip": "Optional speaker reference. Connect a character voice with its transcript when the model requires one.",
            })),
        }

    RETURN_TYPES = ("TTS_ENGINE",)
    RETURN_NAMES = ("TTS_engine",)
    FUNCTION = "create_engine_config"
    CATEGORY = "TTS Audio Suite/⚙️ Engines"

    def create_engine_config(
        self,
        connection_mode: str,
        family: str,
        package_id: str,
        task: str,
        backend: str,
        device: int,
        threads: int,
        language: str,
        server_url: str = "",
        binary_path: str = "",
        model_path: str = "",
        model_id: str = "",
        voice_id: str = "",
        instruct: str = "",
        temperature: float = -1.0,
        top_p: float = -1.0,
        top_k: int = -1,
        repetition_penalty: float = -1.0,
        max_tokens: int = 0,
        max_steps: int = 0,
        num_inference_steps: int = 0,
        guidance_scale: float = -1.0,
        advanced_json: str = "{}",
        auto_download_runtime: bool = True,
        auto_download_model: bool = True,
        show_server_console: bool = False,
        speaker_mode: str = "Custom Character Switching",
        speaker2: Any = None,
        speaker3: Any = None,
        speaker4: Any = None,
        **kwargs: Any,
    ) -> tuple:
        mode = str(connection_mode).strip().lower()
        if mode not in {"auto", "external_server", "existing_binary", "managed"}:
            raise ValueError(f"Unsupported audio.cpp connection mode: {connection_mode}")
        family = str(family).strip()
        package_id = str(package_id or "auto").strip()
        if not family:
            raise ValueError("audio.cpp family is required")

        url = str(server_url or "").strip().rstrip("/")
        binary = os.path.abspath(os.path.expanduser(binary_path)) if binary_path.strip() else ""
        model = os.path.abspath(os.path.expanduser(model_path)) if model_path.strip() else ""
        if mode == "external_server":
            parsed = urlparse(url)
            if url and (parsed.scheme not in {"http", "https"} or not parsed.netloc):
                raise ValueError("audio.cpp external_server mode requires a valid HTTP(S) server_url")
        if mode == "existing_binary":
            if binary and not os.path.isfile(binary):
                raise FileNotFoundError(f"audio.cpp binary not found: {binary}")

        try:
            advanced = json.loads(advanced_json or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid audio.cpp advanced JSON: {exc.msg}") from exc
        if not isinstance(advanced, Mapping):
            raise ValueError("audio.cpp advanced JSON must contain an object")

        uses_existing_server = mode == "external_server"
        if package_id == "auto" and not uses_existing_server:
            package_id = _recommended_package(family)
        if not uses_existing_server:
            _validate_package(family, package_id)
            resolved_task = _resolve_task(family, package_id, task)
        else:
            # The loaded model reported by /v1/models owns this decision.
            resolved_task = str(task or "auto").lower()

        config: Dict[str, Any] = {
            "engine_type": "audio_cpp",
            "connection_mode": mode,
            "family": family,
            "package_id": package_id,
            "requested_task": str(task or "auto").lower(),
            "task": resolved_task,
            "backend": str(backend).lower(),
            "device": int(device),
            "threads": int(threads),
            "language": str(language or "auto"),
            "server_url": url,
            "external_server_url": url,
            "binary_path": binary,
            "model_path": model,
            "model_id": str(model_id or "").strip(),
            "voice_id": str(voice_id or "").strip(),
            "instruct": str(instruct or "").strip(),
            "advanced_options": dict(advanced),
            "auto_download_runtime": bool(auto_download_runtime),
            "auto_download_model": bool(auto_download_model),
            "show_server_console": bool(show_server_console),
            "multi_speaker_mode": str(speaker_mode),
        }
        speaker_slots = {number: voice for number, voice in ((2, speaker2), (3, speaker3), (4, speaker4)) if voice is not None}
        for key, voice in kwargs.items():
            match = SPEAKER_INPUT_PATTERN.fullmatch(key)
            if match and voice is not None:
                speaker_slots[int(match.group(1))] = voice
        last_speaker = max(speaker_slots, default=1)
        try:
            from utils.audio_cpp.capabilities import get_capability
            from utils.audio_cpp.dialogue import DIALOGUE_STATUSES

            capability = get_capability(family)
            maximum = capability["native_multi_speaker"]["max_speakers"]
            if maximum is not None and last_speaker > maximum:
                raise ValueError(f"audio.cpp {family} supports at most {maximum} speakers")
            if speaker_mode == "Native Multi-Speaker":
                if capability["native_multi_speaker"]["suite_status"] not in DIALOGUE_STATUSES:
                    raise ValueError(f"audio.cpp {family} native multi-speaker mode is not integrated; use Custom Character Switching")
                if uses_existing_server or resolved_task not in {"tts", "clon"}:
                    raise ValueError("Audio.cpp native dialogue requires a local TTS or voice cloning server. Use Custom Character Switching otherwise.")
        except ImportError:
            pass
        config["speaker_references"] = speaker_slots
        optional_values = {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repetition_penalty": float(repetition_penalty),
            "guidance_scale": float(guidance_scale),
        }
        for key, value in optional_values.items():
            if value >= 0:
                config[key] = value
        for key, value in {
            "max_tokens": int(max_tokens),
            "max_steps": int(max_steps),
            "num_inference_steps": int(num_inference_steps),
        }.items():
            if value > 0:
                config[key] = value

        try:
            from utils.audio_cpp.capabilities import get_capability as load_capability

            family_capability = load_capability(family)
            suite_tasks = set(family_capability.get("suite_tasks", []))
        except (ImportError, KeyError, ValueError):
            suite_tasks = {"tts"}
        capabilities = []
        if "tts" in suite_tasks:
            capabilities.append("tts")
        if "asr" in suite_tasks:
            capabilities.append("asr")
        if "voice_conversion" in suite_tasks:
            capabilities.append("voice_conversion")
        if "diarization" in suite_tasks:
            capabilities.append("diarization")
        catalog_module = _catalog_module()
        family_record = catalog_module.get_family(family) if catalog_module is not None else None
        if resolved_task == "vdes" or "vdes" in getattr(family_record, "runtime_tasks", ()):
            capabilities.append("voice_design")
        return ({"engine_type": "audio_cpp", "config": config, "capabilities": capabilities},)


NODE_CLASS_MAPPINGS = {"AudioCppEngineNode": AudioCppEngineNode}
NODE_DISPLAY_NAME_MAPPINGS = {"AudioCppEngineNode": "⚙️ audio.cpp Multi-TTS Engine"}

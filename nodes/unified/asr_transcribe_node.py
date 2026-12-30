"""
Unified ASR Transcribe Node - Engine-agnostic transcription for TTS Audio Suite.
"""

import os
import sys
import importlib.util
from typing import Any, Dict

# Add project root directory to path for imports
current_dir = os.path.dirname(__file__)
nodes_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(nodes_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Load base_node module directly
base_node_path = os.path.join(nodes_dir, "base", "base_node.py")
base_spec = importlib.util.spec_from_file_location("base_node_module", base_node_path)
base_module = importlib.util.module_from_spec(base_spec)
sys.modules["base_node_module"] = base_module
base_spec.loader.exec_module(base_module)

BaseChatterBoxNode = base_module.BaseChatterBoxNode

from engines.gigaam_asr import DEFAULT_PRECISION as GIGAAM_DEFAULT_PRECISION
from engines.gigaam_asr import MULTILINGUAL_MODEL_NAME as GIGAAM_DEFAULT_MODEL
from utils.asr.types import ASRRequest, asr_result_to_json
from utils.asr.pipeline import run_asr, format_asr_info, append_info_items
from utils.audio.audio_hash import generate_stable_audio_component


class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


any_typ = AnyType("*")

# Global cache for ASR results (audio hash + engine config + ASR params)
GLOBAL_ASR_CACHE = {}


def _add_gigaam_cache_options(cache_data, engine_cfg, waveform):
    from engines.adapters.asr_gigaam_adapter import resolve_backend_options

    cache_data["audio_layout"] = (tuple(waveform.shape), str(waveform.dtype))
    backend, precision, device = resolve_backend_options(engine_cfg, cache_data["timestamps"])
    cache_data["device"] = device
    if backend == "pytorch":
        cache_data.update(
            backend=backend,
            model_name=engine_cfg.get("model_name", GIGAAM_DEFAULT_MODEL),
            precision=precision,
        )
        del cache_data["chunk_size"], cache_data["overlap"]
    elif precision != GIGAAM_DEFAULT_PRECISION:
        cache_data["precision"] = precision


class UnifiedASRTranscribeNode(BaseChatterBoxNode):
    @classmethod
    def NAME(cls):
        return "✏️ ASR Transcribe"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "engine": ("TTS_ENGINE", {
                    "tooltip": "Connect an ASR-capable engine: Qwen3-TTS, Granite ASR, GigaAM ASR, or an Audio.cpp family marked ASR. The node routes to the right adapter and preserves available timing and speaker data."
                }),
                "audio": (any_typ, {
                    "tooltip": "Audio to transcribe. Accepts AUDIO, Character Voices output, or VideoHelper audio."
                }),
            },
            "optional": {
                "language": (["Auto"] + [
                    "Chinese",
                    "English",
                    "Cantonese",
                    "Arabic",
                    "German",
                    "French",
                    "Spanish",
                    "Portuguese",
                    "Indonesian",
                    "Italian",
                    "Korean",
                    "Russian",
                    "Thai",
                    "Vietnamese",
                    "Japanese",
                    "Turkish",
                    "Hindi",
                    "Malay",
                    "Dutch",
                    "Swedish",
                    "Danish",
                    "Finnish",
                    "Polish",
                    "Czech",
                    "Filipino",
                    "Persian",
                    "Greek",
                    "Romanian",
                    "Hungarian",
                    "Macedonian",
                    "Armenian",
                    "Azerbaijani",
                    "Bashkir",
                    "Belarusian",
                    "Georgian",
                    "Kazakh",
                    "Kyrgyz",
                    "Tajik",
                    "Tatar",
                    "Turkmen",
                    "Uzbek",
                ], {
                    "default": "Auto",
                    "tooltip": "Language hint for ASR.\n• Auto: Let the engine handle language itself when possible\n• Explicit language: Better when you know the spoken language and want more predictable results\n\nEngine caveat:\n• Qwen ASR has native Auto language detection\n• GigaAM Multilingual-v2 supports Auto and 21 language hints. GigaAM v4 CTC accepts Auto, Russian, or English.\n• Granite currently supports English, French, German, Spanish, Portuguese, and Japanese\n• Granite 4.1 plus drops Japanese, but adds native speaker diarization and native word timestamps\n• Granite + forced aligner on Auto uses a truthful heuristic for timestamps: Japanese script -> Japanese mode, otherwise the generic space-delimited aligner path"
                }),
                "task": (["transcribe", "translate"], {
                    "default": "transcribe",
                    "tooltip": "Task mode:\n• transcribe: Same-language transcription\n• translate: Experimental speech translation to the engine's configured ASR translation target\n\nImportant:\n• GigaAM supports transcribe only\n• Translation support varies a lot by engine and backend\n• In this repo, current ASR translation paths are prompt-driven rather than fully native task APIs\n• Expect uneven quality depending on language pair and model\n• Translation target is configured on the engine node, not here"
                }),
                "timestamps": (["none", "word"], {
                    "default": "none",
                    "tooltip": "Timing detail for the ASR timing output:\n• none: Text only, except native speaker turns may still carry segment timing\n• word: Request word timings when supported for use with Text to SRT Builder\n\nGigaAM: PyTorch provides native word timings; ONNX requires none.\nGranite: plus provides native word timings with diarization off. Other timing paths use the Qwen forced aligner.\nAudio.cpp: requests word timings when the selected model declares the option, and uses timings returned by default. Qwen3-ASR needs its optional forced aligner for word timings."
                }),
                "chunk_size": ("INT", {
                    "default": 30, "min": 0, "max": 600, "step": 1,
                    "tooltip": "Maximum Suite chunk duration in seconds. Cuts prefer quiet pauses. 0 passes the entire recording to the engine, subject to its limits. GigaAM PyTorch uses native voice detection."
                }),
                "overlap": ("INT", {
                    "default": 2, "min": 0, "max": 30, "step": 1,
                    "tooltip": "Fallback overlap in seconds when no pause is found. Must be smaller than chunk size. Matching words are merged where possible. Ignored for native chunking and GigaAM."
                }),
                "enable_asr_cache": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Cache ASR results in memory so SRT tweaks are instant. Disable if you want fresh ASR every run."
                }),
                "diarization": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Speaker attribution:\n• True: Preserve speaker turns when supported\n• False: Plain transcription without speaker turns\n\nKeep diarization off for GigaAM. Granite 4.1 plus provides native speaker turns and uses the Qwen forced aligner when word timings are also requested. Audio.cpp preserves speaker turns when the selected model returns them and warns otherwise."
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "asr_timing_data", "info")
    FUNCTION = "transcribe"
    CATEGORY = "TTS Audio Suite/✏️ ASR"

    def transcribe(
        self,
        engine: Dict[str, Any],
        audio: Any,
        language: str = "Auto",
        task: str = "transcribe",
        timestamps: str = "none",
        diarization: bool = False,
        chunk_size: int = 30,
        overlap: int = 2,
        enable_asr_cache: bool = True,
    ):
        if not isinstance(engine, dict):
            raise ValueError("Engine input must be a configuration dict")

        capabilities = engine.get("capabilities", [])
        if capabilities and "asr" not in capabilities:
            raise ValueError("Engine does not support ASR")

        audio_dict = self.normalize_audio_input(audio, "audio")

        # Warn if forced aligner is enabled but language is not supported by aligner
        if engine.get("config", engine).get("asr_use_forced_aligner", False):
            aligner_supported = {
                "Chinese", "English", "Cantonese", "French", "German",
                "Italian", "Japanese", "Korean", "Portuguese", "Russian", "Spanish"
            }
            if language != "Auto" and language not in aligner_supported:
                print(f"⚠️ Forced aligner may not support language '{language}'. "
                      f"Supported: {sorted(aligner_supported)}")
        forced_aligner_enabled = engine.get("config", engine).get("asr_use_forced_aligner", False)

        req = ASRRequest(
            audio=audio_dict,
            language=None if language == "Auto" else language,
            task=task,
            timestamps=timestamps,
            chunk_size=chunk_size,
            overlap=overlap,
            use_forced_aligner=forced_aligner_enabled,
            diarization=diarization,
        )

        cache_key = None
        engine_type = engine.get("engine_type")
        if enable_asr_cache:
            hash_audio = audio_dict
            if engine_type == "gigaam_asr":
                waveform = audio_dict["waveform"]
                hash_audio = {**audio_dict, "waveform": waveform.detach().float()}

            audio_component = generate_stable_audio_component(reference_audio=hash_audio)
            engine_cfg = engine.get("config", engine)
            cache_data = {
                "engine_type": engine_type,
                "family": engine_cfg.get("family"),
                "package_id": engine_cfg.get("package_id"),
                "model_id": engine_cfg.get("model_id"),
                "model_path": engine_cfg.get("model_path"),
                "connection_mode": engine_cfg.get("connection_mode"),
                "server_url": engine_cfg.get("server_url"),
                "advanced_options": str(engine_cfg.get("advanced_options", {})),
                "model_name": engine_cfg.get("model_name"),
                "model_size": engine_cfg.get("model_size"),
                "device": engine_cfg.get("device"),
                "dtype": engine_cfg.get("dtype"),
                "attn": engine_cfg.get("attn_implementation"),
                "max_new_tokens": engine_cfg.get("max_new_tokens"),
                "forced_aligner": engine_cfg.get("asr_use_forced_aligner", False),
                "asr_translate_target_language": engine_cfg.get("asr_translate_target_language"),
                "asr_translate_instruction_override": engine_cfg.get("asr_translate_instruction_override"),
                "do_sample": engine_cfg.get("do_sample"),
                "num_beams": engine_cfg.get("num_beams"),
                "temperature": engine_cfg.get("temperature"),
                "top_k": engine_cfg.get("top_k"),
                "top_p": engine_cfg.get("top_p"),
                "repetition_penalty": engine_cfg.get("repetition_penalty"),
                "length_penalty": engine_cfg.get("length_penalty"),
                "no_repeat_ngram_size": engine_cfg.get("no_repeat_ngram_size"),
                "early_stopping": engine_cfg.get("early_stopping"),
                "language": req.language,
                "task": req.task,
                "timestamps": req.timestamps,
                "diarization": req.diarization,
                "chunk_size": req.chunk_size,
                "overlap": req.overlap,
                "audio_component": audio_component,
            }
            if engine_type == "gigaam_asr":
                _add_gigaam_cache_options(cache_data, engine_cfg, waveform)
            cache_key = str(sorted(cache_data.items()))
            cached = GLOBAL_ASR_CACHE.get(cache_key)
            if cached is not None:
                print("💾 CACHE HIT: Using cached ASR result")
                result = cached
            else:
                result = run_asr(engine, req)
                GLOBAL_ASR_CACHE[cache_key] = result
        else:
            result = run_asr(engine, req)

        info = format_asr_info(result)
        if timestamps == "word" and not result.segments:
            info = append_info_items(
                info,
                "WARNINGS",
                "Word timing data was requested, but this run returned no timed segments.",
            )
            if engine_type != "gigaam_asr" and not forced_aligner_enabled:
                info = append_info_items(
                    info,
                    "NOTES",
                    "If you need high-quality subtitle timing from ASR output, enable the Qwen3 Forced Aligner when supported by the engine.",
                )
        elif timestamps == "none":
            info = append_info_items(
                info,
                "NOTES",
                "asr_timing_data has no word timings because timestamps=none.",
            )

        return (result.text or "", asr_result_to_json(result), info)


NODE_CLASS_MAPPINGS = {
    "UnifiedASRTranscribeNode": UnifiedASRTranscribeNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnifiedASRTranscribeNode": "✏️ ASR Transcribe"
}

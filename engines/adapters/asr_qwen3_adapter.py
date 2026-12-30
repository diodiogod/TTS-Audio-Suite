"""
Qwen3-ASR adapter for unified ASR pipeline.
Uses qwen_asr package (transformers backend) and optional forced aligner.
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import comfy.model_management as model_management
import comfy.utils

from engines.qwen3_asr.prompting import DEFAULT_TRANSLATE_INSTRUCTION_TEMPLATE
from utils.asr.chunking import chunk_ranges, iter_chunks
from utils.asr.chunk_merger import Transcript
from utils.asr.types import ASRRequest, ASRResult, ASRWord


class Qwen3ASREngineAdapter:
    def __init__(self, engine_data: Dict[str, Any]):
        self.engine_data = engine_data
        self.config = engine_data.get("config", engine_data)

    def _resolve_precision(self, precision: str) -> torch.dtype:
        if precision == "bf16":
            return torch.bfloat16
        if precision == "fp16":
            return torch.float16
        if precision == "fp32":
            return torch.float32
        # auto
        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability()
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32

    def _get_model(self, req: ASRRequest):
        from utils.models.unified_model_interface import unified_model_interface, ModelLoadConfig
        from utils.device import resolve_torch_device

        device = self.config.get("device", "auto")
        if model_management.cpu_mode():
            device = "cpu"
        elif device != "cpu":
            device = resolve_torch_device(device)

        # Infer ASR model variant from existing Qwen3 model_size setting
        model_size = self.config.get("model_size", "1.7B")
        model_name = "Qwen3-ASR-0.6B" if model_size == "0.6B" else "Qwen3-ASR-1.7B"
        model_id = model_name

        precision = self.config.get("dtype", "auto")

        attn = self.config.get("attn_implementation", "auto")
        if attn == "auto":
            flash_attn = False
        else:
            flash_attn = attn == "flash_attention_2"

        forced_aligner_enabled = self.config.get("asr_use_forced_aligner", False)

        forced_aligner_model = "Qwen3-ForcedAligner-0.6B" if forced_aligner_enabled else ""

        additional_params = {
            "precision": precision,
            "attn_implementation": "flash_attention_2" if flash_attn else "sdpa",
            "max_new_tokens": int(self.config.get("max_new_tokens", 256)),
        }

        if forced_aligner_enabled:
            additional_params["forced_aligner"] = forced_aligner_model
            additional_params["forced_aligner_kwargs"] = None

        config = ModelLoadConfig(
            engine_name="qwen3_asr",
            model_type="asr",
            model_name=model_name,
            model_path=model_id,
            device=device,
            runtime_mode=self.config.get("runtime_mode", "main_environment"),
            runtime_profile=self.config.get("runtime_profile"),
            additional_params=additional_params,
        )

        return unified_model_interface.load_model(config)

    def _prepare_audio(self, audio: Dict[str, Any]) -> torch.Tensor:
        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]

        if waveform.ndim == 3:
            waveform = waveform[0]
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0)
        else:
            waveform = waveform[0]

        if sample_rate != 16000:
            w = waveform.view(1, 1, -1)
            w = F.interpolate(w, size=int(w.shape[-1] * 16000 / sample_rate), mode="linear", align_corners=False)
            waveform = w.view(-1)
        return waveform

    def _build_translate_context(self, req: ASRRequest, target_language: str, instruction_template: str) -> str:
        source_language = (
            req.language
            if req.language and req.language.lower() != "auto"
            else "the spoken source language"
        )
        context = str(instruction_template or DEFAULT_TRANSLATE_INSTRUCTION_TEMPLATE).strip()
        context = context.replace("{source_language}", source_language)
        context = context.replace("{language}", source_language)
        context = context.replace("{target_language}", target_language)
        return context

    def transcribe(self, req: ASRRequest) -> ASRResult:
        model_management.throw_exception_if_processing_interrupted()

        model = self._get_model(req)
        waveform = self._prepare_audio(req.audio)
        sample_rate = 16000

        target_language = self.config.get("asr_translate_target_language", "English")
        translate_instruction_override = str(
            self.config.get("asr_translate_instruction_override", DEFAULT_TRANSLATE_INSTRUCTION_TEMPLATE)
            or DEFAULT_TRANSLATE_INSTRUCTION_TEMPLATE
        ).strip()
        warnings: List[str] = []
        notes: List[str] = []
        translate_mode = req.task == "translate"
        language = None if not req.language or req.language.lower() == "auto" else req.language
        if translate_mode:
            return_ts = False
            language = target_language
            notes.append(
                f"Qwen translation target is '{target_language}'. In this integration, translation is still prompt-driven, but the target language is also forced through Qwen's assistant prompt path instead of leaving language control empty."
            )
            if translate_instruction_override != DEFAULT_TRANSLATE_INSTRUCTION_TEMPLATE:
                notes.append(
                    "Qwen custom translation instruction override is active on the engine node. This only affects ASR translation mode and can change model behavior significantly."
                )
            if req.timestamps == "word" or req.use_forced_aligner or self.config.get("asr_use_forced_aligner", False):
                warnings.append("Qwen timestamps skipped: translation mode returns text only.")
        else:
            return_ts = req.timestamps == "word" or req.use_forced_aligner or self.config.get("asr_use_forced_aligner", False)
        context = (
            self._build_translate_context(req, target_language, translate_instruction_override)
            if translate_mode else ""
        )

        wav_np = waveform.cpu().numpy()
        ranges = chunk_ranges(wav_np, sample_rate, req.chunk_size, req.overlap)
        transcript = Transcript()
        if getattr(model, "backend", None) == "transformers":
            from utils.asr.progress_callback import ASRProgressStreamer
            total_tokens = int(self.config.get("max_new_tokens", 256)) * len(ranges)
            model._streamer_factory = lambda max_new_tokens, pb: ASRProgressStreamer(
                max_new_tokens or total_tokens, pb, label="ASR",
            )
            model._progress_bar = comfy.utils.ProgressBar(total_tokens)

        for chunk, offset, overlap in iter_chunks(wav_np, sample_rate, ranges):
            results = model.transcribe(
                audio=[(chunk, sample_rate)],
                context=[context],
                language=language,
                return_time_stamps=return_ts,
            )
            res = results[0]
            stamps = getattr(res, "time_stamps", None) if return_ts else None
            words = [
                ASRWord(ts.start_time + offset, ts.end_time + offset, ts.text)
                for ts in (stamps or [])
            ]
            transcript.add_words(res.text, words, overlap)

        output_language = getattr(results[0], "language", None)
        if translate_mode:
            output_language = target_language

        raw = None
        if warnings or notes:
            raw = {}
            if warnings:
                raw["warnings"] = warnings
            if notes:
                raw["notes"] = notes

        return ASRResult(text=transcript.text, language=output_language, segments=transcript.segments, raw=raw)

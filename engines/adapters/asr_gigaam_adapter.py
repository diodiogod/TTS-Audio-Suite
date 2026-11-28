"""GigaAM ONNX adapter for the unified ASR pipeline."""

from engines.gigaam_asr import DEFAULT_PRECISION, MULTILINGUAL_MODEL_NAME, V4_CTC_MODEL_NAME
from engines.gigaam_asr.runtime import (
    ENGINE_NAME,
    MAX_CLIP_SECONDS,
    MIN_CLIP_SAMPLES,
    SAMPLE_RATE,
    normalize_language,
    validate_precision,
)
from engines.gigaam_asr.v4_ctc import normalize_language as normalize_v4_language
from utils.asr.types import ASRRequest, ASRResult


def _prepare_audio(audio):
    import torch

    waveform = audio["waveform"].detach().to(device="cpu", dtype=torch.float32)
    sample_rate = audio["sample_rate"]
    if waveform.ndim == 3:
        if waveform.shape[0] != 1:
            raise ValueError("GigaAM expects one audio item. Process each batch item separately.")
        waveform = waveform[0]
    if waveform.ndim == 2 and waveform.shape[0] > 0:
        waveform = waveform.mean(dim=0)
    if waveform.ndim != 1 or not waveform.numel() or sample_rate <= 0:
        raise ValueError("GigaAM expects a non-empty audio waveform and a positive sample rate.")
    if sample_rate != SAMPLE_RATE:
        from torchaudio.functional import resample

        waveform = resample(waveform, orig_freq=sample_rate, new_freq=SAMPLE_RATE)
    return waveform.numpy()


def _pause_cut(audio, max_samples):
    import numpy as np

    frame_size = SAMPLE_RATE // 50
    limit = min(audio.size, max_samples)
    frame_count = limit // frame_size
    frames = audio[:frame_count * frame_size].reshape(frame_count, frame_size)
    power = np.mean(frames**2, axis=1)

    # Preserve separate phrases when a sustained, nearly silent gap is available.
    quiet = power < 0.0001**2
    starts, ends = np.flatnonzero(np.diff(quiet, prepend=False, append=False)).reshape(-1, 2).T
    centers = (starts + ends) * frame_size // 2
    min_cut = min(5 * SAMPLE_RATE, max_samples // 2)
    pauses = centers[(ends - starts >= 25) & (starts > 0) & (ends < frame_count) & (centers >= min_cut)]
    if pauses.size:
        return int(pauses[0])

    # When a split is required, prefer a quieter 160 ms window near the limit.
    search_frames = min(5 * SAMPLE_RATE, max_samples // 2) // frame_size
    if audio.size > max_samples and search_frames >= 8:
        quiet = power[-search_frames:] < 0.01**2
        windows = np.lib.stride_tricks.sliding_window_view(quiet, 8).all(axis=1)
        matches = np.flatnonzero(windows)
        if matches.size:
            return int((frame_count - search_frames + matches[-1] + 4) * frame_size)
    return limit


def _iter_audio_chunks(audio, max_samples):
    if audio.size <= max_samples:
        yield audio
        return

    start = 0
    while start < audio.size:
        end = start + _pause_cut(audio[start:], max_samples)
        yield audio[start:end]
        start = end


def _request_options(req, language_normalizer):
    if req.task != "transcribe":
        raise ValueError("GigaAM supports transcription only. Select task=transcribe.")
    if req.timestamps != "none":
        raise ValueError("Select timestamps=none for GigaAM transcription.")
    if req.diarization:
        raise ValueError("Set diarization to false for GigaAM transcription.")
    if req.use_forced_aligner:
        raise ValueError("Disable the forced aligner for GigaAM transcription.")

    max_seconds = min(req.chunk_size or MAX_CLIP_SECONDS, MAX_CLIP_SECONDS)
    max_samples = int(max_seconds * SAMPLE_RATE)
    if max_samples < MIN_CLIP_SAMPLES:
        raise ValueError("Set GigaAM chunk_size to 0 or a positive duration of at least 20 ms.")
    return language_normalizer(req.language), max_samples


class GigaAMASREngineAdapter:
    def __init__(self, engine_data):
        config = engine_data.get("config", engine_data)
        self.model_name = config.get("model_name", MULTILINGUAL_MODEL_NAME)
        if self.model_name not in (MULTILINGUAL_MODEL_NAME, V4_CTC_MODEL_NAME):
            raise ValueError(f"Unknown GigaAM ASR model: {self.model_name}.")
        if config.get("device", "cpu") != "cpu":
            raise ValueError("GigaAM ASR runs on CPU only.")
        self.precision = validate_precision(config.get("precision", DEFAULT_PRECISION))

    def _get_model(self):
        from utils.models.unified_model_interface import ModelLoadConfig, unified_model_interface

        # Keep the existing cache key for workflows using the INT8 default.
        additional_params = {} if self.precision == DEFAULT_PRECISION else {"precision": self.precision}
        return unified_model_interface.load_model(ModelLoadConfig(
            engine_name=ENGINE_NAME,
            model_type="asr",
            model_name=self.model_name,
            model_path=self.model_name,
            device="cpu",
            additional_params=additional_params,
        ))

    def transcribe(self, req: ASRRequest) -> ASRResult:
        is_ctc = self.model_name == V4_CTC_MODEL_NAME
        language, max_samples = _request_options(req, normalize_v4_language if is_ctc else normalize_language)

        from comfy.model_management import throw_exception_if_processing_interrupted

        throw_exception_if_processing_interrupted()
        audio = _prepare_audio(req.audio)
        if req.chunk_size == 0 and audio.size > max_samples:
            raise ValueError("GigaAM clips are limited to 30 seconds. Set chunk_size to 1–30 to process longer audio.")

        text = self._transcribe_chunks(audio, language, max_samples)
        reported_language = None if is_ctc or language == "auto" else language
        return ASRResult(text=text, language=reported_language)

    def _transcribe_chunks(self, audio, language, max_samples):
        import numpy as np
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar

        model = None
        text_parts = []
        progress = ProgressBar(audio.size)
        for chunk in _iter_audio_chunks(audio, max_samples):
            throw_exception_if_processing_interrupted()
            if chunk.any():
                if model is None:
                    model = self._get_model()
                padded = chunk
                if chunk.size < MIN_CLIP_SAMPLES:
                    padded = np.pad(chunk, (0, MIN_CLIP_SAMPLES - chunk.size))
                text = model.transcribe_clip(padded, language).strip()
                throw_exception_if_processing_interrupted()
                if text:
                    text_parts.append(text)
            progress.update(chunk.size)

        return " ".join(text_parts)

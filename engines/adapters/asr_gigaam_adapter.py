"""GigaAM adapter for the unified ASR pipeline."""

from time import perf_counter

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
    return waveform.contiguous().numpy()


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


def _pad_onnx_clip(clip):
    if clip.size >= MIN_CLIP_SAMPLES:
        return clip

    import numpy as np

    return np.pad(clip, (0, MIN_CLIP_SAMPLES - clip.size))


def _validate_request(req, backend):
    if req.task != "transcribe":
        raise ValueError("GigaAM supports transcription only. Select task=transcribe.")
    if req.timestamps not in ("none", "word"):
        raise ValueError("GigaAM timestamps must be none or word.")
    if backend == "onnx" and req.timestamps == "word":
        raise ValueError("Select backend=pytorch for GigaAM word timestamps, or set timestamps=none.")
    if req.diarization:
        raise ValueError("Set diarization to false for GigaAM transcription.")
    if req.use_forced_aligner:
        raise ValueError("Disable the forced aligner for GigaAM transcription.")


def resolve_backend_options(config, timestamps="none"):
    """Resolve the backend, precision and device for inference, caching and model status."""
    backend = config.get("backend", "onnx")
    device = config.get("device", "auto")
    if backend == "auto":
        from engines.gigaam_asr.torch_runtime import resolve_torch_device

        device = resolve_torch_device(device)
        backend = "pytorch" if device == "cuda" or timestamps == "word" else "onnx"

    if backend == "pytorch":
        from engines.gigaam_asr.torch_runtime import resolve_torch_options

        precision, device = resolve_torch_options(config.get("torch_precision", "auto"), device)
        return backend, precision, device
    if backend == "onnx":
        if device not in ("auto", "cpu"):
            raise ValueError("GigaAM ONNX runs on CPU. Select device=auto or cpu, or backend=pytorch.")
        return backend, validate_precision(config.get("precision", DEFAULT_PRECISION)), "cpu"
    raise ValueError("GigaAM backend must be auto, onnx or pytorch.")


class GigaAMASREngineAdapter:
    def __init__(self, engine_data):
        self.config = engine_data.get("config", engine_data)
        self.model_name = self.config.get("model_name", MULTILINGUAL_MODEL_NAME)
        if self.model_name not in (MULTILINGUAL_MODEL_NAME, V4_CTC_MODEL_NAME):
            raise ValueError(f"Unknown GigaAM ASR model: {self.model_name}.")

    def _get_model(self, backend, precision, device):
        from utils.models.unified_model_interface import ModelLoadConfig, unified_model_interface

        # Keep all existing ONNX cache keys, including those without a precision parameter.
        additional_params = {}
        if backend == "pytorch":
            additional_params = {"backend": "pytorch", "precision": precision}
        elif precision != DEFAULT_PRECISION:
            additional_params["precision"] = precision
        return unified_model_interface.load_model(ModelLoadConfig(
            engine_name=ENGINE_NAME,
            model_type="asr",
            model_name=self.model_name,
            model_path=self.model_name,
            device=device,
            additional_params=additional_params,
        ))

    def transcribe(self, req: ASRRequest) -> ASRResult:
        from comfy.model_management import throw_exception_if_processing_interrupted

        backend, precision, device = resolve_backend_options(self.config, req.timestamps)
        _validate_request(req, backend)
        is_ctc = self.model_name == V4_CTC_MODEL_NAME
        language = (normalize_v4_language if is_ctc else normalize_language)(req.language)

        throw_exception_if_processing_interrupted()
        audio = _prepare_audio(req.audio)
        duration = audio.size / SAMPLE_RATE
        print(
            f"🎙️ GigaAM ASR Settings: model={self.model_name} | backend={backend} | "
            f"device={device} | precision={precision} | language={language} | "
            f"timestamps={req.timestamps} | audio={duration:.2f}s",
            flush=True,
        )
        started = perf_counter()
        if backend == "pytorch":
            throw_exception_if_processing_interrupted()
            result = self._transcribe_torch(audio, req, language, is_ctc, precision, device)
        else:
            result = self._transcribe_onnx(audio, req, language, is_ctc, precision)
        throw_exception_if_processing_interrupted()
        print(f"✅ GigaAM ASR transcribed {duration:.2f}s of audio in {perf_counter() - started:.2f}s", flush=True)
        return result

    def _transcribe_torch(self, audio, req, language, is_ctc, precision, device):
        from engines.gigaam_asr.torch_runtime import preflight_torch_audio

        reported_language = None if is_ctc or language == "auto" else language
        empty = preflight_torch_audio(audio, reported_language)
        if empty is not None:
            return empty
        return self._get_model("pytorch", precision, device).transcribe(
            audio, reported_language, word_timestamps=req.timestamps == "word",
            preflight=False,
        )

    def _transcribe_onnx(self, audio, req, language, is_ctc, precision):
        max_seconds = min(req.chunk_size or MAX_CLIP_SECONDS, MAX_CLIP_SECONDS)
        max_samples = int(max_seconds * SAMPLE_RATE)
        if max_samples < MIN_CLIP_SAMPLES:
            raise ValueError("Set GigaAM chunk_size to 0 or a positive duration of at least 20 ms.")
        if req.chunk_size == 0 and audio.size > max_samples:
            raise ValueError("GigaAM clips are limited to 30 seconds. Set chunk_size to 1–30 to process longer audio.")

        text = self._transcribe_chunks(audio, language, max_samples, precision)
        reported_language = None if is_ctc or language == "auto" else language
        return ASRResult(text=text, language=reported_language)

    def _transcribe_chunks(self, audio, language, max_samples, precision):
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar

        model = None
        text_parts = []
        progress = ProgressBar(audio.size)
        last_print = perf_counter()
        processed_samples = 0
        for chunk in _iter_audio_chunks(audio, max_samples):
            throw_exception_if_processing_interrupted()
            if chunk.any():
                if model is None:
                    model = self._get_model("onnx", precision, "cpu")
                text = model.transcribe_clip(_pad_onnx_clip(chunk), language).strip()
                throw_exception_if_processing_interrupted()
                if text:
                    text_parts.append(text)
            progress.update(chunk.size)
            processed_samples += chunk.size
            now = perf_counter()
            if audio.size > max_samples and (now - last_print >= 1 or processed_samples == audio.size):
                print(
                    f"   GigaAM ONNX: {processed_samples / SAMPLE_RATE:.1f}/{audio.size / SAMPLE_RATE:.1f}s audio processed",
                    flush=True,
                )
                last_print = now

        return " ".join(text_parts)

"""Official PyTorch GigaAM inference and Suite-managed model assets."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from engines.gigaam_asr import MULTILINGUAL_MODEL_NAME, V4_CTC_MODEL_NAME
from engines.gigaam_asr.runtime import (
    ENGINE_NAME,
    MAX_CLIP_SECONDS,
    MIN_CLIP_SAMPLES,
    SAMPLE_RATE,
    _model_file_size,
    normalize_language,
)
from engines.gigaam_asr.v4_ctc import normalize_language as normalize_v4_language
from utils.asr.types import ASRResult, ASRSegment, ASRWord, asr_segment_to_dict

GIGAAM_REVISION = "e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
GIGAAM_INSTALL_COMMAND = (
    "python -m pip install --no-deps "
    f"git+https://github.com/salute-developers/GigaAM.git@{GIGAAM_REVISION}"
)
GIGAAM_CDN = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
TORCH_MODEL_SUBDIR = Path(ENGINE_NAME) / "pytorch"
TORCH_PRECISIONS = ("auto", "float32", "float16")
_TORCH_MODELS = {
    V4_CTC_MODEL_NAME: ("v4_ctc", {"v4_ctc.ckpt": 472_398_109}),
    MULTILINGUAL_MODEL_NAME: (
        "multilingual_v2_rnnt",
        {
            "multilingual_v2_rnnt.ckpt": 1_574_887_968,
            "multilingual_v2_rnnt_raw_tokenizer.model": 26_877,
            "multilingual_v2_rnnt_e2e_tokenizer.model": 54_214,
        },
    ),
}
_VAD_FILES = {"vad.ckpt": 5_417_979}
_DOWNLOAD_LOCK = Lock()


def _resolve_torch_device(device):
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("GigaAM PyTorch device must be auto, cpu or cuda.")
    if device == "cpu":
        return device

    from comfy.cli_args import args

    if args.cpu:
        if device == "cuda":
            raise ValueError("GigaAM PyTorch CUDA is disabled by ComfyUI --cpu. Select cpu or auto.")
        return "cpu"

    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available():
        raise ValueError("GigaAM PyTorch CUDA is unavailable. Select cpu or auto.")
    return device


def resolve_torch_options(precision, device):
    """Return the effective encoder precision and device used as the Suite cache key."""
    if precision not in TORCH_PRECISIONS:
        raise ValueError("GigaAM PyTorch precision must be auto, float32 or float16.")
    device = _resolve_torch_device(device)
    if precision == "auto":
        precision = "float16" if device == "cuda" else "float32"
    if precision == "float16" and device != "cuda":
        raise ValueError("GigaAM PyTorch float16 requires CUDA. Select float32 or auto on CPU.")
    return precision, device


def _model_directories():
    from utils.models.extra_paths import get_all_tts_model_paths

    return [Path(root) / TORCH_MODEL_SUBDIR for root in get_all_tts_model_paths("TTS")]


def _has_assets(directory, files):
    return all(_model_file_size(directory / name) == size for name, size in files.items())


def is_torch_model_installed(model_name, precision):
    if model_name not in _TORCH_MODELS or precision not in TORCH_PRECISIONS:
        return False
    # fp16_encoder changes how the same checkpoint is loaded.
    _, files = _TORCH_MODELS[model_name]
    return any(_has_assets(directory, files) for directory in _model_directories())


def _asset_directory(files):
    from utils.security.path_access import allowed_path

    with _DOWNLOAD_LOCK:
        directories = _model_directories()
        for directory in directories:
            if _has_assets(directory, files):
                for name in files:
                    allowed_path(directory / name)
                return str(directory.resolve())

        target = Path(allowed_path(directories[0]))
        if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
            raise FileNotFoundError(
                f"GigaAM PyTorch assets are missing or incomplete in offline mode. "
                f"Place {', '.join(files)} in {target}."
            )

        from utils.downloads.unified_downloader import unified_downloader

        target.mkdir(parents=True, exist_ok=True)
        # Publish complete files atomically so a failed download never appears installed.
        with TemporaryDirectory(prefix=".download-", dir=target) as staging:
            for name, size in files.items():
                destination = target / name
                if _model_file_size(destination) == size:
                    allowed_path(destination)
                    continue
                candidate = Path(staging) / name
                if (
                    not unified_downloader.download_file(
                        f"{GIGAAM_CDN}/{name}", str(candidate), f"GigaAM PyTorch/{name}"
                    )
                    or _model_file_size(candidate) != size
                ):
                    raise RuntimeError(f"GigaAM PyTorch download is incomplete: {name}.")
                candidate.replace(destination)
        return str(target)


def _head_segments(result, duration, long_form):
    if long_form:
        segments = [(item.start, item.end, item) for item in result.segments]
    else:
        segments = [(0.0, duration, result)]
    return [
        ASRSegment(
            start=start,
            end=end,
            text=item.text,
            words=[
                ASRWord(start=word.start, end=word.end, text=word.text)
                for word in item.words or ()
            ],
        )
        for start, end, item in segments
        if item.text.strip()
    ]


def _normalize_result(heads, duration, long_form, language, word_timestamps):
    segments = _head_segments(heads["e2e"], duration, long_form)
    raw_segments = _head_segments(heads["raw"], duration, long_form)
    return ASRResult(
        text=" ".join(segment.text for segment in segments),
        language=language,
        segments=segments if word_timestamps else [],
        raw={
            "text": " ".join(segment.text for segment in raw_segments),
            "segments": (
                [asr_segment_to_dict(segment) for segment in raw_segments]
                if word_timestamps else []
            ),
        },
    )


def preflight_torch_audio(samples, language):
    """Return an empty result or check prerequisites for native decoding."""
    # Audio below one mel window cannot supply a native feature frame.
    if samples.size < MIN_CLIP_SAMPLES or not samples.any():
        return ASRResult(text="", language=language, raw={"text": "", "segments": []})
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("GigaAM PyTorch needs ffmpeg on PATH to transcribe audio.")
    return None


class TorchGigaamModel:
    """Own one official dual-head ASR model and its optional native VAD."""

    def __init__(self, model_name, precision, device):
        if model_name not in _TORCH_MODELS:
            raise ValueError(f"Unsupported GigaAM ASR model '{model_name}'.")
        self.precision, self.device = resolve_torch_options(precision, device)
        try:
            from gigaam import load_model
        except ImportError as exc:
            raise RuntimeError(
                "GigaAM PyTorch is unavailable. Install the pinned GigaAM package in "
                f"ComfyUI's Python environment:\n  {GIGAAM_INSTALL_COMMAND}\nImport error: {exc}"
            ) from exc

        self.model_name = model_name
        upstream_name, files = _TORCH_MODELS[model_name]
        self._load_model = load_model
        self._lock = Lock()
        self._vad = None
        self._model = load_model(
            upstream_name,
            download_root=_asset_directory(files),
            device=self.device,
            fp16_encoder=self.precision == "float16",
        )

    def parameters(self):
        for model in (self._model, self._vad):
            if model is not None:
                yield from model.parameters()

    def unload(self):
        with self._lock:
            self._model = None
            self._vad = None

    def transcribe(self, samples, language, word_timestamps, *, preflight=True):
        from comfy.model_management import throw_exception_if_processing_interrupted

        with self._lock:
            if self._model is None:
                raise RuntimeError("GigaAM PyTorch was unloaded. Reload the GigaAM engine.")
            if samples.ndim != 1 or not samples.size:
                raise ValueError("GigaAM expects non-empty mono 16 kHz audio.")
            if self.model_name == V4_CTC_MODEL_NAME:
                normalize_v4_language(language)
                language = None
            else:
                language = normalize_language(language)
                if language == "auto":
                    language = None
            throw_exception_if_processing_interrupted()
            if preflight:
                empty = preflight_torch_audio(samples, language)
                if empty is not None:
                    return empty

            duration = samples.size / SAMPLE_RATE
            long_form = samples.size > MAX_CLIP_SECONDS * SAMPLE_RATE
            heads = self._transcribe_native(samples, language, word_timestamps, long_form)
            return _normalize_result(heads, duration, long_form, language, word_timestamps)

    def _transcribe_native(self, samples, language, word_timestamps, long_form):
        import soundfile
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar

        progress = ProgressBar(2 if long_form else 1)

        def check_interrupt(_module, _inputs):
            throw_exception_if_processing_interrupted()

        with TemporaryDirectory(prefix="gigaam-audio-") as directory:
            path = str(Path(directory) / "audio.wav")
            soundfile.write(path, samples, SAMPLE_RATE, subtype="FLOAT")
            with self._model.encoder.register_forward_pre_hook(check_interrupt):
                if long_form:
                    print("🔍 GigaAM PyTorch: detecting speech with upstream VAD")
                    if self._vad is None:
                        self._vad = self._load_model(
                            "vad",
                            download_root=_asset_directory(_VAD_FILES),
                            device=self.device,
                            fp16_encoder=False,
                        )

                    def vad_probs(audio):
                        with self._vad.register_forward_pre_hook(check_interrupt):
                            probabilities = self._vad.speech_probs(audio).numpy()
                        throw_exception_if_processing_interrupted()
                        progress.update(1)
                        print("🎙️ GigaAM PyTorch: decoding speech segments")
                        return probabilities

                    # The callback keeps native VAD weights under Suite lifecycle control.
                    heads = self._model.transcribe_longform(
                        path, language=language, word_timestamps=word_timestamps, vad=vad_probs
                    )
                    print(f"✅ GigaAM PyTorch: decoded {len(heads['e2e'].segments)} speech segments")
                else:
                    heads = self._model.transcribe(
                        path, language=language, word_timestamps=word_timestamps
                    )
        throw_exception_if_processing_interrupted()
        progress.update(1)
        return heads

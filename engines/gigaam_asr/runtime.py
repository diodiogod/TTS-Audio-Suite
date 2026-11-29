"""CPU runtime for the published GigaAM Multilingual-v2 RNN-T ONNX packages.

Adapted from the v0.3.1 ONNX client, packaged by Maksim Popkov:
https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/multi_client.py
"""

# MIT License
#
# Copyright (c) 2026 Giga
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import os
from pathlib import Path, PurePosixPath
from stat import S_ISREG

from engines.gigaam_asr import DEFAULT_PRECISION, GIGAAM_PRECISIONS
from engines.gigaam_asr import MULTILINGUAL_MODEL_NAME as MODEL_NAME


ENGINE_NAME = "gigaam_asr"
MODEL_REPO_ID = "ai-babai/gigaam-multilingual-v2-onnx"
MODEL_REVISION = "2ba2f3882940b11703320abcbf3163b0247a57ef"
SAMPLE_RATE = 16_000
MAX_CLIP_SECONDS = 30
MIN_CLIP_SAMPLES = 320

GIGAAM_LANGUAGES = {
    "auto": "Auto",
    "ru": "Russian",
    "en": "English",
    "kk": "Kazakh",
    "ky": "Kyrgyz",
    "uz": "Uzbek",
    "be": "Belarusian",
    "fr": "French",
    "es": "Spanish",
    "ba": "Bashkir",
    "ka": "Georgian",
    "hy": "Armenian",
    "ro": "Romanian",
    "tk": "Turkmen",
    "az": "Azerbaijani",
    "tg": "Tajik",
    "de": "German",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "tt": "Tatar",
}

_PREFIX = "multilingual_v2_rnnt"
_FLOAT_ENCODER = f"{_PREFIX}_encoder.onnx"
_EXTERNAL_WEIGHTS = f"{_PREFIX}_encoder.weights.bin"
_ADVANCE = f"{_PREFIX}_advance.onnx"
_MEL = f"{_PREFIX}_mel.npz"
_TOKENIZER = f"{_PREFIX}_e2e_tokenizer.model"
# Exact byte counts from the Hub tree for MODEL_REVISION. The encoder is first.
_COMMON_FILES = {"config.json": 3_561, _ADVANCE: 23_009_508, _MEL: 43_014, _TOKENIZER: 54_214}
_MODEL_FILES = {
    "int8": {f"{_PREFIX}_encoder.int8.onnx": 787_823_851, "manifest.json": 2_713, **_COMMON_FILES},
    "int4": {f"{_PREFIX}_encoder.int4.onnx": 496_211_213, "manifest.json": 2_598, **_COMMON_FILES},
    "fp16": {_FLOAT_ENCODER: 2_107_025, _EXTERNAL_WEIGHTS: 1_575_965_952, "manifest.json": 813, **_COMMON_FILES},
    "fp32": {_FLOAT_ENCODER: 2_196_820, _EXTERNAL_WEIGHTS: 3_093_703_168, "manifest.json": 2_967, **_COMMON_FILES},
}
_LICENSE_FILES = ("LICENSE", "LICENSE-APACHE-2.0", "NOTICE")


def validate_precision(precision):
    if precision not in GIGAAM_PRECISIONS:
        raise ValueError(f"GigaAM precision must be one of {', '.join(GIGAAM_PRECISIONS)}.")
    return precision


def normalize_language(language):
    hint = (language or "").strip().lower()
    if not hint:
        return "auto"
    if hint == "kz":
        return "kk"
    for code, label in GIGAAM_LANGUAGES.items():
        if hint in (code, label.lower()):
            return code
    raise ValueError(f"GigaAM does not support '{language}'. Select Auto or a GigaAM language.")


def _model_file_size(path):
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_size if S_ISREG(info.st_mode) else None


def _has_model_files(directory, model_files):
    return all(_model_file_size(directory / name) == size for name, size in model_files.items())


def resolve_model_dir(precision=DEFAULT_PRECISION, *, download=True):
    model_files = _MODEL_FILES[validate_precision(precision)]
    subfolder = "" if precision == DEFAULT_PRECISION else precision
    return _resolve_model_dir(
        MODEL_NAME, MODEL_REPO_ID, MODEL_REVISION, subfolder,
        model_files, license_subfolder=subfolder, download=download,
    )


def _resolve_model_dir(model_name, repo_id, revision, subfolder, model_files, *, license_subfolder, download=True):
    from utils.models.extra_paths import get_all_tts_model_paths
    from utils.security.path_access import allowed_path

    relative_base = Path(ENGINE_NAME) / model_name
    roots = get_all_tts_model_paths("TTS")
    for root in roots:
        directory = Path(root) / relative_base / subfolder
        if _has_model_files(directory, model_files):
            return Path(allowed_path(directory))

    cached = _cached_model_dir(repo_id, revision, subfolder, model_files)
    if cached is not None or not download:
        return cached

    return _download_model_dir(
        model_name, repo_id, revision, Path(roots[0]) / relative_base,
        subfolder, model_files, license_subfolder,
    )


def _cached_model_dir(repo_id, revision, subfolder, model_files):
    from huggingface_hub import try_to_load_from_cache

    graph_path = PurePosixPath(subfolder, next(iter(model_files))).as_posix()
    cached = try_to_load_from_cache(repo_id, graph_path, revision=revision)
    if isinstance(cached, str):
        directory = Path(cached).parent
        if _has_model_files(directory, model_files):
            return directory


def _download_model_dir(model_name, repo_id, revision, target_base, subfolder, model_files, license_subfolder):
    from huggingface_hub.constants import HF_HUB_OFFLINE

    target_dir = target_base / subfolder
    # Suite's HTTP fallback needs an explicit guard when the host is offline.
    if HF_HUB_OFFLINE or os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}:
        raise FileNotFoundError(
            f"GigaAM model assets are missing in offline mode. Place {repo_id} "
            f"at revision {revision} in {target_dir} "
            "or populate the pinned Hugging Face cache."
        )

    from utils.downloads.unified_downloader import unified_downloader

    # The Suite downloader preserves repo-relative paths when using the HF CLI.
    files = []
    for name, size in model_files.items():
        path = PurePosixPath(subfolder, name).as_posix()
        file_info = {"remote": path, "local": path}
        # The shared downloader otherwise skips any existing file.
        if _model_file_size(target_dir / name) not in (None, size):
            file_info["force_download"] = True
        files.append(file_info)
    for name in _LICENSE_FILES:
        path = PurePosixPath(license_subfolder, name).as_posix()
        files.append({"remote": path, "local": path})
    base = unified_downloader.download_huggingface_model(
        repo_id=repo_id,
        model_name=model_name,
        files=files,
        engine_type=ENGINE_NAME,
        revision=revision,
        target_dir=str(target_base),
    )
    if base and _has_model_files(Path(base) / subfolder, model_files):
        return Path(base) / subfolder
    raise FileNotFoundError(
        f"GigaAM model download is incomplete. Install {repo_id} at revision {revision} in {target_dir}."
    )


def _onnx_session(ort, path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    return session


def _multilingual_encoder_session(ort, directory, encoder_file):
    from onnxruntime.capi.onnxruntime_pybind11_state import Fail

    try:
        return _onnx_session(ort, directory / encoder_file)
    except Fail as exc:
        if encoder_file != _FLOAT_ENCODER or "escapes model directory" not in str(exc):
            raise
        raise RuntimeError(
            "ONNX Runtime rejected the GigaAM external weights path. Place the encoder and "
            f"{_EXTERNAL_WEIGHTS} as regular files in the same Suite model directory. "
            "If a hardlink fails on macOS, use a filesystem clone or copy for the weights file."
        ) from exc


class _OnnxClipRuntime:
    def unload(self):
        self._sessions = None

    def _sessions_for_clip(self, audio):
        sessions = self._sessions
        if sessions is None:
            raise RuntimeError("GigaAM sessions were unloaded. Reload the GigaAM engine.")
        if audio.ndim != 1 or not MIN_CLIP_SAMPLES <= audio.size <= MAX_CLIP_SECONDS * SAMPLE_RATE:
            raise ValueError("GigaAM expects mono 16 kHz audio clips from 20 ms to 30 seconds.")
        return sessions


class GigaAMASRRuntime(_OnnxClipRuntime):
    """Run the full-context encoder and advance graph for the formatted e2e head."""

    def __init__(self, model_dir=None, *, precision=DEFAULT_PRECISION):
        model_files = _MODEL_FILES[validate_precision(precision)]
        try:
            import numpy as np
            import onnxruntime as ort
            import sentencepiece as spm
        except ImportError as exc:
            raise ImportError(
                "GigaAM requires NumPy, ONNX Runtime and SentencePiece. "
                "Install onnxruntime and sentencepiece in ComfyUI's Python environment."
            ) from exc

        directory = Path(model_dir) if model_dir is not None else resolve_model_dir(precision)
        if not _has_model_files(directory, model_files):
            raise FileNotFoundError(f"Incomplete GigaAM Multilingual-v2 {precision.upper()} package in {directory}.")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))["cfg"]
        language = cfg["language_conditioning"]
        self._slots = {code: index for index, code in enumerate(("auto", *language["languages"]))}
        self._num_slots = language["num_slots"]
        self._preprocessor = cfg["preprocessor"]
        self._head = manifest["head_order"].index("e2e")
        with np.load(directory / _MEL, allow_pickle=False) as mel:
            self._window = mel["window"]
            self._filterbank = mel["filterbank"]
        self._tokenizer = spm.SentencePieceProcessor(model_file=str(directory / _TOKENIZER))
        encoder = _multilingual_encoder_session(ort, directory, next(iter(model_files)))
        inputs = encoder.get_inputs()
        if len(inputs) != 3 or inputs[2].name != "language_vector":
            raise ValueError("Expected the GigaAM full-context ONNX encoder with language conditioning.")
        self._encoder_inputs = [item.name for item in inputs]
        self._features_dtype = np.float16 if inputs[0].type == "tensor(float16)" else np.float32
        self._language_dtype = np.float16 if inputs[2].type == "tensor(float16)" else np.float32
        self._sessions = encoder, _onnx_session(ort, directory / _ADVANCE)

    def transcribe_clip(self, audio, language="auto"):
        import numpy as np

        encoder, advance = self._sessions_for_clip(audio)

        preprocessor = self._preprocessor
        frames = np.lib.stride_tricks.sliding_window_view(audio, preprocessor["win_length"])[
            ::preprocessor["hop_length"]
        ]
        spectrum = np.fft.rfft(frames * self._window, n=preprocessor["n_fft"])
        power = spectrum.real**2 + spectrum.imag**2
        # Compute the same mel contraction without BLAS warnings in the host NumPy build.
        mel_power = np.einsum("tf,fm->tm", power, self._filterbank)
        mel = np.log(np.clip(mel_power, 1e-9, 1e9))
        features = mel.T[None, :, :].astype(self._features_dtype, copy=False)

        lang_vector = np.zeros((1, self._num_slots), dtype=self._language_dtype)
        lang_vector[0, self._slots[normalize_language(language)]] = 1
        sizes = np.array([features.shape[-1]], dtype=np.int64)
        lengths, projected = encoder.run(
            None, dict(zip(self._encoder_inputs, (features, sizes, lang_vector), strict=True))
        )
        (tokens,) = advance.run(None, {"projected": projected, "lengths": lengths})
        row = tokens[:, self._head, 0]
        return self._tokenizer.decode(row[row >= 0].tolist())

"""CPU runtime for the published GigaAM v4 CTC E2E ONNX package.

The frontend and greedy decoding follow the pinned ONNX client, packaged by
Maksim Popkov:
https://huggingface.co/ai-babai/gigaam-v4-onnx/blob/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e/ctc_transcribe.py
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

from itertools import groupby
from pathlib import Path

from . import DEFAULT_PRECISION, V4_CTC_MODEL_NAME
from .runtime import _OnnxClipRuntime, _has_model_files, _onnx_session, _resolve_model_dir, validate_precision


MODEL_REPO_ID = "ai-babai/gigaam-v4-onnx"
MODEL_REVISION = "b383b237364db47ff2e0682cde51be5396c97b7b"
_SUBFOLDER = "ctc-e2e"
_GRAPHS = {
    "int8": "model.int8.onnx",
    "int4": "model.int4.onnx",
    "fp16": "model.fp16.onnx",
    "fp32": "model.onnx",
}
_FRONTEND = "preprocessor.onnx"
_TOKENS = "tokens.txt"


def normalize_language(language):
    hint = (language or "").strip().lower()
    if hint in ("", "auto"):
        return "auto"
    if hint in ("ru", "russian"):
        return "ru"
    if hint in ("en", "english"):
        return "en"
    raise ValueError("GigaAM v4 CTC supports Russian and English. Select Auto, Russian, or English.")


def resolve_model_dir(precision=DEFAULT_PRECISION, *, download=True):
    return _resolve_model_dir(
        V4_CTC_MODEL_NAME, MODEL_REPO_ID, MODEL_REVISION, _SUBFOLDER,
        (_GRAPHS[validate_precision(precision)], _FRONTEND, _TOKENS),
        license_subfolder="", download=download,
    )


class GigaAMV4CTCRuntime(_OnnxClipRuntime):
    """Run the ONNX log-mel frontend and formatted CTC head."""

    def __init__(self, model_dir=None, *, precision=DEFAULT_PRECISION):
        graph = _GRAPHS[validate_precision(precision)]
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("Install onnxruntime in ComfyUI's Python environment for GigaAM v4 CTC.") from exc

        files = (graph, _FRONTEND, _TOKENS)
        directory = Path(model_dir) if model_dir is not None else resolve_model_dir(precision)
        if not _has_model_files(directory, files):
            raise FileNotFoundError(f"Incomplete GigaAM v4 CTC {precision.upper()} package in {directory}.")

        frontend = _onnx_session(ort, directory / _FRONTEND)
        asr = _onnx_session(ort, directory / graph)
        self._blank = int(asr.get_modelmeta().custom_metadata_map["blank_id"])
        self._tokens = {}
        for line in (directory / _TOKENS).read_text(encoding="utf-8").splitlines():
            token, index = line.rsplit(" ", 1)
            self._tokens[int(index)] = token.replace("▁", " ")
        self._sessions = frontend, asr

    def transcribe_clip(self, audio, language="auto"):
        import numpy as np

        frontend, asr = self._sessions_for_clip(audio)
        normalize_language(language)
        features, lengths = frontend.run(None, {
            "waveforms": audio[None, :],
            "waveform_lengths": np.array([audio.size], dtype=np.int64),
        })
        log_probs, encoded_lengths = asr.run(None, {"features": features, "feature_lengths": lengths})
        labels = log_probs[0, :int(encoded_lengths[0])].argmax(axis=-1)
        return "".join(self._tokens[label] for label, _ in groupby(labels) if label != self._blank)

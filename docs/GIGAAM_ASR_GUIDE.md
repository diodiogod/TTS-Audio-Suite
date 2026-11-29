---
type: Engine Guide
description: Transcribe audio in ComfyUI with GigaAM Multilingual-v2 or v4 CTC. Set up ONNX CPU or PyTorch with native word timings.
created: "2026-11-28"
---

# GigaAM ASR

GigaAM transcribes locally in ComfyUI. Multilingual-v2 supports 21 languages. v4 CTC supports Russian and English.

| Capability | ONNX | PyTorch |
| --- | --- | --- |
| Device | CPU | CPU or NVIDIA CUDA |
| Text | Formatted | Formatted and raw |
| Word timings and SRT | Text only | Native word timings in ASR Transcribe, usable by Text to SRT Builder |
| Long recordings | Pause-aware chunks up to 30 seconds | Official GigaAM VAD and long-form inference |
| Model precision | INT8, INT4, FP16 storage, FP32 | FP32 and CUDA FP16 encoder |

The engine node defaults to ONNX INT8. PyTorch uses the same node and requires the optional setup below.

## Setup

TTS Audio Suite's installer handles ONNX Runtime and SentencePiece for the ONNX backend.

For a manual setup, install missing packages with the Python executable that launches ComfyUI, then restart. Install `onnxruntime` for either model if ONNX Runtime is missing. Add `sentencepiece` for Multilingual-v2 if needed.

```sh
python -m pip install onnxruntime
python -m pip install sentencepiece
```

For PyTorch, install the pinned official GigaAM package with the Python executable that launches ComfyUI. Keep `--no-deps` so the installation preserves ComfyUI's PyTorch and the Suite's ONNX Runtime. Complete the normal Suite setup first. Put `ffmpeg` on the server's PATH and restart ComfyUI after installation. [Official package](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)

```sh
python -m pip install --no-deps "git+https://github.com/salute-developers/GigaAM.git@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
```

## Transcribe audio

Import the [GigaAM ASR Transcribe workflow](../example_workflows/GigaAM%20ASR%20Transcribe.json) and upload a clip in **Load Audio**. For an existing graph, connect **Load Audio** to **✏️ ASR Transcribe** and connect **⚙️ GigaAM ASR Engine** to its `engine` input.

Choose `gigaam-multilingual-v2` or `gigaam-v4-ctc` in the engine's `model_name` selector. Set `task=transcribe` and leave speaker diarization off. The `text` output contains the formatted transcript.

- **ONNX** uses `timestamps=none` and the engine's `precision` setting.
- **PyTorch** uses `device=auto` to select CUDA when available and CPU otherwise. Starting ComfyUI with `--cpu` keeps GigaAM on CPU even on a CUDA host. You can also select `cuda` or `cpu` explicitly when starting ComfyUI normally. `torch_precision=auto` enables the FP16 encoder on CUDA and uses FP32 on CPU. Set `timestamps=word` for native timings. The `asr_timing_data` JSON includes the formatted `segments` and the raw head under `raw`. For timed subtitles, connect `text` and `asr_timing_data` to **Text to SRT Builder**.

The last token of a Multilingual-v2 word and the first token of the next word can share an encoder frame. The Suite preserves these native timings, so an SRT cue break between those words can produce a one-frame overlap. Strict SRT validators may reject overlapping cues.

Streaming, translation, and speaker attribution are outside this integration. ASR Transcribe accepts a complete AUDIO input.

For **v4 CTC**, select `Auto`, `Russian`, or `English`. The model decodes both languages with the same graph. The setting validates your selection, and `asr_timing_data.language` stays `null`.

For **Multilingual-v2**, `Auto` transcribes without a language hint and leaves `asr_timing_data.language` empty. Choosing a language conditions the model and reports the selected hint in the result.

| Language | Code | Language | Code | Language | Code |
| --- | --- | --- | --- | --- | --- |
| Russian | `ru` | Spanish | `es` | Tajik | `tg` |
| English | `en` | Bashkir | `ba` | German | `de` |
| Kazakh | `kk` | Georgian | `ka` | Italian | `it` |
| Kyrgyz | `ky` | Armenian | `hy` | Dutch | `nl` |
| Uzbek | `uz` | Romanian | `ro` | Polish | `pl` |
| Belarusian | `be` | Turkmen | `tk` | Portuguese | `pt` |
| French | `fr` | Azerbaijani | `az` | Tatar | `tt` |

GigaAM converts one audio item to mono at 16 kHz. ONNX splits longer recordings into chunks of up to 30 seconds, preferring pauses and using no overlap. With `chunk_size=0`, an ONNX clip must fit in a single 30-second chunk. PyTorch uses upstream VAD and long-form inference for clips over 30 seconds. It uses the native long-form settings.

## Precision and offline use

The Suite downloads the selected model files when an uncached run first needs them. The status indicator reports whether the selected model's files are installed. The transcript cache distinguishes the model, backend, and precision.

| Setting | Multilingual-v2 download | v4 CTC download |
| --- | ---: | ---: |
| `int8` | ~811 MB | ~243 MB |
| `int4` | ~519 MB | ~152 MB |
| `fp16` | ~1.60 GB | ~488 MB |
| `fp32` | ~3.12 GB | ~952 MB |

ONNX FP16 stores selected weights in half precision and can expand them to FP32 in memory. For offline use, place the files in a configured Suite TTS model root. ONNX also recognizes complete Hugging Face caches at the pinned revisions. Set `HF_HUB_OFFLINE=1` before starting ComfyUI to require local model files. [Multilingual-v2 ONNX release](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/tree/2ba2f3882940b11703320abcbf3163b0247a57ef) · [v4 CTC ONNX release](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e) · [Model file layouts](MODEL_LAYOUTS.md#gigaam-asr)

PyTorch downloads official checkpoints into `gigaam_asr/pytorch/` under the Suite's TTS model root. The v4 CTC checkpoint is about 472 MB and the Multilingual-v2 checkpoint and tokenizers total about 1.58 GB. Both Torch precisions share the same checkpoint. The additional 5.4 MB VAD checkpoint downloads on the first long-form request. For long recordings offline, place `vad.ckpt` beside the ASR checkpoint before disconnecting. The installed indicator covers the selected ASR weights.

If ONNX Runtime rejects the external weights path in a manually staged Multilingual-v2 model, place the encoder and its `.weights.bin` side by side as regular files in the Suite model directory. If a hardlink fails on macOS, an APFS clone of the weights file gives it a separate inode while sharing storage blocks.

## Unload and reload

Use **Unload Models** in the ComfyUI queue controls to release GigaAM on the devices covered by ComfyUI's unload action. This covers CUDA models and CPU when ComfyUI is launched with `--cpu`. On accelerator hosts where ComfyUI only scans accelerator devices, restart ComfyUI to release an active CPU model from the UI. Suite code can release it directly with `unified_model_interface.clear_engine_models("gigaam_asr")`.

Cancellation is checked during VAD and decoding. If a checkpoint is downloading or loading, cancellation takes effect after that operation finishes. Loading a different model, backend, or effective device/precision releases the previous GigaAM instance. After an unload, a cached transcript is still available. Disable `enable_asr_cache` or change the input audio to force fresh transcription and reload the model.

## Model credits

The GigaAM team trained the original models. Maksim Popkov converted and packaged both ONNX releases. The weights and conversion code use the MIT license, and upstream encoder components carry Apache-2.0 terms. [Original GigaAM project](https://github.com/salute-developers/GigaAM) · [Multilingual-v2 license](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/LICENSE) · [Multilingual-v2 notices](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/NOTICE) · [v4 CTC license](https://huggingface.co/ai-babai/gigaam-v4-onnx/blob/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e/LICENSE).

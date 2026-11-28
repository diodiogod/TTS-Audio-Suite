---
type: Engine Guide
description: Transcribe audio in ComfyUI with GigaAM Multilingual-v2 or v4 CTC. Choose an ONNX weight format and set up offline models.
created: "2026-11-28"
---

# GigaAM ASR

GigaAM runs locally on CPU in ComfyUI's main Python environment and returns text with punctuation and casing. Multilingual-v2 supports 21 languages. v4 CTC supports Russian and English.

## Setup

TTS Audio Suite's installer handles ONNX Runtime and SentencePiece. GigaAM uses ONNX Runtime's CPU execution provider. Multilingual-v2 also uses SentencePiece to decode tokens.

For a manual setup, install missing packages with the Python executable that launches ComfyUI, then restart. Install `onnxruntime` for either model if ONNX Runtime is missing. Add `sentencepiece` for Multilingual-v2 if needed.

```sh
python -m pip install onnxruntime
python -m pip install sentencepiece
```

## Transcribe audio

Import the [GigaAM ASR Transcribe workflow](../example_workflows/GigaAM%20ASR%20Transcribe.json) and upload a clip in **Load Audio**. For an existing graph, connect **Load Audio** to **✏️ ASR Transcribe** and connect **⚙️ GigaAM ASR Engine** to its `engine` input.

Choose `gigaam-multilingual-v2` or `gigaam-v4-ctc` in the engine's `model_name` selector. The example and older workflows default to Multilingual-v2. Set `task` to `transcribe`, `timestamps` to `none`, and leave `diarization` off. Read the transcript from `text`. GigaAM does not produce word timings, speech translation, or speaker attribution. The usual `asr_timing_data` JSON contains an empty `segments` list. For audio-aligned subtitles, select a timestamp-capable engine and use that engine's word timing output.

For **v4 CTC**, select `Auto`, `Russian`, or `English`. The model decodes both languages with the same graph. The setting validates your selection, and `asr_timing_data.language` stays `null`.

For **Multilingual-v2**, `Auto` lets the model choose the language internally and leaves the result language unknown. Choose one of the following hints to condition the model and report that hint in the result.

| Language | Code | Language | Code | Language | Code |
| --- | --- | --- | --- | --- | --- |
| Russian | `ru` | Spanish | `es` | Tajik | `tg` |
| English | `en` | Bashkir | `ba` | German | `de` |
| Kazakh | `kk` | Georgian | `ka` | Italian | `it` |
| Kyrgyz | `ky` | Armenian | `hy` | Dutch | `nl` |
| Uzbek | `uz` | Romanian | `ro` | Polish | `pl` |
| Belarusian | `be` | Turkmen | `tk` | Portuguese | `pt` |
| French | `fr` | Azerbaijani | `az` | Tatar | `tt` |

GigaAM converts one audio item to mono at 16 kHz. It splits longer recordings into chunks of up to 30 seconds, preferring pauses and using no overlap. With `chunk_size=0`, the clip must fit in a single 30-second chunk.

## Precision and offline use

Choose `precision` in **⚙️ GigaAM ASR Engine**. Both models default to `int8`. The Suite downloads the selected model and format when an uncached run first needs inference. Each model and format has its own ASR result cache entries.

| Setting | Multilingual-v2 download | v4 CTC download |
| --- | ---: | ---: |
| `int8` | ~811 MB | ~243 MB |
| `int4` | ~519 MB | ~152 MB |
| `fp16` | ~1.60 GB | ~488 MB |
| `fp32` | ~3.12 GB | ~952 MB |

FP16 stores selected weights in half precision and can expand them to FP32 in memory. For offline use, place the selected files in the model's folder under a configured Suite TTS model root. Keep the Multilingual-v2 external weights file beside the encoder for `fp16` and `fp32`. GigaAM also recognizes complete Hugging Face caches at the pinned revisions. Set `HF_HUB_OFFLINE=1` before starting ComfyUI to require local files. [Multilingual-v2 ONNX release](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/tree/2ba2f3882940b11703320abcbf3163b0247a57ef) · [v4 CTC ONNX release](https://huggingface.co/ai-babai/gigaam-v4-onnx/tree/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e) · [Model file layouts](MODEL_LAYOUTS.md#gigaam-asr)

If ONNX Runtime rejects the external weights path in a manually staged Multilingual-v2 model, place the encoder and its `.weights.bin` side by side as regular files in the Suite model directory. If a hardlink fails on macOS, an APFS clone of the weights file gives it a separate inode while sharing storage blocks.

## Unload and reload

On ComfyUI launched with `--cpu`, use **Unload Models** in the ComfyUI queue controls to release the ONNX sessions. On hosts where ComfyUI's unload action only scans accelerator devices, restart ComfyUI to release the CPU model from the UI. Suite code can release it directly with `unified_model_interface.clear_engine_models("gigaam_asr")`.

Loading a different model or format releases the previous GigaAM sessions before opening new ones. After an unload, a cached result can still be served from memory. The next uncached transcription loads the selected sessions. Disable `enable_asr_cache` or change the input audio to force fresh ASR.

## Model credits

The GigaAM team trained the original models. Maksim Popkov converted and packaged both ONNX releases. The weights and conversion code use the MIT license, and upstream encoder components carry Apache-2.0 terms. [Original GigaAM project](https://github.com/salute-developers/GigaAM) · [Multilingual-v2 license](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/LICENSE) · [Multilingual-v2 notices](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/NOTICE) · [v4 CTC license](https://huggingface.co/ai-babai/gigaam-v4-onnx/blob/b383b237364db47ff2e0682cde51be5396c97b7b/ctc-e2e/LICENSE).

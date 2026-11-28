---
type: Engine Guide
description: Use GigaAM Multilingual-v2 INT8 to transcribe audio in ComfyUI, including language hints, offline model setup, and timing limitations.
created: "2026-11-28"
---

# GigaAM ASR

GigaAM Multilingual-v2 INT8 runs locally on CPU in ComfyUI's main Python environment. It returns a transcript with punctuation and casing in 21 supported languages.

## Setup

TTS Audio Suite's installer already handles ONNX Runtime and SentencePiece. If both are missing in a manual setup, install them with the Python executable that launches ComfyUI, then restart ComfyUI.

```sh
python -m pip install onnxruntime sentencepiece
```

If either package is already installed, install only the missing one. GigaAM uses the CPU execution provider from your existing ONNX Runtime package. The model loads on the first transcription that needs inference.

## Transcribe audio

Import the [GigaAM ASR Transcribe workflow](../example_workflows/GigaAM%20ASR%20Transcribe.json) and upload a clip in **Load Audio**. For an existing graph, connect **Load Audio** to **✏️ ASR Transcribe** and connect **⚙️ GigaAM ASR Engine** to its `engine` input.

Set `task` to `transcribe`, `timestamps` to `none`, and leave `diarization` off. Read the transcript from `text`. GigaAM does not produce word timings, speech translation, or speaker attribution. The usual `asr_timing_data` JSON contains an empty `segments` list. For audio-aligned subtitles, select a timestamp-capable engine and use that engine's word timing output.

`Auto` lets the model choose the language internally. Select the language as a hint when you know it. GigaAM reports an explicit hint in the result and leaves the language unknown in Auto mode.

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

## Model files and offline use

The first run downloads about 810 MB from the [pinned INT8 package](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/tree/2ba2f3882940b11703320abcbf3163b0247a57ef). For an offline install, put the listed files from that revision in [the GigaAM model folder](MODEL_LAYOUTS.md#gigaam-asr) under a configured Suite TTS model root. GigaAM also recognizes a complete Hugging Face cache for that revision. Set `HF_HUB_OFFLINE=1` when starting ComfyUI to require local files.

## Unload and reload

On ComfyUI launched with `--cpu`, use **Unload Models** in the ComfyUI queue controls to release the ONNX sessions. On hosts where ComfyUI's unload action only scans accelerator devices, restart ComfyUI to release the CPU model from the UI. Suite code can release it directly with `unified_model_interface.clear_engine_models("gigaam_asr")`.

The next uncached transcription loads the sessions again. Disable `enable_asr_cache` or change the input audio to force fresh ASR.

## Model credits

The GigaAM team trained the [original model](https://github.com/salute-developers/GigaAM). Maksim Popkov converted and packaged the [ONNX release](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/tree/2ba2f3882940b11703320abcbf3163b0247a57ef). The weights and conversion code use the MIT license, and upstream encoder components carry Apache-2.0 terms. See the [license](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/LICENSE) and [notices](https://huggingface.co/ai-babai/gigaam-multilingual-v2-onnx/blob/2ba2f3882940b11703320abcbf3163b0247a57ef/NOTICE).

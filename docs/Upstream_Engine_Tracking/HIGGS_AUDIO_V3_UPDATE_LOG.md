# Higgs Audio v3 Upstream Update Log

- **Last checked** 2026-12-11
- **Suite baseline** `d870cbe0`
- **Suite implementation** `engines/higgs_audio_v3/`

The Suite ships a native port and a bundled codec configuration. Generation uses the Hugging Face Qwen3 backbone with a Suite generation loop. The audio codec comes from the installed Transformers package. Boson recommends SGLang-Omni and vLLM-Omni for the official checkpoint. [Boson model card](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b)

## Check History

| Date | Revisions | Scope |
|---|---|---|
| 2026-12-11 | SGLang-Omni [`3c4b85e6`](https://github.com/sgl-project/sglang-omni/tree/3c4b85e6d65b60873773b5c460ae6a8f64cd0ae7), vLLM-Omni [`075a4ba3`](https://github.com/vllm-project/vllm-omni/tree/075a4ba3e84b5e5e5b265ccb398173065ad4ed81), Transformers [`c53f5d77`](https://github.com/huggingface/transformers/tree/c53f5d77d3e9736ad8dc4824d5cdd6b0792546aa), Boson weights [`239f63fb`](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b/tree/239f63fb7b02b1aa085f98d9efae5e35cc5523e8) | Initial check of codec integration, sampling and end-of-stream handling for [Suite #402](https://github.com/diodiogod/TTS-Audio-Suite/issues/402). |

## Integration Status

| Upstream change | Status | Suite decision |
|---|---|---|
| SGLang switched from its vendored codec to the official Transformers `HiggsAudioV2TokenizerModel` in July. [SGLang-Omni #1057](https://github.com/sgl-project/sglang-omni/pull/1057) | `integrated` | The Suite already imports the same class. Its codec model source file is byte-identical in Transformers 5.16.1 and 5.19.0. The reviewed Transformers revision exposes official V2 model and tokenizer classes. The V3 generation loop remains in the serving integrations and the Suite port. [5.16.1 codec](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py) · [5.19.0 codec](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py) |
| vLLM excludes incomplete frames after reversing the codebook delay pattern. [vLLM-Omni #7942](https://github.com/vllm-project/vllm-omni/pull/7942) | `integrated` | Ported the complete-frame prefix check to the Suite codec boundary. This preserves every valid frame before the first stream marker and gives an explicit error if there are no complete frames. Waveform amplitude is preserved. |
| SGLang changed CUDA reference encoding kernel selection for throughput. [SGLang-Omni #2804](https://github.com/sgl-project/sglang-omni/pull/2804) | `skipped` | The change relies on process-wide backend settings and separate stages. Upstream also measured different reference tokens across the two kernel paths. |

## Validation on 2026-12-11

ComfyUI 0.12.3 on Windows, RTX 4090, PyTorch 2.10.0+cu130, and Transformers 5.16.1. TTS Text used the bundled `female_02` narrator and transcript, chunking and audio cache disabled, SDPA, automatic BF16, temperature 1.0, top-p 0.95, top-k 50, and a 512-token cap.

| Run | Result | ComfyUI prompt ID |
|---|---|---|
| Shouted line, seed 54 | Sample-for-sample match to the pre-filter take. 107,520 samples at 24 kHz, a peak of 1.2421875 and two samples above +1.0. The reported tail noise is present in the same waveform. | `a2d4b2ce-df74-4602-b5df-3a0b54207622` |
| Same line, seed 55 | Sample-for-sample match to its pre-filter take. 104,640 samples and a peak of 0.59375. | `a2d4b2ce-df74-4602-b5df-3a0b54207622` |
| TTS SRT | Two cues generated successfully. Verified mono 24 kHz float waveform, approximately 7 s. | `1b068d40-eb78-4152-8a2d-a9c03b88654f` |

The new codec regression tests cover a fully valid sequence, a mixed end-of-stream tail, and a sequence with zero complete frames. All three passed. The full unit suite had 445 passes and two ASR failures. Both failures reproduced on `d870cbe0`.

The exact noisy take reproduced after the frame-handling update. This rules out incomplete frames as the cause of that take in the Suite. Full-generation waveform parity with SGLang-Omni and vLLM-Omni remains unverified.

# Model Folder Layouts

Use this document for folder structures and placement notes.
For repository/source URLs, use [MODEL_DOWNLOAD_SOURCES.md](MODEL_DOWNLOAD_SOURCES.md).

## ChatterBox

Recommended:

```text
ComfyUI/models/TTS/chatterbox/
```

Legacy (still supported):

```text
ComfyUI/models/chatterbox/
```

Required base files:

- `conds.pt`
- `s3gen.pt`
- `t3_cfg.pt`
- `tokenizer.json`
- `ve.pt`

Optional multilingual subfolders:

```text
ComfyUI/models/TTS/chatterbox/
├── English/
├── German/
└── Norwegian/
```

## ChatterBox Official 23-Lang

```text
ComfyUI/models/TTS/chatterbox_official_23lang/
├── ChatterBox Official 23-Lang/
│   ├── t3_23lang.safetensors
│   ├── t3_mtl23ls_v2.safetensors
│   ├── grapheme_mtl_merged_expanded_v1.json
│   ├── s3gen.pt
│   ├── ve.pt
│   ├── mtl_tokenizer.json
│   └── conds.pt
└── russian_text_stresser/
    ├── russian_dict.db
    └── simple_cases.pkl
```

Notes:

- v1 and v2 coexist in one directory.
- Vietnamese (Viterbox) is available as a community finetune option.
- `russian_text_stresser/` is auxiliary Russian-only data for Official 23-Lang stress labeling and downloads on demand.

## F5-TTS

Recommended:

```text
ComfyUI/models/TTS/F5-TTS/
```

Legacy (still supported):

```text
ComfyUI/models/F5-TTS/
```

Typical structure:

```text
ComfyUI/models/TTS/F5-TTS/
├── F5TTS_Base/
│   ├── model_1200000.safetensors
│   └── vocab.txt
├── F5TTS_v1_Base/
│   ├── model_1250000.safetensors
│   └── vocab.txt
└── vocos/
    ├── config.yaml
    └── pytorch_model.bin
```

Notes:

- F5-TTS models auto-download on first use.
- `vocab.txt` is required per model.
- Vocos is optional and also auto-downloadable.

## F5-TTS Voice References

```text
ComfyUI/models/voices/
├── character1.wav
├── character1.reference.txt
├── narrator.wav
└── narrator.txt
```

Requirements:

- Clean speech, shorter than 12 seconds, with a little trailing silence.
- Text must match spoken audio.
- Naming: `name.wav` + `name.reference.txt` (preferred) or `name.txt`.

See [F5-TTS Reference and Inference Guidelines](F5_TTS_REFERENCE_GUIDE.md) for sample rates, reference clipping, pacing, and text preparation.

## Higgs Audio 2

```text
ComfyUI/models/TTS/HiggsAudio/
└── higgs-audio-v2-3B/
    ├── generation/
    ├── tokenizer/
    └── voices/
```

Notes:

- Both generation model and tokenizer auto-download.
- Place reference audio/transcription in `voices/`.

## VibeVoice

```text
ComfyUI/models/TTS/VibeVoice/
├── vibevoice-1.5B/
└── vibevoice-7B/
```

Notes:

- Both variants auto-download on first use.
- `vibevoice-7B` uses a community mirror in downloader config.

## RVC

Recommended:

```text
ComfyUI/models/TTS/RVC/
├── *.pth
├── content-vec-best.safetensors
├── rmvpe.pt
├── hubert/
├── pretrained_v2/
│   ├── f0G32k.pth
│   ├── f0D32k.pth
│   ├── f0G40k.pth
│   ├── f0D40k.pth
│   ├── f0G48k.pth
│   └── f0D48k.pth
└── .index/
```

Legacy (still supported):

```text
ComfyUI/models/RVC/
```

Notes:

- Base models auto-download.
- Character `.pth` models can be auto-downloaded defaults or user-provided.
- `pretrained_v2/` is used by the integrated RVC trainer and auto-downloads on first training run.
- Training datasets, logs, progress snapshots, and resumable checkpoints are stored under `ComfyUI/output/tts_audio_suite_training/rvc/`, not inside the custom node repo.
- UVR models are downloaded under `ComfyUI/models/TTS/UVR/` (or legacy `ComfyUI/models/UVR/`).

## IndexTTS-2

```text
ComfyUI/models/TTS/IndexTTS/
├── IndexTTS-2/
└── w2v-bert-2.0/
```

Notes:

- Emotion components and semantic feature models auto-download.

## Step Audio EditX

```text
ComfyUI/models/TTS/step_audio_editx/
├── Step-Audio-EditX-2026-01-23/
│   └── CosyVoice-300M-25Hz/
├── Step-Audio-EditX-2025-11-28/  # downloaded only when selected
│   └── CosyVoice-300M-25Hz/
├── Step-Audio-EditX/             # existing unversioned installations
│   └── CosyVoice-300M-25Hz/
└── FunASR-Paraformer/
```

Notes:

- Selected checkpoints and tokenizer assets auto-download at pinned revisions.
- Existing unversioned/local weights are retained and folders are not relabeled; known config compatibility fields may be normalized.
- See [Step Audio EditX checkpoints](STEP_AUDIO_EDITX_CHECKPOINTS.md) for selection and expanded tags.

## Higgs Audio v3

```text
ComfyUI/models/TTS/higgs_audio_v3/
└── higgs-audio-v3-tts-4b/
    ├── config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── chat_template.jinja
    ├── model.safetensors
    ├── model.safetensors.index.json
    └── LICENSE
```

Notes:

- Downloads into its own `higgs_audio_v3` folder.
- Requires the main Transformers 5 environment.
- Reference transcript `.txt` files are optional but improve cloning quality.

## DramaBox

```text
ComfyUI/models/TTS/dramabox/
├── DramaBox/
    ├── dramabox-dit-v1.safetensors
    ├── dramabox-audio-components.safetensors
    ├── assets/
    │   └── silence_latent_frame.pt
    └── gemma-3-12b-it-bnb-4bit/
        ├── config.json
        ├── model-00001-of-00002.safetensors
        ├── model-00002-of-00002.safetensors
        ├── model.safetensors.index.json
        └── tokenizer and processor files...
└── loras/
    └── <adapter_name>/
        ├── adapter_config.json
        └── adapter_model.safetensors
```

Notes:

- Both repositories download directly into the organized suite folder.
- Transformers is forced into local-only loading after download.
- Requires NVIDIA CUDA. Fast mode targets approximately 24GB VRAM; experimental staged/sequential modes can run with less.
- Integrated training exports LoRA adapters into `dramabox/loras/<adapter_name>/`.
- Training jobs, normalized datasets, preprocessing caches, checkpoints, and logs are stored under `ComfyUI/output/tts_audio_suite_training/dramabox/`.
- The LTX-2 Community License requires a paid license for entities with at
  least USD 10 million in annual revenue.

## CosyVoice3

```text
ComfyUI/models/TTS/CosyVoice/
└── Fun-CosyVoice3-0.5B/
    ├── llm.pt
    ├── llm.rl.pt
    └── shared model files...
```

Notes:

- First selected variant downloads first.
- Shared files are reused across variants.

## Qwen3-TTS and Qwen3-ASR

```text
ComfyUI/models/TTS/qwen3_tts/
├── Qwen3-TTS-12Hz-0.6B-CustomVoice/
├── Qwen3-TTS-12Hz-1.7B-CustomVoice/
├── Qwen3-TTS-12Hz-1.7B-VoiceDesign/
├── Qwen3-TTS-12Hz-0.6B-Base/
├── Qwen3-TTS-12Hz-1.7B-Base/
├── qwen2-audio-encoder/
└── asr/
    ├── Qwen3-ASR-1.7B/
    └── Qwen3-ForcedAligner-0.6B/
```

Notes:

- Only selected variants download.
- Shared tokenizer assets are reused.

## MOSS-TTS

```text
ComfyUI/models/TTS/moss_tts/
├── MOSS-TTS-Local-Transformer/
├── MOSS-TTS-v1.5/
├── moss-tts-v1.5-8b-voice-acting/  # Community - LAION
├── MOSS-TTS/
├── MOSS-VoiceGenerator/
├── MOSS-SoundEffect/
├── MOSS-TTSD-v1.0/
├── MOSS-Audio-Tokenizer/
└── loras/
    └── <adapter_name>/
        ├── adapter_config.json
        └── adapter_model.safetensors
```

Notes:

- `MOSS-Audio-Tokenizer` is required by the official TTS and TTSD variants.
- `MOSS-TTS-Local-Transformer` is the smaller 1.7B model.
- `MOSS-TTS-v1.5` is the current 8B delay model with 31-language support.
- `moss-tts-v1.5-8b-voice-acting` is an optional third-party LAION full fine-tune for expressive speech, not an official OpenMOSS model.
- Other compatible full checkpoints placed here are discovered from their `config.json`; unsupported MOSS architectures are rejected explicitly.
- `MOSS-TTS` is the legacy official 8B delay model.
- `MOSS-VoiceGenerator` is the 1.7B voice-design provider used by Voice Designer.
- `MOSS-SoundEffect` is the v1 sound-effect checkpoint used through the MOSS-TTS engine and 🌩️ Sound Effects.
- `MOSS-TTSD-v1.0` is the official 8B native multi-speaker dialogue model.
- Integrated training currently exports LoRA adapters into `moss_tts/loras/<adapter_name>/`.
- Training jobs, temporary manifests, and checkpoints are stored under `ComfyUI/output/tts_audio_suite_training/moss_tts/`.

## MOSS-SoundEffect v2

```text
ComfyUI/models/TTS/moss_soundeffect_v2/
└── MOSS-SoundEffect-v2.0/
    ├── model_index.json
    ├── scheduler/
    ├── text_encoder/
    ├── tokenizer/
    ├── transformer/
    └── vae/
```

Notes:

- This is a separate v2 diffusion family, not a MOSS-TTS checkpoint variant.
- It runs in the configured ComfyUI environment; the official Apache-2.0 inference package is bundled without modifying its dependencies.
- The 🌩️ Sound Effects node limits generation to the official 30-second maximum.

## Granite ASR

```text
ComfyUI/models/TTS/granite_asr/
└── granite-4.0-1b-speech/
    ├── config.json
    ├── chat_template.jinja
    ├── model-00001-of-00003.safetensors
    ├── model-00002-of-00003.safetensors
    ├── model-00003-of-00003.safetensors
    └── tokenizer / processor files...
```

Notes:

- Granite downloads into its own `granite_asr` folder.
- `granite-speech-4.1-2b-plus` adds native speaker diarization and native word-level timestamps, but drops Japanese.
- If Granite word timestamps are enabled, it lazily reuses `Qwen3-ForcedAligner-0.6B` from the Qwen ASR folder instead of duplicating that model.

## GigaAM ASR

### Multilingual-v2

```text
ComfyUI/models/TTS/gigaam_asr/gigaam-multilingual-v2/
├── config.json
├── manifest.json
├── multilingual_v2_rnnt_encoder.int8.onnx
├── multilingual_v2_rnnt_advance.onnx
├── multilingual_v2_rnnt_mel.npz
├── multilingual_v2_rnnt_e2e_tokenizer.model
├── LICENSE
├── LICENSE-APACHE-2.0
└── NOTICE
```

INT8 uses the model root shown above. In the same root, add an `int4/`, `fp16/` or `fp32/` subdirectory for each additional format you install. Each subdirectory has its own config, manifest, advance graph, mel filters, e2e tokenizer, and license files.

| Subdirectory | Encoder files from that package |
| --- | --- |
| `int4/` | `multilingual_v2_rnnt_encoder.int4.onnx` |
| `fp16/` | `multilingual_v2_rnnt_encoder.onnx`, `multilingual_v2_rnnt_encoder.weights.bin` |
| `fp32/` | `multilingual_v2_rnnt_encoder.onnx`, `multilingual_v2_rnnt_encoder.weights.bin` |

For manual offline setup, keep the encoder and its `.weights.bin` sidecar together as regular files if ONNX Runtime rejects a linked sidecar.

### v4 CTC

```text
ComfyUI/models/TTS/gigaam_asr/gigaam-v4-ctc/ctc-e2e/
├── preprocessor.onnx
├── tokens.txt
└── model.int8.onnx
```

Keep the preprocessor and tokens alongside the graph for the selected format. Use `model.int4.onnx` for INT4, `model.fp16.onnx` for FP16 storage, or `model.onnx` for FP32.

### Official PyTorch checkpoints

```text
ComfyUI/models/TTS/gigaam_asr/pytorch/
├── v4_ctc.ckpt
├── multilingual_v2_rnnt.ckpt
├── multilingual_v2_rnnt_raw_tokenizer.model
├── multilingual_v2_rnnt_e2e_tokenizer.model
└── vad.ckpt
```

The Suite fetches the selected model files from the official GigaAM CDN. The VAD checkpoint is shared by the two models and is fetched for long-form transcription.

## Echo-TTS

```text
ComfyUI/models/TTS/
├── echo-tts-base/
│   ├── pytorch_model.safetensors
│   └── pca_state.safetensors
└── fish-s1-dac-min/
    └── pytorch_model.safetensors
```

Notes:

- Both components are required and auto-downloaded on first use.
- License: CC-BY-NC-SA (non-commercial).

## Fish Audio S2 Pro

```text
ComfyUI/models/TTS/fish_audio_s2_pro/
├── codec.pth
├── config.json
├── model-00001-of-00002.safetensors
├── model-00002-of-00002.safetensors
├── model.safetensors.index.json
└── tokenizer.json
```

Optional FP8 variant:

```text
ComfyUI/models/TTS/fish_audio_s2_pro_fp8/
├── codec.pth
├── config.json
├── model.safetensors
├── quantization_info.json
└── tokenizer.json
```

The complete official repository metadata and tokenizer files are downloaded alongside these files. License: Fish Audio Research License (non-commercial without a separate commercial license).

The `s2-pro-bnb-int8` and `s2-pro-bnb-nf4` options reuse `fish_audio_s2_pro/` and quantize its official checkpoint while loading. They do not download another model copy and require `bitsandbytes`.

## Dots TTS

```text
ComfyUI/models/TTS/dots_tts/
├── dots.tts-base/
├── dots.tts-soar/
└── dots.tts-mf/
```

Typical checkpoint contents:

```text
ComfyUI/models/TTS/dots_tts/dots.tts-soar/
├── added_tokens.json
├── chat_template.jinja
├── config.json
├── latent_stats.pt
├── llm_config.json
├── merges.txt
├── model.safetensors
├── speaker_encoder.safetensors
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
├── vocab.json
└── vocoder.safetensors
```

Notes:

- Downloads into a dedicated `dots_tts/` folder.
- Native sample rate is 48kHz.
- Main-environment support works on Transformers 5; on Windows, `normalize_text` falls back to no-op if `WeTextProcessing` is unavailable.

## Audio8 TTS

```text
ComfyUI/models/TTS/audio8_tts/
└── Audio8-TTS-Preview-0.6b/
    └── (13 required official runtime files, including codec weights)
```

Notes:

- The official `Audio8/Audio8-TTS-Preview-0.6b` checkpoint is about 2.39 GiB and includes the 44.1kHz neural codec.
- The 0.6B model plus codec use about 1.75 GiB for parameters at fp16/bf16 or about 3.5 GiB at float32/CPU, before KV cache, activations, and framework overhead.
- Shared Runtime uses Transformers 4.57.3 by default. Main Environment uses ComfyUI’s packages directly. Transformers 5 can truncate cloned speech.
- The engine has unified TTS and SRT support only: no Voice Designer support, special node, training integration, native streaming/timestamps/dialogue, or built-in presets.

## TADA

```text
ComfyUI/models/TTS/tada/
├── TADA-1B/                  # fixed 1B or English in Auto
├── TADA-3B-ML/               # fixed 3B-ML or other languages in Auto
├── tada-codec/
│   ├── encoder/
│   ├── decoder/
│   ├── aligner[-<language>]/ # selected language only
│   └── wav2vec2-large/
└── llama-3.2-1b-tokenizer/   # tokenizer files only
```

Notes:

- TADA runs in the shared Transformers 4 runtime with `hume-tada==0.1.9`.
- The selected 1B or 3B-ML model, shared codec components, and selected language aligner download on demand.
- The Llama tokenizer downloads from an ungated redistribution and is verified against Meta's official Git blob hashes. It remains under the Llama 3.2 Community License.
- Reference audio and its exact transcript are required by this integration.
- Native output is mono 24kHz.

## OmniVoice

```text
ComfyUI/models/TTS/omnivoice/
└── OmniVoice/
```

Main model contents:

```text
ComfyUI/models/TTS/omnivoice/OmniVoice/
├── chat_template.jinja
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── audio_tokenizer/
    ├── config.json
    ├── model.safetensors
    └── preprocessor_config.json
```

Notes:

- Downloads into a dedicated `omnivoice/` folder.
- Native sample rate is 24kHz.
- The main OmniVoice model stays in the main Transformers 5 environment.
- Voice cloning requires reference audio plus explicit reference text in this suite.


## VoxCPM

```text
ComfyUI/models/TTS/voxcpm/
├── VoxCPM2/
│   ├── config.json
│   ├── model.safetensors
│   ├── audiovae.pth
│   ├── tokenization_voxcpm2.py
│   └── tokenizer files...
├── VoxCPM1.5/
│   ├── config.json
│   ├── model.safetensors
│   ├── audiovae.pth
│   └── tokenizer files...
├── VoxCPM-0.5B/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── audiovae.pth
│   └── tokenizer files...
└── loras/
    └── MyVoxCPM2LoRA/
        ├── lora_config.json
        └── lora_weights.safetensors
```

Notes:

- All three official generations use one architecture-gated engine and the official `voxcpm` package.
- VoxCPM2 is the default and outputs 48kHz audio; VoxCPM1.5 outputs 44.1kHz; VoxCPM-0.5B outputs 16kHz.
- Complete `local:<folder>` checkpoints are detected in configured ComfyUI TTS model folders.
- Models run in the main Transformers 5 environment. The optional upstream denoiser and ASR helpers are not part of this integration.
- VoxCPM2 supports official-format LoRA training and inference under `models/TTS/voxcpm/loras/`; legacy-generation training remains disabled pending compatibility testing.
## ZONOS3-Mini

```text
ComfyUI/models/TTS/zonos3_mini/
└── ZONOS3-Mini/
```

Model contents (the layout of the `Zyphra/ZONOS3-Mini` repository):

```text
ComfyUI/models/TTS/zonos3_mini/ZONOS3-Mini/
├── lm/zonos3_mini/
│   ├── model.pth                                   (1.77 GB)
│   ├── params.json
│   ├── tokenizer/superbpe8192.json
│   └── text_rows/pause_tokens_s5000.pt
├── autoencoder/
│   ├── generator.pt                                (7.96 GB)
│   ├── heads/keep2_plain/
│   │   ├── config_full_unfreezeall_mr_drop30_4x10.json
│   │   └── step_0050000.pt                         (0.52 GB)
│   ├── heads/full_mr/                              (optional, decoder = full_mr)
│   │   ├── config_full_unfreezeall_mr.json
│   │   └── step_0050000.pt                         (4.01 GB)
│   └── teacher/                                    (optional, voice_mode = reference)
│       ├── config.json
│       └── model.safetensors                       (0.77 GB)
└── speaker_encoders/ownmect_s2/ckpt_0037.pth       (50 MB)
```

Notes:

- Downloads into a dedicated `zonos3_mini/` folder; optional parts are fetched the first time they are selected.
- Other complete model folders placed under `zonos3_mini/` appear in the engine node as `local:<folder>`.
- Native sample rate is 44.1kHz.
- Runs in the main environment with Zyphra's bundled inference code. Fast requires `cuda:0`, bfloat16, and Triton (`triton-windows` on Windows). Start ComfyUI with `--disable-cuda-malloc` for Fast. Auto falls back to Reference when Fast is unavailable. Reference runs on CPU or CUDA.
- Voice cloning needs reference audio only; no reference transcript is used.

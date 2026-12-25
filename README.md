<a id="readme-top"></a>

[![](https://dcbadge.limes.pink/api/server/EwKE8KBDqD)](https://discord.gg/EwKE8KBDqD)
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Forks][forks-shield]][forks-url]
[![Dynamic TOML Badge][version-shield]][version-url]
[![Ko-Fi](https://img.shields.io/badge/Ko--fi-F16061?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/diogogo)

# TTS Audio Suite v6.3.6

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/diogogo)

*Universal multi-engine TTS extension for ComfyUI - evolved from the original [ChatterBox Voice project](https://github.com/diodiogod/ComfyUI_ChatterBox_SRT_Voice).*

<div align="center">
  <img src="images/AllNodesShowcase.jpg" alt="TTS Audio Suite Nodes Showcase" />
</div>

A comprehensive ComfyUI extension providing unified Text-to-Speech, Voice Conversion, Audio Editing, and integrated RVC model training through multiple engines including ChatterboxTTS, DramaBox, F5-TTS, Higgs Audio 2, Higgs Audio v3, Step Audio EditX, MOSS-TTS, Echo-TTS, and RVC (Real-time Voice Conversion), with modular architecture designed for extensibility, runtime isolation for fragile legacy stacks, and a modern Transformers 5 main environment.

Subtitle workflows are still a core focus: the suite can transcribe to SRT, rebuild subtitles from edited transcripts, or estimate fresh SRT timing from plain text using the same advanced readability rules, while preserving project control tags for downstream TTS.

<!-- ENGINE_COMPARISON_START -->

## Quick Engine Comparison — 24 Engines

| Engine | Languages | Size | Key Features |
|--------|-----------|------|--------------|
| **F5-TTS** | 🇺🇸​🇩🇪​🇪🇸​🇫🇷​🇮🇹​🇯🇵 +4 | ~1.2GB each | Targeted Word/Speech Editing, Speed control |
| **ChatterBox** | 🇺🇸​🇩🇪​🇫🇷​🇮🇹​🇯🇵​🇰🇷 +4 | ~4.3GB | Expressiveness slider |
| **ChatterBox 23L** | 🌐 24 languages | ~4.3GB | V1, V2, and V3 official checkpoints |
| **VibeVoice** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇫🇷​🇮🇹 +21 | 5.4GB / 18GB | 90-min long-form, Native 4-speaker (Base models) |
| **Higgs Audio 2** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇰🇷 | ~9GB | 3 multi-speaker, CUDA graphs (55+ tokens/sec) |
| **Higgs Audio v3** | 🌐 100+ languages | ~8GB | Native inline emotion/style/prosody/SFX tags |
| **IndexTTS 2 / 2.5** | 🇺🇸​🇨🇳​🇪🇸​🇯🇵​🇸🇦 | ~4.7GB / ~5.49GB | Emotion Control: 8 vectors, Text as reference |
| **CosyVoice3** | 🇺🇸​🇨🇳​🇯🇵​🇰🇷 | ~5.4GB | Paralinguistic tags |
| **Qwen3-TTS** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇫🇷​🇮🇹 +4 | ~3-6GB | Voice design, ASR (Automatic Speech Recognition) |
| **Granite ASR** | 🇺🇸​🇩🇪​🇪🇸​🇫🇷​🇯🇵​🇵🇹 | ~4.6GB | Native speaker attribution / diarization (plus model variant), Native word-level timestamps (plus model variant) |
| **GigaAM ASR** | 🌐 21 languages | ~152MB–3.12GB | ONNX CPU or official PyTorch CPU/CUDA, Native word timings for SRT, raw and formatted text, and long-form VAD with PyTorch |
| **Step Audio EditX** | 🇺🇸​🇨🇳​🇯🇵​🇰🇷 | ~7GB | Second Pass Speech Editing Node: 14 emotions, 32 speaking styles |
| **Echo-TTS** | 🇺🇸 | ~5.3GB + ~1.8GB | Diffusion-based (~30s best), Force Speaker KV (speaker drift control) |
| **Fish Audio S2 Pro** | 🌐 80+ languages | ~10.3GB / ~8.0GB | Free-form sub-word emotion/prosody tags, Native multi-speaker and multi-turn dialogue with dynamic speaker references |
| **Dots TTS** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇫🇷​🇮🇹 +13 | ~6GB | Official auto language detect / language control, SOAR and MeanFlow distilled variants |
| **Audio8 TTS** | 🌐 11 recommended languages | ~2.39 GiB | Speech with or without a reference recording, 44.1 kHz output |
| **TADA** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇫🇷​🇮🇹 +4 | ~6.1GB / ~11GB with selected codec assets | Voice cloning, Optional model switching by language |
| **DramaBox** | 🇺🇸 | ~16.4GB | Expressive scene prompting and stage directions, Native and SRT-aware duration targeting |
| **OmniVoice** | 🌐 600+ languages | ~3.7GB | Inline non-verbal tags and pronunciation overrides, Reference-free voice design |
| **VoxCPM** | 🌐 30 languages (V2); EN/ZH legacy | ~5.0GB / ~2.0GB / ~1.6GB | One architecture-gated engine for VoxCPM2, VoxCPM1.5, and legacy VoxCPM-0.5B, VoxCPM2 reference-only, controllable, and ultimate voice cloning |
| **ZONOS3-Mini** | 🌐 44 languages | ~10.3GB (+4GB full_mr) | Fast CUDA-graph inference, six-axis emotion vectors, voice and delivery steering, 30 built-in voices |
| **MOSS-TTS** | 🇺🇸​🇨🇳​🇩🇪​🇪🇸​🇫🇷​🇮🇹 +18 | ~8.5GB tokenizer + ~6.1GB/17GB/18GB model | Reference-free voice design with MOSS-VoiceGenerator, Native 1-5 speaker TTSD dialogue |
| **MOSS-SoundEffect v2** | 🇺🇸​🇨🇳 | ~11.2GB | Durations up to 30 seconds, Native negative prompting, CFG, flow shift, and diffusion-step controls |
| **RVC** | 🌐 Any | 100-300MB | Real-time VC, Integrated training workflow |

📊 **[Full comparison tables →](docs/ENGINE_COMPARISON.md)** | **[Language matrix →](docs/LANGUAGE_SUPPORT.md)** | **[Feature matrix →](docs/FEATURE_COMPARISON.md)** | **[Model download sources →](docs/MODEL_DOWNLOAD_SOURCES.md)** | **[Model folder layouts →](docs/MODEL_LAYOUTS.md)**

*Note: These tables are generated automatically from source: [tts_audio_suite_engines.yaml](docs/Dev%20reports/tts_audio_suite_engines.yaml)*

<!-- ENGINE_COMPARISON_END -->

## Audio.cpp in ComfyUI

The optional **Audio.cpp Multi-TTS Engine** connects to the Suite's existing TTS Text, TTS SRT, ASR Transcribe, and Voice Changer nodes. The Suite's native engines remain available with no change to their setup or workflows.

<!-- AUDIO_CPP_MODEL_TABLE_START -->

> **Catalog snapshot: December 23, 2026 · Audio.cpp v0.9.9.** This is what we’ve documented from the Audio.cpp catalog and model research so far. Your installed runtime may offer newer models or more packages. Being listed does not mean a model or feature has been tested in ComfyUI.

This snapshot includes **113 model families and 406 selectable packages**. Here are a few starting points:

| Model / package | Task | Original release | Est. download | Languages | What it offers |
| --- | --- | --- | --- | --- | --- |
| [Kokoro 82M Q8_0 GGUF](docs/AUDIO_CPP_MODELS.md#tts)<br>`kokoro_tts` | TTS / SRT | [2025-01-27](<https://huggingface.co/hexgrad/Kokoro-82M/blob/55bb9b01502af2e69d1961bc4c31d45e24ebf4b8/README.md>) (family) | 181 MiB | 9 listed (family) | Built-in voices (upstream); No reference audio. Not Suite-tested. |
| [PocketTTS English Q8_0 GGUF](docs/AUDIO_CPP_MODELS.md#tts)<br>`pocket_tts` | TTS / SRT | [2026-01-13](<https://kyutai.org/blog/2026-01-13-pocket-tts/>) (family) | 128 MiB | 7 listed (family) | Optional voice cloning. |
| [Oruk Fourier 2B (English, local noncommercial use)](docs/AUDIO_CPP_MODELS.md#asr)<br>`qwen3_asr` | ASR | [2026-11-22](<https://huggingface.co/oruk/oruk-fourier-2b/commit/8c2a8871f130>) | 3.81 GiB | English | Word timestamps with optional aligner; Diarization unverified; CC BY-NC 4.0. |
| [VibeVoice ASR Streaming 7B Q8_0 GGUF](docs/AUDIO_CPP_MODELS.md#asr)<br>`vibevoice_asr_streaming` | ASR | [2026-09-03](<https://github.com/microsoft/VibeVoice>) (family) | 9.18 GiB | 10 listed (family) | Timing unverified; Speaker turns (upstream). Not Suite-tested. |
| [SeedVC-MLX Q8_0 GGUF](docs/AUDIO_CPP_MODELS.md#voice-conversion)<br>`seed_vc` | VC | [2024-04-16](<https://github.com/Plachtaa/seed-vc#changelogs>) (family) | 2.91 GiB | Language-agnostic | Converts source audio to match a target voice; target reference audio required. |

[Browse the full Audio.cpp model tables →](docs/AUDIO_CPP_MODELS.md)

<!-- AUDIO_CPP_MODEL_TABLE_END -->

[Set up Audio.cpp](#optional-audiocpp-setup) · [Browse Audio.cpp's upstream model table](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/README.md#supported-models) · [Check model licenses](https://github.com/0xShug0/audio.cpp/blob/v0.9.9/docs/model_licenses.md)

## 🚀 Project Evolution Timeline

<details>
<summary>Show milestones from ChatterBox Voice to Audio.cpp</summary>

```
🎭 ChatterBox Voice Era                     🌟 Multi-Engine Era
|                                                      |        
v1.0 ───────────► v1.1 ────────► v2.0 ──────────► v3.0 ─────────┐
Jun 25            Jun 25         Jun 25           Jul 25        │
│                 │              │                │             │
Foundation        SRT            Modular          F5-TTS +      │
ChatterBox        Subtitles      Structure        Audio         │
Voice Cloning     Timing Node    Refactor         Analyzer      │
                                                                ▼
v3.4 ◄──────────────── v3.2 ◄──────────────── v3.1 ◄────────────┘
Jul 25                 Jul 25                 Jul 25             
│                      │                      │                  
Language               Pause                  Character          
Switching              Tags                   Switching          
[German:Bob]           [pause:1s]             [Alice]            
│                                                  
│         ⚙️ TTS Audio Suite Era                                
▼         |                                   
v4.0 ──────────► v4.3 ──────────► v4.4 ────────► v4.5 ──────────┐
Aug 25           Aug 25           Aug 25         Aug 25         │
│                │                │              │              │
BREAKING!        RVC +            Silent         Higgs Audio 2  │
Project          Voice            Speech         New TTS Engine │
Renamed          Conversion       Analyzer       Voice Cloning  │
TTS Audio Suite  + Streaming                                    │
                                                                ▼
v4.9 ◄─────────────── v4.8 ◄────────────────── v4.6 ◄───────────┘
Sep 25                Sep 25                    Aug 25
│                     │                         │
IndexTTS-2            Chatterbox                VibeVoice
Emotion               Multilingual              New TTS Engine
Control               Official (23-lang)        90min Generation
│
│             🎨 Inline Editor Tags Era
▼                            |
v4.12 ──────────────► v4.15 ────────────► v4.16 ───────────────┐
Oct 25                Dez 25              Dez 25               │
│                     │                   │                    │
Per-Seg Parameter     Step Audio EditX    CosyVoice3           │
Switching [seed:24]   Inline Edit tags    TTS + VC             │
                      <laughter:2>                             │
                                                               ▼
v4.24◄─────────────── v4.22 ◄─────────────── v4.19 ◄───────────┘
Mar 26                Mar 26                 Jan 26
│                     │                      │
Text to SRT           Echo-TTS               Qwen3-TTS
Builder               English TTS      TTS + ASR + VoiceDesign
|                                          
|─── 🎓 Training Support Era     🧱 Runtime Isolation T5 Era
▼                                      |
v4.25 ──────────────► v4.26 ────────────► v5.00 ───────────────┐
Apr 26                May 26              Jun 26               │
│                     │                   │                    │
RVC                   MOSS-TTS            Transformers 5       │
Model Training                            Higgs Audio v3 TTS   │
                                                               │
                                                               ▼
v5.3 ◄─────────────── v5.2 ◄─────────────── v5.1 ◄─────────────┘
Jun 26                 Mar 26                 Jan 26
│                      │                      │
Native SRT Duration    OmniVoice TTS          Dots TTS
Granite ASR
Visual Tag Builder
│
▼
v5.4 ───────────────► v5.5 ───────────────► v5.7 ──────────────┐
Jul 26                Jul 26                Aug 26             │
│                     │                     │                  │
Fish Audio S2 Pro     MOSS-TTS v1.5         DramaBox + LoRA    │
                      Sound Eff.+Voice Des.                    │
                      Char. Alias Manager                      │
                                                               │
    ⚙️ Audio.cpp Backend Era                                   |
               |                                               ▼
v6.0 ◄─────────────── v5.12 ◄────────────── v5.11 ◄────────────┘
Dec 26                Dec 26                Nov 26
│                     │                     │
Audio.cpp Backend     GigaAM ASR            ZONOS3-Mini
+100 model families
```

[See the full changelog](CHANGELOG.md) for release-by-release details.

</details>

## 🧩 Adding New Engines

Want to add support for a new TTS engine, Voice Changer, ASR, or special audio model?

Start with the **[New Engine Guide Hub](docs/New%20Engines%20Guides/README.md)**. It is written for users guiding an LLM through the process: first research the official model, then check existing ComfyUI implementations, decide scope, implement in the suite architecture, and run the parity checklist before PR review. For TTS engines, Unified TTS Text and Unified SRT TTS are a required pair.

<details>
<summary><h2>📋 Table of Contents</h2></summary>

- [🧩 Adding New Engines](#-adding-new-engines)
- [🎥 Demo Videos](#-demo-videos)
- [Features](#features)
- [What's New in this Project?](#whats-new-in-this-project)
  - [SRT Timing and TTS Node](#srt-timing-and-tts-node)
  - [Runtime Isolation + Transformers 5 Main Environment](#runtime-isolation--transformers-5-main-environment)
  - [F5-TTS Integration and Audio Analyzer](#f5-tts-integration-and-audio-analyzer)
  - [Silent Speech Analyzer](#silent-speech-analyzer)
  - [Higgs Audio 2 Voice Cloning](#higgs-audio-2-voice-cloning)
  - [Higgs Audio v3 Native Inline Tags and Voice Cloning](#higgs-audio-v3-native-inline-tags-and-voice-cloning)
  - [VibeVoice Long-Form Generation](#vibevoice-long-form-generation)
  - [Character and Narrator Switching](#character-and-narrator-switching)
  - [Language Switching with Bracket Syntax](#language-switching-with-bracket-syntax)
  - [Iterative Voice Conversion](#iterative-voice-conversion)
  - [RVC Voice Conversion Integration](#rvc-voice-conversion-integration)
  - [RVC Model Training](#rvc-model-training)
  - [Pause Tags System](#pause-tags-system)
  - [Multi-language ChatterBox Community Models](#multi-language-chatterbox-community-models)
  - [ChatterBox Multilingual TTS (Official 23-Lang)](#chatterbox-multilingual-tts-official-23-lang)
  - [Universal Streaming Architecture](#universal-streaming-architecture)
  - [IndexTTS-2 With Emotion Control](#indextts-2-with-emotion-control)
  - [Step Audio EditX - LLM Audio Editing](#step-audio-editx---llm-audio-editing)
  - [CosyVoice3 Multilingual Voice Cloning](#cosyvoice3-multilingual-voice-cloning)
  - [Qwen3-TTS - 4 Model Types with Text-to-Voice Design](#qwen3-tts---4-model-types-with-text-to-voice-design)
  - [OmniVoice + Visual Tag Builder](#omnivoice--visual-tag-builder)
  - [VoxCPM - V2, 1.5, and Legacy 0.5B](#voxcpm---v2-15-and-legacy-05b)
  - [Echo-TTS Voice Cloning](#echo-tts-voice-cloning)
  - [Text Normalization & Phonemization](#text-normalization--phonemization)
  - [Multiline TTS Tag Editor and Per-Segment Parameter Switching](#multiline-tts-tag-editor-and-per-segment-parameter-switching)
- [🚀 Quick Start](#-quick-start)
- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Installation Methods](#installation-methods)
  - [Troubleshooting Dependency Issues](#troubleshooting-dependency-issues)
  - [Updating the Node](#updating-the-node)
- [📁 Example Workflows](#-example-workflows)
- [License](#license)
- [Credits](#credits)
- [🔗 Links](#-links)

</details>

## 🎥 Demo Videos

<div align="center">
  <a href="https://youtu.be/aHz1mQ2bvEY">
    <img src="https://img.youtube.com/vi/aHz1mQ2bvEY/maxresdefault.jpg" width="400" alt="ChatterBox SRT Voice v3.2 - F5-TTS Integration & Features Overview">
  </a>
  <br>
  <strong><a href="https://youtu.be/aHz1mQ2bvEY">▶️ v3.2 Features Overview (20min) - F5-TTS Integration, Speech Editor & More!</a></strong>
</div>

<br>

<div align="center">
  <a href="https://youtu.be/VyOawMrCB1g?si=7BubljRhsudGqG3s">
    <img src="https://img.youtube.com/vi/VyOawMrCB1g/maxresdefault.jpg" width="400" alt="ChatterBox SRT Voice Demo">
  </a>
  <br>
  <strong><a href="https://youtu.be/VyOawMrCB1g?si=7BubljRhsudGqG3s">▶️ Original Demo - SRT Timing & Basic Features</a></strong>
</div>

## Features

- 🎤 **Multi-Engine TTS**
- ⚙️ **[Audio.cpp integration](#audiocpp-in-comfyui)** → Use local models for TTS, SRT-to-speech, transcription, and voice conversion in the Suite's unified nodes.
- 🎨 **Voice Designer** → Create reusable voices with compatible Qwen3-TTS, MOSS, OmniVoice, and VoxCPM2 engines
- 🌩️ **Sound Effects** → **[📖 Sound Effects Guide](docs/SOUND_EFFECTS_GUIDE.md)**
- 🔄 **Voice Conversion**
- ✏️ **ASR Transcription**
- 📺 **Text to SRT Builder**
- 🎓 **Integrated Model Training**
- 🎨 **Audio Post-Processing** → **[📖 Inline Edit Tags Guide](docs/INLINE_EDIT_TAGS_USER_GUIDE.md)**
- 🎭 **Character and Language Switching** → **[📖 Character Switching Guide](docs/CHARACTER_SWITCHING_GUIDE.md)**
- 📐 **Visual Tag Builder** → Preset-driven visual tag and attribute assembly for OmniVoice and other tag-based text workflows
- 🏷️ **Multiline TTS Tag Editor and Per-Segment Parameter Switching** → **[📖 Per-Segment Parameters](docs/PARAMETER_SWITCHING_GUIDE.md)** | **[📖 Multiline Tag Editor Guide](docs/MULTILINE_TTS_TAG_EDITOR_GUIDE.md)** | **[📖 OmniVoice Tags Guide](docs/OMNIVOICE_TAGS_GUIDE.md)**
- 📝 **Intelligent Text Chunking** → **[📖 Text Chunking Guide](docs/TEXT_CHUNKING_GUIDE.md)**
- 🤐 **Vocal/Noise Removal** → **[📖 Complete Guide](docs/VOCAL_REMOVAL_GUIDE.md)**
- 🌊 **Audio Wave Analyzer** → **[📖 Complete Guide](docs/🌊_Audio_Wave_Analyzer-Complete_User_Guide.md)**

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

<summary><h2>What's New in this Project? (click to expand)</h2></summary>

<details>
<summary><h3>VoxCPM2: Design a voice, then direct it line by line</h3></summary>

OpenBMB’s **VoxCPM2** generates 48 kHz speech in 30 languages. Clone a speaker from a recording or describe a new one in **🎨 Voice Designer**. Reuse that voice in **TTS Text** and **TTS SRT**, and change the delivery without changing the speaker:

```text
[Alice|instruction:quietly confiding a secret] I know who took the breadcrumb.
[Alice|instruction:triumphant and playful] It was the chairman himself!
```

**New in TTS Audio Suite: experimental negative guidance.** Describe what to avoid in `negative_prompt`, such as `robotic, metallic voice`, and try `negative_strength` at **0.25**. Depending on the wording, you may get a more expressive reading at the cost of clarity or word accuracy. This is a Suite addition, not an official OpenBMB feature. It’s off by default and can be switched per segment.

You can also **train and load VoxCPM2 LoRAs** in ComfyUI. The same engine supports VoxCPM1.5 and 0.5B for older cloning workflows.

[Try the four previews](example_workflows/VoxCPM2%20Engine%20Integration.json) · [Compare negative guidance](#voxcpm2-guidance) · [Train a LoRA](example_workflows/VoxCPM2%20LoRA%20🎓%20Model%20Training.json)

</details>

<details>
<summary><h3>Audio.cpp: More Local Models in the Same Unified Nodes</h3></summary>

The optional **Audio.cpp Multi-TTS Engine** opens up a catalog of local models for speech generation, SRT-to-speech, transcription, and voice conversion. Pick a model on the engine node and connect it to the same Suite nodes you already use. Features such as voice cloning and word timestamps depend on the selected model.

The Audio.cpp runtime is a separate, opt-in setup. Existing Suite engines and workflows keep working as before.

[Set up Audio.cpp](#optional-audiocpp-setup) · [Browse the models](#audiocpp-in-comfyui) · [Try the example workflow](example_workflows/Audio.cpp%20Integration.json)

</details>

<details>
<summary><h3>SRT Timing and TTS Node</h3></summary>

<img title="" src="images/srt.png" alt="SRT Node Screenshot" width="500" data-align="center">

The **"ChatterBox SRT Voice TTS"** node allows TTS generation by processing SRT content (SubRip Subtitle) files, ensuring precise timing and synchronization with your audio.

**Key SRT Features:**

* **SRT style Processing**: Uses SRT style to generate TTS, aligning audio with subtitle timings
* **`smart_natural` Timing Mode**: Intelligent shifting logic that prevents overlaps and ensures natural speech flow
* **`Adjusted_SRT` Output**: Provides actual timings for generated audio for accurate post-processing
* **Segment-Level Caching**: Only regenerates modified segments, significantly speeding up workflows

For comprehensive technical information, refer to the [SRT_IMPLEMENTATION.md](docs/Dev%20reports/SRT_IMPLEMENTATION.md) file.

</details>

<details>
<summary><h3>Preview Video + SRT Overlay, Subtitle Style and Subtitle Effects</h3></summary>

[Open the example workflow](example_workflows/Preview%20Video%20and%20Subtitle%20Style.json) to try a four-second silent clip with no model or media downloads.

Connect **Load Video** or **Create Video** to **🎬 Preview Video + SRT Overlay** and run. Only video is required. Compatible MP4 and WebM files play directly. Other previews use temporary files. Connect **Save Video** downstream only when you want to keep the result. For an embedded subtitle track, use the default **auto** format and codec.

* **Audio** — Connect a clip to replace the soundtrack from the beginning. Longer audio is trimmed to the video length. Leave it disconnected to keep the source audio.
* **Subtitles** — Paste SRT or connect `Adjusted_SRT` from **TTS SRT**. A `delay_ms` of 500 displays every cue half a second later. Use -500 for earlier. Audio stays in place. The `shifted_srt` output drops cues ending before zero and clips cues crossing zero.
* **Burn in** draws permanent captions using FFmpeg with libass. Optionally connect **🎨 Subtitle Style** to choose a preset, font, colors, background opacity, position, horizontal and vertical margins, outline and shadow. Each margin moves the caption inward from the selected edge. A centered axis disables its slider. The live sample uses browser fonts and approximates the result. Run again to render with the server fonts.
* **Word highlighting** works in Burn in mode. It uses matching word timestamps from **ASR Transcribe** (`asr_timing_data` for the same audio) or estimates timing by word length within each cue. Check `info` for the counts.
* **Selectable track** embeds switchable MP4 captions. The player controls their appearance. Styling and word highlighting are ignored. Compatible H.264 video can be copied without re-encoding when replacing audio or embedding text.

#### 3D lettering

Open the [3D lettering example](example_workflows/Subtitle%203D%20Lettering.json) or select **3D & depth** in **Subtitle Style**. Choose **Extruded**, **Gold**, **Chrome** or **Neon** to apply a complete look. The presets use Arial Black when available, set the outline and face color, and remove the background box. You can then change the font or restore a background under **Text & layout**.

For custom styling, enable 3D and use the **Finish** menu. Matte and Neon use your text color. Gold, Silver and Chrome replace the face color and retain the active highlight color. Disconnect **Subtitle Effects** and disable word highlighting to see the full-detail static lettering. The small browser sample approximates the final render.

* Set **Depth** and click an **Extrusion** arrow to choose where the sides extend. Pick the side color with **Depth color**.
* Adjust **Bevel** and choose the light source with **Lighting**. Use the two tilt sliders for perspective.
* Switch to **Text & layout** to adjust fonts, spacing and colors. Turn off **Enable 3D** to keep the settings for later.

The renderer simulates depth with ASS layers. Static lines share one stack of layers. Per-letter animations use fewer layers per character to limit rendering cost. FFmpeg draws captions with libass on the CPU, so complex animations can slow rendering even with a fast GPU. Use **Burn in** or **Save Subtitles** in ASS or MKV mode to preserve the look.

#### Animated subtitles

Load the [Subtitle Effects workflow](example_workflows/Subtitle%20Effects.json) and run it. It makes a silent four-second video. Saving is muted by default.

1. Connect **✨ Subtitle Effects** to `subtitle_fx` on **Preview Video + SRT Overlay**. Select **Burn in** to see the animation. Effects take over from `highlight_words`. **Subtitle Style** controls font, colors, position and background.
2. Choose Anime Opening, Anime Ending, Neon, Cinematic, Social Media, Karaoke Classic, Typewriter, Comic Book, Wave or Stardust. Adjust entrance, exit, timing, active word, scale, bounce, glow, double outline, gradient and particles. **Replay** shows a browser sample. Run the workflow for the actual video.
3. Ordinary SRT is enough. The renderer divides each cue by word length, then estimates letter timing inside each word. Matching ASR word timestamps preserve pauses. The `info` output reports measured and estimated cue counts. Estimates can drift from the vocals, especially in songs.

To use your own subtitles, right-click **Preview Video** and select **Import subtitles (.srt / .ass)** or paste UTF-8 text into `srt`. An ASS script starting with `[Script Info]` keeps its own styles, layering and animation. Only the global delay applies. Conversion of complex ASS to plain SRT is approximate.

| Desired result | Connection |
| --- | --- |
| Timing and caption statistics | Connect `info` to **Preview as Text** |
| Inspect ASS text | `ass` shows the video-range script for SRT input. Above 65,536 characters or 1,000 lines it returns a labeled excerpt to protect the browser. Use `subtitle_export` for complete files. |
| ASS file for Aegisub | Connect `subtitle_export` to **Save Subtitles (ASS / MKV)** and choose **ASS** |
| Switchable animated subtitles | Choose **MKV** or **ASS + MKV** in **Save Subtitles**. This uses the original picture and the selected soundtrack. Use an ASS-capable player with the same fonts installed. |
| Permanent animation | Connect the preview's `video` output in **Burn in** mode to **Save Video** |

Letter effects generate many positioned ASS events and can make large files. When SRT is longer than the video, only overlapping cues are animated for preview and MKV. Saving a standalone ASS file includes the entire shifted timeline. For scripts with joined letters or right-to-left text, check the rendered video before exporting. Use authored ASS for precise placement and syllable timing.

</details>

<details>
<summary><h3>Runtime Isolation + Transformers 5 Main Environment</h3></summary>

This is the new architectural baseline for the suite.

* **Main environment moved forward**: the primary ComfyUI environment is now meant to run on **Transformers 5**
* **Isolation for fragile engines**: engines that still behave better on the older stack can use **a shared** legacy runtime instead of forcing the whole suite backward
* **Cleaner engine strategy**: modern engines such as **Higgs Audio v3**, **MOSS-TTS**, and other compatible stacks can stay native in the main environment
* **Less dependency deadlock**: adding new engines no longer has to mean globally freezing the entire project to one old Transformers version

This matters because the suite now has a clearer split:

- **Main environment** for engines that are healthy on the current stack
- **Isolated runtimes** for engines that are still strategically important but fragile on the modern stack

</details>

<details>
<summary><h3>DramaBox Expressive TTS and Native Duration Targeting</h3></summary>

**NEW**: DramaBox is integrated as an English expressive TTS engine for both
**Unified TTS Text** and **Unified SRT TTS**.

* **Scene-driven prompting**: quoted dialogue, narration, stage directions,
  laughter, sighs, pauses, and delivery transitions
* **Voice cloning**: optional reference audio with a configurable reference
  window
* **Native duration targeting**: explicit generation duration and automatic SRT
  subtitle-duration targeting before final timing correction
* **Generation controls**: CFG, negative prompt, STG, rescale, duration
  multiplier, seed, and optional Perth watermark
* **Segment controls**: character switching, pause tags, prompt templates, and
  parameter switching for supported generation settings
* **Memory options**: fast, staged, and sequential strategies, optional official
  FP8-cast transformer storage, and optional `torch.compile`
* **Generation diagnostics**: conservative near-silence detection in console
  output, TTS generation information, and SRT timing reports
* **LoRA training**: official DramaBox audio-branch IC-LoRA training through
  the unified training nodes, with normalized manifest/index input and managed
  adapter export

**Important limitations:**

- The official model is English-only and can be sensitive to reference audio,
  reference duration, requested generation duration, guidance settings, and seed.
- Fast mode uses roughly 24GB VRAM. Staged/sequential memory strategies and FP8
  are experimental options for reducing peak memory.
- DramaBox uses the conditional LTX-2 Community License.

See the **[DramaBox Prompting Guide](docs/DRAMABOX_PROMPTING_GUIDE.md)** for
prompt syntax, controls, memory modes, duration behavior, and examples.
See the **[DramaBox LoRA Training Guide](docs/DRAMABOX_LORA_GUIDE.md)** for
dataset formats, training workflow, adapter loading, and CPU-safe preflight.

</details>

<details>
<summary><h3>F5-TTS Integration and Audio Analyzer</h3></summary>

<img title="" src="images/waveanalgif.gif" alt="Audio Wave gif" width="500" data-align="center">

* **F5-TTS Voice Synthesis**: High-quality voice cloning with reference audio + text
* **Audio Wave Analyzer**: Interactive waveform visualization for precise timing extraction
* **Multi-language Support**: English, German, Spanish, French, Japanese models
* **Speech Editing Workflows**: Advanced F5-TTS editing capabilities
* **Reference preparation**: [F5-TTS Reference and Inference Guidelines](docs/F5_TTS_REFERENCE_GUIDE.md)

</details>

<details>
<summary><h3>Silent Speech Analyzer</h3></summary>

**NEW in v4.4.0**: Video analysis and mouth movement detection for silent video processing!

* **Mouth Movement Analysis**: Real-time detection of mouth shapes and movements from video
* **Experimental Viseme Classification**: Approximate detection of vowels (A, E, I, O, U) and consonants (B, F, M, etc.) - results are experimental approximations, not precise
* **3-Level Analysis System**:
  - Frame-level mouth movement detection
  - Syllable grouping with temporal analysis  
  - Word prediction using CMU Pronouncing Dictionary (135K+ words)
* **Base SRT Generation**: Creates timing-focused SRT files with start/end speech timing as foundation for user editing
* **MediaPipe Integration**: Production-ready analysis using Google's MediaPipe framework
* **Visual Feedback**: Preview videos with overlaid detection results
* **Automatic Phonetic Placeholders**: Word predictions provide phonetically-sensible placeholders, but phrases require user editing for meaningful content
* **TTS Integration**: SRT output designed for use with TTS SRT nodes after manual content editing

**Perfect for:**

- Creating base timing templates from silent video footage
- Animation and VFX reference timing
- Foundation for manual subtitle creation

**Important Notes**: 

- OpenSeeFace provider is experimental and not recommended for production use - MediaPipe is the stable solution
- Viseme detection is experimental approximation - expect to manually edit both timing and content
- Generated text placeholders are phonetic suggestions, not meaningful sentences

</details>

<details>
<summary><h3>Higgs Audio 2 Voice Cloning</h3></summary>

**NEW in v4.5.0**: State-of-the-art voice cloning technology with advanced neural voice replication!

* **High-Quality Voice Cloning**: Clone any voice from 30+ second reference audio with exceptional fidelity
* **Multi-Speaker Conversations**: Native support for character switching within conversations
* **Real-Time Processing**: Generate speech in cloned voices with minimal latency
* **Universal Integration**: Works seamlessly with existing TTS Text and TTS SRT nodes

**Key Capabilities:**

- **Voice Cloning from Reference Audio**: Upload any 30+ second audio file for voice replication
- **Multi-Language Support**: English (tested), with potential support for Chinese, Korean, German, and Spanish (based on model training data)
- **Character Switching**: Custom mode uses `[CharacterName]` tags and generates each voice separately. The Suite's native Higgs Audio 2 modes currently wire two voices (`[SPEAKER0]` and `[SPEAKER1]`); this is a Suite limitation, not a model speaker limit.
- **Advanced Generation Control**: Fine-tune temperature, top-p, top-k, and token limits
- **Smart Chunking**: Automatic handling of unlimited text length with seamless audio combination
- **Intelligent Caching**: Instant regeneration of previously processed content

**Technical Features:**

- **Modular Architecture**: Clean integration with unified TTS system
- **Automatic Model Management**: Downloads and organizes models in `ComfyUI/models/TTS/HiggsAudio/` structure
- **Progress Tracking**: Real-time generation feedback with tqdm progress bars
- **Voice Reference Discovery**: Flexible voice file management system

**Quick Start:**

1. Add `Higgs Audio Engine` node to configure voice cloning parameters
2. Connect to `TTS Text` or `TTS SRT` node for generation
3. Specify reference audio file or use voice discovery system
4. Generate high-quality cloned speech with automatic optimization

**Perfect for:**

- Voice acting and character dialogue creation
- Audiobook narration with consistent voice characteristics
- Multi-speaker content with distinct voice personalities
- Professional voice replication for content creation

</details>

<details>
<summary><h3>Higgs Audio v3 Native Inline Tags and Voice Cloning</h3></summary>

**NEW**: Higgs Audio v3 is now integrated as a native main-environment engine on the modern Transformers 5 stack.

* **Native inline controls**: official Higgs tags like `<|emotion:amusement|>`, `<|style:whispering|>`, `<|prosody:pause|>`, and `<|sfx:laughter|>`
* **Alias convenience support**: the suite also accepts `<emotion:amusement>`-style input and normalizes it internally to the official Higgs format
* **Zero-shot voice cloning**: reference audio cloning works in both **TTS Text** and **TTS SRT**
* **Unified character workflows**: supports narrator/character switching, SRT timing, pause tags, caching, and multiline tag editor integration
* **Engine-aware inline editor**: the multiline editor now has a dedicated `Higgs Audio v3` inline tags mode instead of pretending all inline systems are Step Audio EditX

**Important behavior note:**

- Higgs Audio v3 does **not** use an explicit language parameter in the official TTS flow
- language is inferred primarily from the text prompt and reinforced by reference context when available

**Good fit for:**

- expressive TTS with official inline emotion/style/prosody/SFX controls
- multilingual zero-shot cloning
- character-driven SRT generation without leaving the unified pipeline

</details>

<details>
<summary><h3>VibeVoice Long-Form Generation</h3></summary>

- **Custom Character Switching**: Use `[Alice]`, `[Bob]` character tags with voice files from the voices folder - supports unlimited characters with pause tags and per-character control
- **Native Multi-Speaker**: Efficient single-pass generation supporting both `[Character]` tag auto-conversion and manual "Speaker 1: Hello" format for up to 4 speakers  
- **Voice File Integration**: Seamless compatibility with existing voice folder structure and Character Voices node
- **Smart Chunking**: Automatic text chunking with configurable time-based limits for memory efficiency
- **Priority System**: Connected speaker2/3/4_voice inputs override character aliases with intelligent warnings

**Technical Features:**

- **Model Support**: Microsoft vibevoice-1.5B/7B (official models for English/Chinese) + vibevoice-hindi-1.5B/7B (community Hindi finetunes) + **KugelAudio-0-Open** and **kugel-2** (Kugel 7B variants)
- **Language Detection**: VibeVoice/KugelAudio automatically detect language from input text and reference audio - **no language parameters are used**
- **Intelligent Caching**: Advanced caching system with mode-aware invalidation for instant regeneration
- **Memory Optimization**: Configurable chunking system balances quality with memory usage
- **Unified Architecture**: Seamless integration with existing TTS Text and TTS SRT nodes

**Quick Start:**

1. Add `⚙️ VibeVoice Engine` node to configure model and multi-speaker mode  
2. Connect to `TTS Text` or `TTS SRT` node for generation
3. Choose between Custom Character Switching (recommended) or Native Multi-Speaker mode
4. Generate long-form content with automatic voice cloning from your voices folder

VibeVoice and KugelAudio run directly in the suite's Transformers 5 main environment.

**Perfect for:**

- Long-form audiobooks and narration with consistent voice quality
- Multi-character dialogue and conversations with distinct speaker voices  
- Extended podcast-style content with natural speech patterns
- Educational content requiring extended generation without quality degradation

</details>

<details>
<summary><h3>Character and Narrator Switching</h3></summary>

Use shared `[CharacterName]` tags in TTS Text and TTS SRT to switch between saved voices. Engine and mode determine reference requirements and supported languages.

* **Multi-Character Support**: Use `[CharacterName]` tags to switch between different voices
* **Voice Folder Integration**: Organized character voice management system
* **🏷️ Character Alias Manager**: Visually assign voices and languages to names such as `[Alice]` → [demo and setup](docs/CHARACTER_SWITCHING_GUIDE.md#aliases-optional)
* **Narrator Fallback**: Unknown character names use the narrator voice with a warning
* **Language Tags**: Request a supported language with `[de:Alice]`
* **SRT Integration**: Character switching within subtitle timing

**📖 [Complete Character Switching Guide](docs/CHARACTER_SWITCHING_GUIDE.md)**

Example usage:

```
Hello! This is the narrator speaking.
[Alice] Hi there! I'm Alice, nice to meet you.
[Bob] And I'm Bob! Great to meet you both.
Back to the narrator for the conclusion.
```

</details>

<details>
<summary><h3>Language Switching with Bracket Syntax</h3></summary>

**NEW in v3.4.0**: Seamless language switching using simple bracket notation!

* **Language Code Syntax**: Use `[language:character]` tags to switch languages and models automatically
* **Smart Model Loading**: Automatically loads correct language models (F5-DE, F5-FR, German, Norwegian, etc.)
* **Flexible Aliases** *(v3.4.3)*: Support for `[German:Alice]`, `[Brazil:Bob]`, `[USA:]`, `[Portugal:]` - no need to remember language codes!
* **Standard Format**: Also supports traditional `[fr:Alice]`, `[de:Bob]`, or `[es:]` (language only) patterns
* **Character Integration**: Combines perfectly with character switching and alias system
* **Performance Optimized**: Language groups processed efficiently to minimize model switching
* **Alias Support**: Language defaults work with character alias system

**Supported Languages:**

* **F5-TTS**: English (en), German (de), Spanish (es), French (fr), Italian (it), Japanese (jp), Thai (th), Portuguese (pt), Hindi (hi)
* **ChatterBox**: English (en), German (de, de-best, de-expressive), Italian (it), French (fr), Russian (ru), Armenian (hy), Georgian (ka), Japanese (ja), Korean (ko), Norwegian (no/nb/nn)
* **ChatterBox 23-Lang** & **Qwen3-TTS**: Use explicit language parameters - language tags directly control output
* **VibeVoice/KugelAudio**: Do NOT use language parameters - auto-detect from text (language tags have no effect on these models)

Example usage:

```
Hello! This is English text with the default model.
[de:Alice] Hallo! Ich spreche Deutsch mit Alice's Stimme.
[fr:] Bonjour! Je parle français avec la voix du narrateur.
[es:Bob] ¡Hola! Soy Bob hablando en español.
Back to English with the original model.
```

**Advanced SRT Integration:**

```srt
1
00:00:01,000 --> 00:00:04,000
Hello! Welcome to our multilingual show.

2
00:00:04,500 --> 00:00:08,000
[de:female_01] Willkommen zu unserer mehrsprachigen Show!

3
00:00:08,500 --> 00:00:12,000
[fr:] Bienvenue à notre émission multilingue!
```

</details>

<details>
<summary><h3>Iterative Voice Conversion</h3></summary>

**NEW**: Progressive voice refinement with intelligent caching for instant experimentation!

* **Refinement Passes**: Multiple conversion iterations (1-30, recommended 1-5)
* **Smart Caching**: Results cached up to 5 iterations - change from 5→3→4 passes instantly
* **Progressive Quality**: Each pass refines output to sound more like target voice

**How it works:**

1. Add **"🔄 ChatterBox Voice Conversion"** node
2. Connect source audio (voice to convert)
3. Connect target audio (voice style to copy)
4. Configure refinement settings:
   - **Refinement Passes**: Number of conversion iterations (1-30, recommended 1-5)
   - Each pass refines the output to sound more like the target
   - **Smart Caching**: Results cached up to 5 iterations for instant experimentation

**Intelligent caching examples:**

- Run **3 passes** → caches iterations 1, 2, 3
- Change to **5 passes** → resumes from cached 3, runs 4, 5
- Change to **2 passes** → returns cached iteration 2 instantly
- Change to **4 passes** → resumes from cached 3, runs 4

**Practical tip**: Start with 1 pass, then test 2-5 passes to find the sweet spot for your audio. More passes can improve voice similarity, but there is no universal best value.

</details>

<details>
<summary><h3>RVC Voice Conversion Integration</h3></summary>

**NEW in v4.1.0**: Professional-grade Real-time Voice Conversion with .pth character models!

* **RVC Character Models**: Load .pth voice models with 🎭 Load RVC Character Model node
* **Unified Voice Changer**: Full RVC integration in the Voice Changer node
* **Iterative Refinement**: 1-30 passes with smart caching (like ChatterBox)
* **Enhanced Quality**: Automatic .index file loading for improved voice similarity
* **Auto-Download**: Required models download from official sources automatically
* **Cache Intelligence**: Skip recomputation - change 5→3→4 passes instantly
* **Neural Network Quality**: High-quality voice conversion using trained RVC models

📖 **See [Model folder layouts](docs/MODEL_LAYOUTS.md#rvc) for detailed setup paths**

**How it works:**

1. Load your .pth RVC model with 🎭 Load RVC Character Model
2. Connect to 🔄 Voice Changer, select "RVC" engine
3. Process with iterative refinement for progressive quality improvement
4. Results cached for instant experimentation with different pass counts

</details>

<details>
<summary><h3>RVC Model Training</h3></summary>

**NEW**: Integrated RVC training inside the suite, using the same unified node style as the rest of the project instead of a detached external workflow.

* **Unified Entry Point**: `🎓 Model Training` accepts `TTS_ENGINE` and routes by engine type
* **RVC Dataset Pipeline**: `📦 RVC Dataset Prep` handles dataset path/zip/folder upload or direct audio input, slicing, HuBERT features, F0 extraction, and reusable prep caches
* **RVC Training Config**: `🎛️ RVC Training Config` exposes practical training controls with tooltip guidance instead of raw upstream garbage
* **Live Dashboard**: Compact in-node dashboard for epoch progress, ETA, speed, recent loss trend, and training health checks
* **Resume + Continue**: Supports exact resume from saved training checkpoints and warm-start `continue_from` for training further from a finished RVC model/artifact
* **Safe Interrupts**: ComfyUI interrupt now saves resumable state at a safe boundary when possible
* **Auto-Downloads**: Required HuBERT, RMVPE, and `pretrained_v2` RVC training init checkpoints are auto-managed

**Current scope:**

1. RVC is the only engine with training support right now.
2. The architecture is unified on purpose so Qwen or other future engines can plug into the same training entry point later.

**Typical flow:**

1. Build `⚙️ RVC Engine`
2. Prepare data with `📦 RVC Dataset Prep`
3. Set parameters with `🎛️ RVC Training Config`
4. Train with `🎓 Model Training`
5. Load the resulting model with `🎭 Load RVC Character Model`

**Important notes:**

- Training job logs, resumable checkpoints, and progress files go under `ComfyUI/output/tts_audio_suite_training/rvc/`
- Final trained `.pth` models and `.index` files go under `ComfyUI/models/TTS/RVC/`
- `save_best_model` is only a low-loss inference candidate, not a magical quality oracle. You still need to listen.

</details>

<details>
<summary><h3>Pause Tags System</h3></summary>

**NEW**: Intelligent pause insertion for natural speech timing control!

* **Smart Pause Syntax**: Use pause tags anywhere in your text with multiple aliases
* **Flexible Duration Formats**: 
  - Seconds: `[pause:1.5]`, `[wait:2s]`, `[stop:3]`
  - Milliseconds: `[pause:500ms]`, `[wait:1200ms]`, `[stop:800ms]`
  - Supported aliases: `pause`, `wait`, `stop` (all work identically)
* **Character Integration**: Pause tags work seamlessly with character switching
* **Intelligent Caching**: Changing pause durations won't regenerate unchanged text segments
* **Universal Support**: Works across all TTS nodes (ChatterBox, F5-TTS, SRT)
* **Automatic Processing**: No additional parameters needed - just add tags to your text

Example usage:

```
Welcome to our show! [pause:1s] Today we'll discuss exciting topics.
[Alice] I'm really excited! [wait:500ms] This will be great.
[stop:2] Let's get started with the main content.
```

</details>

<details>
<summary><h3>Multi-language ChatterBox Community Models</h3></summary>

**NEW in v4.6.29**: ChatterBox TTS now supports 11 languages with community-finetuned models and automatic model management!

**Supported Languages:**

- 🇺🇸 **English**: Original ResembleAI model (default)
- 🇩🇪 **German**: Three variants available:
  - Standard German (stlohrey/chatterbox_de)
  - German Best (havok2) - Multi-speaker hybrid, best quality
  - German Expressive (SebastianBodza) - Emotion control with `<haha>`, `<wow>` tags
- 🇮🇹 **Italian**: Bilingual Italian/English model with `[it]` prefix for Italian text
- 🇫🇷 **French**: 1,400 hours Emilia dataset with zero-shot voice cloning
- 🇷🇺 **Russian**: Complete model with training artifacts
- 🇦🇲 **Armenian**: Complete model with unique architecture
- 🇬🇪 **Georgian**: Complete model with specialized features
- 🇯🇵 **Japanese (experimental)** can skip words or produce unrelated speech even with hiragana input. For Japanese, use **ChatterBox Official 23-Lang Engine** with **v3** and **Japanese** selected.
- 🇰🇷 **Korean**: Uses shared English components with Korean text processing
- 🇳🇴 **Norwegian**: Norwegian ChatterBox model (akhbar/chatterbox-tts-norwegian)

**Key Features:**

* **Language Dropdown**: Simple language selection in all ChatterBox nodes
* **Auto-Download**: Models download automatically on first use (~1GB per language)
* **Local Priority**: Prefers locally installed models over downloads for offline use
* **Safetensors Support**: Modern format support for newer language models
* **Seamless Integration**: Works with existing workflows - just select your language

**Usage**: Select language from dropdown → First generation downloads model → Subsequent generations use cached model

</details>

<details>
<summary><h3>ChatterBox Multilingual TTS (Official 23-Lang)</h3></summary>

**NEW in v4.8.0**: Official ResembleAI Chatterbox Multilingual TTS model with native support for 23 languages!

The **Chatterbox Multilingual TTS** (referred to internally as "ChatterBox Official 23-Lang" to distinguish from community models) is ResembleAI's first production-grade open-source TTS model supporting 23 languages out of the box. This is the official successor to the original ChatterBox model with enhanced multilingual capabilities.

**🎯 Key Advantages over Community Models:**

* **Single Unified Model**: One model handles all 23 languages - no model switching required
* **Language Parameter Switching**: Changes language via parameter, not model loading (faster)
* **Zero-Shot Voice Cloning**: Clone any voice with just a few seconds of reference audio across all languages
* **Production-Grade Quality**: Benchmarked against leading closed-source systems like ElevenLabs
* **MIT Licensed**: Fully open-source with commercial usage rights
* **Perth Watermarking**: Built-in responsible AI usage (disabled by default for compatibility)

**🌍 Supported Languages (23 total + Vietnamese community finetune):**

Arabic (ar), Danish (da), German (de), Greek (el), English (en), Spanish (es), Finnish (fi), French (fr), Hebrew (he), Hindi (hi), Italian (it), Japanese (ja), Korean (ko), Malay (ms), Dutch (nl), Norwegian (no), Polish (pl), Portuguese (pt), Russian (ru), Swedish (sv), Swahili (sw), Turkish (tr), Chinese (zh)

**For Japanese (ja), we recommend v3** with ordinary Japanese text. ChatterBox 23-Lang uses `pykakasi` to convert kanji to hiragana. On older installations, rerun the Suite installer and restart ComfyUI if the console warns that `pykakasi` is missing. If a word has several readings and the model picks the wrong one, spell that word in kana. For example, write `きょうは` for `今日は` when you mean “today”.

**🇻🇳 Vietnamese (Viterbox)**: Community finetune by Dolly AI 23 with expanded Vietnamese tokenization (dolly-vn/viterbox) - select from model version dropdown

**🔧 Fully Integrated Features:**

* ✅ **Character Switching**: Full `[CharacterName]` support with per-character voice references
* ✅ **Language Switching**: `[language:character]` syntax with intelligent parameter switching
* ✅ **Pause Tags**: Complete `[pause:Ns]` support with character voice inheritance  
* ✅ **SRT Processing**: Advanced subtitle timing with overlapping modes and audio assembly
* ✅ **Voice Conversion**: Built-in VC engine supporting all 23 languages
* ✅ **Emotion Control**: Unique exaggeration parameter for expressive speech
* ✅ **Advanced Parameters**: Full control over repetition_penalty, min_p, top_p for fine-tuning
* ✅ **Cache Invalidation**: Proper parameter-based caching for responsive generation

**🆚 vs Community Models:**

| Feature               | Chatterbox Multilingual TTS       | Community Models            |
| --------------------- | --------------------------------- | --------------------------- |
| Languages             | 23 native languages               | 11 finetuned variants       |
| Model Loading         | Single model, parameter switching | Separate model per language |
| Voice Cloning         | Zero-shot across all languages    | Per-model training          |
| Official Support      | ✅ ResembleAI official             | Community maintained        |
| Character Integration | ✅ Full integration                | ✅ Full integration          |
| SRT Support           | ✅ Advanced timing modes           | ✅ Advanced timing modes     |
| Performance           | Optimized single-model            | Multiple model overhead     |

**🎭 Character Example:**

```
[En:Alice] Hello everyone! [De:Hans] Guten Tag! [Es:Maria] ¡Hola! [pause:2s] [En:Alice] That was amazing multilingual switching!
```

This creates seamless multilingual character switching with proper voice inheritance and pause support - all within a single model.

**🎭 NEW: v2 Special Emotion & Sound Tokens** 🚧 *Experimental*

ChatterBox v2 vocabulary includes 30+ special tokens for emotions, sounds, and vocal effects. **Note: These are experimental - tokens may produce minimal or no audible effects.** ResembleAI has not officially documented their usage ([see issue #186](https://github.com/resemble-ai/chatterbox/issues/186)).

Try angle brackets `<emotion>` to experiment:

```
[Alice] Hello! <laughter> hahaha. [pause:0.5] <whisper> This might work slightly.
```

**Available v2 Tokens:**

- **Emotions**: `<giggle>`, `<laughter>`, `<sigh>`, `<cry>`, `<gasp>`, `<groan>`
- **Speech Modifiers**: `<whisper>`, `<mumble>`, `<singing>`, `<humming>`
- **Sounds**: `<cough>`, `<sneeze>`, `<sniff>`, `<inhale>`, `<exhale>`
- **And more!** See the **[📖 Complete v2 Special Tokens Guide](docs/CHATTERBOX_V2_SPECIAL_TOKENS.md)** for all 30+ tokens

**Model Version Selection:**

- **v2** (default): Enhanced tokenization with experimental emotion/sound tokens
- **v1**: Original model without special tokens

Both versions fully support character switching, language switching, and pause tags. The v2 special tokens are **experimental with limited effectiveness** - our implementation is ready for when/if ResembleAI improves this feature. The angle bracket syntax `<emotion>` avoids conflicts with character tags `[Name]` and pause tags `[pause:1s]`.

</details>

<details>
<summary><h3>Universal Streaming Architecture</h3></summary>

**NEW in v4.3.0**: Complete architectural overhaul implementing universal streaming system with parallel processing capabilities!

**Key Features:**

* **Universal Streaming Infrastructure**: Unified processing system eliminating engine-specific code complexity
* **Parallel Processing**: Configurable worker-based processing via `batch_size` parameter
* **Thread-Safe Design**: Stateless wrapper architecture eliminates shared state corruption
* **Future-Proof**: New engines require only adapter implementation

**Performance Notes:**

* **Sequential Recommended**: Use `batch_size=0` for optimal performance (sequential processing)
* **Parallel Available**: `batch_size > 1` enables parallel workers but typically slower due to GPU inference characteristics
* **Memory Efficiency**: Improved model sharing prevents memory exhaustion when switching modes

→ **[📖 Read Technical Details](docs/Dev%20reports/POST_V4.2.3_DEVELOPMENT_REVIEW.md)**

</details>

<details>
<summary><h3>IndexTTS 2 / 2.5 With Emotion Control</h3></summary>

**NEW in v4.9.0**: Revolutionary IndexTTS-2 engine with advanced emotion control and dual-source emotion blending!

* **Separate Emotion Inputs**: Connect vectors or Qwen text emotion to `emotion_control` and audio references to `emotion_audio`; both can be used together
* **Dynamic Text Emotion**: AI-powered QwenEmotion analysis with dynamic `{seg}` template processing for contextual per-segment emotions
* **Direct Audio Reference**: Use any audio file on `emotion_audio` as an emotion reference for natural expression
* **Character Voices Integration**: Use Character Voices `opt_narrator` on `emotion_audio`, including per-character `[Character:emotion_ref]` references
* **8-Emotion Vector Control**: Manual precision control over Happy, Angry, Sad, Surprised, Afraid, Disgusted, Calm, and Melancholic emotions
* **Character Tag Emotions**: Per-character audio emotion control using `[Character:emotion_ref]` syntax, blendable with vector/text emotion
* **Emotion Alpha Control**: Fine-tune emotion conditioning from 0.0 to the official 1.0 maximum
* **IndexTTS-2.5 Multilingual Generation**: Explicit Chinese, English, Japanese, Spanish, and Arabic selection
* **Official 2.5 Duration Factor**: `duration_factor` scales the internal semantic feature sequence (`0.5` shorter/faster, `1.0` unchanged, `2.0` longer/slower). It is not natural prosody or exact-duration planning, does not apply to 2.0, and is not used by SRT native-duration targeting
* **Pronunciation Overrides**: Preserve official `<word|pronunciation>` annotations through suite text processing

> **2.0 versus 2.5:** Treat 2.5 as a multilingual/efficiency alternative, not an automatic voice-cloning quality upgrade. In our manual listening, legacy 2.0 preserved speaker resemblance better when transferring a strong emotion from a different reference voice; 2.5 may still be preferable for Japanese, Spanish, Arabic, or cross-lingual generation. Strong external emotion settings can reduce perceived speaker identity, so compare both models for the target voice.

**Key Features:**

- **Emotion Blending**: Audio references and vector/text emotion are blended in IndexTTS-2's latent conditioning space; character tags select segment-local audio references
- **Dynamic Templates**: Use `{seg}` placeholder for contextual emotion analysis (e.g., "Worried parent speaking: {seg}")
- **Universal Compatibility**: Works with existing TTS Text and TTS SRT nodes seamlessly
- **Advanced Caching**: Stable audio content hashing for reliable cache hits across sessions
- **QwenEmotion Integration**: State-of-the-art text emotion analysis with configurable model selection

**Example Usage:**

```text
Welcome to our show! [Alice:happy_sarah] I'm so excited to be here!
[Bob:angry_narrator] That's completely unacceptable behavior.
```

**Perfect for:**

- Multi-character dialogue with individual emotional expressions
- Dynamic storytelling with contextual emotion adaptation
- Professional voice acting with precise emotional control
- Content creation requiring sophisticated emotional nuance

**📖 [Complete IndexTTS-2 Emotion Control Guide](docs/IndexTTS2_Emotion_Control_Guide.md)**

</details>

<details>
<summary><h3>Step Audio EditX - LLM Audio Editing</h3></summary>

**NEW in v4.15**: Revolutionary LLM-based audio post-processing with emotion, style, and paralinguistic control!

* **🎨 Step Audio EditX - Audio Editor Node**: Post-process ANY TTS audio with advanced editing capabilities
* **📅 Dated Checkpoints**: Choose `2026-01-23` (default for new engine nodes) or `2025-11-28` in the existing model dropdown. Downloads use pinned revisions and separate folders; existing unversioned/local selections keep their files. [Checkpoint guide](docs/STEP_AUDIO_EDITX_CHECKPOINTS.md).
* **🗣️ Paralinguistic Effects**: Original tags plus January sounds such as `<giggle>`, `<chuckle>`, `<inhale>`, `<exhale>`, `<cough>`, and `<clears_throat>`; iteration syntax remains available, e.g. `<giggle:2>`.
* **😊 Emotion Controls**: happy, sad, angry, excited, fear, humour, surprised, disgusted, confusion, empathy, embarrass, depressed, coldness, admiration; older `calm` and `fearful` options remain accepted
* **🎭 Speaking Styles**: whisper, serious, child, older, girl, pure, sister, sweet, exaggerated, ethereal, generous, recite, act_coy, warm, shy, comfort, authority, chat, radio, soulful, gentle, story, vivid, program, news, advertising, roar, murmur, shout, deeply, loudly, arrogant, friendly
* **⚡ Speed Control**: faster, slower, more_faster, more_slower with multi-iteration support
* **🔊 Voice Restoration**: ChatterBox VC integration to restore original voice resemblance after editing
* **🏷️ Inline Edit Tags**: Apply effects directly in text using `<Laughter:2>`, `<emotion:happy>`, `<style:whisper>` tags
* **🎛️ Multiline Tag Editor Integration**: Tabbed interface with dropdowns for all edit types, iteration sliders, and pipe-separator support

**Key Features:**

- **LLM-Based Processing**: 3B parameter Step-1 model for high-quality audio editing
- **Multi-Language Support**: Mandarin Chinese (primary), English, Sichuanese, Cantonese, Japanese, Korean
- **Iteration Control**: 1-5 iterations per effect for strength adjustment (WARNING: 3+ iterations risk voice degradation)
- **Batch Processing**: Automatically processes all tagged segments efficiently
- **Position-Aware**: Paralinguistic tags insert sounds at exact cursor positions
- **Pipe-Separator Tags**: Combine multiple effects `<Laughter:2|emotion:happy|style:whisper>`
- **Universal Compatibility**: Works with ALL TTS engines - F5-TTS, ChatterBox, Higgs Audio 2, VibeVoice, IndexTTS-2

**Example Usage:**

```text
[Alice] Hello there <Laughter:2> my friend! <emotion:happy>
[Bob] Listen carefully <style:whisper|speed:slower>, this is important.
[Alice] I'm laughing so hard <Laughter:3> <restore>
```

**Perfect for:**

- Adding natural expressiveness to robotic TTS output
- Creating dynamic conversations with varied emotional tones
- Professional voice-over work requiring subtle emotional nuances
- Storytelling with immersive paralinguistic effects

**⚠️ Important Notes:**

- **Language Limitation**: Only supports Mandarin, English, Sichuanese, Cantonese, Japanese, Korean - using other languages will lose accents and distort audio
- **Voice Quality**: 3+ iterations can degrade voice resemblance - use `<restore>` tag to recover original voice character
- **Duration Limits**: Segments must be 0.5s - 30s (split longer segments)

**📖 [Complete Inline Edit Tags Guide](docs/INLINE_EDIT_TAGS_USER_GUIDE.md)**

</details>

<details>
<summary><h3>CosyVoice3 Multilingual Voice Cloning</h3></summary>

**NEW in v4.16**: Alibaba's fast multilingual voice cloning with native paralinguistic tags, instruct mode, and zero-shot voice conversion!

* **⚡ Ultra-Fast Generation**: ~0.05 RTF (20x faster than real-time) - 10s audio in ~0.5s
* **🎵 Native Paralinguistic Tags**: Built-in `<breath>`, `<laughter>`, `<cough>`, `<sigh>`, `<laughing>text</laughing>` - processed during generation → **[📖 Tags Guide](docs/COSYVOICE3_TAGS_GUIDE.md)**
* **🎭 Instruct Mode**: Natural language control - "Speak with a joyful tone" or "Use Cantonese dialect with excitement"
* **🔄 Zero-Shot Voice Conversion**: Built-in VC with iterative refinement (10 passes) and chunking via Voice Changer node
* **🌍 4 Core Languages**: English, Chinese, Japanese, Korean with native language tag support
* **🎤 Zero-Shot Voice Cloning**: Clone any voice from 3-30s reference audio
* **~5.4GB Model**: Efficient 0.5B parameter model with production quality

**Key Features:**

- **Native Tag Support**: 13 paralinguistic effects - `<breath>`, `<laughter>`, `<cough>`, `<sigh>`, `<gasp>`, `<laughing>text</laughing>`, `<strong>text</strong>`
- **Instruct Mode**: Control emotions, dialects, styles via text instructions - no tag syntax needed
- **Fast Voice Conversion**: CosyVoice VC with 10-pass iterative refinement and smart/fixed chunking
- **Character Switching**: Full `[CharacterName]` support with per-character voice references
- **Language Switching**: `[en:]`, `[zh:]`, `[ja:]`, `[ko:]` bracket syntax or native `<|en|>` tags
- **Pause Tags**: Complete `[pause:Ns]` support for natural speech timing
- **SRT Processing**: Advanced subtitle timing with all timing modes
- **Speed Control**: 0.5x to 2.0x speech speed adjustment

**Example Usage:**

```
[Alice] Hello everyone! This is zero-shot voice cloning.
[Bob] 你好！我说普通话。[pause:1s] 还可以说方言。
```

**Instruct Mode Examples:**

```
# Speak with Cantonese dialect
Instruct: 请用广东话表达。

# Speak with excitement
Instruct: 用兴奋的语气说话。
```

**Perfect for:**

- Multilingual content with Chinese dialect support
- Voice cloning with fine emotional control via instructions
- Multi-character conversations across languages
- Professional localization with native accent preservation

</details>

<details>
<summary><h3>Qwen3-TTS - 4 Model Types with Text-to-Voice Design</h3></summary>

**NEW in v4.19**: Alibaba's Qwen3-TTS with 3 distinct TTS model types - CustomVoice presets, dedicated text-to-voice design, and zero-shot voice cloning. The engine's **model** dropdown exposes every checkpoint and marks installed checkpoints with a `local:` prefix. Model-specific controls appear only when they apply.
✏️ Unified ASR Transcribe accepts **Qwen3-ASR**, **Granite ASR**, and **GigaAM ASR**. Granite can produce optional timestamps/SRT via the reused Qwen forced aligner. Granite `4.1 plus` also adds native speaker diarization and native word timestamps.

**Model Types:**

* **🎭 CustomVoice Model** (0.6B / 1.7B): 9 preset multilingual speakers (Vivian, Serena, Uncle_Fu, Dylan, Eric, Ryan, Aiden, Ono_Anna, Sohee)
  
  - ✅ Supports style instructions ("Speak cheerfully", "Sound professional")
  - Character switching auto-maps to different preset speakers

* **✍️ VoiceDesign Model** (1.7B only): Dedicated Qwen voice creation from text descriptions
  
  - Input: "A cheerful young woman with a bright, energetic tone"
  - Output: Instant voice generation matching the description
  - ✅ Supports style instructions alongside the voice description
  - Smart disk caching for reuse across sessions

* **🎤 Base Model** (0.6B / 1.7B): Zero-shot voice cloning from 3-30s reference audio
  
  - **ICL mode** (default, best quality): requires reference audio **+ reference transcript** — use the 🎭 Character Voices node which always includes both
  - **X-Vector mode**: uses only the audio to extract a speaker embedding, no transcript needed — faster but lower quality
  - ⚠️ **Does NOT support style instructions** — instruction field is ignored in this mode

* **🔤 ASR**: Qwen3-TTS Engine can be connected to the ✏️ Unified ASR Transcribe node for transcription

> **⚠️ Style instructions only work with CustomVoice and VoiceDesign.** Voice cloning (Base) ignores the instruction field entirely.

**Technical Specs:**

* **🌍 10 Languages**: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian
* **📏 2 Model Sizes**: 0.6B and 1.7B parameter variants (VoiceDesign is 1.7B only)
* **⚡ Attention Options**: eager, flash_attention_2, sdpa, sage_attn for performance tuning
* **🔧 Generation Control**: Temperature, top_k, top_p, repetition_penalty parameters
* **⚡ torch.compile Optimizations**: Optional 1.7x speedup (PyTorch 2.10+ required) → [📖 Setup Guide](docs/qwen3_tts_optimizations.md)

**Unified Features Support:**

- Works with all project features: character switching, language switching, pause tags, SRT timing, Step Audio EditX post-processing
- **ASR Transcription**: ✏️ ASR Transcribe supports Qwen3-ASR, Granite ASR, and GigaAM ASR.

**Voice Designer Node:**

The shared designer accepts Qwen3-TTS, MOSS-TTS, OmniVoice, or VoxCPM2 engine configurations and outputs the same `NARRATOR_VOICE` format. The voice-design instruction lives on **🎨 Voice Designer**; the engine keeps model and generation settings. Select Qwen VoiceDesign or MOSS VoiceGenerator in the engine's model dropdown, or set OmniVoice or VoxCPM2 to **Voice Design** mode. Incompatible models and modes stop with a direct correction message. OmniVoice's controlled tag vocabulary can still be assembled with **📐 Visual Tag Builder**. Connect the resulting `opt_narrator` to **💾 Save Character Voice** when persistence is wanted.

**💾 Save Character Voice** accepts only `opt_narrator`, keeping persistence separate from voice construction. For existing audio, use **🎭 Character Voices** with the audio and its exact transcription, then connect its `opt_narrator` output to Save Character Voice. The save node writes the established three-file format—`name.wav`, `name.reference.txt`, and metadata in `name.txt`—under `models/voices/`.

```
Description: "A deep, authoritative male voice with clear articulation"
→ Voice generated and cached → Use in TTS Text/SRT nodes
```

**Perfect for:**

- Quick multilingual content with preset speakers (CustomVoice)
- Creative voice design from text descriptions with Qwen VoiceDesign
- High-quality voice cloning with reference audio (Base)
- Content requiring specific vocal characteristics defined by text

</details>

<details>
<summary><h3>OmniVoice + Visual Tag Builder</h3></summary>

**NEW in v5.x**: OmniVoice is now integrated into the unified suite with native duration-aware SRT generation and a generalized visual tag workflow.

* **🌍 OmniVoice integration**: official model support with broad upstream language coverage
* **🎯 Native duration targeting**: SRT workflows can send target durations directly into OmniVoice instead of relying only on post-generation time stretching
* **⏱️ Precise segment control**: this is the first engine in the suite where segment duration can be meaningfully guided at generation time, making precise TTS timing far more practical
* **📺 Better SRT timing behavior**: subtitle generation can land much closer to target timings before any fallback timing correction, so stretch-to-fit has less work to do and results can stay more natural
* **📐 Visual Tag Builder**: reusable preset-driven visual node for assembling tag or attribute strings, originally added for OmniVoice voice-design prompting and now generalized for broader tag-based text workflows
* **🔊 Native inline non-verbal tags**: OmniVoice non-verbal controls are exposed in suite-default `<>` form like `<laughter>`, then converted internally for generation → **[📖 OmniVoice Tags Guide](docs/OMNIVOICE_TAGS_GUIDE.md)**

**Practical note:**

Use the built-in OmniVoice preset in **📐 Visual Tag Builder** for the canonical voice-design workflow. If you need a different tag schema, the same node now supports reusable custom presets with saved column order.

</details>

<details>
<summary><h3>VoxCPM - V2, 1.5, and Legacy 0.5B</h3></summary>

One **⚙️ VoxCPM Engine** supports every official OpenBMB generation through the official runtime:

* **VoxCPM2 (default)**: 30 languages, 48kHz output, reference-only cloning, controllable cloning with a style description, exact-transcript “ultimate” cloning, and Voice Design
* **VoxCPM1.5**: English/Chinese, 44.1kHz output, lower VRAM and faster inference than V2; cloning requires the exact reference transcript
* **VoxCPM-0.5B (legacy)**: English/Chinese, 16kHz output, lowest memory requirement; retained for compatibility rather than recommended quality

The suite automatically maps the selected architecture to the correct official cloning mode. It supports TTS Text, TTS SRT, Character Voices, pause tags, per-segment seed/CFG/step overrides, and reusable VoxCPM2 voices through **🎨 Voice Designer**.

In VoxCPM2 Text and SRT, use `[Alice|instruction:barely whispering] Is anyone there? [Bob] Just me.` Alice's direction replaces **voice_instruction** for her segment. Bob uses the engine default. Use `[instruction:quietly amused]` for the narrator. Instructions can share a tag with `cfg`, `num_steps` and `seed`. Keep brackets and pipes out of the direction itself. Legacy models reject instructions.

**Reuse a designed speaker.** Set a second VoxCPM2 engine to **Voice Design** and connect it to **🎨 Voice Designer**. Supply a description and a reference script. Connect its **opt_narrator** output to Text or SRT on the original **Text to Speech** engine. See previews 03 and 04 in the [integration workflow](example_workflows/VoxCPM2%20Engine%20Integration.json).

#### VoxCPM2 guidance

**Experimental negative guidance** is a TTS Audio Suite extension, not an official OpenBMB feature. Set `negative_prompt` to qualities you want to discourage and try `negative_strength` at 0.25. The blend changes how speech is generated; it does not filter recorded noise. Some wording can improve expression at the expense of clarity or word accuracy.

Compare the same line with and without guidance in Text or SRT. Set **optimize** off, use CFG above 1 and at least two steps:

```text
[Alice|instruction:calm|negative:robotic, metallic voice|negative_strength:0.25|cfg:2|steps:10|seed:431] Did you find the tickets?
[Alice|instruction:calm|negative_strength:0|cfg:2|steps:10|seed:431] Did you find the tickets?
```

A blank negative prompt or strength 0 (default) disables negative guidance. Active guidance costs extra time and memory. When cloning, a positive instruction or active negative guidance uses the recording without its transcript. Clear both to use Ultimate Cloning with a matching transcript. VoxCPM1.5 and 0.5B do not support these controls.

#### VoxCPM2 LoRA training

VoxCPM2 also supports the official LoRA workflow. Use **📦 VoxCPM2 Dataset Prep** with audio/transcript pairs, optionally connect **🎛️ VoxCPM2 LoRA Config**, then run **🎓 Model Training**. Finished adapters are stored under `models/TTS/voxcpm/loras/` and appear in the engine's LoRA selector after refreshing node definitions. Start with 1–5 steps, batch size 1, and gradient accumulation enabled to measure VRAM before a real run. Exact checkpoint resume and adapter warm-start are supported.

The optional upstream denoiser and bundled ASR helpers from community nodes are not installed by this engine.

</details>

<details>
<summary><h3>MOSS-TTS - Local/Delay/TTSD Engine Family</h3></summary>

**NEW in v4.26**: OpenMOSS engine family integration with unified support for single-speaker TTS and native multi-speaker dialogue.

**Model Variants:**

* **1.7B**: `MOSS-TTS-Local-Transformer`
* **v1.5 8B**: `MOSS-TTS-v1.5` — 31 languages and more stable cloning
* **Voice Acting 8B (Community - LAION)**: optional third-party full v1.5 fine-tune for expressive delivery; selecting it downloads `laion/moss-tts-v1.5-8b-voice-acting`
* **v1 8B**: `MOSS-TTS`
* **Native 8B Dialogue**: `MOSS-TTSD-v1.0`
* **Voice Designer 1.7B**: `MOSS-VoiceGenerator` — select it in the MOSS engine for Voice Designer
* **Shared Codec**: `MOSS-Audio-Tokenizer`

Compatible community full checkpoints can also be placed in `models/TTS/moss_tts/<model-name>/`.
They are listed as `local:<model-name>` and classified from `config.json`; unsupported layouts fail explicitly.

**Supported Native Input Forms (TTSD):**

* `[Character]` tags
* `[1]` / `[S1]` numeric speaker tags
* Manual `Speaker 1: ...` format

All native forms are normalized internally to canonical `[S1]...[S5]` dialogue.

**Speaker Modes:**

* **Custom Character Switching**: Standard per-character generation, pause tags, segment parameters, and full unified controls.
* **Native Multi-Speaker Dialogue**: Single native TTSD dialogue request with S1-S5 mapping.

**Important Native Compatibility Rule:**

Native TTSD mode now **hard-fails** (explicit error popup) instead of silently switching models when these are detected:

* pause tags
* inline edit tags
* per-segment `[]` parameter changes
* more than 5 speakers

If you need those controls, switch to **Custom Character Switching** and use `MOSS-TTS-Local-Transformer`, `MOSS-TTS-v1.5`, or `MOSS-TTS`.

**Official Prompt Fields Exposed:**

`instruction`, `quality`, `sound_event`, `ambient_sound`, `language`, `duration_tokens`

Per-segment overrides are supported with `[]` parameter syntax for whole-segment conditioning.

**Documentation:**

* [📖 MOSS Prompt Fields Guide](docs/MOSS_TTS_PROMPT_FIELDS_GUIDE.md)
* [📖 MOSS LoRA Guide](docs/MOSS_LORA_GUIDE.md)
* [📖 MOSS Training Guide](docs/MOSS_TRAINING_GUIDE.md)
* [📖 Parameter Switching Guide](docs/PARAMETER_SWITCHING_GUIDE.md)

**Load-time quantization:** The engine's optional `quantization` selector offers `none` (default), `bnb_int8`, and `bnb_nf4`. INT8/NF4 quantize the language backbone when loading the original checkpoint and keep it quantized between runs. They require an NVIDIA CUDA GPU, BitsAndBytes, and Accelerate. Audio prediction heads remain at the selected floating dtype, and the shared audio tokenizer stays on CPU. Quantization reduces weight memory, but generation still needs additional VRAM and speed/quality can change. Clear VRAM releases quantized weights; the next generation reloads them. The selector is appended after existing widgets so older workflows retain their saved values and default to `none`.

**Training status:**

* **Initial MOSS LoRA training support is now integrated** through the unified `🎓 Model Training` flow.
* Current scope is **MOSS-TTS 8B (Delay) LoRA training** with local adapter export into `models/TTS/moss_tts/loras/`.
* The LAION Voice Acting 8B community checkpoint is accepted by the same training path because it uses the v1.5 Delay architecture, but full inference/training validation is pending community feedback.
* Dataset-building UX is still early and will need refinement, but the end-to-end workflow is functional.

</details>

<details>
<summary><h3>Modular ASR + Text to SRT Builder</h3></summary>

**NEW in v4.23**: ASR subtitle generation is now modular instead of being buried inside the transcriber.

The flow is now:

`✏️ ASR Transcribe` → optional `📝 ASR Punctuation / Truecase` → `📺 Text to SRT Builder`

This matters because the suite can now:

* **Separate transcription from subtitle construction** - The ASR node focuses on transcript + timing data, while the new builder owns subtitle formatting
* **Reuse timings with edited text** - Clean or post-process transcript text first, then rebuild SRT using the original timings
* **Use dedicated subtitle controls** - `🔧 SRT Advanced Options` now belongs to the builder stage instead of being mixed into ASR
* **Support Granite better** - Granite can stay raw for alignment, then go through punctuation/truecase before subtitle construction
* **Support diarized Granite workflows** - Granite `4.1 plus` can emit suite-native speaker tags like `[Speaker 1]` for downstream TTS/alias workflows, and if you need both diarization and word timings the node automatically falls back to the reused Qwen forced aligner
* **Support text-only SRT generation** - Leave `asr_timing_data` disconnected and the builder estimates subtitle timings from plain text using the same SRT options that later shape the final cues
* **Preserve project control tags** - Character, language, parameter, pause, and inline edit tags are preserved instead of being broken by subtitle heuristics
* **Keep tag-heavy SRT usable for TTS** - Control tags do not count toward readability metrics, pause tags still affect timing, and active speaker state is re-emitted on wrapped subtitle lines/cues so TTS does not fall back to narrator

**Current intended use:**

* `✏️ ASR Transcribe` for timed transcription with **Qwen3-ASR**, **Granite ASR**, or **GigaAM ASR** (PyTorch)
* `📝 ASR Punctuation / Truecase` mainly for low-punctuation ASR outputs like Granite
* `📺 Text to SRT Builder` to turn cleaned text + ASR timing data into final SRT

Granite note:

* `granite-speech-4.1-2b` keeps Japanese support
* `granite-speech-4.1-2b-plus` adds native diarization and native word timestamps, but drops Japanese
* When Granite diarization and word timestamps are requested together, the suite automatically uses the reused Qwen forced aligner so the output still carries speaker-attributed word timings

**Workflow example:**

Use [Unified ✏️ ASR Transcribe + SRT Builder](example_workflows/Unified%20✏️%20ASR%20Transcribe%20+%20SRT%20Builder.json) for **Granite ASR** and **Qwen3-ASR**, or the [GigaAM ASR integration example](example_workflows/GigaAM%20ASR%20Transcribe.json).

</details>

<details>
<summary><h3>Echo-TTS Voice Cloning</h3></summary>

**NEW in v4.22**: Echo-TTS DiT-based voice cloning with reference audio support.

* **⏱️ Best at ≤30s per generation** — Echo-TTS performs best at ~30 seconds or less per chunk
* **🧩 Long-form (best-effort)** — Longer text is handled via the unified chunking system
* **⚡ CUDA recommended** — CPU works but is very slow for real workloads
* **🔑 Force Speaker KV** — Controls speaker identity drift across chunks
* **🪪 License** — Echo-TTS weights are non-commercial (CC-BY-NC-SA)

**Usage:**

1. Add `⚙️ Echo-TTS Engine` node
2. Connect to `🎤 TTS Text` or `📺 TTS SRT`
3. First run auto-downloads the model (~7.1GB total) into `ComfyUI/models/TTS/echo-tts-base/`

📖 **See [Model folder layouts](docs/MODEL_LAYOUTS.md#echo-tts) for detailed setup paths**

</details>

<details>
<summary><h3>Text Normalization &amp; Phonemization</h3></summary>

Use **📝 Text Normalization & Phonemization** under **TTS Audio Suite → Text** to inspect spelling, convert accents or see how eSpeak would pronounce a word. This optional utility outputs a string and works without a speech engine. Existing workflows retain the settings saved under the former name, **Phoneme Text Normalizer**.

**Try it with a text preview.** Connect `normalized_text` to **Preview as Text**, enter `pão de queijo`, select **IPA Phonemization** and choose **Portuguese**. Run the workflow to see the International Phonetic Alphabet (IPA) transcription. This shows how eSpeak interprets the words. A speech model may pronounce them differently.

| Method | What to expect |
| --- | --- |
| **Pass-through** (default) | Returns the original text for comparison. |
| **Unicode Decomposition** | Separates supported accents from letters. For example, `ã` becomes `a` plus a combining tilde. They can look identical on screen. |
| **IPA Phonemization** | Uses eSpeak to transcribe pronunciation. Only this mode uses the language selector. Auto-detect guesses from accented letters and falls back to English. Choose the language explicitly for short phrases. |
| **Character Mapping** | Simplifies supported spellings, such as `pão` to `pao`. This can change pronunciation or meaning. |

**If IPA conversion fails**, the node stops with an error instead of returning decomposed spelling. Check that eSpeak NG and a supported phonemizer are available in your ComfyUI installation. If the error says there was no pronunciation, check the language and try a word or sentence. Errors are visible even with debug output off.

**For speech generation, start with ordinary text.** ChatterBox 23-language and F5-Polish (multi3) already prepare their own input. In our F5-PT-BR tests, splitting accents made pronunciation worse. Only send IPA to a model that explicitly accepts it.

</details>

<details>
<summary><h3>Multiline TTS Tag Editor and Per-Segment Parameter Switching</h3></summary>

**NEW in v4.12.0**: Fine-grained per-segment control over TTS generation parameters across all engines with an interactive tag editor!

Use **Character** to choose the voice and language for a segment or load a preset. Use **Parameters** to adjust that segment's settings. The **🏷️ Multiline TTS Tag Editor** includes:

- **Rich Text Editor**: Multiline editor with resizable font sizes (2-120px), multiple font families, and customizable UI scaling
- **Visual Tag Management**: Character/language/parameter dropdowns for quick selection, inline tag validation with syntax checking
- **Engine-Aware Inline Tags**: dedicated editor modes for Step Audio EditX, Higgs Audio v3, CosyVoice3, and OmniVoice
- **One-Click Tag Swapping**: click a character, language, audio reference, parameter, or supported native inline tag to open an engine-aware replacement palette; click again or press-drag-release to apply
- **Per-Segment Steering**: choose IndexTTS-2 or ZONOS3-Mini under Steering Engine on the Parameters tab to edit emotion vectors and other steering controls
- **Safe Long-Tag Layout**: long bracket and angle tags wrap inside the editor instead of overflowing the text area; quoted emotion text remains directly editable
- **Preset System**: Save and load up to 3 preset configurations for rapid tag reuse
- **Keyboard Shortcuts**: Alt+L/C/P for tag insertion, Alt+1/2/3 for preset loading
- **History & Undo/Redo**: Full edit history with Alt+Z for undo (Alt+Shift+Z for redo)
- **Tag Formatting**: Auto-format button for proper spacing and structure

This enables dynamic control over individual audio segments without modifying node defaults.

**🎯 Key Features:**

* **⚙️ Per-Segment Control** - Override parameters for individual text segments or SRT subtitle entries
* **🔀 Order-Independent Syntax** - Specify parameters in any order: `[Alice|seed:42|temp:0.5]` or `[seed:42|Alice|temp:0.5]`
* **📝 Alias Support** - Use shortcuts like `temp` (temperature), `cfg_weight` (cfg), `exag` (exaggeration)
* **🔤 Case-Insensitive** - `[SEED:42]`, `[Seed:42]`, `[seed:42]` all work identically
* **📺 SRT Support** - Apply parameters to individual SRT subtitle lines
* **🔙 Backward Compatible** - Works alongside character and language switching: `[de:Alice|seed:42|temp:0.7]`
* **🚨 Smart Filtering** - Unsupported parameters are silently ignored; engine-specific parameters work automatically

**💡 Real-World Examples:**

```
[Alice|seed:42] This is the first segment of Alice.
[Alice|seed:42] This is the second segment, sounding identical.

[Bob|temperature:0.3] Bob speaks carefully and precisely.
[Bob|temperature:0.8] Bob speaks more creatively and varied.

[Narrator|temp:0.4] Important introduction - precise delivery.
[Narrator|temp:0.7] Creative narrative section - more varied!
```

**🔧 Supported Parameters by Engine:**

- **ChatterBox & Official 23-Lang**: seed, temperature, cfg, exaggeration
- **F5-TTS**: seed, temperature, cfg, speed
- **Higgs Audio 2**: seed, temperature, cfg, top_p, top_k
- **VibeVoice**: seed, temperature, cfg, top_p, top_k, inference_steps
- **IndexTTS-2**: seed, temperature, cfg, top_p, top_k, emotion_alpha

**📖 Guides:** [Per-Segment Parameter Switching](docs/PARAMETER_SWITCHING_GUIDE.md) | [Multiline TTS Tag Editor](docs/MULTILINE_TTS_TAG_EDITOR_GUIDE.md) | [OmniVoice Tags Guide](docs/OMNIVOICE_TAGS_GUIDE.md)

Perfect for:

- Creating consistent character voices with fixed seeds across segments
- Varying emotional intensity within a single narration
- Fine-tuning generation quality per-segment without regenerating everything
- Dynamic control in SRT workflows with per-line customization

</details>

## 🚀 Quick Start

> [!TIP]
> You might want to create a clean portable installation just for TTS-Audio-Suite, instead of adding it to your regular ComfyUI setup. This can make the installation process smoother and may reduce initialization time.

### Option 1: ComfyUI Manager (Recommended) ✨

**One-click installation with intelligent dependency management:**

1. Use ComfyUI Manager to install **"TTS Audio Suite"**
2. **That's it!** ComfyUI Manager automatically runs our install.py script which handles:
   - ✅ **Python 3.13 compatibility** (MediaPipe Tasks / OpenSeeFace)
   - ✅ **Dependency conflicts** (NumPy, librosa, etc.)
   - ✅ **All bundled engines** (ChatterBox, F5-TTS, Higgs Audio)
   - ✅ **RVC voice conversion** dependencies
   - ✅ **Intelligent conflict resolution** with --no-deps handling

**Python 3.13 Support:**

- 🟢 **All TTS engines**: ChatterBox, F5-TTS, Higgs Audio ✅ Working
- 🟢 **RVC voice conversion**: ✅ Working  
- 🟢 **OpenSeeFace mouth movement**: ✅ Working (experimental)
- **MediaPipe mouth movement**: Current SDK supports Python 3.13+ through Face Landmarker Tasks. Older installations retain legacy FaceMesh support.

### Shared Runtime installation

**Most users can keep the defaults.** Manager prepares one Shared Runtime during installation or updates. Qwen3-TTS/ASR, Step Audio EditX, Higgs Audio 2, and forced alignment reuse it. Model weights download only when needed. Running a workflow or restarting ComfyUI does not install Python packages.

If an engine reports that Shared Runtime is missing or needs repair, enable **Install shared runtime automatically** under **Settings > TTS Audio Suite > Runtime installation**, then repair/reinstall TTS Audio Suite through Manager. Restart when Manager requests it.

<details>
<summary>Advanced: skip installation or remove an unused shared runtime</summary>

Turn off **Install shared runtime automatically** in the setting above to skip preparation during future installs and updates. Engines still set to Shared Runtime can use an existing environment; the setting does not switch engines to Main Environment.

Open **TTS Audio Suite > Runtime installation details** from ComfyUI's menu to see the configuration file, runtime folder, and installation status. To reclaim the runtime's space, turn off automatic installation, close ComfyUI, and manually delete the displayed **shared_legacy_t4** folder. Model weights and voice files are separate. Engines set to Shared Runtime need that environment restored before they can run again.

To skip the first installation, create this file before installing the suite:

**ComfyUI/user/__tts_audio_suite/runtime_settings.json**

```json
{"install_shared_runtime": false}
```

The UI and installer read the same file. With a custom ComfyUI user directory, use its **__tts_audio_suite** folder. After the suite has loaded, it remembers that location for Manager updates and reinstalls. Before the first installation with a custom user directory, set **TTS_AUDIO_SUITE_USER_DIRECTORY** to that directory in the installer's environment.

</details>

### Releasing TTS models

Use **🧹 Release TTS Models from RAM** under **TTS Audio Suite → Text to Speech** to free RAM and VRAM. It clears the unified TTS model cache and closes its Shared Runtime TTS workers. The next generation reloads its model. Audio.cpp servers have their own stop control.

Connect any output to `signal` to run cleanup after that step. The node passes the value through unchanged, for example **TTS Text → Release TTS Models from RAM → Save Audio**. An unconnected node runs independently, so use it alone for standalone cleanup. API clients can submit this body to `POST /prompt` and wait for the prompt to finish.

```json
{"prompt": {"1": {"class_type": "ReleaseTTSModelsNode", "inputs": {}}}}
```

### Optional audio.cpp setup

The engine node is included with the Suite. The optional server runtime is installed only after you opt in. Managed setup supports Windows (CPU and NVIDIA GPU) and **experimental Linux x86-64 (CPU Portable only)**.

1. Click **Setup** on the Audio.cpp engine node, or open **TTS Audio Suite > Audio.cpp setup** in ComfyUI.
2. Choose **Automatic** or **CPU**, or **NVIDIA GPU** on Windows. Click **Install with ComfyUI Manager** and confirm, or follow **Install without Manager**. Both use the latest official stable release with verified files for the selected build.
3. When prompted, restart **ComfyUI** and refresh your browser. The picker then reads the installed runtime's catalog.
4. Choose a family and package and run the workflow. Existing weights in the Suite's model folders or configured Audio.cpp model roots are reused. A supported package's missing weights download separately if **auto-download model** is enabled.

The Suite starts and stops its own prepared server as needed. Queuing a workflow can open the setup dialog if the server is missing, but cannot install or update the executable.

To update independently of the Suite version, click **Check for updates** in Setup. If Manager allows repair, use **Update with Manager**; otherwise choose **Update without Manager**, opt in, copy the command, stop ComfyUI, and run it. The command runs `install.py --audio-cpp-only` with ComfyUI's own Python and does not reinstall Suite dependencies. Restart ComfyUI and refresh the browser to load the new catalog. There is no need to relax Manager security settings.

Updates verify the official archive hashes before replacing the managed program. They keep no spare program copy, never replace an external executable, and do not download or move models. Allow space for the temporary archives plus one unpacked runtime. If unpacking fails after the old program was removed, retry to reuse the verified archives.

**Linux setup is experimental and hasn't been tested on Linux yet.** If you run into an error, [open an issue](https://github.com/diodiogod/TTS-Audio-Suite/issues). For Linux GPU use, connect your own Audio.cpp binary or server using the options below.

The engine panel shows **On disk** in local modes when the selected package and its known dependencies are present in your configured model folders, even if the server is stopped. This checks the exact package selected by `package_id` (the recommended package when set to `auto`) without loading or downloading it.

<details>
<summary>Already have Audio.cpp? Reuse your program, models, or running server</summary>

Open **Setup → Advanced options** to find the machine-local settings file. If it doesn't exist, create a JSON file at that path. Add the relevant keys there, not in the node's legacy path or URL fields. You don't have to click **Install with ComfyUI Manager**.

- **`existing_binary` — let the Suite run the program you already installed.** Set `executable_path` to your `audiocpp_server` (or `audiocpp_server.exe`) and add your existing model library to `model_roots`, for example `"model_roots": ["D:/Audio.cpp/models"]`. Choose `existing_binary` on the node. The Suite checks those folders before `ComfyUI/models/TTS` and uses matching packages in place. **On disk** and downloads for missing models still work; new downloads go into the Suite's model folder by default.
- **`external_server` — connect to a server you start yourself.** Set `external_server_url` (for example `"http://127.0.0.1:8000"`) and choose `external_server` on the node. Leave `model_id` blank if the server exposes one model, or enter the ID if it exposes more than one. The server handles its model files; the Suite doesn't download them or show **On disk** in this mode.

</details>

For local **VibeVoice**, choose **Native Multi-Speaker** in the Audio.cpp engine to generate a tagged `[Alice]` / `[Bob]` dialogue in one TTS Text request, or one request per compatible TTS SRT cue. Connect the first voice to **opt_narrator**, then the other voices to **Speaker 2–4**, or use saved character voices for the tags. SRT keeps speaker assignments consistent across cues and uses **Custom Character Switching** for cues with features such as pause tags or per-turn settings. Custom remains the default.

The same mode is experimental for **Fish S2 Pro**, **Fish Drama 3**, and **MOSS-TTSD**. Both Fish families need audio and its matching transcript for each speaker. Fish S2 Pro exposes more inputs as you connect them: the Suite does not set a fixed speaker count, but the references and dialogue still have to fit the model's context. Fish Drama 3 has 16 speaker tags, and MOSS-TTSD supports five speakers. MOSS-TTSD can generate voices for speakers without a reference; any cloned voice needs both audio and its transcript.

**Native bracket cues:** In Audio.cpp TTS Text or SRT, put a backslash before a model's bracket tag so the Suite doesn't treat it as a character or pause. For example, `[Alice] You got me. \[laughs]` selects Alice and sends `[laughs]` to the model. Use only cues supported by the selected model; the Suite does not translate them. Ordinary `[Character]` and `[pause:500ms]` tags still follow the Suite's rules.

To skip preparation during future Manager updates and repairs, uncheck **Keep this runtime prepared**. Existing files are kept.

### Option 2: Manual Installation

**Same intelligent installer, manual setup:**

1. **Clone the repository**
   
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/diodiogod/TTS-Audio-Suite.git
   cd TTS-Audio-Suite
   ```

2. **Run the intelligent installer:**
   
   **ComfyUI Portable:**
   
   ```bash
   # Windows:
   ..\..\..\python_embeded\python.exe install.py
   
   # Linux/Mac:
   ../../../python_embeded/python.exe install.py
   ```
   
   **ComfyUI with venv/conda:**
   
   ```bash
   # First activate your ComfyUI environment, then:
   python install.py
   ```
   
   The installer automatically handles all dependency conflicts and Python version compatibility.

3. **Run your first workflow**
   
   - Models auto-download on first use for all engines.
   - If you need offline/manual setup, use:
     - [Model Download Sources](docs/MODEL_DOWNLOAD_SOURCES.md)
     - [Model Folder Layouts](docs/MODEL_LAYOUTS.md)

4. **Try a Workflow**
   
   - Download: [ChatterBox Integration Workflow](example_workflows/Chatterbox%20integration.json)
   - Drag into ComfyUI and start generating!

5. **Restart ComfyUI** and look for 🎤 TTS Audio Suite nodes

> **🧪 Python 3.13 Users**: Installation is fully supported! New nodes default to MediaPipe when its face tracking API is available, otherwise OpenSeeFace. Existing workflow selections are preserved.

> **Need offline/manual setup?** Use [docs/MODEL_DOWNLOAD_SOURCES.md](docs/MODEL_DOWNLOAD_SOURCES.md) and [docs/MODEL_LAYOUTS.md](docs/MODEL_LAYOUTS.md)

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## Installation

<details>
<summary>📋 Detailed Installation Guide (Click to expand if you're having dependency issues)</summary>

This section provides a detailed guide for installing TTS Audio Suite, covering different ComfyUI installation methods.

### Prerequisites

* ComfyUI installation (Portable, Direct with venv, or through Manager)

* Python 3.12 or higher

* **Optional system libraries** (Linux only):
  
  ```bash
  # Ubuntu/Debian - Optional audio features
  sudo apt-get install portaudio19-dev libsamplerate0-dev
  
  # Fedora/RHEL
  sudo dnf install portaudio-devel libsamplerate-devel
  ```
  
  > **📋 Optional:** `libsamplerate0-dev` provides additional audio-resampling support. `portaudio19-dev` enables voice recording. Missing either package no longer blocks installation of the TTS engines.

* **Optional macOS dependencies**:
  
  ```bash
  brew install portaudio
  ```

* **Windows**: No additional system dependencies needed (libraries come pre-compiled)

### Installation Methods

#### 1. Portable Installation

For portable installations, follow these steps:

1. Clone the repository into the `ComfyUI/custom_nodes` folder:
   
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/diodiogod/TTS-Audio-Suite.git
   ```

2. Navigate to the cloned directory:
   
   ```bash
   cd TTS-Audio-Suite
   ```

3. Run the install script to automatically handle all dependencies. **Important:** Use the `python.exe` executable located in your ComfyUI portable installation.
   
   ```bash
   ../../../python_embeded/python.exe install.py
   ```
   
   The script will automatically install all required Python packages and detect any missing system dependencies.

#### 2. Direct Installation with venv

If you have a direct installation with a virtual environment (venv), follow these steps:

1. Clone the repository into the `ComfyUI/custom_nodes` folder:
   
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/diodiogod/TTS-Audio-Suite.git
   ```

2. Activate your ComfyUI virtual environment.  This is crucial to ensure dependencies are installed in the correct environment. The method to activate the venv may vary depending on your setup.  Here's a common example:
   
   ```bash
   cd ComfyUI
   . ./venv/bin/activate
   ```
   
   or on Windows:
   
   ```bash
   ComfyUI\venv\Scripts\activate
   ```

3. Navigate to the cloned directory:
   
   ```bash
   cd custom_nodes/TTS-Audio-Suite
   ```

4. Run the install script to automatically handle all dependencies:
   
   ```bash
   python install.py
   ```
   
   The script will automatically install all required Python packages and detect any missing system dependencies.

#### 3. Installation through the ComfyUI Manager

1. Install the ComfyUI Manager if you haven't already.

2. Use the Manager to install the "TTS Audio Suite" node.

3. The manager might handle dependencies automatically, but it's still recommended to verify the installation.  Navigate to the node's directory:
   
   ```bash
   cd ComfyUI/custom_nodes/TTS-Audio-Suite
   ```

4. Activate your ComfyUI virtual environment (see instructions in "Direct Installation with venv").

5. If you encounter issues, run the install script to manually install dependencies:
   
   ```bash
   python install.py
   ```

### Troubleshooting Dependency Issues

#### Optional System Dependencies (Linux)

**Our install script automatically detects missing optional system libraries** and will display feature warnings like:

```
[!] Optional system dependencies are missing
============================================================
OPTIONAL LINUX SYSTEM DEPENDENCIES
============================================================
• libsamplerate0-dev (optional additional audio-resampling support)
• portaudio19-dev (optional voice recording)

Please install with:
# Ubuntu/Debian:
sudo apt-get install libsamplerate0-dev portaudio19-dev

# Fedora/RHEL:
sudo dnf install libsamplerate-devel portaudio-devel
============================================================
Core TTS installation will continue; only the listed features may be unavailable.
```

#### Python Environment Issues

A common problem is installing dependencies in the wrong Python environment. Always ensure you are installing dependencies within your ComfyUI's Python environment.

Where an engine offers **⚠️ Runtime Isolation**, there are two choices:

- **Main Environment** uses ComfyUI's installed Python packages.
- **⚠️ Shared Runtime** uses one support environment shared by compatible engines, helping avoid dependency conflicts. Keep the engine's default unless you need to change it.

Older workflows that selected Dedicated Runtime now use Shared Runtime. Their other settings stay in place. Existing dedicated folders are kept; after closing ComfyUI, you can delete an unused dedicated folder to reclaim its space. Keep the **shared_legacy_t4** folder if you use Shared Runtime.

* **Verify your Python environment:** After activating your venv or navigating to your portable ComfyUI installation, check the Python executable being used:
  
  ```bash
  which python
  ```
  
  This should point to the Python executable within your ComfyUI installation (e.g., `ComfyUI/python_embeded/python.exe` or `ComfyUI/venv/bin/python`).

* **If `s3tokenizer` fails to install:** This dependency can be problematic. Try upgrading your pip and setuptools:
  
  ```bash
  python -m pip install --upgrade pip setuptools wheel
  ```
  
  Then, try installing the requirements again.

* **If you cloned the node manually (without the Manager):** Make sure you install the requirements.txt file.

### Updating the Node

To update the node to the latest version:

1. Navigate to the node's directory:
   
   ```bash
   cd ComfyUI/custom_nodes/TTS-Audio-Suite
   ```

2. Pull the latest changes from the repository:
   
   ```bash
   git pull
   ```

3. Reinstall the dependencies (in case they have been updated):
   
   ```bash
   python install.py
   ```

</details>

### 1. Clone Repository

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/diodiogod/TTS-Audio-Suite.git
```

### 2. Install Dependencies

Some dependencies, particularly `s3tokenizer`, can occasionally cause installation issues on certain Python setups (e.g., Python 3.10, sometimes used by tools like Stability Matrix).

To minimize potential problems, it's highly recommended to first ensure your core packaging tools are up-to-date in your ComfyUI's virtual environment:

```bash
python -m pip install --upgrade pip setuptools wheel
```

After running the command above, install the node's specific requirements:

```bash
python install.py
```

### 3. FFmpeg Audio Processing

Suite setup uses system FFmpeg when available and installs the `imageio-ffmpeg` bundle when needed. SRT stretching uses FFmpeg when available and falls back to the built-in phase vocoder otherwise.

### 4. Models — All Auto-Download

**No manual downloads needed.** All engines download required models automatically on first use.

For offline/manual setup:

- **All model source links (single source of truth):** [docs/MODEL_DOWNLOAD_SOURCES.md](docs/MODEL_DOWNLOAD_SOURCES.md)
- **All folder trees and placement notes:** [docs/MODEL_LAYOUTS.md](docs/MODEL_LAYOUTS.md)

<!-- README_MODEL_DOWNLOAD_TABLE_START -->

| Engine | Primary model path | Auto-download | Notes |
|---|---|---|---|
| ChatterBox | `ComfyUI/models/TTS/chatterbox/` | ✅ | Legacy `ComfyUI/models/chatterbox/` still works |
| ChatterBox 23-Lang | `ComfyUI/models/TTS/chatterbox_official_23lang/` | ✅ | v1/v2/v3 coexist in same folder |
| F5-TTS | `ComfyUI/models/TTS/F5-TTS/` | ✅ | Optional Vocos and voice refs |
| Higgs Audio 2 | `ComfyUI/models/TTS/HiggsAudio/` | ✅ | Generation + tokenizer |
| Higgs Audio v3 | `ComfyUI/models/TTS/higgs_audio_v3/` | ✅ | Official 4B multilingual TTS model |
| VibeVoice | `ComfyUI/models/TTS/VibeVoice/` | ✅ | 1.5B and 7B variants |
| RVC | `ComfyUI/models/TTS/RVC/` | ✅* | Base models auto; character `.pth` can be user-provided |
| IndexTTS-2 | `ComfyUI/models/TTS/IndexTTS/` | ✅ | Emotion components included |
| Step Audio EditX | `ComfyUI/models/TTS/step_audio_editx/` | ✅ | Lazy dated checkpoints + tokenizer stack; unversioned installs retained |
| CosyVoice3 | `ComfyUI/models/TTS/CosyVoice/` | ✅ | Variant-specific lazy downloads |
| Qwen3-TTS / ASR | `ComfyUI/models/TTS/qwen3_tts/` | ✅ | Per-variant download + shared tokenizer |
| MOSS-TTS | `ComfyUI/models/TTS/moss_tts/` | ✅ | Local/Delay/VoiceGenerator/SoundEffect v1/TTSD models plus shared MOSS-Audio-Tokenizer codec |
| MOSS-SoundEffect v2 | `ComfyUI/models/TTS/moss_soundeffect_v2/` | ✅ | Official v2 diffusion pipeline; configured ComfyUI environment |
| Granite ASR | `ComfyUI/models/TTS/granite_asr/` | ✅ | Granite ASR models; plus adds native diarization/timestamps, optional Qwen forced aligner reused lazily for timestamps/SRT fallback |
| GigaAM ASR | `ComfyUI/models/TTS/gigaam_asr/` | ✅ | Downloads the selected ONNX or PyTorch weights on first use. |
| Echo-TTS | `ComfyUI/models/TTS/echo-tts-base/` | ✅ | ~7.1GB total (base + dac); CC-BY-NC-SA |
| Dots TTS | `ComfyUI/models/TTS/dots_tts/` | ✅ | Official base / soar / mf checkpoints with tokenizer, vocoder, speaker encoder |
| Audio8 TTS | `ComfyUI/models/TTS/audio8_tts/Audio8-TTS-Preview-0.6b/` | ✅ | ~2.39 GiB official 0.6B Preview checkpoint; shared Transformers 4.57.3 runtime recommended |
| TADA | `ComfyUI/models/TTS/tada/` | ✅ | Selected 1B or 3B-ML model plus language-specific codec assets and an exact hash-verified ungated Llama tokenizer redistribution |
| DramaBox | `ComfyUI/models/TTS/dramabox/DramaBox/` | ✅ | ~16.4GB download; fast mode roughly 24GB VRAM; experimental FP8, staged, and sequential options can reduce VRAM, but no minimum GPU size is guaranteed; conditional LTX-2 Community License |
| Fish Audio S2 Pro | `ComfyUI/models/TTS/fish_audio_s2_pro/` | ✅ | Official BF16 or optional community FP8 checkpoint; the official checkpoint can be quantized on load with BNB INT8/NF4; main T5 environment with process teardown for Clear VRAM; Fish Audio Research License |
| OmniVoice | `ComfyUI/models/TTS/omnivoice/` | ✅ | Official OmniVoice model. Voice cloning in this suite requires explicit reference text. |
| VoxCPM | `ComfyUI/models/TTS/voxcpm/` | ✅ | VoxCPM2 (recommended), VoxCPM1.5 (lower VRAM/faster), and VoxCPM-0.5B (legacy) |
| ZONOS3-Mini | `ComfyUI/models/TTS/zonos3_mini/` | ✅ | Native Zyphra/ZONOS3-Mini files, ~10.3GB; the full_mr decoder (+4GB) and the reference-mode encoder (+0.8GB) download on first use. No reference transcript needed. |

*Generated from [tts_audio_suite_engines.yaml](docs/Dev%20reports/tts_audio_suite_engines.yaml).*

<!-- README_MODEL_DOWNLOAD_TABLE_END -->

### 5. Restart ComfyUI

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## 💖 Support This Project

If TTS Audio Suite has been helpful for your projects, consider supporting its development:

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/diogogo)

Your support helps maintain and improve this project for the entire community!

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## 📁 Example Workflows

**Ready-to-use ComfyUI workflows** - Download and drag into ComfyUI:

### ⚙️ Audio.cpp Integration

| Workflow | Description | Features | Status | Files |
| --- | --- | --- | --- | --- |
| **⚙️ Audio.cpp Integration** | Try local models with the Audio.cpp Multi-TTS Engine. Uses small model packages and includes first-time setup instructions. | • TTS Text and SRT-to-speech<br>• Voice conversion<br>• ASR transcription and timed subtitles | ✅ **New in v6.0** | [📁 JSON](example_workflows/Audio.cpp%20Integration.json) |

### 🆕 Unified Workflows (v4.5+)

| Workflow                                    | Description                                      | Features                                                                                                                               | Status                 | Files                                                                                                                                  |
| ------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **Unified 📺 TTS SRT**                      | Universal SRT processing with all TTS engines    | • ChatterBox/F5-TTS/Higgs Audio 2<br>• Multiple timing modes<br>• Multi-character switching<br>• Overlap SRT support                   | ✅ **New in v4.5**      | [📁 JSON](example_workflows/Unified%20📺%20TTS%20SRT.json)                                                                             |
| **Unified 🔄 Voice Changer**                | Modern voice conversion with multiple engines    | • RVC + ChatterBox VC<br>• Iterative refinement<br>• Real-time conversion                                                              | ✅ **Updated for v4.3** | [📁 JSON](example_workflows/Unified%20🔄%20Voice%20Changer%20-%20RVC%20X%20ChatterBox.json)                                            |
| **Unified ✏️ ASR Transcribe + SRT Builder** | Modular ASR + subtitle workflow                  | • Granite ASR + Qwen3 ASR examples<br>• Separate transcription and SRT building<br>• Works with the new Text to SRT Builder flow       | ✅ **New in v4.23**     | [📁 JSON](example_workflows/Unified%20✏️%20ASR%20Transcribe%20+%20SRT%20Builder.json)                                                  |
| **Unified 🌩️ Sound Effects**               | Text-to-sound generation with compatible engines | • MOSS-SoundEffect v1 and v2<br>• Per-segment parameters and pauses<br>• Long-duration chunking and audio cache                        | ✅ **New**              | [📁 JSON](example_workflows/Unified%20🌩️%20Sound%20Effects.json)                                                                      |
| **Unified 🎨 Voice Designer**               | Reference-free character voice creation          | • Qwen3-TTS, MOSS-TTS, OmniVoice, and VoxCPM2<br>• Free-form descriptions or Visual Tag Builder<br>• Preview and save reusable character voices | ✅ **New**              | [📁 JSON](example_workflows/Unified%20🎨%20Voice%20Designer.json) · [🖼️ Cover](example_workflows/Unified%20🎨%20Voice%20Designer.jpg) |

### Specific Workflows

| Workflow                               | Description                                                                                                   | Status               | Files                                                                                                               |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **🤐 Voice Cleaning**                  | Audio restoration & cleanup with dual tool pipeline                                                           | ✅ **New in v4.13**   | [📁 JSON](example_workflows/Voice%20Cleaning%20-%20🤐%20Noise%20or%20Vocal%20Removal%20+%20🤐%20Voice%20Fixer.json) |
| **DramaBox LoRA 🎓 Model Training**    | DramaBox IC-LoRA training workflow from staged speech clips                                                   | ✅ **New**            | [📁 JSON](example_workflows/DramaBox%20LoRA%20🎓%20Model%20Training.json)                                           |
| **VoxCPM2 LoRA 🎓 Model Training** | Train on a clip and transcript or JSONL, then compare the exported adapter | ✅ | [📁 JSON](example_workflows/VoxCPM2%20LoRA%20🎓%20Model%20Training.json) |
| **⚙️ VoxCPM2 Engine Integration** | Text, SRT, Voice Designer and reuse with [segment instructions](docs/PARAMETER_SWITCHING_GUIDE.md#shared-parameters) | ✅ | [📁 JSON](example_workflows/VoxCPM2%20Engine%20Integration.json) |
| **MOSS LoRA 🎓 Model Training**        | Initial MOSS LoRA training workflow from clipped speech dataset                                               | ✅ **New in v4.27**   | [📁 JSON](example_workflows/MOSS%20LoRA%20🎓%20Model%20Training.json)                                               |
| **RVC 🎓 Model Training**              | RVC voice model training workflow                                                                             | ✅ **New in v4.25**   | [📁 JSON](example_workflows/RVC%20🎓%20Model%20Training.json)                                                       |
| **🎨 Step Audio EditX - Audio Editor** | Step Audio EditX audio editing with inline edit tags                                                          | ✅ **New in v4.14**   | [📁 JSON](example_workflows/🎨%20Step%20Audio%20EditX%20-%20Audio%20Editor%20+%20Inline%20Edit%20Tags.json)         |
| **⚙️ Step Audio EditX Integration**    | Step Audio EditX TTS engine with zero-shot voice cloning                                                      | ✅ **New in v4.14**   | [📁 JSON](example_workflows/Step%20Audio%20EditX%20Integration.json)                                                |
| **⚙️ Higgs Audio v3 Integration**      | Higgs Audio v3 TTS with zero-shot voice cloning and native inline tags                                        | ✅ **New in v4.27**   | [📁 JSON](example_workflows/Higgs%20Audio%20v3%20Integration.json)                                                  |
| **⚙️ OmniVoice Engine Integration**    | OmniVoice multilingual TTS with cloning, voice design, and native duration control                            | ✅ **New in v4.28**   | [📁 JSON](example_workflows/OmniVoice%20Engine%20Integration.json)                                                  |
| **⚙️ Fish Audio S2 Pro Integration**   | Fish S2 Pro multilingual cloning with native multi-speaker dialogue, inline control, and long-form generation | ✅ **New in v5.3**    | [📁 JSON](example_workflows/Fish%20Audio%20S2%20integration.json)                                                   |
| **⚙️ DramaBox Integration**            | DramaBox expressive scene prompting with native SRT duration targeting                                        | ✅ **New in v5.6**    | [📁 JSON](example_workflows/DramaBox%20integration.json)                                                            |
| **⚙️ Audio8 TTS Engine Integration** | Pigeon dialogue in Text and SRT with exact-transcript voices, pauses and sampling controls | ✅ | [📁 JSON](example_workflows/Audio8%20TTS%20Engine%20Integration.json) |
| **⚙️ TADA Engine Integration** | Text and SRT with character voices, parameter switching and pauses | ✅ **New in v6.1** | [📁 JSON](example_workflows/TADA%20Engine%20Integration.json) · [Guide](docs/TADA_ENGINE_GUIDE.md) |
| **🌈 IndexTTS-2 Integration**          | IndexTTS-2 engine with advanced emotion control                                                               | ✅ **New in v4.9**    | [📁 JSON](example_workflows/🌈%20IndexTTS-2%20integration.json)                                                     |
| **Qwen3 integration + ASR**            | Qwen3-TTS voice generation with ASR transcription                                                             | ✅ **New in v4.21**   | [📁 JSON](example_workflows/Qwen3%20integration%20+%20ASR.json)                                                     |
| **⚙️ GigaAM ASR Integration**          | Local transcription and timed subtitles with Text to SRT Builder                                              | ✅ **New in v5.12.0** | [📁 JSON](example_workflows/GigaAM%20ASR%20Transcribe.json)                                                         |
| **VibeVoice Integration**              | VibeVoice long-form TTS with multi-speaker support                                                            | ✅ **Compatible**     | [📁 JSON](example_workflows/VibeVoice%20integration.json)                                                           |
| **ChatterBox Integration**             | General ChatterBox TTS and Voice Conversion                                                                   | ✅ **Compatible**     | [📁 JSON](example_workflows/Chatterbox%20integration.json)                                                          |
| **F5-TTS Speech Editor**               | Interactive waveform analysis for F5-TTS editing                                                              | ✅ **Updated for v4** | [📁 JSON](example_workflows/👄%20F5-TTS%20Speech%20Editor%20Workflow.json)                                          |

> **💡 Recommended:** Use the new **Unified 📺 TTS SRT** workflow which showcases the unified TTS flow in one comprehensive workflow. It demonstrates SRT processing, timing modes, multi-character switching, and modern engine integration across the suite.
> 
> **📥 Usage:** Download the `.json` files and drag them directly into your ComfyUI interface. The workflows will automatically load with proper node connections.

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## License

The **TTS Audio Suite project code** is licensed under **MIT**.

- Project license: [LICENSE](LICENSE)
- Engine/model licenses are **not unified**
- Each engine keeps its own license and usage terms
- Check the generated engine/model docs before using any specific model:
  - [Engine Comparison](docs/ENGINE_COMPARISON.md)
  - [Model Download Sources](docs/MODEL_DOWNLOAD_SOURCES.md)
  - [Model Folder Layouts](docs/MODEL_LAYOUTS.md)

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## Credits

- **ResembleAI** for ChatterboxTTS
- **ComfyUI** team for the amazing framework
- **sounddevice** library for audio recording functionality
- **[ShmuelRonen](https://github.com/ShmuelRonen/ComfyUI_ChatterBox_Voice)** for the Original ChatteBox Voice TTS node
- **[Diogod](https://github.com/diodiogod/TTS-Audio-Suite)** for the TTS Audio Suite universal multi-engine implementation

<div align="right"><a href="#-table-of-contents">Back to top</a></div>

## 🔗 Links

- [Project License](LICENSE)
- [Documentation Hub](docs)
- [Engine Comparison](docs/ENGINE_COMPARISON.md)
- [Language Support](docs/LANGUAGE_SUPPORT.md)
- [Feature Comparison](docs/FEATURE_COMPARISON.md)
- [Model Download Sources](docs/MODEL_DOWNLOAD_SOURCES.md)
- [Model Folder Layouts](docs/MODEL_LAYOUTS.md)

---

<!-- MARKDOWN LINKS & IMAGES -->

<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/diodiogod/TTS-Audio-Suite.svg?style=for-the-badge
[contributors-url]: https://github.com/diodiogod/TTS-Audio-Suite/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/diodiogod/TTS-Audio-Suite.svg?style=for-the-badge
[forks-url]: https://github.com/diodiogod/TTS-Audio-Suite/network/members
[stars-shield]: https://img.shields.io/github/stars/diodiogod/TTS-Audio-Suite.svg?style=for-the-badge
[stars-url]: https://github.com/diodiogod/TTS-Audio-Suite/stargazers
[issues-shield]: https://img.shields.io/github/issues/diodiogod/TTS-Audio-Suite.svg?style=for-the-badge
[issues-url]: https://github.com/diodiogod/TTS-Audio-Suite/issues
[license-shield]: https://img.shields.io/github/license/diodiogod/TTS-Audio-Suite.svg?style=for-the-badge
[license-url]: https://github.com/diodiogod/TTS-Audio-Suite/blob/master/LICENSE.txt

[version-shield]: https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fdiodiogod%2FTTS-Audio-Suite%2Fmain%2Fpyproject.toml&query=%24.project.version&label=Version&color=red&style=for-the-badge
[version-url]: pyproject.toml

### MediaPipe mouth analysis

`install.py` installs MediaPipe Tasks when MediaPipe is missing and preserves existing legacy installations. Its controlled dependency installation keeps the installed NumPy and OpenCV provider; it does not install a second OpenCV-contrib distribution over an existing `cv2`. Consequently, `pip check` may report MediaPipe's declared OpenCV-contrib dependency as missing even though face tracking uses the installed standard OpenCV API.

The Tasks backend downloads Google's `face_landmarker.task` on first use into `ComfyUI/models/TTS/mediapipe/`, respecting extra model paths. Each video starts a new tracking session. Select **MediaPipe** in Mouth Movement Analyzer; preview, sensitivity and viseme options are unchanged. OpenSeeFace remains available.

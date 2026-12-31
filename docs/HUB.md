# TTS Audio Suite guides

[README](../README.md) · [Install](../README.md#-quick-start) · [Example workflows](../README.md#-example-workflows) · [Compare engines](ENGINE_COMPARISON.md) · [Troubleshooting](../README.md#installation)

## Follow a walkthrough

| [![The active line changes as each character speaks](media/character-switching/dialogue.gif)](CHARACTER_SWITCHING_GUIDE.md) | [![Animated subtitles with a word highlight](media/video-subtitles/anime-opening.gif)](VIDEO_SUBTITLES.md) |
| :--- | :--- |
| **[Give each speaker a voice](CHARACTER_SWITCHING_GUIDE.md)** | **[Put captions on a video](VIDEO_SUBTITLES.md)** |
| [Hear the narrator](media/character-switching/narrator.mp3?raw=true) and [compare the cast](media/character-switching/dialogue.mp3?raw=true). Learn how to trim a reference, save a voice and switch languages. | Run a four-second clip without a model. Compare the [motion presets](VIDEO_SUBTITLES.md#motion-presets), try [3D lettering](VIDEO_SUBTITLES.md#3d-lettering) and [choose an export format](VIDEO_SUBTITLES.md#choose-an-output). |
| [Watch on YouTube · 4:28](https://youtu.be/igeA0RDZzRA) · [OmniVoice JSON](../example_workflows/OmniVoice%20Engine%20Integration.json) | [Watch on YouTube · 2 min](https://youtu.be/d-Ij6r7PW6A) · [Subtitle JSON](../example_workflows/Subtitle%20Effects.json) |

## Choose a workflow

Download the JSON file and drag it onto the ComfyUI canvas.

| I have… | I want… | Start with |
| --- | --- | --- |
| A script | Spoken dialogue | [TTS Text with OmniVoice](../example_workflows/OmniVoice%20Engine%20Integration.json) |
| A recording | A transcript and timed subtitles | [ASR Transcribe + SRT Builder](../example_workflows/Unified%20✏️%20ASR%20Transcribe%20+%20SRT%20Builder.json) |
| An SRT file | Speech timed to each cue | [TTS SRT](../example_workflows/Unified%20📺%20TTS%20SRT.json) |
| A video and subtitles | Visible captions or a selectable track | [Video Preview and Subtitles](../example_workflows/Subtitle%20Effects.json) |
| A description of a speaker | A reusable character voice | [Voice Designer](../example_workflows/Unified%20🎨%20Voice%20Designer.json) |
| A performance | The same delivery in a different voice | [Voice Changer](../example_workflows/Unified%20🔄%20Voice%20Changer%20-%20RVC%20X%20ChatterBox.json) |

## Edit speech and audio

- **Direct a performance** · [Multiline tag editor](MULTILINE_TTS_TAG_EDITOR_GUIDE.md) · [Settings for individual lines](PARAMETER_SWITCHING_GUIDE.md) · [Split long scripts](TEXT_CHUNKING_GUIDE.md)
- **Prepare a recording** · [Wave analyzer](🌊_Audio_Wave_Analyzer-Complete_User_Guide.md) · [Vocal and noise removal](VOCAL_REMOVAL_GUIDE.md) · [F5-TTS references](F5_TTS_REFERENCE_GUIDE.md)
- **Add or edit sounds** · [Generate sound effects](SOUND_EFFECTS_GUIDE.md) · [Inline edits](INLINE_EDIT_TAGS_USER_GUIDE.md) · [Step Audio EditX checkpoints](STEP_AUDIO_EDITX_CHECKPOINTS.md)

## Find an engine or model

[Compare engines](ENGINE_COMPARISON.md) · [Languages](LANGUAGE_SUPPORT.md) · [Cloning and transcript requirements](FEATURE_COMPARISON.md) · [Audio.cpp catalog](AUDIO_CPP_MODELS.md)

| Topic | Guides |
| --- | --- |
| Voice tags and expression | [ChatterBox](CHATTERBOX_V2_SPECIAL_TOKENS.md) · [CosyVoice3](COSYVOICE3_TAGS_GUIDE.md) · [Fish Audio S2](FISH_AUDIO_S2_TAGS.md) · [Higgs Audio v3](HIGGS_AUDIO_V3_INLINE_TAGS.md) · [IndexTTS-2](IndexTTS2_Emotion_Control_Guide.md) · [OmniVoice](OMNIVOICE_TAGS_GUIDE.md) |
| Prompting and inference | [DramaBox](DRAMABOX_PROMPTING_GUIDE.md) · [MOSS-TTS](MOSS_TTS_PROMPT_FIELDS_GUIDE.md) · [Qwen3-TTS](qwen3_tts_optimizations.md) · [TADA](TADA_ENGINE_GUIDE.md) |
| Training | [Example workflows](../README.md#training) · [DramaBox LoRA](DRAMABOX_LORA_GUIDE.md) · [MOSS LoRA](MOSS_LORA_GUIDE.md) · [MOSS training](MOSS_TRAINING_GUIDE.md) |
| Offline installation | [Download models](MODEL_DOWNLOAD_SOURCES.md) · [Place model files](MODEL_LAYOUTS.md) · [Helper models](AUX_MODEL_SOURCES.md) · [Helper folders](AUX_MODEL_LAYOUTS.md) |

[Shared Runtime](../README.md#shared-runtime-installation) · [Free GPU memory](../README.md#releasing-tts-models) · [Add an engine](New%20Engines%20Guides/README.md) · [Changelog](../CHANGELOG.md)

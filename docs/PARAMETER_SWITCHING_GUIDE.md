# ⚙️ Per-Segment Parameter Switching Guide

## Overview

The TTS Audio Suite supports **per-segment parameter control** through bracket tags like `[Alice|seed:42|temp:0.5]`. This allows you to override TTS generation parameters (seed, temperature, cfg, speed, etc.) on a per-segment basis, providing fine-grained control over individual audio segments without modifying node-level defaults.

Use [shared parameters](#shared-parameters) to check compatibility and [engine-specific parameters](#engine-specific-parameters) for additional controls. To make a change explicit, include the desired values in each speaker tag.

---

## ✨ Key Features

- **⚙️ Per-Segment Control** - Override parameters for individual text segments or SRT subtitle entries
- **🔀 Order-Independent** - Specify parameters in any order: `[Alice|seed:42|temp:0.5]` or `[seed:42|Alice|temp:0.5]`
- **📝 Alias Support** - Use shortcuts like `temp` (temperature), `cfg_weight` (cfg), `exag` (exaggeration)
- **🔤 Case-Insensitive** - `[SEED:42]`, `[Seed:42]`, `[seed:42]` all work identically
- **🚨 Smart Filtering** - The parser can warn and skip unsupported parameters (e.g., `[speed:2.0]` on ChatterBox)
- **📺 SRT Support** - Apply parameters to individual SRT subtitle lines
- **🔙 Backward Compatible** - Works alongside character switching: `[de:Alice|seed:42|temp:0.7]`

---

## 🚀 Quick Start

### Basic Parameter Syntax

**Format:** `[character|parameter:value]` or `[parameter:value|character]`

```
[Alice|seed:42] Hi there with a specific seed!
[Bob|temperature:0.5] Bob speaks more deterministically.
[Alice|seed:42|temperature:0.7] Alice with both seed and temperature.
[seed:42|Alice] Order doesn't matter!
```

### Real-World Examples

#### Comparing Takes
```
[Alice|seed:42] This is the first segment of Alice.
[Alice|seed:42] The same seed can still sound different with new text.
[Alice|seed:42] Third segment with same seed.
```

#### Varied Voice Characteristics
```
[Alice|temperature:0.3] Alice speaks carefully and precisely.
[Alice|temperature:0.8] Alice speaks more creatively and varied.
[Alice|temperature:0.3] Alice is precise again.
```

#### SRT Example with Parameters
```srt
1
00:00:01,000 --> 00:00:04,000
[Alice|seed:42] Hello! I'm Alice and this line has a specific seed.

2
00:00:04,500 --> 00:00:09,500
[Bob|seed:100] And I'm Bob with my own unique seed.

3
00:00:10,000 --> 00:00:14,000
[Alice|seed:42] Alice again with the same seed as segment 1.
```

---

## 📋 Supported Parameters

Look up the **tag name**, not the label on the engine node. These tables list the [segment parser](../utils/text/segment_parameters.py) limits. A checkpoint or mode can impose narrower limits. For example, ChatterBox uses `cfg` from 0 to 1, while VoxCPM accepts 0.1 to 10.

### Universal Parameters

`seed` (integer, 0–4294967295) is the only parameter registered for every engine in the segment parser. Use a fixed nonzero seed when comparing takes. Some engines treat zero as random.

### Shared Parameters

These tags work on multiple engines. An instruction field on a node does not necessarily mean the engine accepts an `instruction` tag.

| Parameter | Aliases | Value | Effect | Engines |
|---|---|---|---|---|
| `cfg` | `cfg_weight`, `cfgweight`, `cfg_scale` | 0–20 | Classifier-free guidance strength | ChatterBox, ChatterBox 23L, DramaBox, F5-TTS, IndexTTS, MOSS-SoundEffect v2, TADA, VibeVoice, VoxCPM |
| `duration_seconds` | `seconds` | 0.5–300 | Sound-effect duration in seconds | MOSS-SoundEffect v1 and v2 |
| `exaggeration` | `exag` | 0–2 | Emotion exaggeration | ChatterBox, ChatterBox 23L |
| `guidance_scale` | `guidance` | 0–10 | Classifier-free guidance scale | Audio.cpp, Dots TTS, OmniVoice |
| `inference_steps` | `steps` | 1–150 | Number of inference steps | MOSS-SoundEffect v2, VibeVoice, VoxCPM |
| `instruction` | — | text | Delivery direction for the whole segment | Audio.cpp (compatible models), MOSS-TTS, VoxCPM2 |
| `max_new_tokens` | — | 64–16384 | Maximum generated tokens | Audio8 TTS, Audio.cpp, Fish Audio S2 Pro, Higgs Audio v3, MOSS-TTS |
| `negative_prompt` | `negative`, `neg` | text | Qualities to discourage | DramaBox, MOSS-SoundEffect v2, VoxCPM2 (Suite experiment) |
| `num_steps` | `num_step` | 1–200 | Number of inference steps | Audio.cpp, Dots TTS, Echo-TTS, OmniVoice, TADA, VoxCPM |
| `repetition_penalty` | `rep_penalty` | 0.5–3 | Audio repetition penalty | Audio.cpp, Fish Audio S2 Pro, MOSS-TTS, ZONOS3-Mini |
| `speed` | — | 0.25–3 | Speech speed multiplier | Audio.cpp, CosyVoice3, F5-TTS, OmniVoice, TADA |
| `temperature` | `temp` | 0.1–2 | Sampling randomness | Audio8 TTS, Audio.cpp, ChatterBox, ChatterBox 23L, F5-TTS, Fish Audio S2 Pro, Higgs Audio 2, Higgs Audio v3, IndexTTS, MOSS-TTS, Qwen3-TTS, Step Audio EditX, VibeVoice, ZONOS3-Mini |
| `top_k` | `topk` | 1–4096 | Top-k sampling | Audio8 TTS, Audio.cpp, Higgs Audio 2, Higgs Audio v3, IndexTTS, MOSS-TTS, Qwen3-TTS, ZONOS3-Mini |
| `top_p` | `topp` | 0–1 | Nucleus sampling probability | Audio8 TTS, Audio.cpp, Fish Audio S2 Pro, Higgs Audio 2, Higgs Audio v3, IndexTTS, MOSS-TTS, Qwen3-TTS, VibeVoice, ZONOS3-Mini |

**Step counts:** `steps` is short for `inference_steps`, not `num_steps`. Use the row that lists your engine. VoxCPM accepts either name for the same setting (1–100); use only one per tag.

**Text prompts:** Use plain text without `|` or square brackets inside values. For example, `[Alice|instruction:quietly amused]` directs the whole segment. A negative prompt describes what to avoid, not what to say. See the [feature matrix](FEATURE_COMPARISON.md) for native and experimental support.

### Engine-Specific Parameters

These controls are unique to one engine in the segment parser. Engines with only shared controls appear in the tables above. MOSS-SoundEffect v1 uses the MOSS-TTS backend; see the [Sound Effects Guide](SOUND_EFFECTS_GUIDE.md) for applicable settings.

#### Dots TTS

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `max_generate_length` | `max_audio_patches` | 32–1024 | Maximum audio patch budget |
| `speaker_scale` | `speaker_guidance` | 0–5 | Speaker conditioning scale |

#### DramaBox

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `duration_multiplier` | `dur_mult` | 0.5–3 | Estimated-duration multiplier |
| `gen_duration` | `generation_duration` | 0–60 | Explicit output duration |
| `prompt_template` | `template` | text | Per-segment prompt template using {seg} |
| `ref_duration` | `reference_duration` | 3–30 | Reference-audio duration |
| `rescale_scale` | `rescale` | auto or 0–1 | CFG rescaling |
| `stg_scale` | `stg` | 0–5 | Skip-token guidance strength |

#### Echo-TTS

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `cfg_max_t` | — | 0–1 | CFG maximum t value |
| `cfg_min_t` | — | 0–1 | CFG minimum t value |
| `cfg_scale_speaker` | `cfg_speaker` | 0–20 | CFG scale for speaker guidance |
| `cfg_scale_text` | `cfg_text` | 0–20 | CFG scale for text guidance |
| `rescale_k` | — | 0–5 | Rescale k |
| `rescale_sigma` | — | 0–10 | Rescale sigma |
| `sequence_length` | `seq_len` | 1–2048 | Sequence length / block size |
| `speaker_kv_max_layers` | — | 0–100 | Speaker KV max layers |
| `speaker_kv_min_t` | — | 0–1 | Speaker KV min t |
| `speaker_kv_scale` | — | 0–10 | Speaker KV scale |
| `truncation_factor` | `truncation` | 0–2 | Truncation factor |

#### MOSS-SoundEffect v2

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `sigma_shift` | — | 0–10 | Flow-matching schedule shift |

#### MOSS-TTS

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `ambient_sound` | — | text | Whole-segment ambient sound hint |
| `audio_repetition_penalty` | `audio_rep_penalty` | 0.5–3 | Audio repetition penalty |
| `audio_temperature` | `audio_temp` | 0.1–2.5 | Audio sampling temperature |
| `audio_top_k` | — | 1–200 | Audio top-k sampling |
| `audio_top_p` | — | 0–1 | Audio nucleus sampling probability |
| `duration_tokens` | `tokens` | 0–8192 | Duration hint in audio tokens |
| `n_vq_for_inference` | `n_vq` | 0–32 | RVQ layers (Local 1.7B only) |
| `quality` | — | text | Whole-segment quality hint |
| `sound_event` | — | text | Whole-segment sound event hint |

#### OmniVoice

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `audio_chunk_duration` | — | 1–60 | Native long-form chunk target duration in seconds |
| `audio_chunk_threshold` | — | 1–180 | Native long-form chunking activation threshold in seconds |
| `class_temperature` | — | 0–2 | Token sampling temperature |
| `duration` | — | 0–600 | Fixed output duration in seconds |
| `layer_penalty_factor` | — | 0–10 | Penalty encouraging lower codebook layers first |
| `position_temperature` | — | 0–10 | Mask-position sampling temperature |
| `t_shift` | — | 0–1 | Noise schedule time-step shift |

#### TADA

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `acoustic_cfg_scale` | `acoustic_cfg` | 0–10 | Acoustic classifier-free guidance scale |
| `cfg_schedule` | — | constant, linear, cosine | CFG schedule |
| `duration_cfg_scale` | `duration_cfg` | 0–10 | Duration classifier-free guidance scale |
| `negative_condition_source` | `negative_condition` | negative_step_output, prompt, zero | Source of negative conditioning, not a text prompt |
| `noise_temperature` | `noise_temp` | 0–3 | Acoustic noise temperature |
| `num_flow_matching_steps` | `flow_steps`, `flow_matching_steps` | 1–100 | Flow-matching inference steps |
| `num_transition_steps` | `transition_steps` | 0–64 | Prompt-to-generation transition steps |
| `speed_up_factor` | `speed_up` | 0–4 | Speech speed-up factor; 0 disables it |
| `time_schedule` | — | uniform, cosine, logsnr | Time schedule |

#### VoxCPM2

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `negative_strength` | — | 0–1 | [Experimental guidance blend](../README.md#voxcpm2-guidance); 0 disables it |

#### ZONOS3-Mini

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `fmax_bucket` | — | 0–10 | Bandwidth conditioning bucket (10 = unknown) |
| `loudness_bucket` | — | 0–10 | Loudness conditioning bucket (10 = unknown) |
| `min_p` | — | 0–1 | Minimum probability relative to the top token |
| `speaker_cfg_scale` | `speaker_cfg` | 0–5 | Speaker classifier-free guidance scale |
| `speaking_rate_bucket` | `rate_bucket` | 0–30 | Speaking-rate conditioning bucket (30 = unknown) |

| Control | Tags and ranges | Notes |
|---------|-----------------|-------|
| Named emotion | `happy`, `angry` 0–6 · `confused` 0–4 · `sad`, `calm` 0–8 · `scared` 0–14 | `happy:2` sets the strength. `happy:+2` and `happy:-2` adjust it. |
| Emotion vector | `zonos_vector` in order `happy, angry, confused, sad, calm, scared` | Sign all six values to adjust the connected settings. Unsigned values replace them. Named tags apply after the vector. |
| Delivery and mood | `projection` −3 to 4 · `pace` −3 to 3 · `chatty` −5 to 5 · `hesitant` −8 to 20 · `lively` −16 to 16 · `valence`, `arousal` −6 to 6 | Signed values set the direction and strength. |
| Voice characteristics | `gender`, `age`, `pitch`, `pitch_range` −3 to 3 · `deep`, `bright`, `husky`, `raspy`, `soft`, `authority` 0–6 · `room` −4 to 6 | Embedding voice mode. |
| Accents | `*_accent` 0–2 · `mandarin_accent` 0–1.5 | Pick the accent in Voice Characteristics. |
| Additional effects | Native IDs such as `emotions.proud` −50 to 50 | See the Additional Effects selector for the full list. |
| Effect timing | `full_strength`, `reduction` 0–600 s · `remaining_strength` 0–100% · `control_guidance` 0–5 | Pace and whisper keep their strength throughout the segment. |

```text
[Alice|happy:+2|pace:-1] Increase happiness and slow the delivery.
[Alice|zonos_vector:2,0,0,0,1,0] Set the six emotion strengths.
```

Extra control guidance requires an active delivery effect, embedding voice mode, LACI off, and speaker guidance at 1.

For **word emphasis**, select the words in the tag editor, then choose **Parameters → ZONOS3-Mini → Emphasize Text**. ZONOS3 applies the emphasis within the same take. The ComfyUI console shows the marked words and strength for each chunk.

```text
[Alice] Read this {now:1.5}.
[Alice] Read {this part:4.5} first.
```

Strength is 0–6. The editor inserts 4.5. Works in TTS Text and TTS SRT. Keep each mark within one subtitle cue. ZONOS3 follows the reading position when the language has alignment data and estimates the timing from character positions otherwise.

#### IndexTTS 2 / 2.5

| Parameter | Aliases | Value | Effect |
|---|---|---|---|
| `duration_factor` | `dur_factor` | 0.5–2 | Feature duration multiplier (2.5 only) |
| `emotion_alpha` | — | 0–1 | Emotion strength |

| Emotion tag | Example | Behavior |
|-------------|---------|----------|
| Named strength | `[sad:0.7\|calm:-0.2]` | Unsigned values set the strength. Signed values adjust it. Results stay in 0–1.2. |
| Full vector | `[vector:0,0,0.7,0,0,0.4,0,0.2]` | Order is `happy, angry, sad, afraid, disgusted, melancholic, surprised, calm`. Sign every value for a relative adjustment. |
| Text or preset | `[emotion:"Quiet grief"]` or `[emotion:restrained_anger]` | Use `{seg}` in quoted text to include the current segment in emotion analysis. |
| Audio reference | `[Bob:emotion_ref\|sad:+0.25]` | The audio reference can blend with vector or text emotion. |

Use one of named values, a full vector, or text emotion per segment. In **Parameters**, choose **IndexTTS-2** under **Steering Engine** for the radar, press-and-drag picker, and emotion presets.

---

## 🎯 Advanced Usage

### Combining with Character Switching

Parameters work seamlessly with character and language tags:

```
[de:Alice|seed:42] German Alice with specific seed.
[fr:Bob|temperature:0.7] French Bob with higher temperature.
[seed:123|de:Alice] Order-independent syntax.
```

### MOSS Whole-Segment Prompt Fields

MOSS official prompt fields are better treated as per-segment parameters, not inline `<>` tags:

```
[Alice|instruction:Speak softly and calmly] Hello there.
[Bob|quality:Telephone call quality|ambient_sound:Office room tone] Can you hear me?
[Alice|sound_event:Laughter] That's actually funny.
```

Important:

- These are whole-segment controls
- They are not positional inline effects
- Keep `<>` free for true inline post-processing tags like Step Audio EditX

### DramaBox Prompt Templates

`prompt_template` (alias `template`) applies a `{seg}` wrapper and enables
templating for that segment automatically:

```text
[Narrator|template:A woman whispers, "{seg}"] This line is whispered.
[Narrator] This line returns to the DramaBox engine-node settings.
```

The template should include `{seg}`. If it is omitted, DramaBox warns once and
appends `"{seg}"` automatically. A separate inline enable parameter is not
required.

### Per-Segment Fine-Tuning in SRT

Create dynamic SRT content with per-segment control:

```srt
1
00:00:00,500 --> 00:00:03,000
[Narrator|temp:0.4] The important introduction needs precision.

2
00:00:03,100 --> 00:00:06,500
[Narrator|temp:0.4] Continuing with careful, consistent delivery.

3
00:00:06,600 --> 00:00:10,000
[Narrator|temp:0.7] Now for the creative narrative section!

4
00:00:10,100 --> 00:00:14,000
[Narrator|temp:0.4] Back to precise delivery for the conclusion.
```

### Alias Examples

Use shorter aliases for convenience:

```
[Alice|temp:0.5]           # temperature
[Alice|cfg_weight:0.7]     # Same as cfg:0.7
[Alice|exag:1.5]           # exaggeration
[Alice|steps:50]           # inference_steps (VibeVoice)
[Alice|topk:20]            # top_k
[Alice|topp:0.95]          # top_p
```

### Semantic Parameters for Control

#### Temperature Examples
```
[Alice|temperature:0.2] This is spoken very carefully, word for word.
[Alice|temperature:0.5] This is natural but somewhat consistent.
[Alice|temperature:0.9] This is creative with varied expression.
```

#### Seed Examples

Compare one setting at a time. Keep the text, voice and model fixed:

```text
[Alice|seed:42] Did you find the tickets?
[Alice|seed:100] Did you find the tickets?
```

---

## ⚠️ Important Notes

### Parameter Validation

The parser rejects invalid values instead of clamping them. Check the console for warnings and use a value within both the table range and the engine’s own limits. A supported tag can still fail in an incompatible model or mode.

### Engine Compatibility

For example, `[Alice|speed:0.8|temp:0.5]` requests two controls. The parser allows both for F5-TTS but filters out `speed` for ChatterBox. Changing generation settings can require fresh audio even when caching is enabled.

---

## 🔧 Implementation Notes

### For Node Developers

If you're adding parameter support to a new engine:

1. Import the parameter system:
   ```python
   from utils.text.segment_parameters import apply_segment_parameters
   ```

2. When processing segments with parameters:
   ```python
   if segment.parameters:
       # Apply segment parameters to override config
       segment_config = apply_segment_parameters(base_config, segment.parameters, engine_type)
   else:
       segment_config = base_config
   ```

3. Generate audio with `segment_config` instead of `base_config`

### Parameter Storage

Parameters are stored in the `CharacterSegment.parameters` dictionary:
```python
segment.parameters = {
    'seed': 42,
    'temperature': 0.5,
    'cfg': 0.7
}
```

---

## 📚 See Also

- [Character Switching Guide](CHARACTER_SWITCHING_GUIDE.md) - Multi-character and language switching
- [ChatterBox Special Tokens Guide](CHATTERBOX_V2_SPECIAL_TOKENS.md) - Emotion and sound tokens
- [README](../README.md) - Complete feature overview

---

## 🐛 Troubleshooting

### Parameters Not Being Applied

1. **Check engine compatibility** - Parameter might not be supported by your engine
2. **Verify syntax** - Use `|` to separate parameters: `[Alice|seed:42|temp:0.5]`
3. **Check for typos** - Parameter names are case-insensitive but must match known parameters
4. **Look at console** - Warnings are logged when parameters are unsupported or invalid

### "Parameter not supported" Warning

Check the [shared parameter table](#shared-parameters) before using a tag with another engine. Unsupported parameters are filtered out; they do not enable new model capabilities.

### Values Not Taking Effect

- **Check range** - Use a value within the supported range
- **Verify engine** - Make sure you're using an engine that supports that parameter
- **Check node defaults** - Parameters only override node-level defaults, they don't create new capabilities

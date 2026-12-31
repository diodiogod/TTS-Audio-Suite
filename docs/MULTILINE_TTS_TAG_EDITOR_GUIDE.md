# 🏷️ Multiline TTS Tag Editor Guide

This guide covers the practical user-facing workflow for the `🏷️ Multiline TTS Tag Editor` node.

<a href="https://youtu.be/1SSkK3uTn6A"><img src="https://img.youtube.com/vi/1SSkK3uTn6A/maxresdefault.jpg" width="640" alt="Watch How to Edit TTS Scripts in ComfyUI on YouTube"></a>

**[Watch on YouTube (12:49)](https://youtu.be/1SSkK3uTn6A)** · [English captions](media/tag-editor/full-walkthrough.en.srt)

| Time | In the walkthrough |
| --- | --- |
| [0:00](https://youtu.be/1SSkK3uTn6A) | Connect the editor and switch languages with the globe |
| [1:29](https://youtu.be/1SSkK3uTn6A?t=89) | Change one speaker or recast a role with Find/Replace |
| [3:03](https://youtu.be/1SSkK3uTn6A?t=183) | Add pauses, format tags and validate the script |
| [4:18](https://youtu.be/1SSkK3uTn6A?t=258) | Adjust one line’s speed and add a sigh with OmniVoice |
| [6:06](https://youtu.be/1SSkK3uTn6A?t=366) | Write dialogue and stage directions with DramaBox |
| [7:45](https://youtu.be/1SSkK3uTn6A?t=465) | Blend emotions in IndexTTS-2 and emphasize words in ZONOS3-Mini |
| [9:42](https://youtu.be/1SSkK3uTn6A?t=582) | Reuse presets, restore a previous edit and browse the Library |
| [11:07](https://youtu.be/1SSkK3uTn6A?t=667) | Retime, split and merge SRT cues |

For related topics, also see:

- [Character Switching Guide](CHARACTER_SWITCHING_GUIDE.md)
- [Parameter Switching Guide](PARAMETER_SWITCHING_GUIDE.md)
- [Step Audio EditX Inline Tags User Guide](INLINE_EDIT_TAGS_USER_GUIDE.md)
- [Higgs Audio v3 Inline Tags](HIGGS_AUDIO_V3_INLINE_TAGS.md)
- [CosyVoice3 Tags Guide](COSYVOICE3_TAGS_GUIDE.md)
- [OmniVoice Native Tags Guide](OMNIVOICE_TAGS_GUIDE.md)

## What This Editor Is For

The editor is meant to make tag-heavy TTS text and SRT subtitle editing faster inside ComfyUI without manually rebuilding bracket syntax all the time.

It supports:

- Character switching tags
- Language switching tags
- Per-segment parameter overrides
- Engine-aware inline tags for Step Audio EditX, Higgs Audio v3, CosyVoice3, and OmniVoice
- Presets and edit history
- SRT-aware highlighting and timing editing

![The Multiline TTS Tag Editor sends its text to TTS Text, which connects to Preview Audio](media/tag-editor/workflow.png)

## Main Views

The top bar includes four views:

- `Editor` for direct text editing
- `History` for restoring earlier snapshots
- `Presets` for quick saved snippets or character setups
- `Library` for built-in reference material

<details>
<summary>Insert a saved speaker tag with Alt+1</summary>

![Inserting the language, speaker and seed from preset P1 at the start of a reply](media/tag-editor/preset.gif)

</details>

## Basic Tag Editing

- **Character** holds character and language controls and saved tag presets.
- **Parameters** holds generation settings and IndexTTS-2 or ZONOS3-Mini steering. TTS Audio Suite applies these bracket tags to one segment.
- **Inline Tags** holds engine-specific cues that go in the text.

Common examples:

```text
[Alice]
[en:Alice]
[Alice|seed:42|temperature:0.7]
[pause:1s]
```

Useful behavior:

- Character names are inserted at the caret or wrapped around the current selection
- Language and speaker can be combined in one tag
- Parameters can be stacked with `|`
- Keep pauses separate and before the tag they precede: `[pause:1s] [Alice|temperature:0.7]`
- `Format` moves a pause nested with character or parameter parts into that standalone form
- Presets can store either quick snippets or reusable speaker setups

*Click the language code to change the language for one line.*

![Selecting Brazil on the globe changes the first tag to pt-br while Alice remains the speaker](media/tag-editor/language.gif)

<details>
<summary>Change the speaker while keeping the language</summary>

![Clicking Alice's name on the second line and selecting Bob keeps the English language code](media/tag-editor/speaker.gif)

</details>

<details>
<summary>Adjust one line’s speed or blend emotions</summary>

*OmniVoice — click the number in the speed tag to pick a new value.*

![Changing Bob’s speed from 1 to 0.75](media/tag-editor/speed.gif)

*IndexTTS-2 — click the vector tag to open the radar.*

![Dragging the Happy and Surprised points updates the values in the vector tag](media/tag-editor/emotion.gif)

</details>

## Inline Tags

The editor has an engine-aware `Inline Tags` panel.

Step Audio EditX examples:

```text
<Laughter>
<giggle>
<clears throat:2>
<Question-oh>
<emotion:happy>
<style:whisper:2>
<restore:1@2>
```

Higgs Audio v3 examples:

```text
<|emotion:amusement|>
<|style:whispering|>
<|prosody:pause|>
```

CosyVoice3 examples:

```text
<breath>
<laughing>that was funny</laughing>
```

OmniVoice examples:

```text
<laughter>
<sigh>
<question-ei>
```

Use the dedicated inline tag controls in the sidebar when you do not want to type these by hand.

![Selecting OmniVoice in Inline Tags and inserting a sigh before Alice’s first word](media/tag-editor/sigh.gif)

The Step sound menu includes the original sounds plus the expanded sounds for the `2026-01-23` checkpoint: `inhale`, `exhale`, `laugh`, `chuckle`, `clears throat`, `snort`, `giggle`, `cough`, `breath`, `Surprise-yo`, `Question-ah`, `Question-en`, `Question-yi`, and `Question-oh`. Select `Step-Audio-EditX-2026-01-23` in the engine node to use these sounds. The `2025-11-28` checkpoint supports the original vocabulary; see the [checkpoint guide](STEP_AUDIO_EDITX_CHECKPOINTS.md).

Validation, highlighting, and the tag-swap menu recognize these sounds. Names are case-insensitive, and `<clears_throat>` is accepted as an alias for `<clears throat>`. The insertion controls preserve the existing iteration syntax, such as `<giggle:2>`, and pipe combinations, such as `<giggle:2|emotion:happy>`. The emotion menu also includes `fear` and `humour`.

The editor checks syntax for the chosen tag engine but does not inspect the engine node's selected model checkpoint. A valid new sound still requires the January weights.

Important differences:

- `Step Audio EditX` tags are post-process controls
- `Higgs Audio v3`, `CosyVoice3`, and `OmniVoice` tags are native generation controls
- `OmniVoice` editor insertion uses suite-default angle-tag aliases and the processor converts them internally to official native tags during generation

## SRT Editing

When the text looks like valid SRT, the editor highlights subtitle numbers and timings differently and enables subtitle-specific editing tools.

Example:

```srt
1
00:00:01,000 --> 00:00:04,000
[Alice] Hello there.

2
00:00:04,500 --> 00:00:08,000
[Bob] This is the next subtitle.
```

### Drag Timing Controls

Timing lines are directly draggable:

- Drag the left timestamp to change cue start
- Drag the right timestamp to change cue end
- Drag the arrow to move the whole cue while keeping its duration

Modifiers:

- Hold `Shift` while dragging start or end to move the neighboring cue boundary by the same delta and preserve the existing gap
- Hold `Alt` while dragging for finer timing adjustment

![Dragging the middle arrow moves both timestamps of cue 2 together and keeps its duration at four seconds](media/tag-editor/move-cue.gif)

### Merge Cues

Sometimes TTS sounds better when two short subtitles are spoken as one longer chunk.

Use:

- `Alt+click` on a cue number to merge that cue with the next cue
- `Alt+Shift+click` on a cue number to merge that cue with the previous cue

Merge behavior:

- Keeps the first cue start time
- Keeps the second cue end time
- Combines the text into one subtitle body
- Renumbers the remaining cues

<details>
<summary>Watch Alt+click merge a question and reply</summary>

![Alt-clicking cue 2 joins it with cue 3 and renumbers the following subtitle](media/tag-editor/merge.gif)

</details>

### Split Cues

Sometimes a subtitle is too long and you want to split it into two timed parts.

Use:

- Place the caret inside subtitle text
- Press `Ctrl+Shift+Enter`

Split behavior:

- Splits the cue at the caret position
- Estimates the new timing boundary from the text proportion on each side
- Gives a small bias to the left side when the split happens after punctuation
- Enforces a minimum duration for both resulting cues
- Renumbers following cues

![Placing the cursor before the reply and pressing Ctrl+Shift+Enter gives each speaker a separate cue](media/tag-editor/split.gif)

## Shortcuts

Core shortcuts:

- `Ctrl+Z` or `Cmd+Z` = Undo
- `Ctrl+Shift+Z` / `Cmd+Shift+Z` or `Ctrl+Y` = Redo
- `Alt+Z` = Undo
- `Alt+Shift+Z` = Redo
- `Ctrl+Shift+Enter` = Split current SRT cue at caret
- `Alt+click` on cue number = Merge with next cue
- `Alt+Shift+click` on cue number = Merge with previous cue

Sidebar insertion shortcuts:

- `Alt+C` = Add character tag
- `Alt+L` = Add language tag
- `Alt+P` = Add parameter tag
- `Alt+1`, `Alt+2`, `Alt+3` = Load preset slot

## Editing Tips

- Use merge when subtitles are too short for natural speech flow
- Use split when a single subtitle is too dense or needs better pacing
- Keep SRT text semantically clean before generation so later timing edits remain predictable
- Use presets for repeated speaker or parameter combinations
- Use the `Library` tab as a quick reminder, not as the full manual

## Known Limits

- SRT merge and split are designed for standard subtitle blocks, not malformed subtitle text
- Split timing is estimated from text distribution, so it is a good first pass, not perfect forced alignment
- If you make large structural SRT edits, review the final timings before generation

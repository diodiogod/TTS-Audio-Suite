# Character and Narrator Switching

Use `[Alice]` and `[Bob]` tags in **TTS Text** or **TTS SRT** to select character voices. This is shared TTS Audio Suite syntax; reference requirements, languages, and native multi-speaker modes depend on the selected engine.

[![Character switching walkthrough with the current speaker highlighted](media/character-switching/preview.png)](https://youtu.be/igeA0RDZzRA)

**[Watch on YouTube (4:28)](https://youtu.be/igeA0RDZzRA)** · [English captions](media/character-switching/full-walkthrough.en.srt) · [OmniVoice integration](../example_workflows/OmniVoice%20Engine%20Integration.json)

| Time | In the walkthrough |
| --- | --- |
| [0:17](https://youtu.be/igeA0RDZzRA?t=17) | Connect OmniVoice and assign speakers with character tags |
| [1:21](https://youtu.be/igeA0RDZzRA?t=81) | Preview a voice, trim the recording and edit its transcript |
| [2:08](https://youtu.be/igeA0RDZzRA?t=128) | Check when the voice list and the engine need a transcript |
| [2:27](https://youtu.be/igeA0RDZzRA?t=147) | Load your own recording and type or generate the transcript |
| [2:58](https://youtu.be/igeA0RDZzRA?t=178) | Save a character and use the new voice in a script |
| [3:27](https://youtu.be/igeA0RDZzRA?t=207) | Assign default languages and override one line |
| [4:15](https://youtu.be/igeA0RDZzRA?t=255) | Use character tags in TTS SRT |

<details>
<summary>Follow along with the OmniVoice example and compare the voices</summary>

[Download the short walkthrough (1:59)](media/character-switching/walkthrough.mp4?raw=true) · [Short version captions](media/character-switching/walkthrough.en.srt)

[One narrator (4 seconds)](media/character-switching/narrator.mp3?raw=true) · [Full scene (11 seconds)](media/character-switching/dialogue.mp3?raw=true)

To reproduce the video in **TTS Text**, choose `female_02.wav` as the narrator and paste the following dialogue into the connected tag editor.

```text
The last train was about to leave.
[female_01] Did you remember the tickets?
[male_01] Of course. They're in my coat.
[female_01] And where's your coat?
There was a long pause.
[male_01] On the train.
```

![OmniVoice Engine connected to TTS Text and Preview Audio](../example_workflows/Character%20Switching.jpg)

![Three bundled recordings and their roles in the example](media/character-switching/voices.png)

![The highlight follows each speaker and returns to the narrator on line five](media/character-switching/dialogue.gif)

</details>

## Add character voices

To [create a voice in ComfyUI](https://youtu.be/igeA0RDZzRA?t=147), set **Character Voices** to `none` and connect **Load Audio** to `opt_audio_input`. Type the words in the recording or send the same audio to **ASR Transcribe** and check the result. Connect `opt_narrator` to **Save Character Voice**, enter a name and run the workflow. Saving requires a transcript.

To edit a library voice, preview the recording and drag the waveform handles to trim it. Update the text to match the remaining speech. These edits stay in the workflow. Clearing the field restores the saved transcript when the node runs. Save under a new name to keep the edited version.

To add files manually, save your voices under `ComfyUI/models/voices/`:

```text
ComfyUI/models/voices/
├── alice.wav
├── alice.reference.txt
├── bob.wav
└── bob.reference.txt
```

- The audio filename gives the character its name: `alice.wav` becomes `[Alice]`. Names are case-insensitive. Subfolders are for organization; use unique filenames across your library.
- For engines that use a transcript, put the exact spoken words in `name.reference.txt`. A matching `name.txt` is also accepted when no reference transcript is found. Keep metadata in a separate file from the transcript.
- Transcript requirements vary by engine and mode; see **Reference Transcript** in the [Feature Comparison](FEATURE_COMPARISON.md).

The suite also searches `models/TTS/voices/`, bundled `voices_examples/`, and voice paths configured in `extra_model_paths.yaml`. Supported audio formats include WAV, MP3, FLAC, OGG, M4A, and AAC.

The **Character Voices** picker needs a matching, nonempty text file. A tag can still find the recording without one if the engine accepts audio alone. **Voice Designer** can also feed **Save Character Voice** through `opt_narrator`.

## Set the narrator and write your script

Connect an engine to **TTS Text** or **TTS SRT**. For reference-based voice cloning, select the engine's cloning mode when it offers multiple modes. Choose the default voice with `narrator_voice`, or connect **Character Voices** to `opt_narrator`.

```text
Welcome to our story. This line uses the narrator.
[Alice] Hi, Bob!
[Bob] Hello, Alice.
[Alice] Shall we begin? [narrator] And so their journey started.
The next line uses the narrator again.
```

**Each new line starts with the narrator.** A character tag applies until the next tag on that line. Repeat `[Alice]` at the start of each line Alice should speak; use `[narrator]` to switch back within a line.

Use the same tags inside SRT subtitle text. Subtitle timing is controlled separately by the TTS SRT node's timing mode.

## Languages and segment settings

| Tag | Meaning |
| --- | --- |
| `[Alice]` | Select Alice's voice. |
| `[narrator]` | Select the narrator. |
| `[de:Alice]` | Select Alice and request German. |
| `[fr:]` | Request French with the narrator. |
| `[Alice\|seed:42]` | Select Alice and override the segment's seed. |

Language tags do not translate text or add languages to a model. Some engines infer language from the text; others accept an explicit language or load a language-specific model. See [Language Support](LANGUAGE_SUPPORT.md) for engine coverage and the [Parameter Switching Guide](PARAMETER_SWITCHING_GUIDE.md) for supported segment settings.

Language priority is: explicit tag → character's alias default → node/model default.

## Aliases (optional)

**Character Alias Manager demo (v5.5.3):**

https://github.com/user-attachments/assets/960a27d8-c0d8-45e6-b343-7d18bf85d1d6

Open the manager from **Character Voices** or the **Multiline TTS Tag Editor**, or use the **Open Character Alias Manager** command. Assign friendly names, choose voice files, and set optional default languages. Save changes to apply your mappings.

Alternatively, place `#character_alias_map.txt` in a voice-library root. For example, to address `female_01.wav` as Alice:

```text
Alice = female_01, de
Bob = male_01, fr
```

[Hear the bundled aliases in the walkthrough](https://youtu.be/igeA0RDZzRA?t=221).

```text
[Alice] Guten Morgen!
[Bob] Bonjour, Alice !
[en:Alice] How are you today?
```

The first two lines inherit German for Alice and French for Bob from the alias map. The `en` prefix switches Alice to English for the last line only. Her default stays German.

The language field is optional. Alias Manager user overrides take priority over mappings loaded from files.

## If the wrong voice speaks

- Check the audio filename or alias target. Unknown character names fall back to the narrator and produce a console warning.
- Check the transcript requirements for the engine and mode. If you trim a reference, update its transcript to match the retained speech.
- After adding or changing library files, use **Refresh Voice Cache** to rescan them.

For engine-specific audio preparation, see [F5-TTS Reference and Inference Guidelines](F5_TTS_REFERENCE_GUIDE.md). For visual tag insertion, see the [Multiline TTS Tag Editor Guide](MULTILINE_TTS_TAG_EDITOR_GUIDE.md).


# Video subtitles in ComfyUI

[All guides](HUB.md) · [Example workflows](../README.md#-example-workflows)

<a href="https://youtu.be/d-Ij6r7PW6A"><img src="https://img.youtube.com/vi/d-Ij6r7PW6A/maxresdefault.jpg" width="640" alt="Watch Animated SRT subtitles in ComfyUI on YouTube"></a>

**[Watch on YouTube (2 min)](https://youtu.be/d-Ij6r7PW6A)** · [English captions](media/video-subtitles/walkthrough.en.srt) · [Preset gallery](#motion-presets) · [Export options](#choose-an-output)

| Time | In the walkthrough |
| --- | --- |
| [0:00](https://youtu.be/d-Ij6r7PW6A?t=0) | Connect a video, import captions and play the result |
| [0:20](https://youtu.be/d-Ij6r7PW6A?t=20) | Compare plain subtitles and a karaoke sweep over the same speech |
| [0:46](https://youtu.be/d-Ij6r7PW6A?t=46) | Change background opacity, size, position and margins |
| [1:04](https://youtu.be/d-Ij6r7PW6A?t=64) | Compare six animation presets |
| [1:34](https://youtu.be/d-Ij6r7PW6A?t=94) | Change extrusion, finish and lighting |
| [1:48](https://youtu.be/d-Ij6r7PW6A?t=108) | Save editable subtitles, a switchable track or a finished video |

## Try it without a model

Download the [Video Preview and Subtitles workflow](../example_workflows/Subtitle%20Effects.json), drag the JSON into ComfyUI and click **Run**. It creates a four-second silent clip with sample captions. The save node starts muted. No TTS model or input video is needed. Rendering styled subtitles requires **FFmpeg with libass**.

1. In **Subtitle Style**, select **Karaoke**. Set **Opacity** to **0%** for text without a background box. Choose a bright highlight color and an outline around **2**.
2. In **Subtitle Effects**, select **Typewriter** and click **Replay**. This shows a motion sample in the control panel.
3. Click **Run** to see the rendered video in **Preview Video + SRT Overlay**. Change just the effect to **Wave** and run again to compare.
4. Open **Subtitle Style → 3D & depth** and choose **Gold** or **Chrome**. Run again to compare [3D lettering](#3d-lettering).
5. For static captions, disconnect **Subtitle Effects** and turn off **highlight_words**. Clear the SRT text to preview the video without captions.

## Use your own video

Connect **Load Video** or **Create Video** to `video` on **Preview Video + SRT Overlay**. Run with just this connection to preview the video without saving it to your output directory. Compatible MP4 and WebM files can play directly. Other previews may use temporary files.

Right-click the preview node and select **Import subtitles (.srt / .ass)**, paste UTF-8 text into `srt`, or connect an upstream string. Set **Burn in** to see styling and animation. The remaining inputs are optional.

| Connect | To | What it changes |
| --- | --- | --- |
| **TTS SRT** → `Adjusted_SRT` | `srt` | Uses the timing of the generated speech |
| **Subtitle Style** | `subtitle_style` | Font, colors, size, alignment, margins, outline, shadow and 3D lettering |
| **Subtitle Effects** | `subtitle_fx` | Motion and highlighting. Takes precedence over `highlight_words` |
| **ASR Transcribe** → word timing data | `asr_timing_data` | Uses matching word timestamps from the same audio |
| A mono or stereo **AUDIO** clip | `audio` | Replaces the soundtrack from the beginning. Longer audio is trimmed to video length |

Leave `audio` disconnected to keep the original sound. To move all captions half a second later, set `delay_ms` to **500**. Use **-500** for earlier. The audio stays in place. The `shifted_srt` output removes cues ending before zero and clips those crossing zero.

**Importing ASS** preserves the script's own styling, layers and animation. A script beginning with `[Script Info]` uses its authored effects and the global delay. Use SRT if you want to restyle the captions in the nodes. Converting complex ASS to plain SRT is approximate.

## Position and readability

- **Remove the box.** Set background **Opacity** to **0%** after choosing a style preset. A thin dark outline keeps light text readable over changing footage. Raise opacity for a solid backdrop on busy shots.
- **Move captions away from the edge.** Select bottom center, then increase **Vertical margin** to move the text up. At top center the same slider moves it down. **Horizontal margin** works from the left or right edge. A centered axis disables its slider.
- **Check the font on the rendering machine.** The browser sample is approximate. Install the desired font on the ComfyUI server and run the workflow to check line breaks and placement.

## Motion presets

Each loop uses the same SRT cue, font and transparent subtitle background. Compare the entrance, the active word and the exit.

| Preset comparison | Same caption, different effect |
| --- | --- |
| **Karaoke Classic** · Sweep across the words<br>![Karaoke sweep](media/video-subtitles/karaoke-classic.gif) | **Typewriter** · Reveal one letter at a time<br>![Typewriter reveal](media/video-subtitles/typewriter.gif) |
| **Wave** · Lift letters in sequence<br>![Wave motion](media/video-subtitles/wave.gif) | **Neon** · Pulse with a glowing double outline<br>![Neon glow](media/video-subtitles/neon.gif) |
| **Anime Opening** · Slide up, bounce and highlight<br>![Anime Opening](media/video-subtitles/anime-opening.gif) | **Anime Ending** · Slide in from the side and float<br>![Anime Ending](media/video-subtitles/anime-ending.gif) |
| **Social Media** · Enlarge the active word<br>![Social Media pop](media/video-subtitles/social-media.gif) | **Comic Book** · Pop and spin with a gradient<br>![Comic Book spin](media/video-subtitles/comic-book.gif) |
| **Stardust** · Arc, particles and a dissolving exit<br>![Stardust particles](media/video-subtitles/stardust.gif) | **Cinematic** · Fade the whole line in and out<br>![Cinematic fade](media/video-subtitles/cinematic.gif) |

### Where the timing comes from

An ordinary SRT cue gives the start and end of a phrase. The renderer estimates each word's share of the time from its length, then estimates letter timing inside each word. To try the gallery cue, paste this into `srt` on a video at least four seconds long.

```srt
1
00:00:00,000 --> 00:00:03,950
The train leaves at seven.
```

For simple word highlighting, disconnect **Subtitle Effects** and enable `highlight_words`. For speech with pauses, connect matching **ASR Transcribe** word timestamps. Connect `info` to **Preview as Text** to see how many cues matched and how many used estimates. For exact syllable timing in a song, import an authored ASS script.

## 3D lettering

![Same text with Extruded, Gold, Chrome and a change in lighting](media/video-subtitles/lettering.gif)

In **Subtitle Style → 3D & depth**, try **Extruded**, **Gold**, **Chrome** or **Neon**. These presets select Arial Black when available and remove the box. Switch back to **Text & layout** to change the font or restore a background.

1. Increase **Depth** and click an **Extrusion** arrow to see which way the sides extend. **Depth color** changes the sides.
2. Select **Gold** or **Chrome** and change the **Lighting** arrow. Adjust **Bevel** to shape the edges and the tilt sliders to change perspective.
3. Use **Finish** to try **Silver**. Gold, Silver and Chrome replace the face color but keep the highlight color. Matte and Neon use your text color.
4. Toggle **Enable 3D** off to compare with flat text without losing the settings.

The renderer simulates depth with ASS layers. For full-detail static lettering, disconnect **Subtitle Effects** and turn off word highlighting. Per-letter effects use fewer layers per character to limit render time.

## Choose an output

| Goal | Setup |
| --- | --- |
| Permanent captions that look the same in any player | Choose **Burn in** and connect `video` to **Save Video**. |
| Switchable plain MP4 subtitles | Choose **Selectable track** and use **Save Video** with format and codec set to **auto**. The player controls text appearance. Animation and word highlighting are omitted. |
| Editable ASS file for Aegisub | Connect `subtitle_export` to **Save Subtitles (ASS / MKV)** and choose **ASS**. |
| Switchable animated subtitles | Use the same `subtitle_export` connection and choose **MKV** or **ASS + MKV**. This keeps the original picture and selected soundtrack. Use an ASS-capable player with matching fonts. |

**Keep the full script.** The `ass` text output is for inspection. Above 65,536 characters or 1,000 lines it returns a labeled excerpt to protect the browser. Use `subtitle_export` for a complete file. For SRT input, only overlapping cues are animated for preview and MKV. Standalone ASS export includes the entire shifted timeline.

## Longer videos and troubleshooting

FFmpeg draws captions with libass on the CPU. The number of simultaneously animated letters and layers can matter more than the total video length. Try a short excerpt before rendering a long or complex sequence. Check joined letters and right-to-left text in the final render.

In one local test, a **31-minute** synthetic video at 864 × 1280 and 31.76 fps used 658 cues, Neon 3D lettering and Anime Opening. The node generated 287,113 ASS events and finished in **15 minutes 46 seconds**. Combined Python and FFmpeg resident memory peaked at **1.54 GiB**. Comparable early and late sections showed no progressive slowdown. The test excluded the browser and model inference. Your source footage, hardware and effects will change the result.

| Symptom | Check |
| --- | --- |
| No captions appear | Compare the first cue and `delay_ms` with the clip duration. At least one cue must overlap the video. |
| The effect changes in Replay but not on the video | Select **Burn in**, check `subtitle_fx`, then run again. Imported ASS keeps its own styles. |
| The exported MKV looks different | Check the player's ASS support and installed fonts, or burn in the captions for a fixed appearance. |

### Walkthrough credits

The walkthrough uses ComfyUI screen recordings and local OmniVoice narration. Both speech examples use the same synthetic recording. The coastal footage is [Ocean in Sommaroy](https://commons.wikimedia.org/wiki/File:Ocean_in_Sommaroy.webm) by Netha Hussain, dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). It was cropped for the 3D comparison and its original audio was removed. The CC0 dedication applies to the source footage only.

[Back to TTS Audio Suite](../README.md)

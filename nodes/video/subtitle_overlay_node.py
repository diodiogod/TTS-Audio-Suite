"""Preview video with optional audio, SRT effects, or authored ASS. Export ASS and MKV separately."""

import json
import os
import subprocess
import tempfile
import uuid
from functools import partial
from pathlib import Path

from utils.ffmpeg_utils import FFmpegUtils
from utils.security.path_access import allowed_path
from utils.timing.subtitle_overlay import POSITIONS, make_ass, read_ass, read_cues, shift_cues, write_srt
from utils.timing.subtitle_effects import SubtitleEffectsNode as SubtitleEffectsNode, font_index
from utils.timing.subtitle_depth import DEFAULT_DEPTH, FINISHES, validate_depth


def _source(video, work):
    import av
    from comfy_api.latest import InputImpl

    if isinstance(video, InputImpl.VideoFromComponents):
        path = work / "source.mp4"
        video.save_to(str(path))
    else:
        source = video.get_stream_source()
        if isinstance(source, (str, os.PathLike)):
            path = Path(allowed_path(source, models=False))
        else:
            path = work / "source.mp4"
            path.write_bytes(source.getvalue())

    with av.open(str(path), options={"protocol_whitelist": "file,pipe"}) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else video.get_duration()
        codec = stream.codec_context.name
        copyable = codec == "h264" and stream.codec_context.pix_fmt in ("yuv420p", "yuvj420p")
        audio = container.streams.audio
        sound = audio[0].codec_context.name if audio else None
        suffix = path.suffix.lower()
        direct = ((suffix == ".mp4" and copyable and sound in (None, "aac", "mp3", "opus"))
                  or (suffix == ".webm" and codec in ("vp8", "vp9") and sound in (None, "vorbis", "opus")))
    if duration <= 0:
        raise ValueError("Could not determine video duration.")
    return path, duration, copyable, direct


def _write_audio(audio, path):
    import soundfile as sf

    samples = audio["waveform"].detach().float().cpu()
    if samples.ndim == 3 and samples.shape[0] == 1:
        samples = samples[0]
    if samples.ndim != 2 or samples.shape[0] not in (1, 2):
        raise ValueError("Connect a single mono or stereo AUDIO clip.")
    sf.write(path, samples.T.numpy(), int(audio["sample_rate"]), subtype="FLOAT")


def _media_inputs(source, audio, work):
    inputs = ["-protocol_whitelist", "file,pipe", "-i", str(source)]
    if audio is None:
        return inputs, "0:a:0?"
    _write_audio(audio, work / "dub.wav")
    return inputs + ["-i", "dub.wav"], "1:a:0"


def _render(work, inputs, audio_map, duration, output, *, selectable=False, burn=False, copy_video=False, mkv=False):
    from comfy.model_management import throw_exception_if_processing_interrupted

    exe = FFmpegUtils.get_path()
    if not exe:
        raise RuntimeError("Install FFmpeg with libass to render subtitles.")
    args = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *inputs]
    if selectable or mkv:
        subtitle_index = inputs.count("-i")
        args += ["-f", "ass", "-i", "captions.ass"] if mkv else ["-f", "srt", "-i", "track.srt"]
    args += ["-map", "0:v:0", "-map", audio_map]
    if selectable or mkv:
        args += ["-map", f"{subtitle_index}:s:0", "-c:s", "ass" if mkv else "mov_text", "-disposition:s:0", "default"]
    if copy_video:
        args += ["-c:v", "copy"]
    else:
        filters = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        if burn:
            filters.append("ass=captions.ass")
        args += ["-vf", ",".join(filters), "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p"]
    args += ["-c:a", "aac", "-b:a", "192k", "-t", str(duration)]
    if not mkv:
        args += ["-movflags", "+faststart"]
    args.append(str(output))
    # Keep paths and caption text out of the filter expression. Poll so Cancel stops FFmpeg.
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(args, cwd=work, stderr=log, stdout=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                while proc.poll() is None:
                    throw_exception_if_processing_interrupted()
                    try:
                        proc.wait(timeout=0.3)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
            if proc.returncode:
                log.seek(0)
                detail = log.read().decode("utf8", errors="replace")[-1500:]
                raise RuntimeError(f"Subtitle video render failed. Check FFmpeg and libass.\n{detail}")


DEFAULT_STYLE = {
    "font": "Arial", "font_size": 60, "bold": True, "italic": False, "underline": False,
    "text_color": "#ffffff", "background_color": "#101820", "highlight_color": "#ffd34d",
    "background_opacity": 0.72, "outline": 1.5, "shadow": 0, "position": "bottom center",
    "horizontal_margin": 6, "vertical_margin": 6,
    "depth_3d": DEFAULT_DEPTH,
}


class SubtitleStyleNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "style"
    RETURN_TYPES = ("TTS_SUBTITLE_STYLE",)
    RETURN_NAMES = ("subtitle_style",)
    DESCRIPTION = "Design captions with optional simulated 3D lettering. The browser sample approximates the server render."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"style_json": ("STRING", {
            "default": json.dumps(DEFAULT_STYLE), "fonts": sorted(font_index(), key=str.casefold),
            "finishes": FINISHES, "dynamicPrompts": False,
        })}}

    def style(self, style_json):
        options = json.loads(style_json)
        if not isinstance(options, dict):
            raise ValueError("Expected subtitle style settings.")
        if "margin" in options:  # Workflows saved before separate axis controls.
            options.setdefault("horizontal_margin", options["margin"])
            options.setdefault("vertical_margin", options["margin"])
        style = {k: options.get(k, v) for k, v in DEFAULT_STYLE.items()}
        style["depth_3d"] = validate_depth(style["depth_3d"])
        if style["position"] not in POSITIONS:
            raise ValueError("Invalid subtitle position.")
        for name, limit in (("font_size", 240), ("horizontal_margin", 40), ("vertical_margin", 40),
                            ("background_opacity", 1),
                            ("outline", 10), ("shadow", 12)):
            if not (8 if name == "font_size" else 0) <= float(style[name]) <= limit:
                raise ValueError(f"Invalid {name} in subtitle style.")
            style[name] = float(style[name])
        return (style,)


def _preview(path):
    import folder_paths
    from comfy_api.latest import ui

    for kind in ("input", "temp", "output"):
        root = Path(folder_paths.get_directory_by_type(kind)).resolve()
        if path.is_relative_to(root):
            item = {"filename": path.name, "subfolder": str(path.parent.relative_to(root)) if path.parent != root else "",
                    "type": kind}
            return ui.PreviewVideo([item]).as_dict()
    raise ValueError("Video is outside ComfyUI's preview folders.")


def _ass_preview(script):
    # Preview Any serializes every character into the browser and job history.
    # Never present an incomplete script as a valid ASS file.
    if len(script) <= 65536 and script.count("\n") <= 1000:
        return script
    return (
        f"ASS preview limited ({len(script):,} characters). "
        "Connect subtitle_export to Save Subtitles (ASS / MKV) for the complete file. "
        "Connect info to Preview Any for statistics.\n\n"
        "Excerpt only:\n" + script[:4096] + "\n…"
    )


class SubtitleOverlayNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "overlay"
    RETURN_TYPES = ("VIDEO", "STRING", "STRING", "STRING", "TTS_SUBTITLE_EXPORT")
    RETURN_NAMES = ("video", "shifted_srt", "info", "ass", "subtitle_export")
    OUTPUT_TOOLTIPS = (
        "Video preview result.", "All shifted cues, including those beyond the video.",
        "Connect here to preview subtitle statistics.",
        "Video-range ASS text. Large scripts show a bounded excerpt. Use subtitle_export for lossless export.",
        "Connect to Save Subtitles (ASS / MKV) for full-length ASS or a switchable MKV track.",
    )
    OUTPUT_NODE = True
    SEARCH_ALIASES = ["preview video", "captions", "subtitle delay", "SRT video", "karaoke", "dubbing preview"]
    DESCRIPTION = (
        "Preview a video without saving it. Optionally replace audio and add subtitles. "
        "Right-click to import SRT or ASS. Connect video to Save Video or subtitle_export to Save Subtitles (ASS / MKV)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO", {"tooltip": "Connect Load Video or Create Video. The video sets the duration."}),
                "mode": (["Burn in", "Selectable track"], {
                    "tooltip": "Burn in renders styled captions with FFmpeg and libass. Selectable track adds switchable MP4 text with player styling. Ignored without SRT."}),
                "delay_ms": ("INT", {"default": 0, "min": -86400000, "max": 86400000,
                                     "tooltip": "Shift all subtitles in milliseconds. Positive is later, negative earlier. Audio stays in place."}),
                "highlight_words": ("BOOLEAN", {"default": False,
                    "tooltip": "Highlight SRT words using ASR or estimated timing. Subtitle Effects overrides this setting. Selectable MP4 ignores styling."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Replace the soundtrack starting at zero. Longer audio is trimmed to the video."}),
                "srt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False,
                                   "tooltip": "Paste SRT or an ASS script. ASS keeps its own styling and timing. Leave empty for plain video."}),
                "subtitle_style": ("TTS_SUBTITLE_STYLE", {"tooltip": "Connect Subtitle Style to customize SRT in burn-in, ASS and MKV."}),
                "asr_timing_data": ("STRING", {"forceInput": True,
                    "tooltip": "Optional word timestamps from ASR Transcribe for the same audio, before subtitle delay."}),
                "subtitle_fx": ("TTS_SUBTITLE_FX", {"tooltip": "Animate plain SRT using Subtitle Effects. Overrides highlight_words. ASS input keeps its own effects."}),
            },
        }

    def overlay(self, video, mode, delay_ms, highlight_words, audio=None, srt="", subtitle_style=None,
                asr_timing_data=None, subtitle_fx=None):
        import folder_paths
        from comfy_api.latest import InputImpl

        delay = delay_ms / 1000
        native = bool(srt and srt.lstrip("\ufeff \t\r\n")[:13].lower() == "[script info]")
        ass = ""
        full_script = None
        if native:
            ass, cues = read_ass(srt, delay)
        else:
            cues = read_cues(srt) if srt and srt.strip() else []
        shifted = shift_cues(cues, 0 if native else delay)
        temp = Path(folder_paths.get_temp_directory()).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        output = temp / f"preview_{uuid.uuid4().hex}.mp4"
        try:
            with tempfile.TemporaryDirectory(dir=temp) as directory:
                work = Path(directory)
                source, duration, copyable, direct = _source(video, work)
                plain = not cues and audio is None
                if plain and direct:
                    if source.parent == work:
                        source = source.replace(output)
                    return {"ui": _preview(source), "result": (video, "", "Direct video preview", "", None)}

                visible = shift_cues(shifted, 0, duration)
                if cues and not visible:
                    raise ValueError("No subtitles fall inside this video. Check SRT timestamps and delay_ms.")
                inputs, audio_map = _media_inputs(source, audio, work)
                info = ["Replacement audio"] if audio is not None else []
                selectable = bool(cues) and mode == "Selectable track"
                burn = bool(cues) and not selectable
                if cues:
                    info.append(f"{mode} · {len(visible)} of {len(shifted)} cues overlap the video · {delay_ms:+d} ms")
                if native:
                    info.append("Imported ASS uses authored styles and timing. SRT conversion is best effort.")
                elif cues:
                    # Filter before expanding animation layers. Keep original cue times
                    # so clipping the last word does not speed up an in-progress cue.
                    in_range = [c for c in cues if c.end_time + delay > 0 and c.start_time + delay < duration]
                    width, height = video.get_dimensions()
                    render_script = partial(
                        make_ass, delay=delay, width=width, height=height,
                        **(subtitle_style or DEFAULT_STYLE),
                        highlight_words=highlight_words, asr_timing_data=asr_timing_data, effects=subtitle_fx,
                    )
                    ass, matched, estimated = render_script(in_range)
                    if len(in_range) < len(shifted):
                        # Only an explicit ASS file export needs events beyond the video.
                        full_script = partial(render_script, cues)
                        info.append("ASS preview covers this video. Save Subtitles exports the full timeline.")
                    if subtitle_fx:
                        info.append("Effects: " + subtitle_fx["effect"] + ". Character timing inferred within words.")
                    if highlight_words or subtitle_fx:
                        info.append(f"Word timing: {matched} cues matched ASR, {estimated} estimated.")
                if burn:
                    (work / "captions.ass").write_text(ass, encoding="utf8")
                if selectable:
                    (work / "track.srt").write_text(write_srt(visible), encoding="utf8")
                    info.append("MP4 uses player styling. Use Burn in or export MKV to retain effects.")
                copy_video = copyable and not burn
                _render(work, inputs, audio_map, duration, output, selectable=selectable, burn=burn, copy_video=copy_video)
                info.append("Video stream copied" if copy_video else "Rendered H.264 preview")

            ui = _preview(output)
            if selectable:
                # Browsers generally ignore embedded mov_text. Supply cues to the native video widget too.
                ui["subtitle_cues"] = [(c.start_time, c.end_time, c.text) for c in visible]
            result = video if plain else InputImpl.VideoFromFile(str(output))
            preview = _ass_preview(ass)
            if preview != ass:
                info.append("ASS text preview limited. Full export remains available.")
            return {"ui": ui, "result": (result, write_srt(shifted), "\n".join(info), preview,
                                         (ass, video, audio, full_script))}
        except Exception:
            output.unlink(missing_ok=True)
            raise


class SaveSubtitleNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_files",)
    DESCRIPTION = ("Save editable ASS and/or an MKV with switchable ASS captions using the original picture "
                   "and the preview's audio. Install the same fonts on the playback device.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "subtitle_export": ("TTS_SUBTITLE_EXPORT", {"tooltip": "From Preview Video + SRT Overlay. Requires subtitles."}),
            "format": (["ASS", "MKV", "ASS + MKV"],),
            "filename_prefix": ("STRING", {"default": "video/Subtitles"}),
        }}

    def save(self, subtitle_export, format, filename_prefix):
        import folder_paths
        if not subtitle_export or not subtitle_export[0]:
            raise ValueError("Provide SRT or ASS on the preview node before exporting subtitles.")
        ass, video, audio, full_script = subtitle_export
        root = Path(folder_paths.get_output_directory()).resolve()
        prefix = (root / filename_prefix).resolve()
        if not prefix.is_relative_to(root) or prefix == root:
            raise ValueError("Use a filename prefix inside ComfyUI's output directory.")
        folder, name, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, str(root))
        folder = Path(folder).resolve()
        if not folder.is_relative_to(root) or Path(name).name != name:
            raise ValueError("Invalid subtitle output path.")
        base = folder / f"{name}_{counter:05}_"
        files = []
        with tempfile.TemporaryDirectory(dir=folder) as directory:
            work = Path(directory)
            script = work / "captions.ass"
            if "MKV" in format:
                script.write_text(ass, encoding="utf-8-sig")
                source, duration, _, _ = _source(video, work)
                inputs, audio_map = _media_inputs(source, audio, work)
                _render(work, inputs, audio_map, duration, work / "mux.mkv", mkv=True, copy_video=True)
                files.append((work / "mux.mkv", Path(str(base)+".mkv")))
            if "ASS" in format:
                if full_script is not None:
                    ass = full_script()[0]
                if full_script is not None or not script.exists():
                    script.write_text(ass, encoding="utf-8-sig")
                files.append((script, Path(str(base)+".ass")))
            for src, dest in files:
                if dest.exists():
                    raise FileExistsError(f"Output already exists: {dest}")
                src.rename(dest)
        return ("\n".join(str(path.relative_to(root)) for _, path in files),)

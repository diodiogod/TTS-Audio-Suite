"""Preview and export dubbed videos with styled captions or a selectable MP4 track."""

import json
import os
from functools import lru_cache
import subprocess
import tempfile
import uuid
from pathlib import Path

from utils.ffmpeg_utils import FFmpegUtils
from utils.security.path_access import allowed_path
from utils.timing.subtitle_overlay import POSITIONS, make_ass, read_cues, shift_cues, write_srt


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


def _render(work, inputs, audio_map, duration, output, *, selectable=False, burn=False, copy_video=False):
    from comfy.model_management import throw_exception_if_processing_interrupted

    exe = FFmpegUtils.get_path()
    if not exe:
        raise RuntimeError("Install FFmpeg with libass to render subtitles.")
    args = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *inputs]
    if selectable:
        subtitle_index = inputs.count("-i")
        args += ["-f", "srt", "-i", "track.srt"]
    args += ["-map", "0:v:0", "-map", audio_map]
    if selectable:
        args += ["-map", f"{subtitle_index}:s:0", "-c:s", "mov_text", "-disposition:s:0", "default"]
    if copy_video:
        args += ["-c:v", "copy"]
    else:
        filters = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        if burn:
            filters.append("ass=captions.ass")
        args += ["-vf", ",".join(filters), "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p"]
    args += ["-c:a", "aac", "-b:a", "192k", "-t", str(duration), "-movflags", "+faststart", str(output)]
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
}


@lru_cache(maxsize=1)
def _fonts():
    """Read installed family names once. Fonts stay on the rendering host."""
    from PIL import ImageFont

    if os.name == "nt":
        roots = [Path(os.environ["WINDIR"]) / "Fonts",
                 Path(os.getenv("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"]
    else:
        roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
                 Path.home() / ".local/share/fonts", Path("/System/Library/Fonts"),
                 Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    families = set()
    for root in roots:
        for path in root.rglob("*"):
            if path.suffix.lower() in {".ttf", ".ttc", ".otf"}:
                try:
                    family = ImageFont.truetype(str(path), 16).getname()[0]
                    if family and "," not in family:
                        families.add(family)
                except (OSError, ValueError):
                    continue
    return sorted(families, key=str.casefold)


class SubtitleStyleNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "style"
    RETURN_TYPES = ("TTS_SUBTITLE_STYLE",)
    RETURN_NAMES = ("subtitle_style",)
    DESCRIPTION = "Design reusable burned-in captions. The browser sample approximates the server render."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"style_json": ("STRING", {
            "default": json.dumps(DEFAULT_STYLE), "fonts": _fonts(), "dynamicPrompts": False,
        })}}

    def style(self, style_json):
        options = json.loads(style_json)
        if not isinstance(options, dict):
            raise ValueError("Expected subtitle style settings.")
        if "margin" in options:  # Workflows saved before separate axis controls.
            options.setdefault("horizontal_margin", options["margin"])
            options.setdefault("vertical_margin", options["margin"])
        style = {k: options.get(k, v) for k, v in DEFAULT_STYLE.items()}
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


class SubtitleOverlayNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "overlay"
    RETURN_TYPES = ("VIDEO", "STRING", "STRING")
    RETURN_NAMES = ("video", "shifted_srt", "info")
    OUTPUT_NODE = True
    SEARCH_ALIASES = ["preview video", "captions", "subtitle delay", "SRT video", "karaoke", "dubbing preview"]
    DESCRIPTION = (
        "Preview a video without saving it. Optionally replace audio and add subtitles. "
        "Connect the video output to Save Video for a permanent file."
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
                    "tooltip": "Burn in only. Estimate by word length unless matching ASR word times are connected."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Replace the soundtrack starting at zero. Longer audio is trimmed to the video."}),
                "srt": ("STRING", {"multiline": True, "default": "", "dynamicPrompts": False,
                                   "tooltip": "Paste SRT or connect Adjusted_SRT from TTS SRT. Leave empty for plain video."}),
                "subtitle_style": ("TTS_SUBTITLE_STYLE", {"tooltip": "Connect Subtitle Style to customize burned-in captions."}),
                "asr_timing_data": ("STRING", {"forceInput": True,
                    "tooltip": "Optional word timestamps from ASR Transcribe for the same audio, before subtitle delay."}),
            },
        }

    def overlay(self, video, mode, delay_ms, highlight_words, audio=None, srt="", subtitle_style=None,
                asr_timing_data=None):
        import folder_paths
        from comfy_api.latest import InputImpl

        cues = read_cues(srt) if srt and srt.strip() else []
        delay = delay_ms / 1000
        shifted = shift_cues(cues, delay)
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
                    return {"ui": _preview(source), "result": (video, "", "Direct video preview")}

                visible = shift_cues(cues, delay, duration)
                if cues and not visible:
                    raise ValueError("No subtitles fall inside this video. Check SRT timestamps and delay_ms.")
                inputs = ["-protocol_whitelist", "file,pipe", "-i", str(source)]
                audio_map = "0:a:0?"
                info = []
                if audio is not None:
                    _write_audio(audio, work / "dub.wav")
                    inputs += ["-i", "dub.wav"]
                    audio_map = "1:a:0"
                    info.append("Replacement audio")

                selectable = bool(cues) and mode == "Selectable track"
                burn = bool(cues) and not selectable
                if cues:
                    info.append(f"{mode} · {len(visible)} visible cues · {delay_ms:+d} ms")
                if burn:
                    ass, matched, estimated = make_ass(
                        [c for c in cues if c.start_time + delay < duration], delay,
                        *video.get_dimensions(), **(subtitle_style or DEFAULT_STYLE),
                        highlight_words=highlight_words, asr_timing_data=asr_timing_data,
                    )
                    (work / "captions.ass").write_text(ass, encoding="utf8")
                    if highlight_words:
                        info.append(f"Word timing: {matched} cues matched ASR, {estimated} estimated.")
                if selectable:
                    (work / "track.srt").write_text(write_srt(visible), encoding="utf8")
                    info.append("Player styling. Custom styling and word highlighting require Burn in.")
                copy_video = copyable and not burn
                _render(work, inputs, audio_map, duration, output, selectable=selectable, burn=burn, copy_video=copy_video)
                info.append("Video stream copied" if copy_video else "Rendered H.264 preview")

            ui = _preview(output)
            if selectable:
                # Browsers generally ignore embedded mov_text. Supply cues to the native video widget too.
                ui["subtitle_cues"] = [(c.start_time, c.end_time, c.text) for c in visible]
            result = video if plain else InputImpl.VideoFromFile(str(output))
            return {"ui": ui, "result": (result, write_srt(shifted), "\n".join(info))}
        except Exception:
            output.unlink(missing_ok=True)
            raise

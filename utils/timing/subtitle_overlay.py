"""Time and style SRT cues for FFmpeg/libass subtitle previews."""

import html
import json
import math
import re
import unicodedata
from bisect import bisect_left

from utils.asr.srt_builder import _format_timestamp
from utils.timing.parser import SRTParseError, SRTParser, SRTSubtitle
from utils.timing.subtitle_effects import DEFAULT, animate, split_tokens


POSITIONS = [
    "bottom center",
    "bottom left",
    "bottom right",
    "middle center",
    "middle left",
    "middle right",
    "top center",
    "top left",
    "top right",
]


def read_cues(text):
    # The TTS parser's 50 ms to 30 s synthesis limits don't apply to video captions.
    cues = []
    for number, block in enumerate(
        re.split(r"\n[ \t]*\n+", text.lstrip("\ufeff").strip().replace("\r\n", "\n").replace("\r", "\n")), 1
    ):
        lines = block.strip().splitlines()
        if lines and lines[0].strip().isdigit():
            lines.pop(0)
        if len(lines) < 2 or not SRTParser.TIMESTAMP_PATTERN.fullmatch(lines[0].strip().replace(".", ",")):
            raise ValueError(f"Invalid SRT cue {number}. Expected a time range followed by subtitle text.")
        try:
            start, end = (SRTParser.parse_timestamp(t.strip()) for t in lines[0].split("-->"))
        except (ValueError, SRTParseError) as exc:
            raise ValueError(f"Invalid SRT times in cue {number}: {exc}") from exc
        if end <= start:
            raise ValueError(f"SRT cue {number} must end after it starts.")
        cues.append(SRTSubtitle(number, start, end, "\n".join(lines[1:]).strip()))
    return sorted(cues, key=lambda c: c.start_time)


def shift_cues(cues, delay, limit=math.inf):
    shifted = []
    for cue in cues:
        start = max(0, round(cue.start_time + delay, 3))
        end = min(limit, round(cue.end_time + delay, 3))
        if end > start:
            shifted.append(SRTSubtitle(len(shifted) + 1, start, end, cue.text))
    return shifted


def write_srt(cues):
    return "\n\n".join(
        f"{c.sequence}\n{_format_timestamp(c.start_time)} --> {_format_timestamp(c.end_time)}\n{c.text}"
        for c in cues
    )


def _color(value):
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", value.strip()):
        raise ValueError(f"Expected a six-digit color like #FFD54A, got {value!r}.")
    rgb = value.strip().lstrip("#")
    return rgb[4:] + rgb[2:4] + rgb[:2]


def _time(ticks):
    minutes, cs = divmod(ticks, 6000)
    return f"{minutes // 60}:{minutes % 60:02}:{cs // 100:02}.{cs % 100:02}"


def read_ass(script, delay):
    """Shift dialogue events without flattening authored styles, layers or override tags."""
    lines, cues, originals, seen = [], [], [], set()
    events = False

    def ticks(value):
        match = re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)\.(\d\d)", value.strip())
        if not match:
            raise ValueError(f"Invalid ASS timestamp {value!r}. Expected H:MM:SS.cc.")
        h, m, s, cs = map(int, match.groups())
        return max(0, ((h * 60 + m) * 60 + s) * 100 + cs + round(delay * 100))

    for line in script.lstrip("\ufeff \r\n\t").splitlines():
        key = line.strip().lower()
        if key.startswith("["):
            events = key == "[events]"
        original = key.startswith("comment:") and ",tts-source," in key
        if events and (key.startswith("dialogue:") or original):
            fields = line.split(":", 1)[1].split(",", 9)
            if len(fields) != 10:
                raise ValueError("Expected ASS v4+ dialogue fields including Start, End and Text.")
            a, b = map(ticks, fields[1:3])
            if not b:
                continue
            if b <= a:
                raise ValueError("ASS dialogue must end after it starts.")
            fields[1:3] = _time(a), _time(b)
            line = ("Comment:" if original else "Dialogue:") + ",".join(fields)
            text = (
                re.sub(r"\{[^}]*\}", "", fields[9]).replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ")
            )
            if original:
                originals.append(SRTSubtitle(len(originals) + 1, a / 100, b / 100, text))
            elif (a, b, text) not in seen:
                cues.append(SRTSubtitle(len(cues) + 1, a / 100, b / 100, text))
                seen.add((a, b, text))
        lines.append(line)
    if not cues:
        raise ValueError("No visible ASS dialogue. Check the [Events] section and delay.")
    return "\n".join(lines) + "\n", sorted(originals or cues, key=lambda c: c.start_time)


def _key(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _word_index(data):
    if not data or not data.strip():
        return []
    try:
        words = [
            (float(w["start"]), float(w["end"]), _key(w["text"]))
            for seg in json.loads(data)["segments"]
            for w in seg.get("words", [])
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Connect ASR Transcribe's asr_timing_data JSON with timestamps set to word.") from exc
    return sorted((a, b, key) for a, b, key in words if key and 0 <= a < b and math.isfinite(b))


def _spans(cue, tokens, words):
    """Prefer an exact cue match. Never assign timings from a different sentence."""
    start, end = cue.start_time, cue.end_time
    i = bisect_left(words, (max(0, start - 0.1),))
    keys = [_key(t.group()) for t in tokens]
    # ASR may group several unspaced characters into a word. Distribute only
    # that word's interval among its characters, retaining inter-word pauses.
    if len(tokens) == 1 and len(split_tokens(tokens[0].string)) > 1:
        text = keys[0]
        for j in range(i, len(words)):
            if words[j][0] >= end:
                break
            if words[j][1] <= start:
                continue
            offset, times = 0, []
            for a, b, key in words[j : j + len(text)]:
                if a >= end or not text.startswith(key, offset):
                    break
                a, b = max(a, start), min(b, end)
                times.extend(
                    (a + (b - a) * n / len(key), a + (b - a) * (n + 1) / len(key)) for n in range(len(key))
                )
                offset += len(key)
                if offset == len(text):
                    pieces = split_tokens(tokens[0].string)
                    if len(times) == len(pieces):
                        tokens[:] = pieces
                        return times, True
                    break
    while i < len(words) and words[i][0] < end:
        aligned = words[i : i + len(tokens)]
        if [w[2] for w in aligned] == keys and all(a < end and b > start for a, b, _ in aligned):
            return [(max(a, start), min(b, end)) for a, b, _ in aligned], True
        i += 1

    weights = [max(1, len(_key(t.group()))) for t in tokens]
    total = sum(weights)
    points = [start]
    for weight in weights:
        points.append(points[-1] + (end - start) * weight / total)
    return list(zip(points, points[1:])), False


def _escape(text):
    # Do not let pasted captions introduce ASS overrides, line breaks or drawings.
    return (
        text.replace("\\", "\\\u200b")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", r"\N")
        .replace("\x00", "")
    )


def make_ass(
    cues,
    delay,
    width,
    height,
    font,
    font_size,
    text_color,
    background_color,
    background_opacity,
    position,
    horizontal_margin,
    vertical_margin,
    highlight_words,
    highlight_color,
    asr_timing_data=None,
    bold=True,
    italic=False,
    underline=False,
    outline=1.5,
    shadow=0,
    effects=None,
    depth_3d=None,
):
    depth = depth_3d if depth_3d and depth_3d["enabled"] else None
    if depth and not effects:
        effects = dict(DEFAULT, entrance="None", exit="None", effect="Highlight" if highlight_words else "None")
    if not font.strip() or re.search(r"[,\r\n\x00]", font):
        raise ValueError("Enter a font family name without commas or line breaks.")
    fill, back, accent = map(_color, (text_color, background_color, highlight_color))
    alpha = round((1 - background_opacity) * 255)
    side, align = position.split()
    alignment = {"bottom": 0, "middle": 3, "top": 6}[side] + {"left": 1, "center": 2, "right": 3}[align]
    res_x = round(1080 * width / height)
    mx = round(res_x * horizontal_margin / 100)
    left = mx if align == "left" else 0
    right = mx if align == "right" else 0
    my = round(1080 * vertical_margin / 100) if side != "middle" else 0
    flags = ",".join("-1" if enabled else "0" for enabled in (bold, italic, underline))
    # A separate libass box layer keeps background padding independent of text shadow.
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font.strip()},{font_size},&H00{fill},&H00{fill},&H20000000,&H60000000,{flags},0,100,100,0,0,1,{outline},{shadow},{alignment},{left},{right},{my},1
Style: Box,{font.strip()},{font_size},&HFF{fill},&HFF{fill},&HFF000000,&H{alpha:02X}{back},{flags},0,100,100,0,0,4,0,8,{alignment},{left},{right},{my},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""
    lines = [header]
    words = _word_index(asr_timing_data) if highlight_words or effects else []
    matched = estimated = 0

    def emit(start, end, body, layer=1, style="Default"):
        a, b = (max(0, round((t + delay) * 100)) for t in (start, end))
        if b > a:
            lines.append(f"Dialogue: {layer},{_time(a)},{_time(b)},{style},,0,0,0,,{body}")

    for cue in cues:
        if cue.end_time + delay <= 0:
            continue
        text = html.unescape(re.sub(r"</?(?:[bius]|font)(?:\s[^>]*)?>", "", cue.text, flags=re.I))
        tokens = list(re.finditer(r"\S+", text)) if highlight_words or effects else []
        if effects and tokens:
            a, b = (max(0, round((t + delay) * 100)) for t in (cue.start_time, cue.end_time))
            lines.append(f"Comment: 0,{_time(a)},{_time(b)},Default,TTS-source,0,0,0,,{_escape(text)}")
            spans, exact = _spans(cue, tokens, words)
            if not exact:
                tokens = split_tokens(text)
                spans, _ = _spans(cue, tokens, [])
            matched += int(exact)
            estimated += int(not exact)
            animate(
                emit,
                _escape,
                cue,
                delay,
                tokens,
                spans,
                effects,
                font,
                font_size,
                bold,
                italic,
                res_x,
                side,
                align,
                left,
                right,
                my,
                fill,
                accent,
                back,
                alpha,
                outline,
                depth,
            )
            continue
        normal = _escape(text)
        if background_opacity:
            emit(cue.start_time, cue.end_time, normal, 0, "Box")
        if not tokens:
            emit(cue.start_time, cue.end_time, normal)
            continue
        spans, exact = _spans(cue, tokens, words)
        matched += int(exact)
        estimated += int(not exact)
        cursor = cue.start_time
        for token, (start, end) in zip(tokens, spans):
            start = max(cursor, start)
            if end <= start:
                continue
            emit(cursor, start, normal)
            body = (
                _escape(text[: token.start()])
                + r"{\1c&H"
                + accent
                + "&}"
                + _escape(token.group())
                + r"{\1c}"
                + _escape(text[token.end() :])
            )
            emit(start, end, body)
            cursor = end
        emit(cursor, cue.end_time, normal)
    return "\n".join(lines) + "\n", matched, estimated

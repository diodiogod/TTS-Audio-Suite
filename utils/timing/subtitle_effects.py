"""ASS animation presets and positioned text layout."""

import json
import math
import os
from functools import lru_cache
from pathlib import Path

from utils.timing.subtitle_depth import DepthLayers


@lru_cache(maxsize=1)
def font_index():
    """Read installed family names once. Fonts stay on the rendering host."""
    from PIL import ImageFont

    if os.name == "nt":
        roots = [
            Path(os.environ["WINDIR"]) / "Fonts",
            Path(os.getenv("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts",
        ]
    else:
        roots = [
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".fonts",
            Path.home() / ".local/share/fonts",
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library/Fonts",
        ]
    families = {}
    for root in roots:
        for path in root.rglob("*"):
            if path.suffix.lower() in {".ttf", ".ttc", ".otf"}:
                try:
                    family, face = ImageFont.truetype(str(path), 16).getname()
                    if family and "," not in family:
                        families.setdefault(family, {})[face.casefold()] = str(path)
                        # Windows reports Arial Black as the Black face of Arial.
                        # libass selects it by full name, so use that face for layout too.
                        if family == "Arial" and face.casefold() == "black":
                            families.setdefault("Arial Black", {})["regular"] = str(path)
                except (OSError, ValueError):
                    continue
    return families


# The browser consumes the same presets, ranges and choices as API clients.
DEFAULT = dict(
    entrance="Fade",
    in_ms=220,
    effect="Karaoke sweep",
    scale=100,
    bounce=0,
    glow=0,
    double_outline=False,
    gradient=False,
    particles=False,
    exit="Fade",
    out_ms=180,
)
PRESETS = {
    "Anime Opening": dict(entrance="Slide up", effect="Karaoke sweep", bounce=22, glow=55, particles=True),
    "Anime Ending": dict(entrance="Slide left", in_ms=520, effect="Float", glow=24, out_ms=500),
    "Neon": dict(effect="Pulse", glow=90, double_outline=True, scale=108),
    "Cinematic": dict(effect="None", in_ms=550, out_ms=450),
    "Social Media": dict(entrance="Pop", effect="Pop", scale=120, double_outline=True),
    "Karaoke Classic": {},
    "Typewriter": dict(entrance="None", effect="Typewriter"),
    "Comic Book": dict(entrance="Pop", effect="Spin", scale=122, double_outline=True, gradient=True),
    "Wave": dict(effect="Wave", glow=30, gradient=True),
    "Stardust": dict(effect="Arc", gradient=True, particles=True, exit="Dissolve", out_ms=460),
}
TRANSITIONS = ["None", "Fade", "Slide up", "Slide down", "Slide left", "Slide right", "Pop"]
CHOICES = {
    "entrance": TRANSITIONS,
    "exit": TRANSITIONS + ["Dissolve"],
    "effect": [
        "None",
        "Highlight",
        "Karaoke sweep",
        "Pop",
        "Bounce",
        "Float",
        "Pulse",
        "Typewriter",
        "Wave",
        "Spin",
        "Arc",
    ],
}
RANGES = {"in_ms": [0, 2000], "out_ms": [0, 2000], "scale": [100, 150], "bounce": [0, 80], "glow": [0, 100]}


class SubtitleEffectsNode:
    CATEGORY = "TTS Audio Suite/Video"
    FUNCTION = "effects"
    RETURN_TYPES = ("TTS_SUBTITLE_FX",)
    RETURN_NAMES = ("subtitle_fx",)
    DESCRIPTION = (
        "Animate SRT in Preview Video. Use ASR word times when available or infer them from each cue. "
        "Letter timing is estimated. Connect to Burn in or export ASS/MKV."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "effects_json": (
                    "STRING",
                    {
                        "default": json.dumps(DEFAULT),
                        "presets": PRESETS,
                        "choices": CHOICES,
                        "ranges": RANGES,
                        "dynamicPrompts": False,
                    },
                )
            }
        }

    def effects(self, effects_json):
        raw = json.loads(effects_json)
        if not isinstance(raw, dict):
            raise ValueError("Expected subtitle effects settings.")
        result = {k: raw.get(k, v) for k, v in DEFAULT.items()}
        for k, values in CHOICES.items():
            if result[k] not in values:
                raise ValueError(f"Unknown subtitle {k}.")
        for k, (low, high) in RANGES.items():
            result[k] = int(result[k])
            if not low <= result[k] <= high:
                raise ValueError(f"Invalid subtitle effect {k}.")
        return (result,)


def split_tokens(text):
    import re

    # Give unspaced CJK text a progression even without a language-specific tokenizer.
    cjk = r"\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
    return list(re.finditer(f"[{cjk}][、。！？]*|[^\\s{cjk}]+", text))


def _letters(text):
    try:
        import regex

        return regex.findall(r"\X", text)
    except ImportError:
        import unicodedata

        units = []
        for c in text:
            if units and (unicodedata.combining(c) or c in "\u200d\ufe0f" or units[-1].endswith("\u200d")):
                units[-1] += c
            else:
                units.append(c)
        return units


@lru_cache(maxsize=32)
def _metrics(family, size, bold, italic):
    from PIL import ImageFont

    fonts = font_index()
    faces = fonts.get(family) or fonts.get("DejaVu Sans") or fonts.get("Arial")
    if not faces:
        return ImageFont.load_default(size=max(8, round(size * 0.85)))

    def score(face):
        return (
            ("bold" in face) != bold,
            ("italic" in face or "oblique" in face) != italic,
            face not in ("regular", "normal", "book"),
        )

    face = faces[min(faces, key=score)]
    # libass fits the font ascent + descent to the requested ASS size.
    height = sum(ImageFont.truetype(face, 1000).getmetrics())
    return ImageFont.truetype(face, max(1, round(size * 1000 / height)))


def _layout(cue, tokens, spans, metrics, width):
    rows, row, used, last = [], [], 0, 0
    for token, (start, end) in zip(tokens, spans):
        gap = cue[last : token.start()]
        last = token.end()
        value = token.group()
        w = metrics.getlength(value)
        space = metrics.getlength(" ") if gap else 0
        if row and ("\n" in gap or used + space + w > width):
            rows.append((row, used))
            row, used = [], 0
        if row:
            used += space
        row.append((value, used, w, start, end))
        used += w
    if row:
        rows.append((row, used))
    return rows


def _mix(a, b, ratio):
    return "".join(
        f"{round(int(a[i : i + 2], 16) * (1 - ratio) + int(b[i : i + 2], 16) * ratio):02X}" for i in (0, 2, 4)
    )


def _motion(kind, amount, distance):
    dx, dy = {"Slide left": (1, 0), "Slide right": (-1, 0), "Slide up": (0, 1), "Slide down": (0, -1)}.get(
        kind, (0, 0)
    )
    return dx * amount * distance, dy * amount * distance


def animate(
    emit,
    escape,
    cue,
    delay,
    tokens,
    spans,
    fx,
    font,
    size,
    bold,
    italic,
    width,
    side,
    align,
    left,
    right,
    margin,
    fill,
    accent,
    back,
    alpha,
    outline,
    depth=None,
):
    """Compose ASS events in frame coordinates. Motion does not reflow neighboring words."""
    metrics = _metrics(font, size, bold, italic)
    available = width - left - right
    # A long unbroken word must still fit on a portrait frame.
    widest = max(metrics.getlength(t.group()) for t in tokens)
    if widest > available:
        size *= available / widest
        metrics = _metrics(font, size, bold, italic)
    text = tokens[0].string
    rows = _layout(text, tokens, spans, metrics, available)
    height = size * 1.12
    block = len(rows) * height
    y0 = {"top": margin, "middle": (1080 - block) / 2, "bottom": 1080 - margin - block}[side]
    start, end = cue.start_time, cue.end_time
    duration = end - start
    enter = min(duration / 2, fx["in_ms"] / 1000) if fx["entrance"] != "None" else 0
    leave = min(duration / 2, fx["out_ms"] / 1000) if fx["exit"] != "None" else 0
    first, last = start + enter, end - leave
    effect = fx["effect"]
    sweep = effect == "Karaoke sweep"
    dissolve = fx["exit"] == "Dissolve" and leave > 0
    per_letter = dissolve or effect in ("Wave", "Typewriter", "Arc") or fx["gradient"]
    lettering = DepthLayers(depth, outline, per_letter, effect != "None" or enter or leave) if depth else None
    stops = [max(start, -delay), first, last, end]

    def frame(t, x, y, a, b, power, letter):
        intro = max(0, (first - t) / enter) if enter else 0
        outro = max(0, (t - last) / leave) if leave else 0
        dx, dy = _motion(fx["entrance"], intro, size)
        ex, ey = _motion(fx["exit"], outro, size)
        x, y = x + dx - ex, y + dy - ey
        scale = 100 - 35 * ((intro if fx["entrance"] == "Pop" else 0) + (outro if fx["exit"] == "Pop" else 0))
        if dissolve and letter >= 0:
            x += math.sin(letter * 2.4) * size * 0.42 * outro
            y -= (1 + math.cos(letter * 1.37) * 0.55) * size * outro
            scale *= 1 - 0.75 * outro
        angle = lettering.roll if lettering and letter >= 0 else 0
        if power and b > a:
            p = min(1, max(0, (t - a) / (b - a)))
            pulse = math.sin(math.pi * p)
            lift = max(fx["bounce"], {"Bounce": 32, "Float": 14, "Wave": 28, "Arc": 58}.get(effect, 0))
            y -= lift * pulse
            if effect == "Arc":
                x += math.sin(2 * math.pi * p) * size * 0.25
            if effect == "Spin":
                angle += 18 * pulse * (-1 if letter % 2 else 1)
            scale += pulse * max(fx["scale"] - 100, 16 if effect == "Pop" else 0)
        return round(x), round(y), round(scale), round(angle), round(255 * max(intro, outro))

    def draw(body, x, y, a, b, color, index, word_width=0, box=False):
        begin = max(start, -delay, a if effect == "Typewriter" and not box else start)
        if begin >= end:
            return
        moving = not box and (
            fx["bounce"]
            or fx["scale"] != 100
            or effect in ("Pop", "Bounce", "Float", "Pulse", "Spin", "Wave", "Arc")
        )
        points = stops + [begin]
        if not box and (moving or effect not in ("None", "Typewriter")):
            points.extend([a, b])
        if moving:
            steps = 6 if effect == "Arc" else 2
            points += [a + (b - a) * i / steps for i in range(1, steps)]
        points = sorted({t for t in points if begin <= t <= end})
        for u, v in zip(points, points[1:]):
            ms = (round((v + delay) * 100) - round((u + delay) * 100)) * 10
            if ms <= 0:
                continue
            x1, y1, s1, r1, f1 = frame(u, x, y, a, b, moving, index)
            x2, y2, s2, r2, f2 = frame(v, x, y, a, b, moving, index)
            pos = rf"\pos({x1},{y1})" if (x1, y1) == (x2, y2) else rf"\move({x1},{y1},{x2},{y2},0,{ms})"
            if box:
                f1, f2 = [round(alpha + (255 - alpha) * f / 255) for f in (f1, f2)]
            common = rf"\an5\q2{pos}\fs{size:.2f}\fscx{s1}\fscy{s1}\frz{r1}\alpha&H{f1:02X}&"
            if (s1, r1, f1) != (s2, r2, f2):
                common += rf"\t(0,{ms},\fscx{s2}\fscy{s2}\frz{r2}\alpha&H{f2:02X}&)"

            def layer(n, tags, dx=0, dy=0):
                base = common
                if dx or dy:
                    offset = (
                        rf"\pos({x1 + dx:g},{y1 + dy:g})"
                        if (x1, y1) == (x2, y2)
                        else rf"\move({x1 + dx:g},{y1 + dy:g},{x2 + dx:g},{y2 + dy:g},0,{ms})"
                    )
                    base = common.replace(pos, offset)
                emit(u, v, "{" + base + tags + "}" + body, n)

            if box:
                layer(0, rf"\bord0\shad0\1c&H{back}&\p1")
                continue
            if lettering:
                if not (f1 or f2):
                    common = common.replace(r"\alpha&H00&", "")
                common += lettering.tilt
            active = a <= u < b and effect not in ("None", "Typewriter")
            ink = accent if (active and not sweep) or (sweep and u >= b) else color
            if fx["glow"] or fx["double_outline"]:
                if fx["glow"]:
                    glow = fx["glow"] * (0.16 if active else 0.08)
                    layer(1, rf"\bord{outline + glow / 2:.1f}\blur{glow:.1f}\shad0\3c&H{accent}&\1c&H{accent}&")
                if fx["double_outline"]:
                    layer(2, rf"\bord{outline + 3}\shad0\3c&H{accent}&")
            if lettering:
                lettering.draw(
                    layer,
                    ink,
                    (active and not sweep) or (sweep and u >= b),
                    y1,
                    y2,
                    size * s1 / 100,
                    size * s2 / 100,
                    ms,
                )
            else:
                layer(3, rf"\1c&H{ink}&")
            if active and sweep:
                # Sweep across each word, including when motion splits the word into several events.
                sweep_from = x1 - word_width * s1 / 200 + word_width * s1 / 100 * (u - a) / (b - a)
                sweep_to = x2 - word_width * s2 / 200 + word_width * s2 / 100 * (v - a) / (b - a)
                layer(
                    6,
                    rf"\1c&H{accent}&\bord0\shad0\clip(0,0,{round(sweep_from)},1080)"
                    rf"\t(0,{ms},\clip(0,0,{round(sweep_to)},1080))",
                )

    index = 0
    for row_idx, (row, row_width) in enumerate(rows):
        y = y0 + (row_idx + 0.5) * height
        x0 = {"left": left, "center": (width - row_width) / 2, "right": width - right - row_width}[align]
        if alpha < 255:
            w, h = round(row_width + 16), round(height + 6)
            draw(f"m 0 0 l {w} 0 {w} {h} 0 {h}", x0 + row_width / 2, y, start, end, back, -1, box=True)
        if (
            lettering
            and effect == "None"
            and not (per_letter or fx["particles"] or fx["bounce"] or fx["scale"] != 100)
        ):
            # Static 3D text needs only one stack per line, regardless of its word count.
            value = "".join(
                (" " if i and off > row[i - 1][1] + row[i - 1][2] else "") + word
                for i, (word, off, *_) in enumerate(row)
            )
            draw(escape(value), x0 + row_width / 2, y, start, end, fill, 0)
            continue
        for value, offset, w, a, b in row:
            letters = _letters(value) if per_letter else [value]
            lengths = [metrics.getlength(c) for c in letters]
            factor = w / max(0.01, sum(lengths))
            xx = x0 + offset
            for j, (letter, length) in enumerate(zip(letters, lengths)):
                word_width = length * factor
                x = xx + word_width / 2
                xx += word_width
                lo, hi = a, b
                if effect in ("Typewriter", "Wave", "Arc"):
                    unit = (b - a) / len(letters)
                    lo = a + j * unit
                    hi = min(end, lo + max(unit, 0.22)) if effect != "Typewriter" else b
                color = _mix(fill, accent, (x - x0) / max(1, row_width)) if fx["gradient"] else fill
                draw(escape(letter), x, y, lo, hi, color, index, word_width)
                if dissolve:
                    # Flash a small shard as the letter separates from the baseline.
                    dx = round(math.sin(index * 2.4) * size)
                    dy = round((1.6 + math.cos(index * 1.37)) * size)
                    shard = rf"\an5\move({round(x)},{round(y)},{round(x) + dx},{round(y) - dy})\fad(45,{round(leave * 700)})\1c&H{accent}&\bord0\shad0\p1"
                    emit(last, end, "{" + shard + "}m 0 -4 l 3 0 0 4 -3 0", 7)
                index += 1
            if fx["particles"]:
                for i in range(5):
                    px = round(x0 + offset + w * (i + 1) / 6)
                    py = round(y - size * 0.3)
                    finish = min(end, a + 0.35 + 0.04 * i)
                    travel = round(size * (0.6 + 0.2 * (i % 3)))
                    tags = rf"\an5\move({px},{py},{px + (i - 2) * 14},{py - travel})\fad(35,210)\1c&H{accent}&\bord0\shad0\p1"
                    emit(a, finish, "{" + tags + "}m 0 -6 l 2 -2 6 0 2 2 0 6 -2 2 -6 0 -2 -2", 7)

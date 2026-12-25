"""Bounded ASS layers for extruded, beveled and metallic lettering."""

import math
import re


DEFAULT_DEPTH = {
    "enabled": False,
    "depth": 12,
    "direction": 45,
    "color": "#b84327",
    "bevel": 1.5,
    "finish": "Matte",
    "tilt_x": 0,
    "tilt_y": 0,
    "light": 225,
}

# Face, upper reflection, horizon shade, lower reflection. Shared with the live sample.
FINISHES = {
    "Matte": [],
    "Neon": [],
    "Gold": ["#ffcf5c", "#fff7ca", "#e08212", "#ffe696"],
    "Silver": ["#c0c8d4", "#ffffff", "#78859b", "#e2ebfa"],
    "Chrome": ["#88b3ec", "#f6ffff", "#23365a", "#acdbff"],
}


def validate_depth(options):
    if not isinstance(options, dict):
        raise ValueError("Expected 3D subtitle settings.")
    values = {k: options.get(k, v) for k, v in DEFAULT_DEPTH.items()}
    if not isinstance(values["enabled"], bool) or values["finish"] not in FINISHES:
        raise ValueError("Invalid 3D subtitle finish or toggle.")
    if not re.fullmatch("#[a-fA-F0-9]{6}", str(values["color"])):
        raise ValueError("Depth color must be #RRGGBB.")
    for key, low, high in (
        ("depth", 0, 26),
        ("bevel", 0, 5),
        ("tilt_x", -35, 35),
        ("tilt_y", -35, 35),
        ("direction", 0, 360),
        ("light", 0, 360),
    ):
        values[key] = float(values[key])
        if not low <= values[key] <= high:
            raise ValueError(f"Invalid 3D subtitle {key}.")
    return values


def _blend(a, b, t):
    """Interpolate CSS colors and return ASS byte order."""
    return "".join(f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02X}" for i in (5, 3, 1))


def _color(rgb):
    return rgb[5:7] + rgb[3:5] + rgb[1:3]


class DepthLayers:
    """Precompute the side walls, rim and face material once per cue."""

    def __init__(self, settings, outline, compact, animated=False):
        angle = math.radians(settings["direction"])
        light = math.radians(settings["light"])
        depth = settings["depth"]
        finish = settings["finish"]
        neon = finish == "Neon"
        metal = bool(FINISHES[finish])
        self.tilt = rf"\frx{settings['tilt_x']:g}\fry{settings['tilt_y']:g}"
        self.roll = 4 if neon else 0
        self.layers = []
        self.face_tags = ""
        self.face_offset = (0, 0)
        dx, dy = round(depth * math.cos(angle)), round(depth * math.sin(angle))
        # Sample every pixel of the dominant axis for stills. Skip repeated offsets
        # on moving pieces, where every extra copy also needs its own motion tags.
        steps = max(abs(dx), abs(dy))
        count = min(steps, 4 if compact else 8 if animated else steps)
        wall = settings["color"]
        bevel = settings["bevel"]
        if neon:
            self.layers.append((dx * 0.375, dy * 0.5, r"\1c&HFF327D&\3c&HFF328A&\bord10\blur17\shad0"))
        elif metal and count:
            self.layers.append((3, dy, r"\1c&H1B090F&\3c&H2D1735&\bord6\blur7\shad0"))
        elif count:
            # A continuous silhouette behind the whole extrusion, not a border
            # around each individual slice of the colored ramp.
            for n in range(count, -1, -1):
                self.layers.append(
                    (
                        round(dx * n / count),
                        round(dy * n / count),
                        rf"\1c&H3E8BFF&\3c&H3E1816&\bord{outline + 3:g}",
                    )
                )
            self.face_tags = r"\3c&H3E1816&"

        front = "#f59f43" if finish == "Gold" else "#d7ebff"
        # Carry the chosen wall color into the rim while preserving the warm lit edge.
        if not metal:
            front = "#ffb241"
        # Changing the light rotates the bright end of the side-wall gradient.
        if math.cos(angle - light) > 0.001 and not neon:
            front, wall = wall, front
        for n in range(count, -1, -1) if count else ():
            t = n / count
            x, y = round(dx * t), round(dy * t)
            if neon:
                rim = _blend("#66fbff", "#df53ff", t if math.sin(light) < 0 else 1 - t)
                tags = rf"\1c&H{_color(wall)}&\3c&H{rim}&\bord{max(1, bevel):g}"
            else:
                color = _blend(front, wall, t)
                edge = "2D1735" if finish == "Gold" else "422114" if metal else color
                stroke = 1 if metal else 0
                if count < steps:
                    stroke = max(stroke, (steps / count - 1) * 0.65)
                    edge = color
                tags = rf"\1c&H{color}&\3c&H{edge}&\bord{stroke:.2f}"
            self.layers.append((x, y, tags + r"\shad0"))
        if neon:
            self.layers.append((0, 0, rf"\1c&H572508&\3c&H371807&\bord{outline + 3:g}\shad0"))
            self.face_tags = r"\3c&HEFFF51&"
        if bevel:
            bx, by = bevel * math.cos(light), bevel * math.sin(light)
            if metal:
                shine, shade = ("BAF4FF", "192878") if finish == "Gold" else ("FFFFFF", "563221")
                self.layers.append((bx, by, rf"\1c&H{shine}&\3c&H{shine}&\bord{outline:g}\shad0"))
                self.face_tags = rf"\3c&H{shade}&"
                self.face_offset = (-bx / 2, -by / 2)
            elif not neon:
                for sign, color in ((-1, "1C1010"), (1, "F1FBFF")):
                    self.layers.append((sign * bx, sign * by, rf"\shad0\1c&H{color}&\3c&H{color}&"))

        self.palette = FINISHES[finish]
        self.reverse = math.sin(light) > 0
        self.strips = 8 if compact else 16 if animated else 62

    def draw(self, layer, ink, highlighted, y1, y2, size1, size2, ms):
        for dx, dy, tags in self.layers:
            layer(3, tags, dx, dy)
        metallic = self.palette and not highlighted
        face = ("27A1F3" if self.palette == FINISHES["Gold"] else _color(self.palette[0])) if metallic else ink
        layer(4, rf"\1c&H{face}&" + self.face_tags + (r"\shad0" if self.layers else ""), *self.face_offset)
        if not metallic:
            return
        # The two gradients meet at a sharp reflection line. Clip in script
        # coordinates, tracking the caption's position and scale during motion.
        count = min(self.strips, max(2, round(max(size1, size2) * 0.7)))

        def clip(y, size, i):
            top = y + size * (i / count - 0.5) * 62 / 89
            bottom = y + size * ((i + 1) / count - 0.5) * 62 / 89
            return rf"\clip(0,{round(top)},65535,{round(bottom)})"

        for i in range(count):
            k = (count - 1 - i if self.reverse else i) * 62 / count
            if k < 32:
                color = _blend(self.palette[0], self.palette[1], k / 32)
            else:
                color = _blend(self.palette[2], self.palette[3], (k - 32) / 29)
            first, last = clip(y1, size1, i), clip(y2, size2, i)
            tags = rf"\bord0\shad0\1c&H{color}&{first}"
            if first != last:
                tags += rf"\t(0,{ms},{last})"
            layer(5, tags)

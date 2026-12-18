"""Protect explicit native bracket cues while the Suite parses an Audio.cpp prompt."""

import re


_ESCAPED_BRACKETS = re.compile(r"\\(\[[^\[\]\r\n]+\])")


class AudioCppPromptEscapes:
    def __init__(self, text: str):
        self.text = text
        self._literals: dict[int, str] = {}
        if "\\[" not in text:
            return

        # One unused private-use character per distinct cue keeps it atomic
        # through the shared text chunker, even if the cue contains spaces.
        occupied = set(text)
        markers = (char for char in map(chr, range(0xF0000, 0xFFFFE)) if char not in occupied)
        by_literal: dict[str, str] = {}

        def protect(match: re.Match) -> str:
            literal = match[1]
            if literal not in by_literal:
                marker = next(markers, None)
                if marker is None:
                    raise ValueError("Too many distinct escaped tags in the Audio.cpp prompt.")
                by_literal[literal] = marker
                self._literals[ord(marker)] = literal
            return by_literal[literal]

        self.text = _ESCAPED_BRACKETS.sub(protect, text)

    def restore(self, text: str, *, keep_escape: bool = False) -> str:
        if not self._literals:
            return text
        return text.translate(
            {marker: "\\" + literal for marker, literal in self._literals.items()}
            if keep_escape else self._literals
        )

    def restore_position(self, text: str, position: int) -> int:
        """Account for expanded cues before a Suite audio edit's text position."""
        prefix = text[:position]
        return position + len(self.restore(prefix)) - len(prefix)

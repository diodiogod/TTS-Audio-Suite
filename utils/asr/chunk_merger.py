"""Join adjacent ASR windows, keeping transcript and word timings in sync."""
import re
from difflib import SequenceMatcher

from utils.asr.types import ASRSegment, ASRWord

# Treat unspaced East Asian characters individually. Keep original character
# positions so trimming never requires reconstructing punctuation from tokens.
_TOKEN = re.compile(r"[一-鿿㐀-䶿ぁ-ヿ가-힣]|(?:(?![一-鿿㐀-䶿ぁ-ヿ가-힣])[^\W_])+")
_SEPARATORS = " \t\r\n.,!?;:…。！？，、；："


def _letters(text):
    return "".join(c for c in text if c.isalnum()).casefold()


def _aligned_prefix(previous, incoming, text):
    # PR #410: require time overlap for every word and 60% for the phrase.
    if not previous or not incoming or incoming[0].start >= previous[-1].end:
        return 0, 0
    for count in range(min(len(previous), len(incoming)), 0, -1):
        if previous[-count].end <= incoming[0].start:
            continue
        if count == 1 and (previous[-1].start != incoming[0].start or previous[-1].end != incoming[0].end):
            continue
        end = incoming[count - 1].end
        shared = min(previous[-1].end, end) - max(previous[-count].start, incoming[0].start)
        if shared < 0.6 * (end - incoming[0].start):
            continue
        if not all(
            _letters(left.text) == _letters(right.text)
            and max(left.start, right.start) < min(left.end, right.end)
            for left, right in zip(previous[-count:], incoming)
        ):
            continue

        aligned = [_letters(w.text) for w in incoming]
        if not all(aligned) or _letters(text) != "".join(aligned):
            break
        if count == len(incoming):
            return len(text), count
        prefix = "".join(aligned[:count])
        length = 0
        for index, char in enumerate(text):
            if char.isalnum():
                length += len(char.casefold())
            if length == len(prefix):
                return index + 1, count
            if length > len(prefix):
                break
        break
    return 0, 0


def _text_prefix(previous, text, overlap, min_words):
    # Without timings, only compare the suffix/prefix that could plausibly fit.
    left = [m.group().casefold() for m in _TOKEN.finditer(previous)]
    matches = list(_TOKEN.finditer(text))
    right = [m.group().casefold() for m in matches]
    limit = min(len(left), len(right), max(1, int(overlap * 8)))
    for count in range(limit, min_words - 1, -1):
        a, b = left[-count:], right[:count]
        if count == 2 and min_words > 1:
            # Short standalone phrases such as "Go now! Go now!" are ambiguous.
            if min(len(left), len(right)) == 2 or sum(map(len, a)) < 8:
                continue
        if len(set(a)) == 1 and min_words > 1:
            continue
        if a != b:
            # Allow one minor spelling difference only with ample exact context.
            different = [(x, y) for x, y in zip(a, b) if x != y]
            if count < 5 or len(different) != 1:
                continue
            x, y = different[0]
            if min(len(x), len(y)) < 4 or SequenceMatcher(None, x, y).ratio() < 0.88:
                continue
        return matches[count - 1].end()
    return 0


class Transcript:
    """Accumulate word segments or plain text, never matching across a silent chunk."""

    def __init__(self, min_words=2):
        self.parts = []
        self.segments = []
        self._last_text = ""
        self._last_segments = []
        self._min_words = min_words

    def add(self, text, segments, overlap):
        text = (text or "").strip()
        cut = count = 0
        if overlap > 0 and text and self._last_text:
            if segments or self._last_segments:
                cut, count = _aligned_prefix(self._last_segments, segments, text)
            else:
                cut = _text_prefix(self._last_text, text, overlap, self._min_words)
        if cut:
            tail = text[cut:]
            text = tail.lstrip(_SEPARATORS)
            # A chunk-final period can be an artificial sentence break. The
            # continuing chunk has the context to supply the comma instead.
            if text and tail.startswith(",") and self.parts[-1].endswith("."):
                self.parts[-1] = self.parts[-1][:-1] + ","
            segments = segments[count:]
        self._last_text = text
        self._last_segments = segments
        if text:
            self.parts.append(text)
        self.segments.extend(segments)

    def add_words(self, text, words: list[ASRWord], overlap):
        self.add(text, [ASRSegment(w.start, w.end, w.text, words=[w]) for w in words], overlap)

    @property
    def text(self):
        return " ".join(self.parts)

    def add_turns(self, turns, overlap):
        """Keep speaker labels outside matching and never splice different speakers."""
        if overlap > 0 and turns and self._last_segments:
            left, right = self._last_segments[-1], turns[0]
            if left.speaker == right.speaker:
                if left.words or right.words:
                    cut, count = _aligned_prefix(left.words, right.words, right.text)
                else:
                    cut = _text_prefix(left.text, right.text, overlap, self._min_words)
                    count = 0
                if cut:
                    original = right.text
                    right.text = original[cut:].lstrip(_SEPARATORS)
                    right.words = right.words[count:]
                    if not right.text:
                        turns = turns[1:]
                    elif right.words:
                        right.start = right.words[0].start
                    else:
                        right.start += (right.end - right.start) * cut / len(original)
        self._last_segments = turns
        self.segments.extend(turns)

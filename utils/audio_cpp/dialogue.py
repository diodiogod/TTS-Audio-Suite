"""Model-specific request formats for Audio.cpp native dialogue."""

import json
from collections.abc import Mapping


DIALOGUE_STATUSES = {"supported", "experimental"}
_FISH_AUDIO_FIELDS = {"fish_audio": "audio", "fish_drama3": "audio_path"}
REFERENCE_OPTIONS = {
    "vibevoice": {"voice_samples", "vibevoice.voice_samples"},
    "fish_audio": {"multi_reference_cond"},
    "fish_drama3": {"multi_reference_cond", "references"},
    "moss_ttsd": {"voice_samples", "moss_ttsd.voice_samples", "reference_text", "moss_ttsd.reference_text"},
}


def reference_transcript(voice_ref):
    if not isinstance(voice_ref, Mapping):
        return ""
    return str(
        voice_ref.get("reference_text") or voice_ref.get("prompt_text") or voice_ref.get("text") or ""
    ).strip()


def format_dialogue(family, turns):
    """Convert Suite-local, one-based speaker numbers into upstream tags."""
    if family == "vibevoice":
        return "\n".join(f"Speaker {speaker}: {line}" for speaker, line in turns)
    if family == "moss_ttsd":
        return " ".join(f"[S{speaker}] {line}" for speaker, line in turns)
    return " ".join(f"<|speaker:{speaker - 1}|>{line}" for speaker, line in turns)


def validate_dialogue_reference(family, has_audio, transcript, speaker):
    if family != "moss_ttsd" and not has_audio:
        raise ValueError(f"audio.cpp {family} requires reference audio for {speaker} in Native Multi-Speaker mode.")
    if has_audio and family != "vibevoice" and not transcript:
        raise ValueError(
            f"audio.cpp {family} requires a matching reference transcript for {speaker} "
            "in Native Multi-Speaker mode. Use a character voice with audio and its transcript."
        )


def build_reference_options(family, references):
    for index, (path, transcript) in enumerate(references, start=1):
        validate_dialogue_reference(family, bool(path), transcript, f"Speaker {index}")

    if family in _FISH_AUDIO_FIELDS:
        audio_field = _FISH_AUDIO_FIELDS[family]
        items = [
            {
                audio_field: path,
                # Unlike S2 Pro, Drama 3 assigns untagged reference text to Speaker 0.
                "text": f"<|speaker:{index}|> {transcript}" if family == "fish_drama3" else transcript,
            }
            for index, (path, transcript) in enumerate(references)
        ]
        return {"multi_reference_cond": json.dumps(items, ensure_ascii=False)}

    paths = [path or "" for path, _ in references]
    if not any(paths):
        return {}  # MOSS-TTSD can create voices for the entire cast.
    if any("," in path for path in paths):
        raise ValueError(
            f"audio.cpp {family} uses commas to separate reference WAV paths. "
            "Move the WAV or connect the audio directly."
        )
    result = {"voice_samples": ",".join(paths)}
    if family == "moss_ttsd":
        result["reference_text"] = format_dialogue(
            family, [(index, transcript) for index, (path, transcript) in enumerate(references, 1) if path]
        )
    return result

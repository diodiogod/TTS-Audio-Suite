import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PATH = ROOT / "nodes/higgs_audio_v3/higgs_audio_v3_processor.py"
spec = importlib.util.spec_from_file_location("higgs_v3_multiline_test", PATH)
processor_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(processor_module)
normalize = processor_module.normalize_multiline_speaker_tags


@pytest.mark.unit
def test_multiline_speaker_and_delivery_tags_follow_their_dialogue():
    parser = processor_module.character_parser
    parser.set_available_characters(["narrator", "speaker_1", "speaker_2", "speaker_5"])
    parser.reset_session_cache()
    text = """[pause:1s]

[Speaker_1]
<|emotion:affection|>
Hello!

[Speaker_2]
<|emotion:pride|><|prosody:speed_slow|>
My turn.

[pause:2s]

[Speaker_5]
Welcome back.
"""
    segments = parser.parse_text_segments(normalize(text), engine_type="higgs_audio_v3")
    assert [(segment.character, segment.text) for segment in segments] == [
        ("narrator", "[pause:1s]"),
        ("speaker_1", "<|emotion:affection|> Hello!"),
        ("speaker_2", "<|emotion:pride|><|prosody:speed_slow|> My turn."),
        ("narrator", "[pause:2s]"),
        ("speaker_5", "Welcome back."),
    ]


@pytest.mark.unit
@pytest.mark.parametrize("text", [
    "[Speaker_1] Already on one line.\n[Speaker_2] Next.",
    "[pause:1s]\n[Speaker_1] Hello.",
    "[Speaker_1]\n\nA separate paragraph.",
    "[Speaker_1]\n[pause:1s]\nHello.",
])
def test_existing_line_and_pause_boundaries_are_preserved(text):
    assert normalize(text) == text


@pytest.mark.unit
def test_normalization_is_idempotent():
    text = "[Speaker_1]\n<|emotion:affection|>\nHello!"
    assert normalize(normalize(text)) == normalize(text)

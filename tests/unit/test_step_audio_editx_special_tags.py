import pytest

from utils.text.step_audio_editx_special_tags import parse_edit_tags_with_iterations


@pytest.mark.unit
@pytest.mark.parametrize("source", [
    "<restore:1@2> Hello world",
    "<emotion:happy:3> <restore:1@2> Hello world",
    "Hello world <emotion:happy:3> <restore:1@2>",
])
def test_restore_keeps_its_reference_iteration(source):
    clean_text, tags = parse_edit_tags_with_iterations(source)
    assert clean_text == "Hello world"
    assert [tag.position for tag in tags if tag.edit_type == "restore"] == [2]


@pytest.mark.unit
@pytest.mark.parametrize("source, expected_prefixes", [
    ("Hello <Laughter> world", ["Hello"]),
    ("Hello <emotion:happy> world <Laughter|Sigh> test", ["Hello world", "Hello world"]),
    ("Hello <Laughter> <emotion:happy> world", ["Hello"]),
    ("Hello <emotion:happy> <Laughter> world", ["Hello"]),
    ("<emotion:happy> Hello <Laughter> world", ["Hello"]),
])
def test_paralinguistic_tags_stay_at_word_boundaries(source, expected_prefixes):
    clean_text, tags = parse_edit_tags_with_iterations(source)
    prefixes = [clean_text[:tag.position] for tag in tags if tag.edit_type == "paralinguistic"]
    assert prefixes == expected_prefixes

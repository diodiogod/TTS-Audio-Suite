from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from engines.adapters.asr_qwen3_adapter import Qwen3ASREngineAdapter
from utils.asr.types import ASRRequest, asr_result_to_dict


pytestmark = pytest.mark.unit


def _chunk(text, *words):
    times = [SimpleNamespace(text=w, start_time=s, end_time=e) for w, s, e in words]
    return SimpleNamespace(text=text, time_stamps=times, language="English")


def _transcribe(*chunks, overlap=2, timestamps="word"):
    adapter = Qwen3ASREngineAdapter({})
    adapter._get_model = Mock()
    adapter._get_model.return_value.transcribe.side_effect = [[chunk] for chunk in chunks]
    audio = {"waveform": torch.zeros(1, 1, 16000 * 5), "sample_rate": 16000}
    return adapter.transcribe(ASRRequest(
        audio=audio, timestamps=timestamps, chunk_size=4, overlap=overlap,
    ))


def test_timed_overlap_is_removed_from_transcript_and_serialized_segments():
    result = _transcribe(
        _chunk("Take a turn.", ("Take", 0, 1), ("a", 2.1, 2.4), ("turn", 2.4, 3.5)),
        _chunk("A turn. Then stop!", ("A", 0.1, 0.4), ("turn", 0.4, 1.6),
               ("Then", 2, 2.3), ("stop", 2.5, 2.9)),
    )
    data = asr_result_to_dict(result)
    assert data["text"] == "Take a turn. Then stop!"
    assert [s["text"] for s in data["segments"]] == ["Take", "a", "turn", "Then", "stop"]
    assert data["segments"][3]["words"][0]["start"] == 4.0


def test_same_phrase_spoken_twice_at_different_times_is_kept():
    result = _transcribe(
        _chunk("Go now.", ("Go", 2, 2.2), ("now", 2.2, 2.6)),
        _chunk("Go now!", ("Go", 1, 1.2), ("now", 1.2, 1.6)),
    )
    assert result.text == "Go now. Go now!"
    assert len(result.segments) == 4


def test_unaligned_text_is_not_trimmed():
    result = _transcribe(_chunk("Go now."), _chunk("Go now!"), timestamps="none")
    assert result.text == "Go now. Go now!"
    assert not result.segments


def test_aligned_cjk_prefix_does_not_require_spaces():
    result = _transcribe(
        _chunk("你好。", ("你", 2, 2.3), ("好", 2.3, 2.6)),
        _chunk("你好，世界！", ("你", 0, 0.3), ("好", 0.3, 0.6),
               ("世", 1, 1.3), ("界", 1.3, 1.6)),
    )
    assert result.text == "你好。 世界！"
    assert [s.text for s in result.segments] == list("你好世界")


def test_incomplete_alignment_leaves_both_outputs_intact():
    result = _transcribe(
        _chunk("Go now.", ("Go", 2, 2.2), ("now", 2.2, 2.6)),
        _chunk("Go now, please!", ("Go", 0, 0.2), ("now", 0.2, 0.6)),
    )
    assert result.text == "Go now. Go now, please!"
    assert len(result.segments) == 4


def test_weak_timing_overlap_does_not_remove_words():
    result = _transcribe(
        _chunk("Go now.", ("Go", 2, 2.1), ("now", 2.1, 2.2)),
        _chunk("Go now!", ("Go", 0, 0.1), ("now", 0.1, 0.8)),
    )
    assert result.text == "Go now. Go now!"
    assert len(result.segments) == 4

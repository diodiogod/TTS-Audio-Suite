"""No-model tests for audio.cpp ASR and unified voice-conversion contracts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from utils.asr.types import ASRRequest
from utils.audio_cpp import session as session_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


asr_module = _load_module(
    "audio_cpp_asr_adapter_test_module", "engines/adapters/asr_audio_cpp_adapter.py"
)
vc_module = _load_module(
    "audio_cpp_vc_adapter_test_module", "engines/adapters/audio_cpp_vc_adapter.py"
)
node_module = _load_module(
    "audio_cpp_multitask_node_test_module", "nodes/engines/audio_cpp_engine_node.py"
)


def _fake_save_factory(tmp_path):
    paths = []

    def save(_waveform, _sample_rate):
        path = tmp_path / f"audio-{len(paths)}.wav"
        path.write_bytes(b"wav")
        paths.append(path)
        return str(path)

    return paths, save


@pytest.mark.unit
def test_engine_node_advertises_asr_and_vc_consumers():
    asr_engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "qwen3_asr", "auto", "auto", "cpu", 0, 4, "auto"
    )[0]
    vc_engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "seed_vc", "auto", "auto", "cpu", 0, 4, "auto"
    )[0]

    assert asr_engine["config"]["task"] == "asr"
    assert asr_engine["capabilities"] == ["asr"]
    assert vc_engine["config"]["task"] == "vc"
    assert vc_engine["capabilities"] == ["voice_conversion"]


@pytest.mark.unit
@pytest.mark.parametrize(("family", "selection", "expected"), [
    ("nemotron_asr", "English", "en-US"),
    ("nemotron_asr", "en_GB", "en-GB"),
    ("nemotron_asr", "Danish", "da-DK"),
    ("nemotron_asr", "Portuguese", "pt-PT"),
    ("nemotron_asr", "pt-BR", "pt-BR"),
    ("nemotron_asr", "Auto", None),
    ("nemotron_asr", None, None),
    ("qwen3_asr", "English", "English"),
])
def test_asr_adapter_sends_loader_language_prompt(monkeypatch, tmp_path, family, selection, expected):
    _paths, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(
        asr_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )
    requests = []

    def run(request):
        requests.append(request)
        return SimpleNamespace(raw={"text": "hello"})

    # The external server's actual model family is authoritative.
    session = SimpleNamespace(family=family, task="asr", model_id="asr", run=run)
    monkeypatch.setattr(session_module, "get_audio_cpp_session", lambda _config: session)
    adapter = asr_module.AudioCppASREngineAdapter({"connection_mode": "external_server"})
    adapter.transcribe(ASRRequest(
        audio={"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
        language=selection,
        chunk_size=0,
    ))
    assert len(requests) == 1
    if expected is None:
        assert "language" not in requests[0]
    else:
        assert requests[0]["language"] == expected


@pytest.mark.unit
def test_nemotron_rejects_unsupported_hint_before_sending_audio(monkeypatch):
    session = SimpleNamespace(family="nemotron_asr", task="asr", model_id="nemotron")
    monkeypatch.setattr(session_module, "get_audio_cpp_session", lambda _config: session)
    adapter = asr_module.AudioCppASREngineAdapter({"family": "nemotron_asr"})
    with pytest.raises(ValueError, match="does not support.*'Indonesian'.*Choose Auto"):
        adapter.transcribe(ASRRequest(
            audio={"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
            language="Indonesian",
            chunk_size=0,
        ))


@pytest.mark.unit
def test_asr_adapter_normalizes_words_and_speaker_turns(monkeypatch, tmp_path):
    paths, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(
        asr_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )

    class FakeSession:
        task = "asr"
        model_id = "vibe-asr"

        def supports_request_option(self, name, option_type):
            return False

        def run(self, request):
            assert Path(request["audio"]).is_absolute()
            assert Path(request["audio"]).is_file()
            return SimpleNamespace(raw={
                "text": "hello world",
                "language": "en",
                "words": [
                    {"word": "hello", "start_sample": 0, "end_sample": 8000},
                    {"word": "world", "start_sample": 8000, "end_sample": 16000},
                ],
                "speaker_turns": [
                    {
                        "start_sample": 0,
                        "end_sample": 16000,
                        "speaker_id": "Speaker 1",
                        "text": "hello world",
                    }
                ],
            })

    monkeypatch.setattr(session_module, "get_audio_cpp_session", lambda _config: FakeSession())
    adapter = asr_module.AudioCppASREngineAdapter({
        "engine_type": "audio_cpp",
        "config": {"family": "vibevoice_asr", "connection_mode": "external_server"},
    })
    result = adapter.transcribe(ASRRequest(
        audio={"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
        timestamps="word",
        diarization=True,
        chunk_size=0,
    ))

    assert result.text == "[Speaker 1] hello world"
    assert result.language == "en"
    assert result.segments[0].speaker == "Speaker 1"
    assert [word.text for word in result.segments[0].words] == ["hello", "world"]
    assert paths and not paths[0].exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    "family,timestamps,declares_option,aligner,advanced,diarization,expected_options,probes,expected_words",
    [
        ("future_asr", "word", True, None, {}, False, {"return_timestamps": True}, 1, True),
        ("future_asr", "word", True, None, {}, True, {"return_timestamps": True}, 1, True),
        ("future_asr", "word", False, None, {}, False, {}, 1, False),
        ("future_asr", "none", True, None, {}, False, {}, 0, False),
        ("future_asr", "word", True, None, {"return_timestamps": False}, False,
         {"return_timestamps": False}, 0, False),
        ("qwen3_asr", "word", True, None, {}, False, {"audio_chunk_mode": "none"}, 0, False),
        ("qwen3_asr", "word", False, "aligner.gguf", {}, False,
         {"audio_chunk_mode": "none", "return_timestamps": True}, 0, True),
    ],
)
def test_asr_requests_declared_word_timestamps(
    monkeypatch, tmp_path, family, timestamps, declares_option, aligner, advanced,
    diarization, expected_options, probes, expected_words,
):
    _, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(asr_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save))

    class FakeSession:
        task = "asr"
        model_id = "test-asr"
        config = {"session_options": {"qwen3_asr.forced_aligner_model_path": aligner}}
        option_checks = []

        def supports_request_option(self, name, option_type):
            self.option_checks.append((name, option_type))
            return declares_option

        def run(self, request):
            assert request["options"] == expected_options
            raw = {"text": "hello"}
            if request["options"].get("return_timestamps"):
                raw["words"] = [{"word": "hello", "start_sample": 1600, "end_sample": 8000}]
            return SimpleNamespace(raw=raw)

    session = FakeSession()
    session.family = family
    monkeypatch.setattr(session_module, "get_audio_cpp_session", lambda _config: session)
    adapter = asr_module.AudioCppASREngineAdapter({"config": {"family": family, "advanced_options": advanced}})
    result = adapter.transcribe(ASRRequest(
        audio={"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
        timestamps=timestamps, diarization=diarization, chunk_size=0,
    ))

    assert session.option_checks == [("return_timestamps", "bool")] * probes
    assert result.text == "hello"
    if expected_words:
        assert [(word.start, word.end, word.text) for word in result.segments[0].words] == [(0.1, 0.5, "hello")]
    else:
        assert not result.segments
        if timestamps == "word":
            assert any("returned no word timestamps" in line for line in result.raw["warnings"])
    if family == "qwen3_asr" and not aligner:
        assert any("require the optional Qwen3 Forced Aligner" in line for line in result.raw["warnings"])
    if diarization:
        assert any("returned no speaker-attributed turns" in line for line in result.raw["warnings"])


@pytest.mark.unit
def test_asr_adapter_uses_suite_chunking_and_deduplicates_overlap(monkeypatch, tmp_path):
    paths, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(
        asr_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )

    class FakeSession:
        task = "asr"
        model_id = "nemotron-asr"
        owned = True

        def __init__(self):
            self.requests = []
            self.restarts = 0
            self.texts = iter((
                "one two three",
                "three four five",
                "five six seven",
            ))

        def restart_owned_runtime(self):
            self.restarts += 1

        def run(self, request):
            self.requests.append(request)
            assert Path(request["audio"]).is_file()
            return SimpleNamespace(raw={"text": next(self.texts), "language": "en"})

    fake_session = FakeSession()
    monkeypatch.setattr(
        session_module, "get_audio_cpp_session", lambda _config: fake_session
    )
    adapter = asr_module.AudioCppASREngineAdapter({
        "engine_type": "audio_cpp",
        "config": {"family": "nemotron_asr", "connection_mode": "external_server"},
    })
    result = adapter.transcribe(ASRRequest(
        audio={"waveform": torch.zeros(1, 1, 80), "sample_rate": 10},
        chunk_size=4,
        overlap=2,
    ))

    assert result.text == "one two three four five six seven"
    assert len(fake_session.requests) == 3
    assert fake_session.restarts == 2
    assert result.raw["timing"]["suite_chunks"] == 3
    assert any("Suite-side ASR chunking" in note for note in result.raw["notes"])
    assert [chunk["text"] for chunk in result.raw["chunks"]] == [
        "one two three",
        "three four five",
        "five six seven",
    ]
    assert [(chunk["start"], chunk["end"]) for chunk in result.raw["chunks"]] == [
        (0.0, 4.0),
        (2.0, 6.0),
        (4.0, 8.0),
    ]
    assert paths and all(not path.exists() for path in paths)


@pytest.mark.unit
def test_vibevoice_diarization_keeps_native_chunking(monkeypatch, tmp_path):
    paths, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(
        asr_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )
    captured = {}

    class FakeSession:
        task = "asr"
        model_id = "vibe-asr"

        def run(self, request):
            captured.update(request)
            return SimpleNamespace(raw={
                "text": "hello",
                "speaker_turns": [{
                    "start_sample": 0,
                    "end_sample": 16000,
                    "speaker_id": "1",
                    "text": "hello",
                }],
            })

    monkeypatch.setattr(
        session_module, "get_audio_cpp_session", lambda _config: FakeSession()
    )
    adapter = asr_module.AudioCppASREngineAdapter({
        "engine_type": "audio_cpp",
        "config": {"family": "vibevoice_asr", "connection_mode": "external_server"},
    })
    result = adapter.transcribe(ASRRequest(
        audio={"waveform": torch.zeros(1, 1, 16000), "sample_rate": 16000},
        diarization=True,
        chunk_size=30,
        overlap=2,
    ))

    assert captured["options"]["audio_chunk_mode"] == "fixed"
    assert captured["options"]["audio_chunk_seconds"] == 30
    assert result.text == "[Speaker 1] hello"
    assert len(paths) == 1 and not paths[0].exists()


@pytest.mark.unit
def test_vc_adapter_forces_vc_task_and_uses_source_target_audio(monkeypatch, tmp_path):
    paths, fake_save = _fake_save_factory(tmp_path)
    monkeypatch.setattr(
        vc_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )
    captured = {}

    class FakeSession:
        task = "vc"
        model_id = "seed-vc"
        family = "seed_vc"

        def run(self, request):
            captured.update(request)
            assert Path(request["audio"]).is_file()
            assert Path(request["voice_ref"]).is_file()
            return SimpleNamespace(
                waveform=torch.ones(1, 2400),
                sample_rate=24000,
                named_audio={},
            )

    def fake_session(config):
        assert config["requested_task"] == "vc"
        assert config["task"] == "vc"
        return FakeSession()

    monkeypatch.setattr(session_module, "get_audio_cpp_session", fake_session)
    adapter = vc_module.AudioCppVoiceConversionAdapter({
        "family": "seed_vc",
        "connection_mode": "managed",
    })
    audio = {"waveform": torch.zeros(1, 1, 1600), "sample_rate": 16000}
    converted, info = adapter.convert_voice(audio, audio)

    assert converted["waveform"].shape == (1, 1, 2400)
    assert converted["sample_rate"] == 24000
    assert "source_audio" not in captured
    assert "target_voice" not in captured
    assert "Seed-VC" not in info or "seed_vc" in info
    assert paths and all(not path.exists() for path in paths)

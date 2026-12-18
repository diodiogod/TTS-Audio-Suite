"""Focused tests for the audio.cpp adapter, processors, and engine node."""

from __future__ import annotations

import importlib.util
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter_module = _load_module("audio_cpp_adapter_test_module", "engines/adapters/audio_cpp_adapter.py")
processor_module = _load_module("audio_cpp_processor_test_module", "nodes/audio_cpp/audio_cpp_processor.py")
srt_module = _load_module("audio_cpp_srt_test_module", "nodes/audio_cpp/audio_cpp_srt_processor.py")
node_module = _load_module("audio_cpp_engine_node_test_module", "nodes/engines/audio_cpp_engine_node.py")


def _write_reference_recording(tmp_path):
    path = tmp_path / "narrator.wav"
    with wave.open(str(path), "wb") as recording:
        recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * 160)
    return path


class _FakeSession:
    def __init__(self, sample_rate=32000):
        self.sample_rate = sample_rate
        self.requests = []
        self.owned = True
        self.endpoint = ""
        self.model_id = "owned-test-model"
        self.family = "qwen3_tts"
        self.config = {"task": "tts"}

    def run(self, request):
        self.requests.append(dict(request))
        # Owned sessions receive a random HTTP endpoint only after the server
        # starts. That transient port must not change the audio cache identity.
        self.endpoint = "http://127.0.0.1:54321"
        if request.get("voice_ref"):
            from pathlib import Path

            assert Path(request["voice_ref"]).is_absolute()
            assert Path(request["voice_ref"]).is_file()
        return SimpleNamespace(
            waveform=torch.ones(1, self.sample_rate // 10),
            sample_rate=self.sample_rate,
            named_audio={},
        )


def test_phonon_rejects_references_but_allows_plain_tts(monkeypatch, tmp_path):
    from utils.audio_cpp import capabilities

    session = _FakeSession()
    session.family = "gradium_phonon"
    session.config["package_id"] = "gradium_phonon_31m_en_q8_0"
    family_spec = SimpleNamespace(
        display_name="Gradium Phonon",
        runtime_tasks=("tts",),
        raw={"tasks": ["tts"], "capabilities": {"tts": ["built_in_voices", "long_form"]}},
        options={"request": [{"name": "voice_embedding_file"}]},
    )
    monkeypatch.setattr(capabilities, "load_catalog", lambda: SimpleNamespace(
        families={session.family: family_spec}, packages={},
    ))
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    adapter = adapter_module.AudioCppEngineAdapter(
        {"family": session.family, "advanced_options": {"voice_embedding_file": "preset.safetensors"}}
    )
    for voice in ({"audio_path": str(tmp_path / "does-not-exist.wav")}, {"reference_text": "Sample transcript"}):
        with pytest.raises(ValueError, match=r"does not accept a reference recording or transcript for 'Alice'.*opt_narrator"):
            adapter.generate_single("Test.", voice, character_name="Alice")
    assert session.requests == []

    adapter.generate_single("Test.", enable_audio_cache=False)
    (request,) = session.requests
    assert request["options"]["voice_embedding_file"] == "preset.safetensors"
    assert "reference_text" not in request and "voice_ref" not in request


@pytest.mark.parametrize(("family", "owned", "model_path"), [
    ("new_family", True, ""), ("gradium_phonon", False, ""), ("gradium_phonon", True, "custom.gguf"),
])
def test_audio_cpp_keeps_server_error_when_reference_support_is_unknown(monkeypatch, family, owned, model_path):
    session = _FakeSession()
    session.family, session.owned = family, owned
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    adapter = adapter_module.AudioCppEngineAdapter({"family": family, "model_path": model_path})
    original = adapter_module.AudioCppHTTPError(
        500, f"unknown {family} request option: reference_text. See the runtime docs.",
        path="/v1/tasks/run", error_type="server_error",
    )

    def run(request):
        session.requests.append(request)
        raise original

    monkeypatch.setattr(session, "run", run)
    with pytest.raises(RuntimeError, match=r"rejected the voice-reference field 'reference_text'.*keep the reference audio") as exc:
        adapter.generate_single("Test.", {"reference_text": "Transcript"}, enable_audio_cache=False)
    assert exc.value.__cause__ is original
    assert str(original) in str(exc.value)
    (request,) = session.requests
    assert request["reference_text"] == "Transcript"


@pytest.mark.parametrize(("family", "option", "sends_transcript"), [
    ("pocket_tts_small", None, False),
    ("pocket_tts_small", {"name": "reference_text", "required": False}, True),
    ("catalog_optional", {"name": "reference_text", "required": False}, True),
    ("catalog_required", {"name": "reference_text", "required": True}, True),
    ("fish_audio", {"name": "reference_text", "required": False}, True),
])
def test_audio_cpp_catalog_transcript_policy_keeps_reference_audio(monkeypatch, tmp_path, family, option, sends_transcript):
    from utils.audio_cpp import capabilities

    session = _FakeSession()
    session.family = family
    spec = SimpleNamespace(
        runtime_tasks=("tts", "clon"), raw={}, options={"request": [option] if option else []},
        recommended_package_id="test_package",
    )
    monkeypatch.setattr(capabilities, "load_catalog", lambda: SimpleNamespace(families={family: spec}, packages={}))
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    recording = _write_reference_recording(tmp_path)
    adapter = adapter_module.AudioCppEngineAdapter({"family": family})
    adapter.generate_single("Read this.", {"audio_path": str(recording), "reference_text": "My clip"}, enable_audio_cache=False)
    (request,) = session.requests
    assert request["voice_ref"] == str(recording)
    assert request.get("reference_text") == ("My clip" if sends_transcript else None)


@pytest.mark.parametrize("family", ["catalog_required", "fish_audio"])
def test_audio_cpp_checks_required_transcript_only_for_reference_generation(monkeypatch, tmp_path, family):
    from utils.audio_cpp import capabilities

    session = _FakeSession()
    session.family = family
    spec = SimpleNamespace(
        runtime_tasks=("tts", "clon"), raw={}, recommended_package_id="test_package",
        options={"request": [{"name": "reference_text", "required": family == "catalog_required"}]},
    )
    monkeypatch.setattr(capabilities, "load_catalog", lambda: SimpleNamespace(families={family: spec}, packages={}))
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    recording = _write_reference_recording(tmp_path)
    adapter = adapter_module.AudioCppEngineAdapter({"family": family})
    with pytest.raises(ValueError, match="requires the transcript matching the reference recording"):
        adapter.generate_single("Read this.", {"audio_path": str(recording)}, enable_audio_cache=False)
    assert not session.requests
    adapter.generate_single("Use a default voice.", enable_audio_cache=False)
    assert "reference_text" not in session.requests[0]


def test_audio_cpp_retries_unknown_transcript_once_and_caches_audio_only(monkeypatch, tmp_path):
    adapter_module.get_audio_cache().clear_cache()
    adapter_module._CACHE_SAMPLE_RATES.clear()
    session = _FakeSession()
    session.family = "undocumented_test_family"
    original_run = session.run
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)

    def reject_transcript(request):
        if "reference_text" in request:
            session.requests.append(dict(request))
            raise adapter_module.AudioCppHTTPError(
                500, "unknown undocumented_test_family request option: reference_text", path="/v1/tasks/run"
            )
        return original_run(request)

    monkeypatch.setattr(session, "run", reject_transcript)
    recording = _write_reference_recording(tmp_path)
    adapter = adapter_module.AudioCppEngineAdapter({"family": session.family})
    voice = {"audio_path": str(recording), "reference_text": "My clip"}
    output, _ = adapter.generate_single("Read this.", voice, seed=8)
    replay, _ = adapter.generate_single("Read this.", {**voice, "reference_text": "Edited clip"}, seed=8)
    assert torch.equal(output, replay)
    assert len(session.requests) == 2  # Replaying under the audio-only key is a cache hit.
    adapter.generate_single("Read the next chunk.", voice, seed=8)
    assert [request.get("reference_text") for request in session.requests] == ["My clip", None, None]
    assert all(request["voice_ref"] == str(recording) and request["seed"] == "8" for request in session.requests)


@pytest.mark.parametrize("mode", ["declared_optional", "declared_required", "explicit", "unrelated_failure"])
def test_audio_cpp_does_not_retry_documented_or_explicit_transcripts(monkeypatch, tmp_path, mode):
    from utils.audio_cpp import capabilities

    session = _FakeSession()
    session.family = "test_family"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    spec = SimpleNamespace(runtime_tasks=("tts", "clon"), raw={}, recommended_package_id="test_package", options={"request": (
        [{"name": "reference_text", "required": mode == "declared_required"}] if mode.startswith("declared_") else []
    )})
    monkeypatch.setattr(capabilities, "load_catalog", lambda: SimpleNamespace(families={session.family: spec}, packages={}))
    field = "temperature" if mode == "unrelated_failure" else "reference_text"
    original = adapter_module.AudioCppHTTPError(500, f"unknown test_family request option: {field}", path="/v1/tasks/run")

    def fail(request):
        session.requests.append(dict(request))
        raise original

    monkeypatch.setattr(session, "run", fail)
    recording = _write_reference_recording(tmp_path)
    adapter = adapter_module.AudioCppEngineAdapter({"family": session.family, "advanced_options": (
        {"reference_text": "User override"} if mode == "explicit" else {}
    )})
    with pytest.raises(RuntimeError) as exc:
        adapter.generate_single("Read this.", {"audio_path": str(recording), "reference_text": "My clip"}, enable_audio_cache=False)
    (request,) = session.requests
    assert str(original) in str(exc.value)
    assert not getattr(session, "rejects_reference_text", False)
    if mode == "explicit":
        assert request["options"]["reference_text"] == "User override"
        assert "reference_text" not in request
    if mode == "unrelated_failure":
        assert exc.value is original


def test_audio_cpp_does_not_relabel_unrelated_or_unsent_option_errors(monkeypatch):
    session = _FakeSession()
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    adapter = adapter_module.AudioCppEngineAdapter({"family": "qwen3_tts"})
    for option in ("temperature", "reference_text"):
        original = adapter_module.AudioCppHTTPError(
            500, f"unknown qwen3_tts request option: {option}", path="/v1/tasks/run"
        )
        monkeypatch.setattr(session, "run", lambda request: (_ for _ in ()).throw(original))
        with pytest.raises(adapter_module.AudioCppHTTPError) as exc:
            adapter.generate_single("Test.", enable_audio_cache=False)
        assert exc.value is original


def test_adapter_caches_real_sample_rate_and_cleans_reference(monkeypatch, tmp_path):
    adapter_module.get_audio_cache().clear_cache()
    adapter_module._CACHE_SAMPLE_RATES.clear()
    session = _FakeSession(sample_rate=32000)
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    created = []

    def fake_save(waveform, sample_rate):
        path = tmp_path / f"reference-{len(created)}.wav"
        path.write_bytes(b"temporary")
        created.append(path)
        return str(path)

    monkeypatch.setattr(
        adapter_module.AudioProcessingUtils, "save_audio_to_temp_file", staticmethod(fake_save)
    )
    adapter = adapter_module.AudioCppEngineAdapter(
        {"family": "qwen3_tts", "package_id": "qwen3_tts_1_7b_base_q8_0", "task": "tts"}
    )
    voice = {"audio": {"waveform": torch.zeros(1, 80), "sample_rate": 16000}}

    first, first_rate = adapter.generate_single("hello", voice, seed=7)
    second, second_rate = adapter.generate_single("hello", voice, seed=7)

    assert first_rate == second_rate == 32000
    assert torch.equal(first, second)
    assert len(session.requests) == 1
    assert session.requests[0]["seed"] == "7"
    assert len(created) == 1
    assert created[0].exists()
    adapter.close()
    assert all(not path.exists() for path in created)


@pytest.mark.parametrize("family, text, expected", [
    ("vibevoice", "Hello there.\nGood morning.", "Speaker 1: Hello there. Good morning."),
    ("vibevoice", "Speaker 1: Already labeled.", "Speaker 1: Already labeled."),
    ("fish_audio", "Keep this text.", "Keep this text."),
])
def test_custom_switching_sends_the_family_prompt_contract(monkeypatch, tmp_path, family, text, expected):
    session = _FakeSession()
    session.family = family
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    monkeypatch.setattr(adapter_module, "generate_stable_audio_component", lambda **kwargs: "voice-hash")
    reference = tmp_path / "speaker.wav"
    reference.touch()
    adapter = adapter_module.AudioCppEngineAdapter({"family": family})

    voice = {"audio_path": str(reference)}
    if family == "fish_audio":
        voice["reference_text"] = "The words in the reference."
    adapter.generate_single(text, voice, enable_audio_cache=False, character_name="Bob")

    assert session.requests[0]["text"] == expected
    assert session.requests[0]["voice_ref"] == str(reference)
    assert "voice_samples" not in session.requests[0]["options"]


def test_native_dialogue_sends_ordered_samples_and_caches_the_cast(monkeypatch, tmp_path):
    session = _FakeSession()
    session.family = "vibevoice"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    monkeypatch.setattr(
        adapter_module, "generate_stable_audio_component",
        lambda audio_file_path: Path(audio_file_path).read_bytes().hex(),
    )
    adapter = adapter_module.AudioCppEngineAdapter({"family": "vibevoice"})
    adapter.audio_cache.clear_cache()
    refs = []
    for name in ("alice.wav", "bob.wav"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        refs.append({"audio_path": str(path)})
    script = "Speaker 1: Hello.\nSpeaker 2: Hi.\nSpeaker 1: Welcome."
    adapter.generate_dialogue(script, refs)
    adapter.generate_dialogue(script, refs)
    assert len(session.requests) == 1
    assert session.requests[0]["text"] == script
    assert "voice_ref" not in session.requests[0]
    assert session.requests[0]["options"]["voice_samples"] == ",".join(ref["audio_path"] for ref in refs)
    adapter.generate_dialogue(script, refs[::-1])
    assert len(session.requests) == 2
    session.owned = False
    with pytest.raises(ValueError, match="requires a local server"):
        adapter.generate_dialogue(script, refs)


@pytest.fixture
def native_dialogue_capabilities(monkeypatch):
    from utils.audio_cpp import capabilities

    # Use the same Suite metadata even when the test environment has only the
    # small, bundled bootstrap catalog and not the installed Audio.cpp runtime.
    overlay = capabilities._load_overlay()["families"]
    original = capabilities.get_capability
    monkeypatch.setattr(capabilities, "get_capability", lambda family: {
        "reference_transcript": "none", **overlay[family]
    } if family in {"fish_audio", "fish_drama3", "moss_ttsd"} else original(family))


@pytest.mark.parametrize("family, audio_field, tagged", [
    ("fish_audio", "audio", False),
    ("fish_drama3", "audio_path", True),
])
def test_native_fish_requests_use_ordered_audio_and_transcripts(
    monkeypatch, tmp_path, native_dialogue_capabilities, family, audio_field, tagged
):
    session = _FakeSession()
    session.family = family
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    adapter = adapter_module.AudioCppEngineAdapter({
        "family": family, "advanced_options": {"multi_reference_cond": "override", "temperature": 0.7},
    })
    adapter.audio_cache.clear_cache()
    refs = []
    for name in ("ada", "ben"):
        path = tmp_path / f"{name}.wav"
        path.write_bytes(name.encode())
        refs.append({"audio_path": str(path), "reference_text": f"{name} sample"})
    script = "<|speaker:1|>Second speaker first. <|speaker:0|>First speaker last."
    adapter.generate_dialogue(script, refs)
    adapter.generate_dialogue(script, refs)
    assert len(session.requests) == 1
    request = session.requests[0]
    assert request["text"] == script
    assert "voice_ref" not in request
    assert request["options"]["temperature"] == 0.7
    assert json.loads(request["options"]["multi_reference_cond"]) == [
        {audio_field: ref["audio_path"], "text": (
            f"<|speaker:{index}|> " if tagged else ""
        ) + ref["reference_text"]}
        for index, ref in enumerate(refs)
    ]
    with pytest.raises(ValueError, match="reference transcript for Speaker 2"):
        adapter.generate_dialogue(script, [refs[0], {"audio_path": refs[1]["audio_path"]}])
    with pytest.raises(ValueError, match="reference audio for Speaker 2"):
        adapter.generate_dialogue(script, [refs[0], None])
    refs[1]["reference_text"] = "Different transcript"
    adapter.generate_dialogue(script, refs)
    assert len(session.requests) == 2


def test_native_moss_requests_keep_uncloned_speaker_positions(
    monkeypatch, tmp_path, native_dialogue_capabilities
):
    session = _FakeSession()
    session.family = "moss_ttsd"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    adapter = adapter_module.AudioCppEngineAdapter({
        "family": "moss_ttsd",
        "advanced_options": {"moss_ttsd.voice_samples": "override", "moss_ttsd.reference_text": "override"},
    })
    path = tmp_path / "ben.wav"
    path.touch()
    voice = {"audio_path": str(path), "reference_text": "Ben sample"}
    script = "[S1] First. [S2] Second. [S3] Third."
    adapter.generate_dialogue(script, [None, voice, None], enable_audio_cache=False)
    request = session.requests[-1]
    assert request["text"] == script
    assert "voice_ref" not in request
    assert request["options"] == {"voice_samples": f",{path},", "reference_text": "[S2] Ben sample"}
    adapter.generate_dialogue(script, [None, None, None], enable_audio_cache=False)
    assert session.requests[-1]["options"] == {}
    with pytest.raises(ValueError, match="reference transcript for Speaker 2"):
        adapter.generate_dialogue(script, [None, {"audio_path": str(path)}, None])


def test_fish_dialogue_has_no_suite_speaker_ceiling(monkeypatch, tmp_path, native_dialogue_capabilities):
    session = _FakeSession()
    session.family = "fish_audio"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    config = {"family": "fish_audio"}
    processor = processor_module.AudioCppProcessor(adapter_module.AudioCppEngineAdapter(config), config)
    reference = tmp_path / "sample.wav"
    reference.touch()
    cast = [f"Character{i}" for i in range(17)]
    segments = [SimpleNamespace(character=name, text=f"Line {i}.", parameters={}) for i, name in enumerate(cast)]
    voices = {name: {"audio_path": str(reference), "reference_text": f"Reference {i}."}
              for i, name in enumerate(cast)}
    processor._process_native_dialogue(segments, voices, {}, 0, False, False)

    (request,) = session.requests
    assert "<|speaker:16|>Line 16." in request["text"]
    refs = json.loads(request["options"]["multi_reference_cond"])
    assert len(refs) == 17 and refs[-1] == {"audio": str(reference), "text": "Reference 16."}


class _ProcessorAdapter:
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self.config = {}

    def update_config(self, config):
        self.config = dict(config)

    def generate_single(self, **kwargs):
        return torch.ones(1, self.sample_rate // 10), self.sample_rate


def test_audio_cpp_text_escapes_only_the_requested_cues(monkeypatch, tmp_path, native_dialogue_capabilities):
    session = _FakeSession()
    session.family = "fish_drama3"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    monkeypatch.setattr(processor_module, "get_character_mapping", lambda *args, **kwargs: {})
    config = {"family": session.family}
    processor = processor_module.AudioCppProcessor(adapter_module.AudioCppEngineAdapter(config), config)
    ada = tmp_path / "ada.wav"
    ada.write_bytes(b"voice")
    cue = "[a long native cue. " + "very " * 22 + "softly]"
    lead = "A short sentence. " * 7
    text = rf"[Ada] {lead}First. \[laughs] \{cue} End. [pause:0.1] \[pause:0.2] Still Ada."
    assert processor.get_character_order(text) == ["ada"]
    assert processor.get_character_order("[Ada] First. [laughs] Still talking.") == ["ada", "laughs"]

    records = processor.process_text(
        text, {"ada": {"audio_path": str(ada)}}, seed=5, max_chars_per_chunk=100,
        show_text_logging=False, enable_audio_cache=False,
    )
    sent = [request["text"] for request in session.requests]
    assert len(sent) >= 3
    assert any(f"[laughs] {cue}" in chunk for chunk in sent)
    assert sent[-1] == "[pause:0.2] Still Ada."
    assert all(request["voice_ref"] == str(ada) for request in session.requests)
    assert [record["waveform"].shape[-1] for record in records if record["text"] == "[pause:0.1s]"] == [3200]
    assert r"\[" not in "".join(sent)


def test_audio_cpp_preserves_edit_positions_after_restoring_a_native_cue(monkeypatch):
    monkeypatch.setattr(processor_module, "get_character_mapping", lambda *args, **kwargs: {})
    processor = processor_module.AudioCppProcessor(_ProcessorAdapter(), {"family": "fish_audio"})
    (record,) = processor.process_text(
        r"[Ada] Hello \[laughs] friend <Laughter> again.", {}, seed=5,
        enable_chunking=False, apply_edit_postprocessing=False, show_text_logging=False,
    )
    (edit,) = record["edit_tags"]
    assert record["text"] == "Hello [laughs] friend again."
    assert record["text"][:edit.position].rstrip() == "Hello [laughs] friend"


@pytest.mark.parametrize("mode", ["Custom Character Switching", "Native Multi-Speaker"])
def test_audio_cpp_srt_escapes_native_cues_and_keeps_adjusted_srt_reusable(
    monkeypatch, tmp_path, native_dialogue_capabilities, mode
):
    from utils.timing.parser import SRTParser

    session = _FakeSession()
    session.family = "fish_drama3"
    monkeypatch.setattr(adapter_module, "_get_session", lambda config: session)
    monkeypatch.setattr(processor_module, "get_character_mapping", lambda *args, **kwargs: {})
    ada, ben = tmp_path / "ada.wav", tmp_path / "ben.wav"
    for path in (ada, ben):
        path.write_bytes(b"voice")
    config = {"family": session.family, "multi_speaker_mode": mode,
              "speaker_references": {2: {"audio_path": str(ben), "reference_text": "Ben sample."}}}
    instance = srt_module.AudioCppSRTProcessor.__new__(srt_module.AudioCppSRTProcessor)
    instance.config = config
    instance._processor = processor_module.AudioCppProcessor(adapter_module.AudioCppEngineAdapter(config), config)
    instance.SRTParser = SRTParser
    cue = r"\[native  <model-event!> cue]"
    first = f"[Ada] First. {cue}\n[Ben] Second."
    last = r"[Ben] Last. \[laughs]"
    script = f"1\n00:00:00,000 --> 00:00:01,000\n{first}\n\n2\n00:00:01,000 --> 00:00:02,000\n{last}\n"
    _, _, _, adjusted = instance.process_srt_content(
        script, {"narrator": {"audio_path": str(ada), "reference_text": "Ada sample."}}, seed=9,
        timing_mode="pad_with_silence", timing_params={}, enable_audio_cache=False,
    )
    if mode == "Native Multi-Speaker":
        assert [request["text"] for request in session.requests] == [
            f"<|speaker:0|>First. {cue[1:]} <|speaker:1|>Second.",
            "<|speaker:0|>Last. [laughs]",
        ]
        assert json.loads(session.requests[1]["options"]["multi_reference_cond"])[0]["audio_path"] == str(ben)
    else:
        assert [request["text"] for request in session.requests] == [f"First. {cue[1:]}", "Second.", "Last. [laughs]"]
        assert [request["voice_ref"] for request in session.requests] == [str(ada), str(ben), str(ben)]
    assert first in adjusted and last in adjusted


def test_native_dialogue_formats_character_turns_and_preserves_speaker_slots(monkeypatch):
    class DialogueAdapter(_ProcessorAdapter):
        def generate_single(self, **kwargs):
            pytest.fail("Native dialogue must not generate a series of individual turns")

        def generate_dialogue(self, script, references, seed, enable_audio_cache):
            self.result = (script, references)
            return torch.ones(1, 6), 24000

    monkeypatch.setattr(
        processor_module, "get_character_mapping",
        lambda characters, **_kwargs: {name: ("ben.wav", "") for name in characters if name.lower() == "ben"},
    )
    adapter = DialogueAdapter()
    processor = processor_module.AudioCppProcessor(adapter, {
        "family": "vibevoice",
        "multi_speaker_mode": "Native Multi-Speaker",
        "speaker_references": {3: {"audio_path": "celia.wav"}},
    })
    records = processor.process_text(
        "[Ada] First.\n[Ben] Second.\n[Celia] Third.\n[Ada] Fourth.",
        {"narrator": {"audio_path": "ada.wav"}}, seed=9, max_chars_per_chunk=1,
        show_text_logging=False,
    )
    assert len(records) == 1
    assert records[0]["sample_rate"] == 24000
    assert adapter.result == (
        "Speaker 1: First.\nSpeaker 2: Second.\nSpeaker 3: Third.\nSpeaker 1: Fourth.",
        [{"audio_path": "ada.wav"}, {"audio_path": "ben.wav", "reference_text": ""}, {"audio_path": "celia.wav"}],
    )
    with pytest.raises(ValueError, match="pause tags"):
        processor.process_text("[Ada] First [pause:0.1]", {"narrator": {"audio_path": "ada.wav"}}, seed=9)
    with pytest.raises(ValueError, match="reference audio.*Speaker 2"):
        processor.process_text("[Ada] First.\n[Unmapped] Second.", {"narrator": {"audio_path": "ada.wav"}}, seed=9)


@pytest.mark.parametrize("mode", ["Native Multi-Speaker", "Custom Character Switching"])
@pytest.mark.parametrize("family, first_cue, reversed_cue", [
    ("vibevoice", "Speaker 1: First.\nSpeaker 2: Second.", "Speaker 1: Third.\nSpeaker 2: Fourth."),
    ("fish_audio", "<|speaker:0|>First. <|speaker:1|>Second.", "<|speaker:0|>Third. <|speaker:1|>Fourth."),
    ("fish_drama3", "<|speaker:0|>First. <|speaker:1|>Second.", "<|speaker:0|>Third. <|speaker:1|>Fourth."),
    ("moss_ttsd", "[S1] First. [S2] Second.", "[S1] Third. [S2] Fourth."),
])
def test_srt_speaker_mode_keeps_cast_and_cue_timing(
    monkeypatch, capsys, native_dialogue_capabilities, mode, family, first_cue, reversed_cue
):
    class CueAdapter(_ProcessorAdapter):
        def generate_single(self, **kwargs):
            calls.append(("custom", kwargs["text"], [kwargs["voice_ref"]["audio_path"]]))
            return super().generate_single(**kwargs)

        def generate_dialogue(self, script, references, seed, enable_audio_cache):
            calls.append(("native", script, [ref["audio_path"] for ref in references]))
            return torch.ones(1, 2400), 24000

    monkeypatch.setattr(processor_module, "get_character_mapping", lambda *args, **kwargs: {})
    calls = []
    cues = [
        _Subtitle(1, "[Ada] First.\n[Ben] Second.", 0, 0.5),
        _Subtitle(2, "[Ben] Third.\n[Ada] Fourth.", 1, 1.5),
        _Subtitle(3, "[Ben] Fifth. [pause:0.1] [Ada] Sixth.", 2, 2.5),
    ]
    instance = srt_module.AudioCppSRTProcessor.__new__(srt_module.AudioCppSRTProcessor)
    instance.config = {"family": family, "multi_speaker_mode": mode,
                       "speaker_references": [{"audio_path": "ben.wav", "reference_text": "Ben sample."}]}
    instance._processor = processor_module.AudioCppProcessor(CueAdapter(), instance.config)
    instance.SRTParser = lambda: SimpleNamespace(parse_srt_content=lambda *args, **kwargs: cues)
    audio, _, _, adjusted = instance.process_srt_content(
        "unused", {"narrator": {"audio_path": "ada.wav", "reference_text": "Ada sample."}}, seed=9,
        timing_mode="pad_with_silence", timing_params={}, enable_audio_cache=False,
    )
    if mode == "Native Multi-Speaker":
        assert calls[:-2] == [
            ("native", first_cue, ["ada.wav", "ben.wav"]),
            ("native", reversed_cue, ["ben.wav", "ada.wav"]),
        ]
        assert "SRT cue: switching to Custom Character Switching" in capsys.readouterr().out
    else:
        assert calls[:-2] == [
            ("custom", "First.", ["ada.wav"]),
            ("custom", "Second.", ["ben.wav"]),
            ("custom", "Third.", ["ben.wav"]),
            ("custom", "Fourth.", ["ada.wav"]),
        ]
    assert calls[-2:] == [("custom", "Fifth.", ["ben.wav"]), ("custom", "Sixth.", ["ada.wav"])]
    assert audio["sample_rate"] == 24000
    assert audio["waveform"].shape[-1] >= 2.5 * 24000
    assert "00:00:01,000" in adjusted


def test_processor_materializes_leading_pause_at_response_rate(monkeypatch):
    segment = SimpleNamespace(
        text="[pause:0.01] hello",
        character="narrator",
        parameters={},
        language=None,
        explicit_language=False,
    )
    monkeypatch.setattr(processor_module.AudioCppProcessor, "_setup_character_parser", lambda self, text: None)
    monkeypatch.setattr(
        processor_module.character_parser,
        "parse_text_segments",
        lambda text, engine_type=None: [segment],
    )
    monkeypatch.setattr(processor_module, "get_character_mapping", lambda *args, **kwargs: {})
    processor = processor_module.AudioCppProcessor(_ProcessorAdapter(32000), {"language": "auto"})

    records = processor.process_text(
        "ignored", {}, seed=1, enable_chunking=False, show_text_logging=False
    )

    assert processor.sample_rate == 32000
    assert records[0]["sample_rate"] == 32000
    assert records[0]["waveform"].shape == (1, 320)
    assert records[1]["sample_rate"] == 32000


def test_processor_uses_glm_transcripts_and_resets_rate_between_generations(monkeypatch):
    segment = SimpleNamespace(
        text="hello",
        character="Alice",
        parameters={},
        language=None,
        explicit_language=False,
    )
    monkeypatch.setattr(
        processor_module.AudioCppProcessor, "_setup_character_parser", lambda self, text: None
    )
    monkeypatch.setattr(
        processor_module.character_parser,
        "parse_text_segments",
        lambda text, engine_type=None: [segment],
    )
    discovery_modes = []

    def mapping(characters, engine_type):
        discovery_modes.append(engine_type)
        return {"Alice": ("alice.wav", "matching transcript")}

    monkeypatch.setattr(processor_module, "get_character_mapping", mapping)
    adapter = _ProcessorAdapter(24000)
    processor = processor_module.AudioCppProcessor(adapter, {"family": "glm_tts"})

    processor.process_text("first", {}, seed=1, enable_chunking=False, show_text_logging=False)
    adapter.sample_rate = 32000
    processor.process_text("second", {}, seed=1, enable_chunking=False, show_text_logging=False)

    assert discovery_modes == ["audio_and_text", "audio_and_text"]
    assert processor.sample_rate == 32000


def test_processor_rejects_mixed_response_rates():
    processor = processor_module.AudioCppProcessor(_ProcessorAdapter(), {})
    segments = [
        {"waveform": torch.zeros(1, 8), "sample_rate": 24000, "text": "a"},
        {"waveform": torch.zeros(1, 8), "sample_rate": 32000, "text": "b"},
    ]
    with pytest.raises(RuntimeError, match="inconsistent sample rates"):
        processor.combine_audio_segments(segments)


def test_engine_node_resolves_owned_package_task(monkeypatch):
    monkeypatch.setattr(node_module, "_recommended_package", lambda family: "design-package")
    monkeypatch.setattr(node_module, "_validate_package", lambda family, package: None)
    monkeypatch.setattr(node_module, "_resolve_task", lambda family, package, task: "vdes")

    engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "qwen3_tts", "auto", "auto", "cuda", 0, 4, "auto"
    )[0]

    assert engine["config"]["package_id"] == "design-package"
    assert engine["config"]["task"] == "vdes"
    assert engine["config"]["threads"] == 4
    assert engine["capabilities"] == ["tts", "voice_design"]


def test_engine_node_keeps_external_server_task_authoritative():
    engine = node_module.AudioCppEngineNode().create_engine_config(
        "external_server",
        "qwen3_tts",
        "auto",
        "auto",
        "cpu",
        0,
        4,
        "auto",
        server_url="http://127.0.0.1:8080",
    )[0]
    assert engine["config"]["task"] == "auto"
    assert engine["config"]["package_id"] == "auto"


def test_engine_node_uses_pinned_catalog_contract():
    inputs = node_module.AudioCppEngineNode.INPUT_TYPES()
    assert "qwen3_tts" in inputs["required"]["family"][0]
    assert "qwen3_tts_1_7b_base_q8_0" in inputs["required"]["package_id"][0]

    engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "qwen3_tts", "auto", "auto", "cpu", 0, 4, "auto"
    )[0]
    assert engine["config"]["package_id"] == "qwen3_tts_1_7b_base_q8_0"
    assert engine["config"]["task"] == "tts"


def test_engine_node_exposes_native_mode_and_does_not_shift_speaker_four():
    optional = node_module.AudioCppEngineNode.INPUT_TYPES()["optional"]
    assert optional["speaker_mode"][0] == ["Custom Character Switching", "Native Multi-Speaker"]
    assert all(name in optional for name in ("speaker2", "speaker3", "speaker4"))
    engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "vibevoice", "auto", "auto", "cpu", 0, 4, "auto",
        speaker_mode="Native Multi-Speaker", speaker4="fourth",
    )[0]
    assert engine["config"]["speaker_references"] == {4: "fourth"}
    assert engine["config"]["multi_speaker_mode"] == "Native Multi-Speaker"


def test_engine_node_keeps_speaker_sixteen_in_its_slot(monkeypatch, native_dialogue_capabilities):
    optional = node_module.AudioCppEngineNode.INPUT_TYPES()["optional"]
    assert "speaker16" in optional
    monkeypatch.setattr(node_module, "_recommended_package", lambda family: "package")
    monkeypatch.setattr(node_module, "_validate_package", lambda family, package: None)
    engine = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "fish_drama3", "auto", "clon", "cpu", 0, 4, "auto",
        speaker_mode="Native Multi-Speaker", speaker16="sixteenth",
    )[0]
    assert engine["config"]["speaker_references"] == {16: "sixteenth"}
    with pytest.raises(ValueError, match="at most 16 speakers"):
        node_module.AudioCppEngineNode().create_engine_config(
            "managed", "fish_drama3", "auto", "clon", "cpu", 0, 4, "auto", speaker17="seventeenth",
        )
    fish = node_module.AudioCppEngineNode().create_engine_config(
        "managed", "fish_audio", "auto", "tts", "cpu", 0, 4, "auto",
        speaker_mode="Native Multi-Speaker", speaker5="fifth", speaker17="seventeenth",
    )[0]
    assert optional.get("speaker17")[0] == "*"
    assert fish["config"]["speaker_references"] == {5: "fifth", 17: "seventeenth"}


def test_unified_nodes_construct_audio_cpp_processors_without_nodes_package_collision():
    text_module = _load_module(
        "audio_cpp_unified_text_test_module", "nodes/unified/tts_text_node.py"
    )
    srt_unified_module = _load_module(
        "audio_cpp_unified_srt_test_module", "nodes/unified/tts_srt_node.py"
    )
    engine = node_module.AudioCppEngineNode().create_engine_config(
        "external_server",
        "pocket_tts",
        "auto",
        "auto",
        "cpu",
        0,
        4,
        "auto",
        server_url="http://127.0.0.1:9999",
        model_id="wiring-only",
    )[0]

    text_wrapper = text_module.UnifiedTTSTextNode()._create_proper_engine_node_instance(engine)
    srt_wrapper = srt_unified_module.UnifiedTTSSRTNode()._create_proper_engine_node_instance(engine)

    assert type(text_wrapper.adapter).__name__ == "AudioCppEngineAdapter"
    assert type(text_wrapper.processor).__name__ == "AudioCppProcessor"
    assert type(srt_wrapper.processor).__name__ == "AudioCppSRTProcessor"


def test_unified_nodes_surface_audio_cpp_runtime_errors(monkeypatch, tmp_path):
    from utils.audio_cpp import session as session_module

    monkeypatch.setattr("folder_paths.get_system_user_directory", lambda name: str(tmp_path / name), raising=False)
    text_module = _load_module(
        "audio_cpp_unified_text_error_test_module", "nodes/unified/tts_text_node.py"
    )
    srt_unified_module = _load_module(
        "audio_cpp_unified_srt_error_test_module", "nodes/unified/tts_srt_node.py"
    )
    engine = node_module.AudioCppEngineNode().create_engine_config(
        "external_server",
        "pocket_tts",
        "auto",
        "auto",
        "cpu",
        0,
        4,
        "auto",
        server_url="http://127.0.0.1:9999",
        model_id="error-only",
    )[0]

    def fail_session(config):
        raise RuntimeError("visible audio.cpp failure")

    monkeypatch.setattr(session_module, "get_audio_cpp_session", fail_session)

    with pytest.raises(RuntimeError, match="visible audio.cpp failure"):
        text_module.UnifiedTTSTextNode().generate_speech(
            engine, "hello", "none", 1, enable_chunking=False, enable_audio_cache=False
        )
    with pytest.raises(RuntimeError, match="visible audio.cpp failure"):
        srt_unified_module.UnifiedTTSSRTNode().generate_srt_speech(
            engine,
            "1\n00:00:00,000 --> 00:00:01,000\nhello",
            "none",
            1,
            "concatenate",
            enable_audio_cache=False,
        )


class _Subtitle:
    def __init__(self, sequence, text, start, end):
        self.sequence = sequence
        self.text = text
        self.start_time = start
        self.end_time = end
        self.duration = end - start


class _SRTTextProcessor:
    sample_rate = 16000

    def reset_sample_rate(self):
        return None

    def process_text(self, **kwargs):
        return [{"waveform": torch.ones(1, 8000), "sample_rate": 16000, "text": kwargs["text"]}]

    def combine_audio_segments(self, records, **kwargs):
        return records[0]["waveform"]


def test_srt_delays_blank_cue_until_dynamic_rate_is_known(monkeypatch):
    subtitles = [_Subtitle(1, "", 0.0, 0.25), _Subtitle(2, "hello", 0.25, 0.75)]
    instance = srt_module.AudioCppSRTProcessor.__new__(srt_module.AudioCppSRTProcessor)
    instance.config = {}
    instance._processor = _SRTTextProcessor()
    instance.SRTParser = lambda: SimpleNamespace(
        parse_srt_content=lambda content, allow_overlaps: subtitles
    )
    monkeypatch.setattr(instance, "_check_interrupt", lambda *args: None)
    monkeypatch.setattr(srt_module.SRTOverlapHandler, "detect_overlaps", lambda items: False)
    monkeypatch.setattr(
        srt_module.SRTOverlapHandler,
        "handle_smart_natural_fallback",
        lambda mode, overlaps, label: (mode, False),
    )
    captured = {}

    def fake_assemble(audio, subs, mode, params, rate):
        captured["segments"] = audio
        return torch.cat(audio, dim=-1), None, None

    monkeypatch.setattr(instance, "_assemble", fake_assemble)
    monkeypatch.setattr(
        srt_module,
        "SRTReportGenerator",
        lambda: SimpleNamespace(
            generate_timing_report=lambda *args: "report",
            generate_adjusted_srt_string=lambda *args: "adjusted",
        ),
    )

    audio, _, report, adjusted = instance.process_srt_content(
        "unused", {}, 0, "concatenate", {}, enable_audio_cache=False
    )

    assert captured["segments"][0].shape[-1] == 4000
    assert audio["sample_rate"] == 16000
    assert audio["waveform"].shape == (1, 1, 12000)
    assert (report, adjusted) == ("report", "adjusted")

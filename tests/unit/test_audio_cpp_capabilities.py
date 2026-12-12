import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.audio_cpp.capabilities import (
    get_package_dependencies,
    get_capability,
    load_capabilities,
    public_capabilities,
    validate_voice_reference,
)
from utils.audio_cpp.catalog import AUDIO_CPP_RELEASE_TAG, _load_bundled_catalog, load_catalog


@pytest.mark.unit
def test_capability_overlay_covers_the_pinned_catalog():
    from utils.audio_cpp.capabilities import _size_snapshot

    capabilities = load_capabilities()
    assert set(capabilities) == set(load_catalog().families)
    assert all(
        set((family.get("original_release") or {}))
        >= {"date", "precision", "source_url", "source_type", "confidence"}
        for family_id, family in capabilities.items()
        if family_id in _load_bundled_catalog().families
    )
    assert capabilities["vibevoice"]["native_multi_speaker"] == {
        "supported": True,
        "max_speakers": 4,
        "limit_source": "https://github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-tts.md",
        "suite_status": "supported",
        "references": "audio",
    }
    assert capabilities["vibevoice_asr"]["asr_features"] == {
        "diarization": "native",
        "timing": "native_segment",
    }
    assert capabilities["nemotron_asr"]["asr_features"] == {
        "diarization": "none",
        "timing": "native_word",
    }
    assert capabilities["qwen3_asr"]["asr_features"]["timing"] == "optional_forced_aligner"
    assert capabilities["voxtral_realtime"]["asr_features"] == {
        "diarization": "none",
        "timing": "none",
    }
    assert capabilities["seed_vc"]["original_release"] == {
        "date": "2024-04-16",
        "precision": "day",
        "source_url": "https://github.com/Plachtaa/seed-vc#changelogs",
        "source_type": "official_release",
        "confidence": "high",
        "notes": "Date refers to Seed-VC v2; the family also contains v1 and SVC routes.",
    }
    public = public_capabilities()
    assert set(public["packages"]) == set(load_catalog().packages)
    assert all(public["families"][name]["inline_controls"] for name in ("fish_audio", "higgs_audio_tts", "omnivoice"))
    assert not public["families"]["index_tts2"]["inline_controls"]
    assert public["packages"]["index_tts2_q8_0"]["metadata"]["languages"] == ["zh", "en"]
    assert "inline_controls" not in public["packages"]["index_tts2_q8_0"]["metadata"]
    assert public["packages"]["qwen3_tts_1_7b_base_q8_0"]["voice_features"]["voice_cloning"] is True
    assert public["packages"]["qwen3_tts_1_7b_customvoice_q8_0"]["voice_features"] == {
        "built_in_voices": True, "voice_cloning": False, "voice_design": False,
    }
    snapshot = _size_snapshot()
    if public["release"] == snapshot["release"]:
        for family, maximum in [("fish_audio", None), ("fish_drama3", 16), ("moss_ttsd", 5)]:
            native = public["families"][family]["native_multi_speaker"]
            assert native["supported"] and native["suite_status"] == "experimental"
            assert native["max_speakers"] == maximum
        assert public["sizes_checked_at"] == snapshot["checked_at"]
        assert public["packages"]["oruk_fourier_2b_safetensors"]["estimated_download_bytes"] == 4088462971
        assert public["packages"]["oruk_fourier_2b_safetensors"]["metadata"]["languages"] == ["en"]
        assert public["packages"]["oruk_fourier_2b_safetensors"]["metadata"]["original_release"]["date"] == "2026-11-22"
        assert public["families"]["cohere_asr"]["original_release"]["date"] == "2026-03-26"
        assert public["families"]["cohere_asr"]["suite_tasks"] == ["asr"]
        assert public["families"]["cohere_asr"]["suite_support"] == "untested"
        assert public["packages"]["m5_tts_50m_voiceclone_q8_0"]["metadata"]["original_release"]["date"] == "2026-11-09"
        assert public["packages"]["m5_tts_50m_customvoice_q8_0"]["metadata"]["original_release"]["date"] == "2026-11-10"
        assert public["packages"]["gradium_phonon_31m_en_q8_0"]["metadata"]["license"] == "Apache-2.0"
        assert public["packages"]["gradium_phonon_40m_fr_q8_0"]["metadata"]["license"] == "CC BY-NC 4.0"
        assert public["families"]["fish_drama3"]["inline_controls"] is True
        index_25 = public["packages"]["index_tts2_5_q8_0"]["metadata"]
        assert index_25["inline_controls"] is True and "ja" in index_25["languages"]
    elif public["release"] == AUDIO_CPP_RELEASE_TAG:
        assert public["packages"]["qwen3_tts_1_7b_base_q8_0"]["estimated_download_bytes"] == 2695175104
    else:
        assert public["packages"]["qwen3_tts_1_7b_base_q8_0"]["estimated_download_bytes"] is None
    mio = public["packages"]["miotts_1_7b_q8_0"]
    assert mio["dependencies"] == ["miocodec_q8_0"]
    aux = get_package_dependencies("miotts_1_7b_q8_0")[0]
    primary_size = mio["primary_download_bytes"]
    assert mio["estimated_download_bytes"] == (None if primary_size is None else primary_size + aux["estimated_download_bytes"])
    assert aux["session_option"] == "miotts.codec_model_path"


@pytest.mark.unit
@pytest.mark.parametrize(("tags", "supports_inline"), [
    (["inline_tags"], True),
    (["emotion_control", "style_control"], False),
    ([], False),
])
def test_catalog_distinguishes_inline_cues_from_request_controls(tags, supports_inline):
    from utils.audio_cpp.capabilities import _public_family_capability

    family = SimpleNamespace(raw={"capabilities": {"clone": tags}}, runtime_tasks=("clon",), options={}, status="supported")
    assert _public_family_capability(family, {}, {})["inline_controls"] is supports_inline


@pytest.mark.unit
def test_glm_requires_audio_and_matching_transcript():
    with pytest.raises(ValueError, match="requires reference audio"):
        validate_voice_reference("glm_tts", {}, "Alice")
    with pytest.raises(ValueError, match="requires the transcript"):
        validate_voice_reference(
            "glm_tts",
            {"audio": {"waveform": object(), "sample_rate": 24000}},
            "Alice",
        )


@pytest.mark.unit
def test_optional_reference_family_accepts_default_voice():
    validate_voice_reference("pocket_tts", {}, "narrator")
    assert get_capability("supertonic")["built_in_voices"] is True


@pytest.mark.unit
def test_explicit_package_reference_support_overrides_family_rule(monkeypatch):
    from utils.audio_cpp import capabilities

    monkeypatch.setattr(capabilities, "load_catalog", _load_bundled_catalog)
    reference = {"audio_path": "reference.wav"}
    capabilities.validate_voice_reference_support("qwen3_tts", "qwen3_tts_1_7b_base_q8_0", reference, "Alice")
    with pytest.raises(ValueError, match="CustomVoice.*does not accept a reference"):
        capabilities.validate_voice_reference_support("qwen3_tts", "qwen3_tts_1_7b_customvoice_q8_0", reference, "Alice")


@pytest.mark.unit
@pytest.mark.parametrize(("tags", "tasks", "options", "cloning"), [
    (["built_in_voices"], ["tts"], ["voice_id"], False),
    (["built_in_voices"], ["tts"], [], None),
    (["built_in_voices"], ["tts", "clon"], ["voice_id"], True),
    (["built_in_voices"], ["tts"], ["voice_id", "reference_text"], None),
    (["built_in_voices", "speaker_reference"], ["tts"], ["voice_id"], True),
    ([], ["tts"], [], None),
])
def test_preset_voice_check_uses_catalog_without_suite_model_entries(monkeypatch, tags, tasks, options, cloning):
    from utils.audio_cpp import capabilities

    family = SimpleNamespace(
        display_name="New model",
        runtime_tasks=tuple(tasks),
        raw={"tasks": tasks, "capabilities": {"tts": tags}},
        options={"request": [{"name": option} for option in options]},
    )
    monkeypatch.setattr(capabilities, "load_catalog", lambda: SimpleNamespace(
        families={"new_family": family}, packages={},
    ))
    args = "new_family", "new_package", {"audio_path": "reference.wav"}, "Alice"
    assert capabilities._package_voice_features(family, None)["voice_cloning"] is cloning
    if cloning is False:
        with pytest.raises(ValueError, match="New model does not accept a reference"):
            capabilities.validate_voice_reference_support(*args)
    else:
        capabilities.validate_voice_reference_support(*args)


@pytest.mark.unit
def test_native_speaker_cap_needs_upstream_evidence():
    from utils.audio_cpp.capabilities import CapabilityError, _validate_native_speaker_limit

    with pytest.raises(CapabilityError, match="documented upstream source"):
        _validate_native_speaker_limit("new_family", {"supported": True, "max_speakers": 4})
    _validate_native_speaker_limit("new_family", {"supported": True, "max_speakers": None})

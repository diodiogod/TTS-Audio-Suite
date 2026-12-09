import asyncio
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.audio_cpp.catalog import (
    AUDIO_CPP_RELEASE_VERSION,
    CatalogError,
    _load_bundled_catalog,
    _load_catalog,
    family_choices,
    get_model_specs_dir,
    load_catalog,
    package_choices,
    recommended_package,
    resolve_task,
)


@pytest.fixture
def bundled_catalog(monkeypatch):
    monkeypatch.setattr("utils.audio_cpp.catalog._load_managed_catalog", lambda: None)


@pytest.mark.unit
@pytest.mark.usefixtures("bundled_catalog")
def test_pinned_release_catalog_has_exact_suite_compatible_surface():
    catalog = load_catalog()

    assert AUDIO_CPP_RELEASE_VERSION == "0.5.1"
    assert len(catalog.families) == 32
    assert len(catalog.packages) == 96
    assert set(family_choices()) == set(catalog.families)
    assert len(package_choices()) == 96
    assert set(path.name for path in get_model_specs_dir().glob("*.json")) == {
        family.spec_filename for family in catalog.families.values()
    }
    assert "vevo2" in catalog.families
    assert catalog.family("vevo2").runtime_tasks == ("tts", "vc", "s2s", "svc")
    assert catalog.family("qwen3_asr").runtime_tasks == ("asr",)
    assert catalog.family("seed_vc").runtime_tasks == ("vc", "svc")


@pytest.mark.unit
@pytest.mark.usefixtures("bundled_catalog")
def test_catalog_merges_package_download_defaults_and_maps_local_paths():
    catalog = load_catalog()
    package = catalog.package("chatterbox_q8_0")

    assert package.repo == "audio-cpp/audio.cpp-gguf"
    assert package.revision == "main"
    assert package.local_files == (Path("chatterbox-q8_0.gguf"),)
    assert recommended_package("chatterbox") == "chatterbox_q8_0"

    # Upstream release-0.5.1 uses strip_prefix="." here.  It means no strip,
    # not a literal directory named dot.
    assert catalog.package("vietneu_tts_v3_turbo_q8_0").local_files == (Path("model.gguf"),)


@pytest.mark.unit
@pytest.mark.usefixtures("bundled_catalog")
def test_resolve_task_uses_compiled_ids_and_specialized_package_semantics():
    assert resolve_task("chatterbox", "chatterbox_q8_0", "clone") == "clon"
    assert (
        resolve_task("qwen3_tts", "qwen3_tts_1_7b_voicedesign_q8_0", "auto") == "vdes"
    )
    assert (
        resolve_task("irodori_tts", "irodori_tts_600m_v3_voicedesign_f16", "auto") == "vdes"
    )
    assert resolve_task("qwen3_tts", "qwen3_tts_1_7b_base_q8_0", "auto") == "tts"
    assert resolve_task("pocket_tts", "pocket_tts_english_q8_0", "clone") == "tts"
    with pytest.raises(CatalogError, match="does not belong"):
        resolve_task("chatterbox", "vevo2_q8_0", "auto")


@pytest.mark.unit
@pytest.mark.usefixtures("bundled_catalog")
def test_every_package_maps_to_safe_relative_files():
    for package in load_catalog().packages.values():
        assert package.local_files
        for path in package.local_files:
            assert not path.is_absolute()
            assert ".." not in path.parts


@pytest.mark.unit
def test_installed_catalog_adopts_new_packages_and_compiled_families(tmp_path, monkeypatch):
    from utils.audio_cpp import capabilities
    from utils.audio_cpp import catalog as catalog_module
    from utils.audio_cpp.discovery import package_inference_path, resolve_model

    fallback = _load_bundled_catalog()
    upstream = dict(fallback.family("qwen3_asr").raw)
    package = {
        "id": "new_checkpoint",
        "format": "gguf",
        "target_directory": "New-ASR",
        "files": ["new-q8.gguf"],
    }
    upstream["packages"] = [package]
    (tmp_path / "qwen3_asr.json").write_text(json.dumps(upstream), encoding="utf-8")
    for family_id, task, package_id in (("new_asr", "asr", "asr_weights"), ("music", "gen", "music_weights")):
        spec = dict(upstream, family=family_id, tasks=[task], packages=[dict(package, id=package_id)],
                    capabilities={"asr": ["word_timestamps", "speaker_turns"], "gen": ["music"]})
        (tmp_path / f"{family_id}.json").write_text(json.dumps(spec), encoding="utf-8")
    catalog = _load_catalog(
        tmp_path, loaders={
            "qwen3_asr": {"tasks": {"asr": ["offline"]}},
            "new_asr": {"tasks": {"asr": ["offline"]}},
            "music": {"tasks": {"gen": ["offline"]}},
        },
        release_version="9.9.9", release_tag="v9.9.9", fallback=fallback,
    )
    assert set(catalog.families) == {"qwen3_asr", "new_asr"}
    assert catalog.family("qwen3_asr").recommended_package_id == fallback.family("qwen3_asr").recommended_package_id
    assert catalog.package("new_checkpoint").can_download
    monkeypatch.setattr(catalog_module, "_load_managed_catalog", lambda: catalog)
    data = capabilities.public_capabilities()
    assert data["release"] == "v9.9.9"
    assert data["families"]["new_asr"]["suite_support"] == "untested"
    assert data["families"]["new_asr"]["suite_tasks"] == ["asr"]
    assert data["families"]["new_asr"]["asr_features"] == {"diarization": "unknown", "timing": "unknown"}
    assert data["families"]["new_asr"]["upstream_capabilities"] == {"asr": ["word_timestamps", "speaker_turns"]}
    assert data["families"]["qwen3_asr"]["asr_features"]["timing"] == "optional_forced_aligner"
    assert data["packages"]["new_checkpoint"]["estimated_download_bytes"] is None

    model_dir = tmp_path / "New-ASR"
    model_dir.mkdir()
    (model_dir / "other-f16.gguf").write_bytes(b"f16")
    (model_dir / "new-q8.gguf").write_bytes(b"q8")
    resolved = resolve_model("new_checkpoint", [tmp_path], catalog=catalog)
    assert package_inference_path(resolved.package, resolved.path) == model_dir / "new-q8.gguf"


@pytest.mark.unit
def test_catalog_and_capabilities_recover_after_runtime_lock_clears(tmp_path, monkeypatch):
    from utils.audio_cpp import capabilities, capability_api, catalog, runtime_installer, setup
    from utils.audio_cpp.runtime_integrity import write_integrity
    from utils.audio_cpp.runtime_update import managed_runtime_lock

    root = tmp_path.resolve()
    manifest = runtime_installer.RuntimeManifest(
        backend="cpu", assets=(), required_files=("audiocpp_cli.exe",),
        release_version="9.9.9", release_tag="v9.9.9",
    )
    directory = runtime_installer.runtime_install_path(root, "cpu", manifest)
    specs = directory / "model_specs"
    specs.mkdir(parents=True)
    (directory / "audiocpp_cli.exe").write_bytes(b"test executable")
    upstream = _load_bundled_catalog().family("qwen3_tts").raw
    spec = dict(upstream, family="cosyvoice3", packages=[dict(upstream["packages"][0], id="cosyvoice3_q8_0")])
    (specs / "cosyvoice3.json").write_text(json.dumps(spec), encoding="utf-8")
    write_integrity(directory, manifest)

    calls = []

    def list_loaders(command, **_kwargs):
        calls.append(command)
        return json.dumps({"schema_version": 1, "loaders": {"cosyvoice3": {"tasks": {"tts": ["offline"]}}}})

    # Isolate this cache from any real managed runtime used by other tests.
    uncached_read = catalog._read_managed_catalog.__wrapped__
    monkeypatch.setattr(catalog, "_read_managed_catalog", lru_cache(maxsize=1)(uncached_read))
    monkeypatch.setattr(catalog, "_CATALOG_LOCK_TIMEOUT", 0.05)
    monkeypatch.setattr(catalog.subprocess, "check_output", list_loaders)
    monkeypatch.setattr(setup, "managed_runtime_root", lambda: root)
    monkeypatch.setattr(setup, "preferred_backend", lambda: "cpu")
    monkeypatch.setattr(runtime_installer, "get_runtime_manifests", lambda: {"cpu": manifest})

    handlers = {}
    routes = SimpleNamespace(get=lambda path: lambda handler: handlers.setdefault(path, handler),
                             post=lambda path: lambda handler: handler)
    web = SimpleNamespace(json_response=lambda payload, **kwargs: (payload, kwargs))
    capability_api.register_audio_cpp_capability_routes(routes, web)
    endpoint = handlers["/api/tts-audio-suite/audio-cpp-capabilities"]
    with managed_runtime_lock(root):
        fallback, kwargs = asyncio.run(endpoint(None))
        assert kwargs["headers"]["Cache-Control"] == "no-store"
        assert fallback["catalog_source"] == "bundled"
        assert "cosyvoice3" not in fallback["families"]
        assert not calls

    restored, _ = asyncio.run(endpoint(None))
    assert restored["release"] == "v9.9.9"
    assert restored["catalog_source"] == "managed"
    assert "cosyvoice3" in family_choices()
    assert restored["families"]["cosyvoice3"]["packages"] == ["cosyvoice3_q8_0"]
    assert capabilities.get_capability("cosyvoice3")["suite_tasks"] == ["tts", "srt", "character_switching"]
    assert calls == [[str(directory / "audiocpp_cli.exe"), "--list-loaders", "--json"]]


@pytest.mark.unit
def test_installed_catalog_reuses_legacy_file_if_new_name_is_missing(tmp_path):
    from utils.audio_cpp.discovery import package_inference_path, resolve_model

    fallback = _load_bundled_catalog()
    raw = fallback.family("citrinet_asr").raw
    old = fallback.package("citrinet_asr_q8_0")
    updated_package = {**raw["packages"][0], "files": ["updated-name.gguf"], "strip_prefix": ""}
    (tmp_path / "citrinet_asr.json").write_text(
        json.dumps({**raw, "packages": [updated_package]}), encoding="utf-8"
    )
    current = _load_catalog(
        tmp_path, loaders={"citrinet_asr": {"tasks": {"asr": ["offline"]}}},
        release_version="9.9.9", fallback=fallback,
    )
    directory = tmp_path / old.target_directory
    directory.mkdir()
    legacy_file = directory / old.local_files[0]
    legacy_file.write_bytes(b"old")
    resolved = resolve_model(old.id, [tmp_path], catalog=current)
    assert package_inference_path(resolved.package, resolved.path) == legacy_file

    updated_file = directory / "updated-name.gguf"
    updated_file.write_bytes(b"new")
    resolved = resolve_model(old.id, [tmp_path], catalog=current)
    assert package_inference_path(resolved.package, resolved.path) == updated_file

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.audio_cpp import resolver
from utils.audio_cpp.catalog import load_catalog
from utils.audio_cpp.discovery import package_install_path
from utils.audio_cpp.runtime_installer import runtime_install_path, get_runtime_manifest
from utils.audio_cpp.runtime_integrity import write_integrity
from utils.audio_cpp.settings import AudioCppSettings


@pytest.mark.unit
def test_package_on_disk_checks_exact_files_and_dependencies_without_loading(monkeypatch, tmp_path):
    from utils.audio_cpp.capabilities import get_package_dependencies
    from utils.audio_cpp.catalog import _load_bundled_catalog

    catalog = _load_bundled_catalog()
    shared, managed = tmp_path / "existing-install", tmp_path / "managed"
    settings = AudioCppSettings(
        connection_mode="external",
        external_server_url="http://127.0.0.1:18080",
        model_roots=(str(shared),),
        managed_model_root=str(managed),
    )
    monkeypatch.setattr(resolver, "load_settings", lambda: settings)
    monkeypatch.setattr(resolver, "_catalog_module", lambda: SimpleNamespace(load_catalog=lambda: catalog))
    monkeypatch.setattr(resolver, "_downloader_module", lambda: pytest.fail("Badge invoked downloader"))
    monkeypatch.setattr(resolver, "prepared_binary", lambda *args: pytest.fail("Badge probed the runtime"))
    package = catalog.package("miotts_1_7b_q8_0")
    (dependency,) = get_package_dependencies(package.id)

    def write_package_files(record, root):
        for relative_path in record.local_files:
            file = package_install_path(record, root) / relative_path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"test")

    assert not resolver.audio_cpp_package_on_disk(package.id, "managed")
    write_package_files(package, shared)
    assert not resolver.audio_cpp_package_on_disk(package.id, "managed")
    write_package_files(dependency["package"], managed)
    assert resolver.audio_cpp_package_on_disk(package.id, "managed")
    assert not resolver.audio_cpp_package_on_disk("miotts_1_7b_bf16", "managed")
    assert not resolver.audio_cpp_package_on_disk("../not-a-package", "managed")
    assert not resolver.audio_cpp_package_on_disk(package.id, "auto")  # Machine prefers a remote server.
    assert not resolver.audio_cpp_package_on_disk(package.id, "external_server")
    (package_install_path(package, shared) / package.local_files[0]).write_bytes(b"")
    assert not resolver.audio_cpp_package_on_disk(package.id, "managed")


@pytest.mark.unit
def test_status_keeps_server_light_when_package_lookup_fails(monkeypatch):
    import asyncio
    from utils.audio_cpp import capability_api, session

    handlers = {}
    routes = SimpleNamespace(get=lambda path: lambda handler: handlers.setdefault(path, handler),
                             post=lambda path: lambda handler: handler)
    web = SimpleNamespace(json_response=lambda payload, **kwargs: (payload, kwargs))
    capability_api.register_audio_cpp_capability_routes(routes, web)
    status = handlers["/api/tts-audio-suite/audio-cpp-status"]
    sessions = [{"state": "model_ready"}]
    monkeypatch.setattr(session, "audio_cpp_session_statuses", lambda: sessions)

    seen = []
    def on_disk(package_id, connection_mode):
        seen.append((package_id, connection_mode))
        if connection_mode == "managed":
            return True
        raise OSError("Configured disk unavailable")

    monkeypatch.setattr(resolver, "audio_cpp_package_on_disk", on_disk)
    payload, headers = asyncio.run(status(SimpleNamespace(query={})))
    assert payload == {"sessions": sessions} and seen == []
    assert headers["headers"]["Cache-Control"] == "no-store"
    for mode, complete in (("managed", True), ("auto", False)):
        query = {"package_id": "requested-package", "connection_mode": mode}
        payload, _ = asyncio.run(status(SimpleNamespace(query=query)))
        assert payload == {"sessions": sessions, "package_on_disk": complete}
    assert seen == [("requested-package", "managed"), ("requested-package", "auto")]


@pytest.mark.unit
def test_auto_reuses_machine_external_server_without_loading_owned_dependencies(monkeypatch):
    monkeypatch.setattr(
        resolver,
        "load_settings",
        lambda: AudioCppSettings(
            connection_mode="external",
            external_server_url="HTTP://127.0.0.1:18080/",
            executable_path="C:/ignored/audiocpp_server.exe",
        ),
    )
    monkeypatch.setattr(
        resolver,
        "_catalog_module",
        lambda: (_ for _ in ()).throw(AssertionError("external mode loaded the catalog")),
    )
    monkeypatch.setattr(
        resolver,
        "_downloader_module",
        lambda: (_ for _ in ()).throw(AssertionError("external mode loaded a downloader")),
    )
    monkeypatch.setattr(
        resolver,
        "_runtime_installer_module",
        lambda: (_ for _ in ()).throw(AssertionError("external mode loaded an installer")),
    )

    result = resolver.resolve_audio_cpp_config(
        {
            "config": {
                "connection_mode": "auto",
                "family": "qwen3_tts",
                "package_id": "auto",
                "task": "auto",
            }
        }
    )

    assert result["connection_mode"] == "external_server"
    assert result["server_url"] == "http://127.0.0.1:18080"
    assert result["binary_path"] == ""
    assert result["model_path"] == ""
    assert "model_id" not in result
    assert result["task"] == "auto"


@pytest.mark.unit
def test_owned_explicit_paths_resolve_recommended_package_task_and_cuda(monkeypatch, tmp_path):
    binary = tmp_path / "audiocpp_server.exe"
    binary.write_bytes(b"exe")
    model = tmp_path / "Qwen-VoiceDesign"
    model.mkdir()
    monkeypatch.setattr(resolver, "load_settings", lambda: AudioCppSettings(executable_path=str(binary), model_roots=(str(tmp_path),)))
    monkeypatch.setattr(resolver, "_cuda_available", lambda: True)

    result = resolver.resolve_audio_cpp_config(
        {
            "connection_mode": "managed",
            "family": "qwen3_tts",
            "package_id": "qwen3_tts_1_7b_voicedesign_q8_0",
            "requested_task": "auto",
            "backend": "auto",
            "device": "cuda:2",
            "binary_path": str(binary),
            "model_path": str(model),
            "model_id": "My Qwen model",
        }
    )

    assert result["connection_mode"] == "owned_process"
    assert result["package_id"] == "qwen3_tts_1_7b_voicedesign_q8_0"
    assert result["task"] == "vdes"
    assert result["backend"] == "cuda"
    assert result["device_index"] == 2
    assert result["binary_path"] == str(binary.resolve())
    assert result["model_path"] == str(model.resolve())
    assert result["model_id"] == "My-Qwen-model"


@pytest.mark.unit
def test_owned_reuses_external_model_root_and_configured_runtime_root(monkeypatch, tmp_path):
    external_models = tmp_path / "existing-audio-cpp" / "models"
    managed_models = tmp_path / "suite" / "audio.cpp" / "models"
    configured_runtime = tmp_path / "existing-audio-cpp" / "runtime"
    settings = AudioCppSettings(
        connection_mode="managed",
        model_roots=(str(external_models),),
        managed_model_root=str(managed_models),
        runtime_root=str(configured_runtime),
        runtime_backend="cpu",
    )
    package = load_catalog().package("chatterbox_q8_0")
    installed_model = package_install_path(package, external_models)
    installed_model.mkdir(parents=True)
    (installed_model / package.local_files[0]).write_bytes(b"gguf")
    manifest = get_runtime_manifest("cpu")
    installed_binary = runtime_install_path(configured_runtime, "cpu") / manifest.binary_name("audiocpp_server")
    installed_binary.parent.mkdir(parents=True)
    for name in manifest.required_files:
        path = installed_binary.parent / name
        path.write_bytes(b"exe")
        if manifest.platform == "linux" and name in {"audiocpp_server", "audiocpp_cli"}:
            path.chmod(0o755)
    write_integrity(installed_binary.parent, manifest)
    monkeypatch.setattr(resolver, "load_settings", lambda: settings)

    result = resolver.resolve_audio_cpp_config(
        {
            "connection_mode": "auto",
            "family": "chatterbox",
            "package_id": "auto",
            "task": "auto",
            "backend": "auto",
            "auto_download_model": False,
            "auto_download_runtime": False,
        }
    )

    assert result["package_id"] == "chatterbox_q8_0"
    assert result["task"] == "clon"
    assert result["backend"] == "cpu"
    assert result["model_path"] == str((installed_model / package.local_files[0]).resolve())
    assert result["binary_path"] == str(installed_binary.resolve())
    assert not managed_models.exists()


@pytest.mark.unit
def test_missing_runtime_never_installs_or_downloads_model_even_with_legacy_permission(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(resolver, "load_settings", lambda: AudioCppSettings(runtime_root=str(tmp_path / "runtime")))
    monkeypatch.setattr(resolver, "_downloader_module", lambda: calls.append("model-downloader"))
    monkeypatch.setattr(resolver, "_runtime_installer_module", lambda: calls.append("runtime-installer"))
    with pytest.raises(resolver.AudioCppResolutionError, match="AUDIO_CPP_SETUP_REQUIRED"):
        resolver.resolve_audio_cpp_config({
            "connection_mode": "managed", "family": "chatterbox", "backend": "cpu",
            "auto_download_model": True, "auto_download_runtime": True,
        })
    assert calls == []
    assert not (tmp_path / "runtime").exists()


@pytest.mark.unit
def test_prepared_server_still_allows_model_downloads(monkeypatch, tmp_path):
    binary = tmp_path / "audiocpp_server.exe"
    binary.write_bytes(b"trusted-local-server")
    root = tmp_path / "models"
    settings = AudioCppSettings(executable_path=str(binary), managed_model_root=str(root))
    monkeypatch.setattr(resolver, "load_settings", lambda: settings)
    calls = []
    def install_package(package, models_root, **kwargs):
        calls.append(Path(models_root))
        target = package_install_path(package, models_root)
        target.mkdir(parents=True)
        for name in package.local_files:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"gguf")
        return SimpleNamespace(path=target)
    monkeypatch.setattr(resolver, "_downloader_module", lambda: SimpleNamespace(install_package=install_package))
    result = resolver.resolve_audio_cpp_config({"family": "chatterbox", "backend": "cpu", "auto_download_model": True})
    assert calls == [root]
    assert Path(result["model_path"]).is_relative_to(root)
    assert result["binary_path"] == str(binary.resolve())


@pytest.mark.unit
def test_missing_model_without_permission_has_actionable_error(monkeypatch, tmp_path):
    managed_models = tmp_path / "managed" / "models"
    binary = tmp_path / "audiocpp_server.exe"
    binary.write_bytes(b"exe")
    monkeypatch.setattr(
        resolver,
        "load_settings",
        lambda: AudioCppSettings(managed_model_root=str(managed_models), executable_path=str(binary)),
    )

    with pytest.raises(resolver.AudioCppResolutionError, match="enable auto_download_model"):
        resolver.resolve_audio_cpp_config(
            {
                "connection_mode": "managed",
                "family": "chatterbox",
                "package_id": "chatterbox_q8_0",
                "backend": "cpu",
                "binary_path": str(binary),
                "auto_download_model": False,
            }
        )


@pytest.mark.unit
def test_miotts_installs_codec_dependency_and_sets_absolute_session_path(monkeypatch, tmp_path):
    managed_models = tmp_path / "managed" / "models"
    catalog = resolver._catalog_module().load_catalog()
    miotts = catalog.package("miotts_1_7b_q8_0")
    miotts_dir = package_install_path(miotts, managed_models)
    for relative in miotts.local_files:
        target = miotts_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"miotts")
    binary = tmp_path / "audiocpp_server.exe"
    binary.write_bytes(b"exe")
    installed = {}

    def install_package(package, root, **_kwargs):
        target = package_install_path(package, root)
        for relative in package.local_files:
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"codec")
        installed[package.id] = target
        return SimpleNamespace(path=target, bytes_downloaded=5)

    monkeypatch.setattr(
        resolver,
        "load_settings",
        lambda: AudioCppSettings(managed_model_root=str(managed_models), executable_path=str(binary)),
    )
    monkeypatch.setattr(
        resolver,
        "_downloader_module",
        lambda: SimpleNamespace(install_package=install_package),
    )

    result = resolver.resolve_audio_cpp_config(
        {
            "connection_mode": "managed",
            "family": "miotts",
            "package_id": "miotts_1_7b_q8_0",
            "backend": "cpu",
            "binary_path": str(binary),
            "auto_download_model": True,
        }
    )

    assert "miocodec_q8_0" in installed
    assert result["session_options"]["miotts.codec_model_path"] == str(
        installed["miocodec_q8_0"].resolve()
    )


@pytest.mark.unit
def test_owned_existing_binary_allows_explicit_hip_backend(monkeypatch, tmp_path):
    binary = tmp_path / "audiocpp_server.exe"
    binary.write_bytes(b"exe")
    model = tmp_path / "model"
    model.mkdir()
    monkeypatch.setattr(resolver, "load_settings", lambda: AudioCppSettings(executable_path=str(binary), model_roots=(str(tmp_path),)))

    result = resolver.resolve_audio_cpp_config(
        {
            "connection_mode": "existing_binary",
            "family": "chatterbox",
            "package_id": "chatterbox_q8_0",
            "backend": "hip",
            "binary_path": str(binary),
            "model_path": str(model),
        }
    )

    assert result["backend"] == "hip"
    assert result["binary_path"] == str(binary.resolve())


@pytest.mark.unit
def test_cpu_backend_reuses_installed_cuda_profile_before_downloading_duplicate(
    monkeypatch, tmp_path
):
    from utils.audio_cpp import setup
    from utils.audio_cpp.runtime_installer import WINDOWS_RUNTIME_MANIFESTS

    monkeypatch.setattr(setup, "get_runtime_manifests", lambda: WINDOWS_RUNTIME_MANIFESTS)
    model = tmp_path / "model"
    model.mkdir()
    runtime_root = tmp_path / "runtime"
    manifest = WINDOWS_RUNTIME_MANIFESTS["cuda"]
    cuda_binary = runtime_install_path(runtime_root, "cuda", manifest) / "audiocpp_server.exe"
    cuda_binary.parent.mkdir(parents=True)
    for name in manifest.required_files:
        (cuda_binary.parent / name).write_bytes(b"runtime-file")
    write_integrity(cuda_binary.parent, manifest)
    monkeypatch.setattr(
        resolver,
        "load_settings",
        lambda: AudioCppSettings(runtime_root=str(runtime_root), runtime_backend="cpu", model_roots=(str(tmp_path),)),
    )

    result = resolver.resolve_audio_cpp_config(
        {
            "connection_mode": "managed",
            "family": "chatterbox",
            "package_id": "chatterbox_q8_0",
            "model_path": str(model),
            "backend": "auto",
            "auto_download_runtime": False,
        }
    )

    assert result["backend"] == "cpu"
    assert result["binary_path"] == str(cuda_binary.resolve())


@pytest.mark.unit
@pytest.mark.parametrize("field,value", [
    ("binary_path", "C:/Windows/System32/cmd.exe"),
    ("server_url", "http://untrusted.example"),
    ("binary_args", ["-c", "malicious-command"]),
    ("environment", {"PATH": "attacker"}),
    ("temp_root", "C:/arbitrary"),
    ("runtime_root", "C:/arbitrary"),
    ("model_spec_override", "C:/arbitrary"),
])
def test_workflow_cannot_override_process_authority(monkeypatch, field, value):
    monkeypatch.setattr(resolver, "load_settings", lambda: AudioCppSettings())
    with pytest.raises(resolver.AudioCppResolutionError, match="machine settings"):
        resolver.resolve_audio_cpp_config({"family": "chatterbox", field: value})

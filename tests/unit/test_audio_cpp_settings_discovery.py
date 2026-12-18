import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.audio_cpp.catalog import load_catalog
from utils.audio_cpp.discovery import (
    find_installed_package,
    package_install_path,
    resolve_model,
    resolve_model_roots,
)
from utils.audio_cpp.settings import AudioCppSettings, get_settings_path, load_settings, save_settings


class FakeFolderPaths:
    def __init__(self, user_root, models_root, registry):
        self.user_root = Path(user_root)
        self.models_dir = str(models_root)
        self.folder_names_and_paths = {
            key: ([str(path) for path in paths], set()) for key, paths in registry.items()
        }

    def get_system_user_directory(self, name):
        return str(self.user_root / name)

    def get_folder_paths(self, name):
        return list(self.folder_names_and_paths[name][0])


@pytest.mark.unit
def test_settings_live_under_comfyui_system_user_directory_and_round_trip(tmp_path):
    fake = FakeFolderPaths(tmp_path / "user", tmp_path / "models", {})
    expected = tmp_path / "user" / "tts_audio_suite" / "audio_cpp" / "settings.json"
    settings = AudioCppSettings(
        connection_mode="external",
        external_server_url="http://127.0.0.1:19090",
        model_roots=(str(tmp_path / "shared"),),
        runtime_backend="cuda",
        extras={"future_key": {"kept": True}},
    )

    assert get_settings_path(fake) == expected
    assert save_settings(settings, folder_paths_module=fake) == expected
    loaded = load_settings(folder_paths_module=fake, strict=True)
    assert loaded == settings
    assert json.loads(expected.read_text(encoding="utf-8"))["future_key"] == {"kept": True}
    assert not list(expected.parent.glob("*.tmp"))


@pytest.mark.unit
def test_broken_settings_fail_safe_unless_strict(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{broken", encoding="utf-8")

    assert load_settings(path) == AudioCppSettings()
    with pytest.raises(json.JSONDecodeError):
        load_settings(path, strict=True)


@pytest.mark.unit
def test_model_root_precedence_deduplicates_and_keeps_managed_last(tmp_path):
    explicit = tmp_path / "explicit"
    configured = tmp_path / "configured"
    dedicated = tmp_path / "dedicated"
    tts_primary = tmp_path / "tts-primary"
    tts_secondary = tmp_path / "tts-secondary"
    managed = tts_primary / "audio.cpp" / "models"
    fake = FakeFolderPaths(
        tmp_path / "user",
        tmp_path / "models",
        {"audio_cpp": [dedicated], "TTS": [tts_primary, tts_secondary]},
    )
    settings = AudioCppSettings(
        model_roots=(str(configured), str(dedicated)),
        managed_model_root=str(managed),
    )

    assert resolve_model_roots(
        [explicit, managed], settings=settings, folder_paths_module=fake
    ) == [
        explicit,
        configured,
        dedicated,
        tts_secondary / "audio.cpp" / "models",
        managed,
    ]


@pytest.mark.unit
def test_discovery_prefers_existing_external_model_without_copying(tmp_path):
    package = load_catalog().package("chatterbox_q8_0")
    external = tmp_path / "existing-audio-cpp-models"
    managed = tmp_path / "managed"
    installed = package_install_path(package, external)
    installed.mkdir(parents=True)
    (installed / package.local_files[0]).write_bytes(b"gguf")

    assert find_installed_package(package, [external, managed]) == installed
    resolved = resolve_model(package.id, [external, managed])
    assert resolved is not None
    assert resolved.root == external
    assert resolved.path == installed
    assert not managed.exists()


@pytest.mark.unit
def test_install_preference_defaults_off_and_requires_boolean(tmp_path):
    from utils.audio_cpp.settings import SettingsError
    assert AudioCppSettings().install_runtime is False
    with pytest.raises(SettingsError, match="true or false"):
        AudioCppSettings.from_mapping({"install_runtime": "false"})
    path = tmp_path / "settings.json"
    save_settings(AudioCppSettings(install_runtime=True, runtime_backend="cpu"), path)
    assert load_settings(path, strict=True).install_runtime is True


@pytest.mark.unit
@pytest.mark.parametrize("backend", [[], {}, None, 1])
def test_setup_rejects_non_string_backend_without_writing(monkeypatch, backend):
    from utils.audio_cpp import setup
    monkeypatch.setattr(setup, "save_settings", lambda *args: pytest.fail("Invalid request wrote settings"))
    with pytest.raises(ValueError, match="Invalid"):
        setup.save_install_preference({"install_runtime": True, "runtime_backend": backend})


@pytest.mark.unit
def test_installer_uses_remembered_comfyui_user_settings(monkeypatch, tmp_path):
    from utils.audio_cpp import settings
    from utils.runtimes import settings as shared_settings
    monkeypatch.setattr(settings, "_import_folder_paths", lambda: None)
    monkeypatch.setattr(shared_settings, "settings_path", lambda: tmp_path / "custom-user" / "__tts_audio_suite" / "runtime_settings.json")
    assert settings.get_settings_path() == tmp_path / "custom-user" / "__tts_audio_suite" / "audio_cpp" / "settings.json"


@pytest.mark.unit
def test_linux_manual_install_command_keeps_venv_and_custom_user_directory(monkeypatch):
    import shlex
    from pathlib import PurePosixPath
    from utils.audio_cpp import setup

    interpreter = "/opt/ComfyUI env/venv/bin/python"
    user_dir = "/home/o'neil/comfy user"
    root = PurePosixPath("/opt/ComfyUI/custom_nodes/TTS Suite")
    settings_file = PurePosixPath(user_dir) / "__tts_audio_suite/audio_cpp/settings.json"
    monkeypatch.setattr(sys, "executable", interpreter)
    monkeypatch.setattr(setup, "PROJECT_ROOT", root)

    instructions = setup._manual_install_command("linux", settings_file)

    assert instructions["shell"] == "Linux terminal"
    assert shlex.split(instructions["command"]) == [
        "env", f"TTS_AUDIO_SUITE_USER_DIRECTORY={user_dir}", interpreter, str(root / "install.py"), "--audio-cpp-only",
    ]


@pytest.mark.unit
def test_windows_manual_install_command_quotes_literal_paths(monkeypatch):
    from pathlib import PureWindowsPath
    from utils.audio_cpp import setup

    interpreter = r"C:\Comfy's Portable\python_embeded\python.exe"
    root = PureWindowsPath(r"D:\Comfy$ Test\O’Neil\Suite")
    settings_file = PureWindowsPath(r"D:\Comfy's User\__tts_audio_suite\audio_cpp\settings.json")
    monkeypatch.setattr(sys, "executable", interpreter)
    monkeypatch.setattr(setup, "PROJECT_ROOT", root)

    assert setup._manual_install_command("windows", settings_file) == {
        "shell": "PowerShell",
        "command": (
            r"$env:TTS_AUDIO_SUITE_USER_DIRECTORY = 'D:\Comfy''s User'; "
            r"& 'C:\Comfy''s Portable\python_embeded\python.exe' 'D:\Comfy$ Test\O’’Neil\Suite\install.py' --audio-cpp-only"
        ),
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_setup_http_only_saves_preferences_and_rejects_foreign_origin(monkeypatch):
    from types import SimpleNamespace
    from utils.audio_cpp import setup, setup_api, runtime_installer
    handlers = {}
    class Routes:
        def get(self, path):
            return lambda function: handlers.setdefault(("GET", path), function)
        def post(self, path):
            return lambda function: handlers.setdefault(("POST", path), function)
    web = SimpleNamespace(json_response=lambda value, status=200, **kwargs: SimpleNamespace(data=value, status=status))
    monkeypatch.setattr(setup, "setup_status", lambda: {"runtime_ready": False})
    monkeypatch.setattr(setup, "runtime_updates_status", lambda: {"release": "v9.9.9", "profiles": {}})
    saved = []
    monkeypatch.setattr(setup, "save_install_preference", lambda value: saved.append(value))
    monkeypatch.setattr(runtime_installer, "install_managed_runtime", lambda *args, **kwargs: pytest.fail("HTTP invoked installer"))
    setup_api.register_audio_cpp_setup_routes(Routes(), web)
    check = await handlers[("GET", "/api/tts-audio-suite/audio-cpp-setup/updates")](None)
    assert check.data["release"] == "v9.9.9"
    assert saved == []
    async def body():
        return {"install_runtime": True, "runtime_backend": "cpu"}
    request = SimpleNamespace(headers={"Origin": "http://foreign.example"}, scheme="http", host="127.0.0.1:8188", json=body)
    handler = handlers[("POST", "/api/tts-audio-suite/audio-cpp-setup")]
    assert (await handler(request)).status == 403
    assert saved == []
    request.headers["Origin"] = "http://127.0.0.1:8188"
    assert (await handler(request)).status == 200
    assert saved == [{"install_runtime": True, "runtime_backend": "cpu"}]

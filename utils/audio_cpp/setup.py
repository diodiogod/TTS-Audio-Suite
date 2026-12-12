"""Optional installation hook and read-only resolution of prepared audio.cpp runtimes."""

import shlex
import sys
from dataclasses import replace
from pathlib import Path

from .settings import load_settings, get_settings_path, save_settings
from .releases import fetch_latest_release
from .runtime_installer import UNSUPPORTED_PLATFORM, RuntimeInstallError, get_runtime_manifests, runtime_install_path
from .runtime_integrity import verify_integrity
from .runtime_update import installed_manifest, release_manifest, update_managed_runtime


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETUP_REQUIRED = "AUDIO_CPP_SETUP_REQUIRED"


def _powershell_quote(value):
    # PowerShell treats smart single quotes as delimiters too.
    return "'" + value.replace("'", "''").replace("‘", "‘‘").replace("’", "’’") + "'"


def _manual_install_command(platform, settings_file):
    """Return terminal instructions only; a setup request never runs a command."""
    if not sys.executable or platform not in {"windows", "linux"}:
        return None
    executable = sys.executable
    # Do not resolve the interpreter: a venv's Python is often a symlink.
    if platform == "windows" and Path(executable).name.lower() == "pythonw.exe":
        console_python = Path(executable).with_name("python.exe")
        if console_python.is_file():
            executable = str(console_python)
    installer = str(PROJECT_ROOT / "install.py")
    system_user_dir = settings_file.parent.parent
    user_dir = str(system_user_dir.parent) if system_user_dir.name == "__tts_audio_suite" else None
    if platform == "windows":
        windows_prefix = f"$env:TTS_AUDIO_SUITE_USER_DIRECTORY = {_powershell_quote(user_dir)}; " if user_dir else ""
        command = f"{windows_prefix}& {_powershell_quote(executable)} {_powershell_quote(installer)} --audio-cpp-only"
        return {"shell": "PowerShell", "command": command}
    linux_prefix = f"env TTS_AUDIO_SUITE_USER_DIRECTORY={shlex.quote(user_dir)} " if user_dir else ""
    return {"shell": "Linux terminal", "command": f"{linux_prefix}{shlex.join([executable, installer, '--audio-cpp-only'])}"}


def managed_runtime_root(settings=None):
    settings = settings or load_settings(strict=True)
    # Executables belong outside data/model folders writable by workflows.
    return Path(settings.runtime_root).expanduser().resolve() if settings.runtime_root else PROJECT_ROOT / "runtimes" / "audio_cpp"


def preferred_backend(settings=None):
    settings = settings or load_settings(strict=True)
    if settings.runtime_backend != "auto":
        return settings.runtime_backend
    if get_runtime_manifests().keys() == {"cpu"}:
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except (ImportError, RuntimeError):
        return "cpu"


def prepared_binary(settings, backend, *, hashes=True):
    if settings.executable_path:
        path = Path(settings.executable_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Configured audio.cpp server does not exist: {path}")
        return path
    root = managed_runtime_root(settings)
    manifests = get_runtime_manifests()
    if not manifests:
        raise ValueError(f"{SETUP_REQUIRED}: {UNSUPPORTED_PLATFORM} Configure an existing executable or server.")
    if backend not in manifests:
        raise ValueError(
            f"{SETUP_REQUIRED}: Managed Audio.cpp has no {backend} build for this platform. "
            f"Choose {' or '.join(manifests)} or configure an existing executable or server."
        )
    for candidate_backend in (["cpu", "cuda"] if backend == "cpu" else [backend]):
        template = manifests.get(candidate_backend)
        if template is None:
            continue
        try:
            manifest = installed_manifest(root, template)
        except RuntimeInstallError as exc:
            raise ValueError(str(exc)) from exc
        path = runtime_install_path(root, candidate_backend, manifest)
        if path.resolve() == path and verify_integrity(path, manifest, hashes=hashes):
            return path / manifest.binary_name("audiocpp_server")
    raise ValueError(
        f"{SETUP_REQUIRED}: audio.cpp {backend} needs installation or repair. "
        "Open TTS Audio Suite > Audio.cpp setup to install through Manager or copy the manual command. "
        "Restart after installation. Generation never installs the server."
    )


def setup_status():
    settings = load_settings(strict=True)
    manifests = get_runtime_manifests()
    recommended_backend = preferred_backend(replace(settings, runtime_backend="auto"))
    backend = preferred_backend(settings)
    if manifests and backend not in manifests:
        backend = recommended_backend
    manifest = manifests.get(backend)
    settings_file = get_settings_path()
    root = managed_runtime_root(settings).resolve()
    try:
        binary = prepared_binary(settings, backend, hashes=False)
        ready, error = True, ""
    except ValueError as exc:
        binary, ready, error = None, False, str(exc)
    profiles = {}
    for name, template in manifests.items():
        try:
            profile = installed_manifest(root, template)
            profile_path = runtime_install_path(root, name, profile)
            profile_ready = profile_path.resolve() == profile_path and verify_integrity(profile_path, profile, hashes=False)
            profiles[name] = {"version": profile.release_version if profile_path.exists() else None, "ready": profile_ready}
        except RuntimeInstallError as exc:
            profiles[name] = {"version": None, "ready": False, "error": str(exc)}
    return {
        "install_runtime": settings.install_runtime,
        "runtime_backend": settings.runtime_backend,
        "selected_backend": backend,
        "recommended_backend": recommended_backend,
        "release": profiles.get(backend, {}).get("version"),
        "profiles": profiles,
        "supported": bool(manifests),
        "experimental": bool(manifest and manifest.platform == "linux"),
        "runtime_ready": ready,
        "runtime_folder": str(root),
        "existing_binary": bool(settings.executable_path),
        "settings_file": str(settings_file),
        "installation_directory": PROJECT_ROOT.name,
        "manual_install": _manual_install_command(manifest.platform, settings_file) if manifest else None,
        "binary_path": str(binary) if binary else "",
        "error": error,
    }


def runtime_updates_status():
    """Read-only check. Never downloads or launches Audio.cpp."""
    templates = get_runtime_manifests()
    if not templates:
        raise ValueError(UNSUPPORTED_PLATFORM)
    release = fetch_latest_release()
    profiles = {}
    for name, template in templates.items():
        try:
            candidate = release_manifest(template, release)
            profiles[name] = {"version": candidate.release_version, "download_bytes": sum(a.size for a in candidate.assets)}
        except ValueError as exc:
            profiles[name] = {"error": str(exc)}
    return {"release": release["tag_name"], "profiles": profiles}


def save_install_preference(value):
    required = {"install_runtime", "runtime_backend"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"update_runtime"}:
        raise ValueError("Expected install_runtime and runtime_backend, with an optional update_runtime request.")
    if type(value["install_runtime"]) is not bool or type(value["runtime_backend"]) is not str or value["runtime_backend"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Invalid audio.cpp installation preference.")
    if type(value.get("update_runtime", False)) is not bool or (value.get("update_runtime") and not value["install_runtime"]):
        raise ValueError("An Audio.cpp update request requires installation opt-in.")
    if value["install_runtime"]:
        manifests = get_runtime_manifests()
        if not manifests:
            raise ValueError(UNSUPPORTED_PLATFORM)
        if value["runtime_backend"] != "auto" and value["runtime_backend"] not in manifests:
            raise ValueError(f"Choose {' or '.join(manifests)} for managed Audio.cpp setup on this platform.")
    settings = load_settings(strict=True)
    if not value["install_runtime"] or value["runtime_backend"] != settings.runtime_backend:
        value = {"update_runtime": False, **value}
    save_settings(replace(settings, **value))
    from utils.runtimes.settings import remember_user_directory
    remember_user_directory()


def prepare_runtime(*, update=False):
    """Called only by install.py, either directly or through Manager."""
    settings = load_settings(strict=True)
    if not settings.install_runtime:
        if update:
            raise ValueError("Open Audio.cpp Setup and check Keep Audio.cpp ready before running this command.")
        print("[i] Optional audio.cpp runtime setup is disabled; installed files are kept.")
        return None
    if settings.executable_path:
        if update or settings.update_runtime:
            raise ValueError("Update your separately configured Audio.cpp executable yourself. The Suite will not replace it.")
        return None
    backend = preferred_backend(settings)
    template = get_runtime_manifests().get(backend)
    if template is None:
        if update or settings.update_runtime:
            raise ValueError(f"No managed Audio.cpp {backend} build on this platform.")
        print(f"[i] Optional Audio.cpp runtime for {backend} is not available on this platform; skipping installation.")
        return None
    root = managed_runtime_root(settings).resolve()
    current = installed_manifest(root, template)
    current_path = runtime_install_path(root, backend, current)
    if not (update or settings.update_runtime) and current_path.resolve() == current_path and verify_integrity(current_path, current):
        print(f"[i] Keeping installed Audio.cpp {current.release_tag} ({backend}).")
        return current_path
    if settings.update_runtime:
        save_settings(replace(settings, update_runtime=False))
    latest = release_manifest(template, fetch_latest_release())
    print(f"[i] Preparing Audio.cpp {latest.release_tag} ({backend}). Model files will not be changed.")
    target = update_managed_runtime(root, template, latest)
    print(f"[+] Audio.cpp {latest.release_tag} is ready: {target}")
    return target

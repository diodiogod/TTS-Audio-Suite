"""Optional installation hook and read-only resolution of prepared audio.cpp runtimes."""

import shlex
import sys
from dataclasses import replace
from pathlib import Path

from .settings import load_settings, get_settings_path, save_settings
from .releases import STABLE_RELEASE_VERSION
from .runtime_installer import UNSUPPORTED_PLATFORM, get_runtime_manifests, runtime_install_path
from .runtime_integrity import verify_integrity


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
        command = f"{windows_prefix}& {_powershell_quote(executable)} {_powershell_quote(installer)}"
        return {"shell": "PowerShell", "command": command}
    linux_prefix = f"env TTS_AUDIO_SUITE_USER_DIRECTORY={shlex.quote(user_dir)} " if user_dir else ""
    return {"shell": "Linux terminal", "command": f"{linux_prefix}{shlex.join([executable, installer])}"}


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
        manifest = manifests.get(candidate_backend)
        if manifest is None:
            continue
        path = runtime_install_path(root, candidate_backend, manifest)
        if verify_integrity(path, manifest, hashes=hashes):
            return path / manifest.binary_name("audiocpp_server")
    raise ValueError(
        f"{SETUP_REQUIRED}: audio.cpp {backend} needs installation or repair. "
        "Open TTS Audio Suite > Audio.cpp setup and click Install through Manager. "
        "Restart when Manager requests it. Generation never installs the server."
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
    try:
        binary = prepared_binary(settings, backend, hashes=False)
        ready, error = True, ""
    except ValueError as exc:
        binary, ready, error = None, False, str(exc)
    profiles = {}
    for name, profile in manifests.items():
        try:
            prepared_binary(settings, name, hashes=False)
            profile_ready = True
        except ValueError:
            profile_ready = False
        profiles[name] = {"download_bytes": sum(asset.size for asset in profile.assets),
                          "ready": profile_ready}
    return {
        "install_runtime": settings.install_runtime,
        "runtime_backend": settings.runtime_backend,
        "selected_backend": backend,
        "recommended_backend": recommended_backend,
        "release": STABLE_RELEASE_VERSION,
        "download_bytes": sum(asset.size for asset in manifest.assets) if manifest else 0,
        "profiles": profiles,
        "supported": bool(manifests),
        "experimental": bool(manifest and manifest.platform == "linux"),
        "runtime_ready": ready,
        "runtime_folder": str(managed_runtime_root(settings)),
        "settings_file": str(settings_file),
        "installation_directory": PROJECT_ROOT.name,
        "manual_install": _manual_install_command(manifest.platform, settings_file) if manifest else None,
        "binary_path": str(binary) if binary else "",
        "error": error,
    }


def save_install_preference(value):
    if not isinstance(value, dict) or set(value) != {"install_runtime", "runtime_backend"}:
        raise ValueError("Expected only install_runtime and runtime_backend.")
    if type(value["install_runtime"]) is not bool or type(value["runtime_backend"]) is not str or value["runtime_backend"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Invalid audio.cpp installation preference.")
    if value["install_runtime"]:
        manifests = get_runtime_manifests()
        if not manifests:
            raise ValueError(UNSUPPORTED_PLATFORM)
        if value["runtime_backend"] != "auto" and value["runtime_backend"] not in manifests:
            raise ValueError(f"Choose {' or '.join(manifests)} for managed Audio.cpp setup on this platform.")
    settings = load_settings(strict=True)
    save_settings(replace(settings, **value))
    from utils.runtimes.settings import remember_user_directory
    remember_user_directory()


def prepare_runtime():
    """Called only by install.py during Manager installation/update/repair."""
    settings = load_settings(strict=True)
    if not settings.install_runtime:
        print("[i] Optional audio.cpp runtime setup is disabled; installed files are kept.")
        return None
    from .runtime_installer import install_managed_runtime
    backend = preferred_backend(settings)
    manifest = get_runtime_manifests().get(backend)
    if manifest is None:
        print(f"[i] Optional Audio.cpp runtime for {backend} is not available on this platform; skipping installation.")
        return None
    root = managed_runtime_root(settings)
    # A repair explicitly requested through Manager may replace an incomplete
    # runtime; the installer stages and verifies before replacing anything.
    target = runtime_install_path(root, backend, manifest)
    print(f"[i] Preparing optional audio.cpp {backend} runtime through the installation hook.")
    valid = verify_integrity(target, manifest)
    return install_managed_runtime(root, backend, overwrite=target.exists() and not valid)

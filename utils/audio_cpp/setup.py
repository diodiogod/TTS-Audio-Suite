"""Optional installation hook and read-only resolution of prepared audio.cpp runtimes."""

import sys
from dataclasses import replace
from pathlib import Path

from .settings import load_settings, get_settings_path, save_settings
from .runtime_installer import get_runtime_manifest, runtime_install_path
from .runtime_integrity import verify_integrity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETUP_REQUIRED = "AUDIO_CPP_SETUP_REQUIRED"


def managed_runtime_root(settings=None):
    settings = settings or load_settings(strict=True)
    # Executables belong outside data/model folders writable by workflows.
    return Path(settings.runtime_root).expanduser().resolve() if settings.runtime_root else PROJECT_ROOT / "runtimes" / "audio_cpp"


def preferred_backend(settings=None):
    settings = settings or load_settings(strict=True)
    if settings.runtime_backend != "auto":
        return settings.runtime_backend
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
    for candidate_backend in (["cpu", "cuda"] if backend == "cpu" else [backend]):
        if candidate_backend not in {"cpu", "cuda"}:
            continue
        manifest = get_runtime_manifest(candidate_backend)
        path = runtime_install_path(root, candidate_backend)
        if verify_integrity(path, manifest, hashes=hashes):
            return path / "audiocpp_server.exe"
    raise ValueError(
        f"{SETUP_REQUIRED}: audio.cpp {backend} needs installation or repair. "
        "Open TTS Audio Suite > Audio.cpp setup and click Install through Manager. "
        "Restart when Manager requests it. Generation never installs the server."
    )


def setup_status():
    settings = load_settings(strict=True)
    backend = preferred_backend(settings)
    manifest = get_runtime_manifest(backend)
    try:
        binary = prepared_binary(settings, backend, hashes=False)
        ready, error = True, ""
    except ValueError as exc:
        binary, ready, error = None, False, str(exc)
    profiles = {}
    for name in ("cpu", "cuda"):
        try:
            prepared_binary(settings, name, hashes=False)
            profile_ready = True
        except ValueError:
            profile_ready = False
        profiles[name] = {"download_bytes": sum(asset.size for asset in get_runtime_manifest(name).assets),
                          "ready": profile_ready}
    return {
        "install_runtime": settings.install_runtime,
        "runtime_backend": settings.runtime_backend,
        "selected_backend": backend,
        "recommended_backend": preferred_backend(replace(settings, runtime_backend="auto")),
        "release": manifest.release_version,
        "download_bytes": sum(asset.size for asset in manifest.assets),
        "profiles": profiles,
        "supported": sys.platform == "win32",
        "runtime_ready": ready,
        "runtime_folder": str(managed_runtime_root(settings)),
        "settings_file": str(get_settings_path()),
        "installation_directory": PROJECT_ROOT.name,
        "binary_path": str(binary) if binary else "",
        "error": error,
    }


def save_install_preference(value):
    if not isinstance(value, dict) or set(value) != {"install_runtime", "runtime_backend"}:
        raise ValueError("Expected only install_runtime and runtime_backend.")
    if type(value["install_runtime"]) is not bool or type(value["runtime_backend"]) is not str or value["runtime_backend"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("Invalid audio.cpp installation preference.")
    if value["install_runtime"] and sys.platform != "win32":
        raise ValueError("Managed audio.cpp installation currently supports Windows only.")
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
    from .runtime_installer import install_windows_runtime
    backend = preferred_backend(settings)
    root = managed_runtime_root(settings)
    # A repair explicitly requested through Manager may replace an incomplete
    # runtime; the installer stages and verifies before replacing anything.
    target = runtime_install_path(root, backend)
    print(f"[i] Preparing optional audio.cpp {backend} runtime through the installation hook.")
    valid = verify_integrity(target, get_runtime_manifest(backend))
    return install_windows_runtime(root, backend, overwrite=target.exists() and not valid)

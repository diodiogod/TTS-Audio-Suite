"""Verified, side-by-side Windows audio.cpp runtime installer."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping, Optional, Sequence, Union

from .releases import STABLE_RELEASE_VERSION, SUPPORTED_RELEASES, get_release
from .downloader import AudioCppDownloadError, ProgressCallback, download_url_to_path
from .runtime_integrity import verify_integrity, write_integrity


class RuntimeInstallError(RuntimeError):
    """Raised when a managed audio.cpp runtime cannot be verified or installed."""


@dataclass(frozen=True)
class RuntimeAsset:
    filename: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class RuntimeManifest:
    backend: str
    assets: tuple[RuntimeAsset, ...]
    required_files: tuple[str, ...]
    release_version: str = STABLE_RELEASE_VERSION
    release_tag: str = ""
    release_commit: str = ""
    profile: str = "default"
    platform: str = "windows"

_STABLE_RELEASE = get_release()
_RELEASE_URL = f"https://github.com/0xShug0/audio.cpp/releases/download/{_STABLE_RELEASE.tag}"

WINDOWS_RUNTIME_MANIFESTS: Mapping[str, RuntimeManifest] = {
    "cpu": RuntimeManifest(
        backend="cpu",
        assets=(
            # The standard 0.9.7 CPU build raises an illegal instruction
            # during Citrinet inference on a Ryzen 7 5800X.
            RuntimeAsset(
                filename=f"audio-{_STABLE_RELEASE.tag}-bin-windows-x64-cpu-portable.zip",
                url=f"{_RELEASE_URL}/audio-{_STABLE_RELEASE.tag}-bin-windows-x64-cpu-portable.zip",
                size=38_205_663,
                sha256="d6eb194ad9e009d962ac0274825bb042e12d9db82976ca992d6c27cbc6bd078f",
            ),
        ),
        required_files=("audiocpp_server.exe", "audiocpp_cli.exe"),
        release_tag=_STABLE_RELEASE.tag,
        release_commit=_STABLE_RELEASE.commit,
        profile="portable",
    ),
    "cuda": RuntimeManifest(
        backend="cuda",
        assets=(
            RuntimeAsset(
                filename=f"audio-{_STABLE_RELEASE.tag}-bin-windows-x64-cuda13.3.zip",
                url=f"{_RELEASE_URL}/audio-{_STABLE_RELEASE.tag}-bin-windows-x64-cuda13.3.zip",
                size=284_446_511,
                sha256="151c940ec23a0cfa1b6daba554f086bc4e232762095350c6f519c104b30125c7",
            ),
            RuntimeAsset(
                filename=f"audio-{_STABLE_RELEASE.tag}-cudart-windows-x64-cuda13.3.zip",
                url=f"{_RELEASE_URL}/audio-{_STABLE_RELEASE.tag}-cudart-windows-x64-cuda13.3.zip",
                size=575_457_454,
                sha256="09da3ba1498629ffd21a085ae14d66cc191f3c80faec30307a04301419da74b0",
            ),
        ),
        required_files=(
            "audiocpp_server.exe",
            "audiocpp_cli.exe",
            "cublas64_13.dll",
            "cublasLt64_13.dll",
            "cufft64_12.dll",
        ),
        release_tag=_STABLE_RELEASE.tag,
        release_commit=_STABLE_RELEASE.commit,
        profile="cuda13.3",
    ),
}


@dataclass(frozen=True)
class RuntimeInstallResult:
    manifest: RuntimeManifest
    path: Path
    executable: Path
    already_present: bool = False


def get_runtime_manifest(backend: str) -> RuntimeManifest:
    normalized = str(backend).strip().lower()
    try:
        return WINDOWS_RUNTIME_MANIFESTS[normalized]
    except KeyError as exc:
        raise RuntimeInstallError("audio.cpp runtime backend must be 'cpu' or 'cuda'") from exc


def runtime_install_path(
    runtime_root: Union[str, Path], backend: str, manifest: Optional[RuntimeManifest] = None
) -> Path:
    manifest = manifest or get_runtime_manifest(backend)
    return (
        Path(runtime_root).expanduser()
        / f"release-{manifest.release_version}"
        / f"windows-{manifest.backend}-{manifest.profile}"
    )


def runtime_is_complete(path: Union[str, Path], manifest: RuntimeManifest) -> bool:
    root = Path(path)
    return root.is_dir() and all(
        (root / relative).is_file() and (root / relative).stat().st_size > 0
        for relative in manifest.required_files
    )


def active_runtime_path(runtime_root: Union[str, Path], backend: str) -> Path:
    """Resolve a valid explicitly selected runtime, falling back to stable."""
    root = Path(runtime_root).expanduser()
    marker = root / "active.json"
    if marker.is_file():
        try:
            value = json.loads(marker.read_text(encoding="utf-8"))
            version = str(value.get("version", ""))
            selected_backend = str(value.get("backend", ""))
            profile = str(value.get("profile", "default"))
            explicitly_pinned = value.get("pinned") is True
            if (
                selected_backend == backend
                and version in set(SUPPORTED_RELEASES)
                and (version == STABLE_RELEASE_VERSION or explicitly_pinned)
            ):
                candidate = root / f"release-{version}" / f"windows-{backend}-{profile}"
                if candidate.is_dir():
                    return candidate
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return runtime_install_path(root, backend)


def select_installed_runtime(
    runtime_root: Union[str, Path],
    version: str,
    backend: str,
    profile: str = "default",
    *,
    pinned: bool = True,
) -> Path:
    """Atomically select an already installed runtime, enabling rollback."""
    get_release(version)
    root = Path(runtime_root).expanduser()
    candidate = root / f"release-{version}" / f"windows-{backend}-{profile}"
    required = get_runtime_manifest(backend).required_files
    if not candidate.is_dir() or any(not (candidate / item).is_file() for item in required):
        raise RuntimeInstallError(f"Cannot select incomplete audio.cpp runtime: {candidate}")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "active.json"
    temporary = root / ".active.json.tmp"
    temporary.write_text(
        json.dumps(
            {"version": version, "backend": backend, "profile": profile, "pinned": pinned},
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, marker)
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_path(member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or (path.parts and ":" in path.parts[0])
    ):
        raise RuntimeInstallError(f"Unsafe path in runtime archive: {member_name!r}")
    return Path(*path.parts)


def _extract_zip(archive: Path, destination: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                relative = _safe_member_path(info.filename)
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise RuntimeInstallError(f"Runtime archive contains a symlink: {info.filename}")
                target = destination / relative
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info, "r") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeInstallError(f"Cannot extract runtime archive {archive.name}: {exc}") from exc


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)


def _publish_directory(staging: Path, target: Path, overwrite: bool) -> None:
    if not target.exists() and not target.is_symlink():
        staging.rename(target)
        return
    if not overwrite:
        raise RuntimeInstallError(f"Runtime target exists but is incomplete: {target}")
    backup = target.with_name(f".{target.name}.{uuid.uuid4().hex}.backup")
    target.rename(backup)
    try:
        staging.rename(target)
    except BaseException:
        if not target.exists() and backup.exists():
            backup.rename(target)
        raise
    _remove_path(backup)


def install_windows_runtime(
    runtime_root: Union[str, Path],
    backend: str,
    *,
    overwrite: bool = False,
    manifest: Optional[RuntimeManifest] = None,
    platform_name: Optional[str] = None,
    timeout: int = 600,
    opener=None,
    progress: Optional[ProgressCallback] = None,
) -> RuntimeInstallResult:
    """Download, hash, extract, validate, and atomically publish a runtime."""

    platform_value = (platform_name or sys.platform).lower()
    if platform_value not in {"win32", "windows"}:
        raise RuntimeInstallError("Managed audio.cpp release binaries are currently Windows-only")
    selected = manifest or get_runtime_manifest(backend)
    if selected.backend != str(backend).strip().lower():
        raise RuntimeInstallError("Runtime manifest backend does not match the requested backend")
    target = runtime_install_path(runtime_root, selected.backend, selected)
    if runtime_is_complete(target, selected) and verify_integrity(target, selected) and not overwrite:
        select_installed_runtime(
            runtime_root,
            selected.release_version,
            selected.backend,
            selected.profile,
            pinned=False,
        )
        return RuntimeInstallResult(
            selected, target, target / "audiocpp_server.exe", already_present=True
        )
    if (target.exists() or target.is_symlink()) and not overwrite:
        raise RuntimeInstallError(f"Runtime target exists but is incomplete: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{target.name}.", suffix=".staging", dir=target.parent))
    archives = work / "archives"
    payload = work / "payload"
    archives.mkdir()
    payload.mkdir()
    try:
        for asset in selected.assets:
            archive = archives / asset.filename
            try:
                downloaded = download_url_to_path(
                    asset.url,
                    archive,
                    timeout=timeout,
                    opener=opener,
                    progress=progress,
                    progress_label=asset.filename,
                )
            except AudioCppDownloadError as exc:
                raise RuntimeInstallError(str(exc)) from exc
            if downloaded != asset.size:
                raise RuntimeInstallError(
                    f"Runtime asset {asset.filename} has size {downloaded}; expected {asset.size}"
                )
            actual_hash = _sha256(archive)
            if actual_hash.lower() != asset.sha256.lower():
                raise RuntimeInstallError(
                    f"SHA256 mismatch for {asset.filename}: expected {asset.sha256}, got {actual_hash}"
                )
            _extract_zip(archive, payload)

        if not runtime_is_complete(payload, selected):
            missing = [
                item
                for item in selected.required_files
                if not (payload / item).is_file() or (payload / item).stat().st_size == 0
            ]
            raise RuntimeInstallError(f"Runtime staging validation failed; missing: {missing}")
        write_integrity(payload, selected)
        _publish_directory(payload, target, overwrite=overwrite)
        result = RuntimeInstallResult(selected, target, target / "audiocpp_server.exe")
        marker = Path(runtime_root).expanduser() / "active.json"
        marker_tmp = marker.with_suffix(".tmp")
        marker_tmp.write_text(
            json.dumps(
                {
                    "version": selected.release_version,
                    "backend": selected.backend,
                    "profile": selected.profile,
                    "pinned": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(marker_tmp, marker)
        return result
    finally:
        _remove_path(work)

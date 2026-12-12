"""Verified, side-by-side audio.cpp runtime installer."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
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

    def binary_name(self, stem: str) -> str:
        return f"{stem}.exe" if self.platform == "windows" else stem

_STABLE_RELEASE = get_release()
_RELEASE_URL = f"https://github.com/0xShug0/audio.cpp/releases/download/{_STABLE_RELEASE.tag}"

# The shipped hashes recognize already-installed v0.9.7 runtimes. New installs
# derive version and hashes from official release metadata, not these archives.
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


LINUX_RUNTIME_MANIFESTS: Mapping[str, RuntimeManifest] = {
    "cpu": RuntimeManifest(
        backend="cpu",
        assets=(
            RuntimeAsset(
                filename=f"audio-{_STABLE_RELEASE.tag}-bin-ubuntu-x64-cpu-portable.tar.gz",
                url=f"{_RELEASE_URL}/audio-{_STABLE_RELEASE.tag}-bin-ubuntu-x64-cpu-portable.tar.gz",
                size=73_750_946,
                sha256="32b0e038296de3ebc4aff83d8b24d8cea4f620c9a7420cfacf1914895d7027f5",
            ),
        ),
        required_files=("audiocpp_server", "audiocpp_cli", "libggml.so.0", "libggml-base.so.0"),
        release_tag=_STABLE_RELEASE.tag,
        release_commit=_STABLE_RELEASE.commit,
        profile="portable",
        platform="linux",
    ),
}

UNSUPPORTED_PLATFORM = "Managed Audio.cpp setup supports Windows and experimental Linux x86-64 (CPU only)."


@dataclass(frozen=True)
class RuntimeInstallResult:
    manifest: RuntimeManifest
    path: Path
    executable: Path
    already_present: bool = False


def get_runtime_manifests(
    *, platform_name: Optional[str] = None, machine_name: Optional[str] = None
) -> Mapping[str, RuntimeManifest]:
    system = (platform_name or sys.platform).lower()
    if system in {"win32", "windows"}:
        return WINDOWS_RUNTIME_MANIFESTS
    if system.startswith("linux") and (machine_name or platform.machine()).lower() in {"x86_64", "amd64"}:
        return LINUX_RUNTIME_MANIFESTS
    return {}


def get_runtime_manifest(
    backend: str, *, platform_name: Optional[str] = None, machine_name: Optional[str] = None
) -> RuntimeManifest:
    normalized = str(backend).strip().lower()
    manifests = get_runtime_manifests(platform_name=platform_name, machine_name=machine_name)
    if not manifests:
        raise RuntimeInstallError(UNSUPPORTED_PLATFORM)
    try:
        return manifests[normalized]
    except KeyError as exc:
        raise RuntimeInstallError(
            f"No managed Audio.cpp runtime for backend '{normalized}' on this platform. "
            f"Choose {' or '.join(manifests)}, or configure an existing executable or server."
        ) from exc


def runtime_install_path(
    runtime_root: Union[str, Path], backend: str, manifest: Optional[RuntimeManifest] = None
) -> Path:
    manifest = manifest or get_runtime_manifest(backend)
    return (
        Path(runtime_root).expanduser()
        / f"release-{manifest.release_version}"
        / f"{manifest.platform}-{manifest.backend}-{manifest.profile}"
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
    manifest = get_runtime_manifest(backend)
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
                and value.get("platform", "windows") == manifest.platform
                and version in set(SUPPORTED_RELEASES)
                and (version == STABLE_RELEASE_VERSION or explicitly_pinned)
            ):
                candidate = root / f"release-{version}" / f"{manifest.platform}-{backend}-{profile}"
                if candidate.is_dir():
                    return candidate
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return runtime_install_path(root, backend, manifest)


def select_installed_runtime(
    runtime_root: Union[str, Path],
    version: str,
    backend: str,
    profile: str = "default",
    *,
    pinned: bool = True,
    manifest: Optional[RuntimeManifest] = None,
) -> Path:
    """Atomically select an already installed runtime, enabling rollback."""
    get_release(version)
    root = Path(runtime_root).expanduser()
    manifest = manifest or get_runtime_manifest(backend)
    candidate = root / f"release-{version}" / f"{manifest.platform}-{backend}-{profile}"
    if not runtime_is_complete(candidate, manifest):
        raise RuntimeInstallError(f"Cannot select incomplete audio.cpp runtime: {candidate}")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "active.json"
    temporary = root / ".active.json.tmp"
    temporary.write_text(
        json.dumps(
            {"version": version, "backend": backend, "profile": profile, "platform": manifest.platform, "pinned": pinned},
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


def verify_runtime_archive(path: Path, asset: RuntimeAsset) -> None:
    size = path.stat().st_size
    if size != asset.size:
        raise RuntimeInstallError(f"Runtime asset {asset.filename} has size {size}; expected {asset.size}")
    if _sha256(path).lower() != asset.sha256.lower():
        raise RuntimeInstallError(f"SHA256 mismatch for {asset.filename}")


def download_runtime_archive(path: Path, asset: RuntimeAsset, *, timeout=600, opener=None, progress=None) -> None:
    try:
        download_url_to_path(
            asset.url, path, timeout=timeout, opener=opener, progress=progress,
            progress_label=asset.filename, expected_size=asset.size,
        )
    except AudioCppDownloadError as exc:
        raise RuntimeInstallError(str(exc)) from exc
    verify_runtime_archive(path, asset)


def _safe_member_path(member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(":" in part for part in path.parts)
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


def _extract_tar_gz(archive: Path, destination: Path) -> None:
    try:
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                target = destination / _safe_member_path(member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if member.type not in {tarfile.REGTYPE, tarfile.AREGTYPE}:
                    raise RuntimeInstallError(f"Runtime archive member is not a regular file: {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                # Keep executability without applying archive owners or privileged mode bits.
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
    except (OSError, tarfile.TarError) as exc:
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


def install_managed_runtime(
    runtime_root: Union[str, Path],
    backend: str,
    *,
    overwrite: bool = False,
    manifest: Optional[RuntimeManifest] = None,
    platform_name: Optional[str] = None,
    machine_name: Optional[str] = None,
    timeout: int = 600,
    opener=None,
    progress: Optional[ProgressCallback] = None,
) -> RuntimeInstallResult:
    """Download, hash, extract, validate, and atomically publish a runtime."""

    available = get_runtime_manifest(backend, platform_name=platform_name, machine_name=machine_name)
    selected = manifest or available
    if (selected.platform, selected.backend) != (available.platform, available.backend):
        raise RuntimeInstallError("Runtime manifest does not match the requested platform or backend")
    target = runtime_install_path(runtime_root, selected.backend, selected)
    executable = target / selected.binary_name("audiocpp_server")
    if runtime_is_complete(target, selected) and verify_integrity(target, selected) and not overwrite:
        select_installed_runtime(
            runtime_root,
            selected.release_version,
            selected.backend,
            selected.profile,
            pinned=False,
            manifest=selected,
        )
        return RuntimeInstallResult(selected, target, executable, already_present=True)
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
            download_runtime_archive(archive, asset, timeout=timeout, opener=opener, progress=progress)
            if selected.platform == "linux":
                _extract_tar_gz(archive, payload)
            else:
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
        select_installed_runtime(
            runtime_root, selected.release_version, selected.backend, selected.profile, pinned=False, manifest=selected
        )
        return RuntimeInstallResult(selected, target, executable)
    finally:
        _remove_path(work)

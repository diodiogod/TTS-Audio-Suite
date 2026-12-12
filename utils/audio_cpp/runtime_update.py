"""Resolve official releases and replace only Suite-managed runtime binaries."""

from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile

from .releases import RELEASE_DOWNLOAD_ROOT, official_https_open, stable_version
from .runtime_installer import (
    RuntimeAsset, RuntimeInstallError, _extract_tar_gz, _extract_zip, _safe_member_path,
    download_runtime_archive, runtime_install_path, runtime_is_complete, verify_runtime_archive,
)
from .runtime_integrity import INTEGRITY_FILENAME, verify_integrity, write_integrity


def release_manifest(template, release):
    """Use only this platform's known build layout and official SHA-256 digests."""
    tag = release.get("tag_name")
    version = stable_version(tag)
    records = {
        item.get("name"): item for item in release["assets"]
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    assets = []
    for legacy in template.assets:
        suffix = legacy.filename.removeprefix(f"audio-{template.release_tag}-")
        name = f"audio-{tag}-{suffix}"
        record = records.get(name, {})
        digest = record.get("digest")
        size = record.get("size")
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
            raise ValueError(f"Audio.cpp {tag} has no verified download for {name}. The installed runtime was not changed.")
        assets.append(RuntimeAsset(name, f"{RELEASE_DOWNLOAD_ROOT}/{tag}/{name}", size, digest[7:].lower()))
    return replace(template, assets=tuple(assets), release_version=version, release_tag=tag, release_commit="")


def version_key(version):
    return tuple(int(part) for part in version.split("."))


def _selection_file(root, template):
    return root / f"active-{template.platform}-{template.backend}.json"


def _contained_path(root, path):
    if not path.is_relative_to(root) or path == root or path.resolve() != path:
        raise RuntimeInstallError(f"Refusing to modify a linked or out-of-scope audio.cpp path: {path}")
    return path


def installed_manifest(runtime_root, template):
    """Read the installer's local selection, or recognize the previous pinned layout."""
    root = Path(runtime_root).resolve()
    marker = _selection_file(root, template)
    if not marker.exists() and not marker.is_symlink():
        return template
    try:
        record = json.loads(_contained_path(root, marker).read_text(encoding="utf-8"))
        return release_manifest(template, record)
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        raise RuntimeInstallError(f"Invalid installed Audio.cpp selection: {marker}. {exc}") from exc


def _select_runtime(root, template, manifest):
    marker = _selection_file(root, template)
    _contained_path(root, marker)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump({
            "tag_name": manifest.release_tag,
            "assets": [{"name": a.filename, "size": a.size, "digest": f"sha256:{a.sha256}"} for a in manifest.assets],
        }, handle)
    try:
        temporary.replace(marker)
    finally:
        temporary.unlink(missing_ok=True)


def managed_runtime_lock(runtime_root, *, timeout=0):
    # Serialize updates and new launches across ComfyUI and installer processes.
    # Existing server processes are checked separately before their files are removed.
    from filelock import FileLock

    root = Path(runtime_root).resolve()
    lock_file = _contained_path(root, root / ".runtime.lock")
    return FileLock(str(lock_file), timeout=timeout)


def _check_not_running(paths):
    import psutil

    executables = {
        path / manifest.binary_name(stem)
        for path, manifest in paths.items()
        for stem in ("audiocpp_server", "audiocpp_cli")
    }
    names = {path.name.casefold() for path in executables}
    for process in psutil.process_iter(["name", "exe"], ad_value=None):
        info = process.info
        if (info["name"] or "").casefold() not in names:
            continue
        if not info["exe"] or Path(info["exe"]).resolve() in executables:
            raise RuntimeInstallError("Audio.cpp is still running. Stop ComfyUI and retry the update.")


def _replacement_bytes(root, path, manifest):
    """Do not delete extra files, links, or directories not owned by the installer."""
    _contained_path(root, path)
    if not path.exists():
        return 0
    if not path.is_dir():
        raise RuntimeInstallError(f"The Audio.cpp program folder is not a directory: {path}")
    try:
        record = json.loads(_contained_path(root, path / INTEGRITY_FILENAME).read_text(encoding="utf-8"))
        if (record.get("version"), record.get("backend"), record.get("profile"), record.get("archives")) != (
            manifest.release_version, manifest.backend, manifest.profile, [asset.sha256 for asset in manifest.assets]
        ):
            raise ValueError("invalid installation record")
        files = record["files"]
        if not isinstance(files, dict) or not set(manifest.required_files).issubset(files):
            raise ValueError("invalid file inventory")
        size = 0
        for entry in path.rglob("*"):
            _contained_path(root, entry)
            relative = entry.relative_to(path).as_posix()
            if entry.is_dir():
                continue
            if not entry.is_file() or (relative != INTEGRITY_FILENAME and relative not in files):
                raise ValueError("an untracked file or folder is present")
            size += entry.stat().st_size
        return size
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        raise RuntimeInstallError(f"Cannot safely replace Audio.cpp program folder {path}: {exc}") from exc


def _archive_inventory(archives, manifest):
    files = {}
    try:
        for archive in archives:
            if manifest.platform == "linux":
                with tarfile.open(archive, "r:gz") as bundle:
                    for member in bundle:
                        path = _safe_member_path(member.name).as_posix()
                        if member.type in {tarfile.REGTYPE, tarfile.AREGTYPE}:
                            files[path] = member.size
                        elif not member.isdir():
                            raise RuntimeInstallError(f"Runtime archive member is not a regular file: {member.name}")
            else:
                with zipfile.ZipFile(archive) as bundle:
                    for member in bundle.infolist():
                        path = _safe_member_path(member.filename).as_posix()
                        if stat.S_ISLNK(member.external_attr >> 16):
                            raise RuntimeInstallError(f"Runtime archive contains a symlink: {member.filename}")
                        if not member.is_dir():
                            files[path] = member.file_size
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        raise RuntimeInstallError(f"Cannot inspect Audio.cpp download: {exc}") from exc
    if not all(files.get(name, 0) > 0 for name in manifest.required_files):
        raise RuntimeInstallError("The new Audio.cpp archive is missing required runtime files.")
    if not any(name.startswith("model_specs/") and name.endswith(".json") and size for name, size in files.items()):
        raise RuntimeInstallError("The new Audio.cpp archive does not include a model catalog.")
    return sum(files.values())


def _download_cache(root, template, keep=()):
    cache = _contained_path(root, root / f".update-{template.platform}-{template.backend}")
    for entry in cache.iterdir() if cache.is_dir() else ():
        # At most one release's archives per backend, including on failure.
        if entry.name not in keep:
            for seed in template.assets:
                suffix = seed.filename.removeprefix(f"audio-{template.release_tag}-")
                if re.fullmatch(r"audio-v\d{1,6}\.\d{1,6}\.\d{1,6}-" + re.escape(suffix), entry.name):
                    _contained_path(root, entry).unlink()
                    break
    return cache


def _verified_downloads(root, template, manifest, *, opener=None):
    cache = _download_cache(root, template, {asset.filename for asset in manifest.assets})
    cache.mkdir(exist_ok=True)
    archives, missing = [], []
    for asset in manifest.assets:
        path = _contained_path(root, cache / asset.filename)
        archives.append(path)
        if path.is_file():
            try:
                verify_runtime_archive(path, asset)
                continue
            except (OSError, RuntimeInstallError):
                path.unlink()
        missing.append((path, asset))
    if shutil.disk_usage(root).free < sum(asset.size for _, asset in missing):
        raise RuntimeInstallError("Not enough free space for the temporary Audio.cpp downloads.")
    for path, asset in missing:
        print(f"[i] Downloading {asset.filename} ({asset.size / 1e6:.0f} MB)")
        try:
            download_runtime_archive(path, asset, opener=opener or official_https_open)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return archives


def update_managed_runtime(runtime_root, template, latest, *, opener=None):
    """Verify the archives first, then do a clean replacement without a spare runtime."""
    from filelock import Timeout

    root = Path(runtime_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with managed_runtime_lock(root):
            current = installed_manifest(root, template)
            current_path = _contained_path(root, runtime_install_path(root, current.backend, current))
            if version_key(latest.release_version) < version_key(current.release_version):
                raise RuntimeInstallError(f"Not downgrading Audio.cpp {current.release_version} to {latest.release_version}.")
            target = _contained_path(root, runtime_install_path(root, latest.backend, latest))
            if current_path == target and verify_integrity(target, latest):
                _select_runtime(root, template, latest)
                _download_cache(root, template)
                return target
            replacements = {current_path: current}
            if target != current_path and target.exists():
                if verify_integrity(target, latest):
                    _check_not_running(replacements)
                    _replacement_bytes(root, current_path, current)
                    if current_path.exists():
                        shutil.rmtree(current_path)
                    _select_runtime(root, template, latest)
                    _download_cache(root, template)
                    return target
                replacements[target] = latest
            reclaimable = sum(_replacement_bytes(root, path, owner) for path, owner in replacements.items())
            _check_not_running(replacements)
            archives = _verified_downloads(root, template, latest, opener=opener)
            expanded_size = _archive_inventory(archives, latest)
            if shutil.disk_usage(root).free + reclaimable < expanded_size:
                raise RuntimeInstallError("Not enough room for the new Audio.cpp runtime, even after removing the old program.")
            _check_not_running(replacements)
            for path, owner in replacements.items():
                if path.exists():
                    _replacement_bytes(root, path, owner)
                    shutil.rmtree(path)
                    print(f"[i] Removed old managed Audio.cpp program: {path}")
            try:
                if shutil.disk_usage(root).free < expanded_size:
                    raise RuntimeInstallError("Not enough space to unpack the Audio.cpp runtime.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".payload-", dir=target.parent) as staging:
                    payload = Path(staging) / "program"
                    payload.mkdir()
                    extract = _extract_tar_gz if latest.platform == "linux" else _extract_zip
                    for archive in archives:
                        extract(archive, payload)
                    if not runtime_is_complete(payload, latest):
                        raise RuntimeInstallError("The extracted Audio.cpp runtime is incomplete.")
                    write_integrity(payload, latest)
                    from .catalog import read_runtime_catalog
                    read_runtime_catalog(payload, latest)
                    payload.rename(target)
                _select_runtime(root, template, latest)
            except (OSError, ValueError, RuntimeError) as exc:
                raise RuntimeInstallError(f"Audio.cpp setup did not finish. Retry to reuse the verified downloads: {exc}") from exc
            for archive in archives:
                archive.unlink()
            return target
    except Timeout as exc:
        raise RuntimeInstallError("Another Audio.cpp launch or installation is in progress. Try again after it finishes.") from exc

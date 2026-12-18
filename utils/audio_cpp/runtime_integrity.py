"""Verify prepared runtime files; this module never downloads or starts software."""

import hashlib
import json
import os
from pathlib import Path


INTEGRITY_FILENAME = "runtime_integrity.json"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_integrity(root, manifest):
    """Called by the installer after verifying the pinned archives."""
    root = Path(root).resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Runtime files cannot be links.")
        if path.is_file() and path.name != INTEGRITY_FILENAME:
            files[path.relative_to(root).as_posix()] = file_digest(path)
    (root / INTEGRITY_FILENAME).write_text(json.dumps({
        "version": manifest.release_version,
        "backend": manifest.backend,
        "profile": manifest.profile,
        "archives": [asset.sha256 for asset in manifest.assets],
        "files": files,
    }, indent=2), encoding="utf-8")


def verify_integrity(root, manifest, *, hashes=True):
    root = Path(root).resolve()
    try:
        metadata = json.loads((root / INTEGRITY_FILENAME).read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            return False
        if (metadata.get("version"), metadata.get("backend"), metadata.get("profile")) != (
            manifest.release_version, manifest.backend, manifest.profile
        ):
            return False
        if metadata.get("archives") != [asset.sha256 for asset in manifest.assets]:
            return False
        files = metadata["files"]
        if not isinstance(files, dict) or not set(manifest.required_files).issubset(files):
            return False
        if manifest.platform == "linux" and os.name != "nt" and not all(
            os.access(root / manifest.binary_name(stem), os.X_OK)
            for stem in ("audiocpp_cli", "audiocpp_server")
        ):
            return False
        actual = {path.relative_to(root).as_posix() for path in root.rglob("*")
                  if path.is_file() and path.name != INTEGRITY_FILENAME}
        if actual != set(files):
            return False
        for relative, expected in files.items():
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
                return False
            if not isinstance(expected, str) or len(expected) != 64:
                return False
            if hashes and file_digest(path) != expected:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False

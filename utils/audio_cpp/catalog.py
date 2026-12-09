"""Audio.cpp packages and compiled tasks, with a bundled pre-setup fallback."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple


# The bundled snapshot keeps workflows editable before a runtime is installed.
AUDIO_CPP_RELEASE_VERSION = "0.5.1"
AUDIO_CPP_RELEASE_TAG = "release-0.5.1"
AUDIO_CPP_RELEASE_COMMIT = "238ab6a9e321c17de8e120559f57efeedaeb1345"

MODEL_SPEC_FILENAMES: Tuple[str, ...] = (
    "citrinet_asr.json",
    "chatterbox.json",
    "confucius4_tts.json",
    "dramabox.json",
    "fish_audio.json",
    "fun_asr_nano.json",
    "glm_tts.json",
    "higgs_audio_tts.json",
    "higgs_audio_stt.json",
    "hviske_asr.json",
    "index_tts2.json",
    "inflect_v2.json",
    "irodori_tts.json",
    "kroko_asr.json",
    "miotts.json",
    "moss_tts_local.json",
    "moss_tts_nano.json",
    "nemotron_asr.json",
    "omnivoice.json",
    "outetts.json",
    "parakeet_tdt.json",
    "pocket_tts.json",
    "qwen3_tts.json",
    "qwen3_asr.json",
    "seed_vc.json",
    "supertonic.json",
    "vevo2.json",
    "vibevoice.json",
    "vibevoice_asr.json",
    "vietneu_tts.json",
    "voxcpm2.json",
    "voxtral_realtime.json",
)

# These are the task IDs actually compiled into release-0.5.1.  Do not derive
# them from the broader human-facing ``tasks`` arrays in the JSON specs.
COMPILED_TASKS: Mapping[str, Tuple[str, ...]] = {
    "citrinet_asr": ("asr",),
    "chatterbox": ("clon", "vc"),
    "confucius4_tts": ("clon",),
    "dramabox": ("tts", "clon"),
    "fish_audio": ("tts",),
    "fun_asr_nano": ("asr",),
    "glm_tts": ("tts", "clon"),
    "higgs_audio_tts": ("tts",),
    "higgs_audio_stt": ("asr",),
    "hviske_asr": ("asr",),
    "index_tts2": ("tts", "clon"),
    "inflect_v2": ("tts",),
    "irodori_tts": ("tts", "clon", "vdes"),
    "kroko_asr": ("asr",),
    "miotts": ("tts",),
    "moss_tts_local": ("tts", "clon"),
    "moss_tts_nano": ("tts", "clon"),
    "nemotron_asr": ("asr",),
    "omnivoice": ("tts",),
    "outetts": ("tts", "clon"),
    "parakeet_tdt": ("asr",),
    "pocket_tts": ("tts",),
    "qwen3_tts": ("tts", "vdes"),
    "qwen3_asr": ("asr",),
    "seed_vc": ("vc", "svc"),
    "supertonic": ("tts",),
    "vevo2": ("tts", "vc", "s2s", "svc"),
    "vibevoice": ("tts",),
    "vibevoice_asr": ("asr",),
    "vietneu_tts": ("tts", "vdes"),
    "voxcpm2": ("tts",),
    "voxtral_realtime": ("asr",),
}

_TASK_ALIASES = {
    "clone": "clon",
    "cloning": "clon",
    "voice_clone": "clon",
    "voice_cloning": "clon",
    "voice_design": "vdes",
    "design": "vdes",
    "voice_conversion": "vc",
    "speech_to_speech": "s2s",
    "singing_voice_conversion": "svc",
}

_SUITE_TASKS = {"tts", "clon", "vdes", "asr"}
# Keep the saved workflow identifier after upstream renamed the loader.
_LEGACY_FAMILY_IDS = {"vieneu_v3_turbo": "vietneu_tts"}
_LOG = logging.getLogger(__name__)
_CATALOG_LOCK_TIMEOUT = 1.0


class _NoManagedCatalog(Exception):
    """No verified installed catalog is available on this attempt."""


class CatalogError(ValueError):
    """Raised when a pinned model specification is missing or inconsistent."""


def _safe_package_relative_path(value: str, label: str) -> PurePosixPath:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or any(":" in part for part in path.parts)
    ):
        raise CatalogError(f"Unsafe {label}: {value!r}")
    return path


@dataclass(frozen=True)
class PackageRecord:
    family: str
    id: str
    display_name: str
    target_directory: str
    format: str
    precision: str
    files: Tuple[str, ...]
    strip_prefix: str
    download: Mapping[str, Any]
    default: bool = False
    description: str = ""

    @property
    def can_download(self) -> bool:
        return self.download.get("kind") == "huggingface_snapshot" and bool(
            re.fullmatch(r"[\w.-]+/[\w.-]+", self.repo)
        ) and all(part not in {".", ".."} for part in self.repo.split("/"))

    def local_relative_path(self, remote_path: str) -> Path:
        """Map one remote package path to its installed relative path."""

        remote = _safe_package_relative_path(remote_path, "remote file path")
        prefix_text = self.strip_prefix.replace("\\", "/").rstrip("/")
        if prefix_text in ("", "."):
            local = remote
        else:
            prefix = _safe_package_relative_path(prefix_text, "strip_prefix")
            if remote == prefix or remote.parts[: len(prefix.parts)] != prefix.parts:
                raise CatalogError(
                    f"Package {self.id!r} file {remote_path!r} is outside "
                    f"strip_prefix {self.strip_prefix!r}"
                )
            local = PurePosixPath(*remote.parts[len(prefix.parts) :])
        if not local.parts:
            raise CatalogError(f"Package {self.id!r} maps {remote_path!r} to an empty path")
        return Path(*local.parts)

    @property
    def local_files(self) -> Tuple[Path, ...]:
        return tuple(self.local_relative_path(path) for path in self.files)

    @property
    def repo(self) -> str:
        return str(self.download.get("repo", ""))

    @property
    def revision(self) -> str:
        return str(self.download.get("revision", "main"))

    @property
    def gated(self) -> bool:
        return bool(self.download.get("gated", False))


@dataclass(frozen=True)
class FamilyRecord:
    id: str
    display_name: str
    description: str
    category: str
    status: str
    runtime_tasks: Tuple[str, ...]
    languages: Tuple[str, ...]
    options: Mapping[str, Any]
    packages: Tuple[PackageRecord, ...]
    recommended_package_id: str
    spec_filename: str
    raw: Mapping[str, Any]

    @property
    def loader_family(self) -> str:
        return str(self.raw["family"])


@dataclass(frozen=True)
class AudioCppCatalog:
    families: Mapping[str, FamilyRecord]
    packages: Mapping[str, PackageRecord]
    specs_dir: Path
    release_version: str = AUDIO_CPP_RELEASE_VERSION
    release_tag: str = AUDIO_CPP_RELEASE_TAG

    def iter_families(self) -> Iterator[FamilyRecord]:
        return iter(self.families.values())

    def iter_packages(self, family: Optional[str] = None) -> Iterator[PackageRecord]:
        if family is None:
            return iter(self.packages.values())
        return iter(self.family(family).packages)

    def family(self, family_id: str) -> FamilyRecord:
        try:
            return self.families[family_id]
        except KeyError as exc:
            raise CatalogError(f"Unknown audio.cpp family: {family_id!r}") from exc

    def package(self, package_id: str) -> PackageRecord:
        try:
            return self.packages[package_id]
        except KeyError as exc:
            raise CatalogError(f"Unknown audio.cpp package: {package_id!r}") from exc

    def installed_layouts(self, package: PackageRecord) -> tuple[PackageRecord, ...]:
        if self.release_version != AUDIO_CPP_RELEASE_VERSION:
            legacy = _load_bundled_catalog().packages.get(package.id)
            if legacy and legacy.family == package.family and (
                legacy.target_directory, legacy.local_files
            ) != (package.target_directory, package.local_files):
                return package, legacy
        return (package,)


def get_model_specs_dir() -> Path:
    """Return the exact release-0.5.1 spec directory shipped with the node."""

    return Path(__file__).resolve().parent / "model_specs"


def _merged_download(spec: Mapping[str, Any], package: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(spec.get("package_defaults", {}).get("download", {}))
    merged.update(package.get("download", {}))
    return merged


def _load_catalog(
    specs_dir: Path,
    *,
    loaders: Optional[Mapping[str, Any]] = None,
    release_version: str = AUDIO_CPP_RELEASE_VERSION,
    release_tag: str = AUDIO_CPP_RELEASE_TAG,
    fallback: Optional[AudioCppCatalog] = None,
) -> AudioCppCatalog:
    families: Dict[str, FamilyRecord] = {}
    packages: Dict[str, PackageRecord] = {}

    paths = ([specs_dir / name for name in MODEL_SPEC_FILENAMES]
             if loaders is None else sorted(specs_dir.glob("*.json")))
    for path in paths:
        if not path.is_file():
            raise CatalogError(f"Missing pinned audio.cpp model spec: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CatalogError(f"Cannot read audio.cpp model spec {path}: {exc}") from exc

        upstream_family = str(raw.get("family", ""))
        family_id = _LEGACY_FAMILY_IDS.get(upstream_family, upstream_family) if loaders is not None else upstream_family
        previous = fallback.families.get(family_id) if fallback is not None else None
        if loaders is None:
            runtime_tasks = COMPILED_TASKS.get(family_id, ())
            if not runtime_tasks:
                raise CatalogError(f"Spec {path.name} has unsupported release family {family_id!r}")
        else:
            compiled = loaders.get(upstream_family, {}).get("tasks", {})
            allowed = set(_SUITE_TASKS)
            if "speaker_reference" in (raw.get("capabilities") or {}).get("vc", ()):
                allowed.add("vc")
            if previous:
                allowed.update(previous.runtime_tasks)
            offline = tuple(task for task, modes in compiled.items() if task in allowed and "offline" in modes)
            if not offline or not (set(offline) & (_SUITE_TASKS | {"vc"})):
                continue
            # Keep Auto behavior for saved workflows whose default still exists.
            order = previous.runtime_tasks if previous else ("tts", "clon", "asr", "vc", "vdes")
            runtime_tasks = tuple(dict.fromkeys(task for task in (*order, *offline) if task in offline))
        if family_id in families:
            raise CatalogError(f"Duplicate audio.cpp family {family_id!r}")

        family_packages = []
        for package_data in raw.get("packages", []):
            if loaders is not None and package_data.get("format") not in {"gguf", "safetensors"}:
                # Auxiliary platform artifacts are not standalone inference models.
                continue
            package_id = str(package_data.get("id", ""))
            if not package_id or package_id in packages:
                raise CatalogError(f"Missing or duplicate package ID {package_id!r} in {path.name}")
            package = PackageRecord(
                family=family_id,
                id=package_id,
                display_name=str(package_data.get("display_name", package_id)),
                target_directory=str(package_data.get("target_directory", "")),
                format=str(package_data.get("format", "")),
                precision=str(package_data.get("precision", "")),
                files=tuple(str(item) for item in package_data.get("files", [])),
                strip_prefix=str(package_data.get("strip_prefix", "")),
                download=_merged_download(raw, package_data),
                default=bool(package_data.get("default", False)),
                description=str(package_data.get("description", "")),
            )
            _safe_package_relative_path(package.target_directory, "target_directory")
            if not package.files:
                raise CatalogError(f"Package {package_id!r} has no downloadable files")
            # Validate prefix mappings when loading, before any filesystem mutation.
            package.local_files
            if loaders is None and not package.can_download:
                raise CatalogError(f"Package {package_id!r} has no supported download source")
            family_packages.append(package)

        package_ids = {package.id for package in family_packages}
        if len(package_ids) != len(family_packages):
            raise CatalogError(f"Duplicate package IDs in {path.name}")
        if previous:
            family_packages.extend(package for package in previous.packages if package.id not in package_ids)
            package_ids.update(package.id for package in previous.packages)
        if not family_packages and loaders is not None:
            continue
        recommendation = str(raw.get("ui", {}).get("recommended_package", ""))
        if previous and previous.recommended_package_id in package_ids:
            recommendation = previous.recommended_package_id
        if recommendation not in package_ids and loaders is not None:
            recommendation = next((p.id for p in family_packages if p.default), family_packages[0].id)
        elif not recommendation:
            recommendation = next((p.id for p in family_packages if p.default), "")
        if recommendation not in package_ids:
            raise CatalogError(
                f"Family {family_id!r} recommends unknown package {recommendation!r}"
            )

        families[family_id] = FamilyRecord(
            id=family_id,
            display_name=str(raw.get("display_name", family_id)),
            description=str(raw.get("description", "")),
            category=str(raw.get("category", "")),
            status=str(raw.get("status", "")),
            runtime_tasks=runtime_tasks,
            languages=tuple(str(item) for item in raw.get("languages", [])),
            options=dict(raw.get("options", {})),
            packages=tuple(family_packages),
            recommended_package_id=recommendation,
            spec_filename=path.name,
            raw=raw,
        )
        for package in family_packages:
            if package.id in packages:
                raise CatalogError(f"Duplicate audio.cpp package ID {package.id!r}")
            packages[package.id] = package

    if loaders is None and set(families) != set(COMPILED_TASKS):
        missing = sorted(set(COMPILED_TASKS) - set(families))
        raise CatalogError(f"Pinned audio.cpp catalog is incomplete; missing {missing}")
    return AudioCppCatalog(families, packages, specs_dir, release_version, release_tag)


@lru_cache(maxsize=1)
def _load_bundled_catalog() -> AudioCppCatalog:
    return _load_catalog(get_model_specs_dir())


def read_runtime_catalog(directory, manifest):
    """Read the catalog for a runtime the caller has already verified."""
    specs = directory / "model_specs"
    if not specs.is_dir():
        raise CatalogError("Audio.cpp runtime has no model catalog.")
    try:
        output = subprocess.check_output(
            [str(directory / manifest.binary_name("audiocpp_cli")), "--list-loaders", "--json"],
            cwd=directory, timeout=10, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        payload = json.loads(output)
        if payload["schema_version"] != 1 or not isinstance(payload["loaders"], dict):
            raise CatalogError("Unrecognized audio.cpp loader registry")
        catalog = _load_catalog(
            specs, loaders=payload["loaders"], fallback=_load_bundled_catalog(),
            release_version=manifest.release_version, release_tag=manifest.release_tag,
        )
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        raise CatalogError(f"Cannot read the Audio.cpp model catalog: {exc}") from exc
    if not catalog.families:
        raise CatalogError("Audio.cpp has no compiled models for tasks supported by the Suite.")
    return catalog


@lru_cache(maxsize=1)
def _read_managed_catalog() -> AudioCppCatalog:
    # Only probe a Suite-managed, verified installation. Workflow fields and
    # externally configured executables do not participate in this discovery.
    from .runtime_installer import RuntimeInstallError, get_runtime_manifests, runtime_install_path, runtime_is_complete
    from .runtime_integrity import verify_integrity
    from .runtime_update import installed_manifest, managed_runtime_lock
    from .setup import managed_runtime_root, preferred_backend

    root = managed_runtime_root()
    manifests = get_runtime_manifests()
    if not root.is_dir() or not manifests:
        raise _NoManagedCatalog
    preferred = preferred_backend()
    # Both backends share this lock. Wait once, not once per backend.
    with managed_runtime_lock(root, timeout=_CATALOG_LOCK_TIMEOUT):
        for backend, template in sorted(manifests.items(), key=lambda item: item[0] != preferred):
            try:
                manifest = installed_manifest(root, template)
                directory = runtime_install_path(root, backend, manifest)
                if directory.resolve() == directory and runtime_is_complete(directory, manifest) and verify_integrity(directory, manifest):
                    return read_runtime_catalog(directory, manifest)
            except (OSError, ValueError, RuntimeInstallError) as exc:
                _LOG.warning("Could not read the managed audio.cpp %s catalog: %s", backend, exc)
    # lru_cache stores successful reads only; neither absence nor contention
    # should pin ComfyUI to the bundled catalog for the rest of the process.
    raise _NoManagedCatalog


def _load_managed_catalog() -> Optional[AudioCppCatalog]:
    from filelock import Timeout
    from .runtime_installer import RuntimeInstallError

    try:
        return _read_managed_catalog()
    except _NoManagedCatalog:
        pass
    except Timeout:
        _LOG.info("Managed audio.cpp runtime is busy; will retry reading its catalog on the next request.")
    except (OSError, ValueError, RuntimeInstallError) as exc:
        _LOG.warning("Could not locate the managed audio.cpp catalog: %s", exc)
    return None


def load_catalog(specs_dir: Optional[Path] = None) -> AudioCppCatalog:
    """Use the installed release catalog where available."""

    if specs_dir is None:
        return _load_managed_catalog() or _load_bundled_catalog()
    return _load_catalog(Path(specs_dir).expanduser().resolve())


def family_choices() -> list[str]:
    return list(load_catalog().families)


def package_choices(family: Optional[str] = None) -> list[str]:
    catalog = load_catalog()
    if family is None:
        return list(catalog.packages)
    return [package.id for package in catalog.family(family).packages]


def get_family(family: str) -> FamilyRecord:
    return load_catalog().family(family)


def get_package(package_id: str) -> PackageRecord:
    return load_catalog().package(package_id)


def recommended_package(family: str) -> str:
    return get_family(family).recommended_package_id


def resolve_task(family: str, package_id: Optional[str], requested: str = "auto") -> str:
    """Resolve a UI task name to a compiled task ID."""

    catalog = load_catalog()
    family_record = catalog.family(family)
    package = catalog.package(package_id) if package_id is not None else None
    if package is not None and package.family != family:
        raise CatalogError(f"Package {package_id!r} does not belong to family {family!r}")
    normalized = str(requested or "auto").strip().lower().replace("-", "_").replace(" ", "_")
    if normalized == "auto":
        if package is not None and "vdes" in family_record.runtime_tasks:
            package_label = f"{package.id} {package.display_name}".lower().replace("_", "")
            if "voicedesign" in package_label:
                return "vdes"
        return family_record.runtime_tasks[0]
    normalized = _TASK_ALIASES.get(normalized, normalized)
    # Several release families condition cloning through a speaker reference on
    # the compiled ``tts`` task instead of exposing a separate ``clon`` task.
    if normalized == "clon" and "clon" not in family_record.runtime_tasks:
        if "tts" in family_record.runtime_tasks:
            return "tts"
    if normalized not in family_record.runtime_tasks:
        supported = ", ".join(family_record.runtime_tasks)
        raise CatalogError(
            f"Task {requested!r} is unavailable for {family!r} in audio.cpp "
            f"{catalog.release_version}; supported: {supported}"
        )
    return normalized

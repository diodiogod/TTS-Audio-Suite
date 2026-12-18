"""Overlay Suite workflow capabilities on the audio.cpp catalog."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Dict, Mapping
from urllib.parse import quote

import yaml

from .catalog import AUDIO_CPP_RELEASE_TAG, AudioCppCatalog, PackageRecord, load_catalog


class CapabilityError(ValueError):
    pass


_RELEASE_DATE_PATTERN = re.compile(r"^\d{4}(?:-\d{2})?(?:-\d{2})?$")
_RELEASE_PRECISIONS = {"day", "month", "year"}
_RELEASE_SOURCES = {
    "official_changelog",
    "official_model_card",
    "official_paper",
    "official_release",
    "official_repository",
    "hf_commit_proxy",
}
_RELEASE_CONFIDENCE = {"high", "medium", "low"}


def get_capability_path() -> Path:
    return Path(__file__).resolve().with_name("integration_capabilities.yaml")


def _load_metadata_yaml(path: Path) -> Dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise CapabilityError(f"Cannot read audio.cpp capability overlay {path}: {exc}") from exc
    if raw.get("schema_version") != 1:
        raise CapabilityError(f"Unrecognized audio.cpp metadata schema in {path.name}")
    return dict(raw)


@lru_cache(maxsize=1)
def _load_overlay() -> Dict[str, Any]:
    return _load_metadata_yaml(get_capability_path())


@lru_cache(maxsize=1)
def _load_research() -> Dict[str, Any]:
    return _load_metadata_yaml(get_capability_path().with_name("catalog_research.yaml"))


@lru_cache(maxsize=1)
def _size_snapshot() -> Dict[str, Any]:
    path = Path(__file__).resolve().with_name("package_size_snapshot.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    value = deepcopy(dict(base))
    for key, item in override.items():
        if isinstance(item, Mapping) and isinstance(value.get(key), Mapping):
            value[key] = _merge(value[key], item)
        else:
            value[key] = deepcopy(item)
    return value


def _validate_original_release(family_id: str, value: Any) -> None:
    if not isinstance(value, Mapping):
        raise CapabilityError(f"audio.cpp {family_id} original_release must be an object")
    date = str(value.get("date", "")).strip()
    precision = str(value.get("precision", "")).strip().lower()
    source_url = str(value.get("source_url", "")).strip()
    source_type = str(value.get("source_type", "")).strip()
    confidence = str(value.get("confidence", "")).strip().lower()
    if not _RELEASE_DATE_PATTERN.fullmatch(date):
        raise CapabilityError(
            f"audio.cpp {family_id} original_release.date must use YYYY, YYYY-MM, or YYYY-MM-DD"
        )
    if precision not in _RELEASE_PRECISIONS:
        raise CapabilityError(f"audio.cpp {family_id} has invalid original release precision: {precision}")
    if not source_url.startswith(("https://", "http://")):
        raise CapabilityError(f"audio.cpp {family_id} original_release.source_url must be an HTTP URL")
    if source_type not in _RELEASE_SOURCES:
        raise CapabilityError(f"audio.cpp {family_id} has invalid original release source type: {source_type}")
    if confidence not in _RELEASE_CONFIDENCE:
        raise CapabilityError(f"audio.cpp {family_id} has invalid original release confidence: {confidence}")


def _generic_capability(family) -> Dict[str, Any]:
    tasks = set(family.runtime_tasks)
    capabilities = family.raw.get("capabilities") or {}
    suite_tasks = []
    if tasks & {"tts", "clon", "vdes"}:
        suite_tasks.extend(["tts", "srt", "character_switching"])
    if "asr" in tasks:
        suite_tasks.append("asr")
    if "vc" in tasks:
        suite_tasks.append("voice_conversion")
    has_speaker_reference = any(
        "speaker_reference" in capabilities.get(task, ())
        for task in ("tts", "clone", "clon")
    )
    return {
        "suite_support": "untested",
        "suite_tasks": suite_tasks,
        "reference_audio": "required" if "clon" in tasks and "tts" not in tasks and "vdes" not in tasks
        else "optional" if has_speaker_reference else "none",
        "voice_design": "vdes" in tasks,
    }


def _validate_native_speaker_limit(family_id, native):
    maximum = native["max_speakers"]
    if native["supported"] and maximum is not None and (
        type(maximum) is not int or maximum < 2 or not str(native.get("limit_source", "")).startswith("https://")
    ):
        raise CapabilityError(
            f"audio.cpp {family_id} needs a documented upstream source for max_speakers; "
            "use null when no fixed limit is documented"
        )


def load_capabilities() -> Dict[str, Dict[str, Any]]:
    return _capabilities_for(load_catalog())


_capability_cache: tuple[AudioCppCatalog, Dict[str, Dict[str, Any]]] | None = None


def _capabilities_for(catalog: AudioCppCatalog) -> Dict[str, Dict[str, Any]]:
    global _capability_cache
    cached = _capability_cache
    if cached is not None and cached[0] is catalog:
        return cached[1]
    raw = _load_overlay()
    families = raw.get("families") or {}
    original_releases = _load_research().get("original_releases") or {}
    resolved: Dict[str, Dict[str, Any]] = {}
    defaults = raw.get("defaults") or {}
    for family_id, family in catalog.families.items():
        item = _merge(defaults, families.get(family_id) or _generic_capability(family))
        if family_id in original_releases:
            item["original_release"] = deepcopy(original_releases[family_id]["original_release"])
        item.update(
            id=family.id,
            display_name=family.display_name,
            description=family.description,
            languages=list(family.languages),
            upstream_tasks=list(family.runtime_tasks),
            packages=[package.id for package in family.packages],
            recommended_package_id=family.recommended_package_id,
        )
        if item.get("original_release") is not None:
            _validate_original_release(family_id, item["original_release"])
        _validate_native_speaker_limit(family_id, item["native_multi_speaker"])
        asr_features = item.get("asr_features") or {}
        if not isinstance(asr_features, Mapping):
            raise CapabilityError(
                f"audio.cpp {family_id} asr_features must be an object"
            )
        diarization = str(asr_features.get("diarization", "none"))
        timing = str(asr_features.get("timing", "none"))
        if diarization not in {"none", "native"}:
            raise CapabilityError(
                f"audio.cpp {family_id} has invalid ASR diarization capability: {diarization}"
            )
        if timing not in {
            "none",
            "native_word",
            "native_segment",
            "optional_forced_aligner",
        }:
            raise CapabilityError(
                f"audio.cpp {family_id} has invalid ASR timing capability: {timing}"
            )
        resolved[family_id] = item
    _capability_cache = catalog, resolved
    return resolved


def get_capability(family: str) -> Dict[str, Any]:
    try:
        return deepcopy(load_capabilities()[str(family)])
    except KeyError as exc:
        raise CapabilityError(f"Unknown audio.cpp capability family: {family!r}") from exc


def _transcript_request_option(family):
    return next((option for option in family.options.get("request") or ()
                 if option.get("name") == "reference_text"), None)


def _reference_transcript_policy(option, override) -> str:
    if override == "required" or (option is not None and option.get("required") is True):
        return "required"
    # A documented conditional requirement can be stricter than required:false.
    if override == "required_with_audio":
        return override
    # Prefer a positive declaration if a newer runtime adds transcript support.
    if option is not None or override == "optional":
        return "optional"
    return "unsupported" if override == "unsupported" else "unknown"


def get_reference_transcript_policy(family_id: str) -> str:
    """Classify the local catalog's cloning transcript contract, not its audio input."""
    family = load_catalog().families.get(family_id)
    if family is None:
        return "unknown"
    override = (_load_overlay().get("families") or {}).get(family_id, {})
    return _reference_transcript_policy(_transcript_request_option(family), override.get("reference_transcript"))


def _public_family_capability(family, item, override):
    # The release declares loader features. These are informational; they
    # don't turn on Suite-specific validation, switch inputs, or change routes.
    task_ids = {"clone": "clon", "design": "vdes"}
    declared = {}
    for name, tags in (family.raw.get("capabilities") or {}).items():
        task = task_ids.get(name, name)
        if task in family.runtime_tasks and isinstance(tags, list):
            declared.setdefault(task, []).extend(tag for tag in tags if isinstance(tag, str))
    transcript = _transcript_request_option(family)
    asr_features = {"diarization": "unknown", "timing": "unknown", **override.get("asr_features", {})}
    speech_tags = set(declared.get("tts", ())) | set(declared.get("clon", ()))
    return {
        **item,
        "asr_features": asr_features,
        "inline_controls": override.get("inline_controls", bool(speech_tags & {"inline_controls", "inline_tags"})),
        "upstream_capabilities": declared,
        "upstream_status": family.status,
        "reference_transcript_policy": _reference_transcript_policy(transcript, override.get("reference_transcript")),
        "upstream_reference_transcript": (
            ("required" if transcript.get("required") else "optional") if transcript is not None
            else "unknown"
        ),
    }


def _package_voice_features(family, voice_mode: Any) -> Dict[str, bool | None]:
    # Dedicated variants override the shared loader. Otherwise use the
    # documented request contract; missing metadata is not a negative.
    if voice_mode in ("clone", "built_in", "design"):
        return {
            "voice_cloning": voice_mode == "clone",
            "built_in_voices": voice_mode == "built_in",
            "voice_design": voice_mode == "design",
        }
    declared = family.raw.get("capabilities") or {}
    tasks = set(family.runtime_tasks) | set(family.raw.get("tasks") or ())
    speech_tags = {
        tag for task in ("tts", "clone", "clon", "design", "vdes") for tag in declared.get(task, ())
    }
    request_fields = {option.get("name") for option in family.options.get("request") or ()}
    built_in = "built_in_voices" in declared.get("tts", ())
    cloning = None
    if (
        tasks & {"clon", "clone"}
        or "speaker_reference" in speech_tags
        or request_fields & {"voice_ref", "multi_reference_cond"}
    ):
        cloning = True
    elif built_in and request_fields & {"voice_id", "voice_embedding_file"} and "reference_text" not in request_fields:
        # A published preset selector plus a request schema with no reference
        # input is stronger evidence than an omitted cloning tag alone.
        cloning = False
    return {
        "voice_cloning": cloning,
        "built_in_voices": True if built_in else None,
        "voice_design": True if "vdes" in family.runtime_tasks else None,
    }


def public_capabilities() -> Dict[str, Any]:
    catalog = load_catalog()
    overlay = _load_overlay()
    snapshot = _size_snapshot()
    if catalog.release_tag == snapshot["release"]:
        raw_sizes, checked_at = snapshot["package_sizes"], snapshot["checked_at"]
    elif catalog.release_tag == AUDIO_CPP_RELEASE_TAG:
        raw_sizes, checked_at = overlay.get("package_sizes") or {}, "2026-08-13"
    else:
        raw_sizes, checked_at = {}, None
    variants = _load_research().get("package_metadata") or {}
    packages = {}
    for package_id, package in catalog.packages.items():
        size = raw_sizes.get(package_id)
        metadata = variants.get(package_id) or {}
        if metadata.get("original_release") is not None:
            _validate_original_release(package_id, metadata["original_release"])
        dependencies = get_package_dependencies(package_id)
        dependency_bytes = sum(
            int(item["estimated_download_bytes"]) for item in dependencies
        )
        packages[package_id] = {
            "id": package.id,
            "family": package.family,
            "display_name": package.display_name,
            "description": package.description,
            "can_download": package.can_download,
            "gated": package.gated,
            "source_url": (
                f"https://huggingface.co/{package.repo}/tree/{quote(package.revision, safe='')}"
                if package.can_download else None
            ),
            "format": package.format,
            "precision": package.precision,
            "estimated_download_bytes": size + dependency_bytes if size is not None else None,
            "primary_download_bytes": size,
            "dependencies": [item["package"].id for item in dependencies],
            "metadata": metadata,
            "voice_features": _package_voice_features(
                catalog.families[package.family], metadata.get("voice_mode"),
            ),
        }
    families = _capabilities_for(catalog)
    family_overrides = overlay.get("families") or {}
    return {
        "schema_version": 1,
        "release": catalog.release_tag,
        "catalog_source": "bundled" if catalog.release_tag == AUDIO_CPP_RELEASE_TAG else "managed",
        "sizes_checked_at": checked_at,
        "families": {
            family.id: _public_family_capability(
                family, families[family.id], family_overrides.get(family.id) or {}
            )
            for family in catalog.iter_families()
        },
        "packages": packages,
    }


def get_package_dependencies(package_id: str) -> list[Dict[str, Any]]:
    entries = (_load_overlay().get("package_dependencies") or {}).get(package_id, [])
    dependencies = []
    for entry in entries:
        package = PackageRecord(
            family=str(entry["family"]),
            id=str(entry["id"]),
            display_name=str(entry["display_name"]),
            target_directory=str(entry["target_directory"]),
            format=str(entry["format"]),
            precision=str(entry["precision"]),
            files=tuple(str(value) for value in entry["files"]),
            strip_prefix=str(entry.get("strip_prefix", "")),
            download={
                "kind": "huggingface_snapshot",
                "repo": str(entry["repo"]),
                "revision": str(entry.get("revision", "main")),
                "gated": False,
            },
        )
        # Validate local mappings before the downloader touches disk.
        package.local_files
        dependencies.append(
            {
                "package": package,
                "session_option": str(entry["session_option"]),
                "estimated_download_bytes": int(entry["estimated_download_bytes"]),
            }
        )
    return dependencies


VOICE_REFERENCE_HELP = (
    "To use the default voice, disconnect opt_narrator, set narrator_voice to none, "
    "and remove any [Character] tags that select saved voices. "
    "To clone a voice, select a model package that supports reference audio."
)


def validate_voice_reference_support(
    family: str, package_id: str, voice_ref: Any, character: str,
) -> None:
    """Use the loaded catalog to catch a reference sent to a preset-only model."""
    from .dialogue import reference_transcript
    from utils.voice.reference import effective_voice_audio

    if effective_voice_audio(voice_ref) is None and not reference_transcript(voice_ref):
        return
    catalog = load_catalog()
    family_record = catalog.families.get(family)
    if family_record is None:
        return

    # Existing research metadata describes dedicated variants even when their
    # shared loader handles both preset voices and cloning.
    package = catalog.packages.get(package_id or family_record.recommended_package_id)
    voice_mode = None
    if package and package.family == family:
        metadata = (_load_research().get("package_metadata") or {}).get(package.id, {})
        voice_mode = metadata.get("voice_mode")
    if _package_voice_features(family_record, voice_mode)["voice_cloning"] is not False:
        return

    name = package.display_name if package and voice_mode else family_record.display_name
    raise ValueError(
        f"Audio.cpp {name} does not accept a reference recording or transcript for '{character}'. "
        + VOICE_REFERENCE_HELP
    )


def validate_voice_reference(family: str, voice_ref: Any, character: str = "narrator") -> None:
    """Enforce requirements that the frontend panel merely explains."""
    from utils.voice.reference import effective_voice_audio

    capability = get_capability(family)
    audio_requirement = capability["reference_audio"]
    has_audio = isinstance(voice_ref, Mapping) and effective_voice_audio(voice_ref) is not None
    if audio_requirement in {"required", "required_per_speaker"} and not has_audio:
        raise ValueError(f"audio.cpp {family} requires reference audio for '{character}'")
    transcript = ""
    if isinstance(voice_ref, Mapping):
        transcript = str(
            voice_ref.get("reference_text") or voice_ref.get("prompt_text") or voice_ref.get("text") or ""
        ).strip()
    if capability["reference_transcript"] == "required" and not transcript:
        raise ValueError(
            f"audio.cpp {family} requires the transcript matching '{character}' reference audio"
        )

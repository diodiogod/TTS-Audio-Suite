"""Overlay Suite workflow capabilities on the audio.cpp catalog."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, Mapping

import yaml

from .catalog import PackageRecord, load_catalog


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


@lru_cache(maxsize=1)
def _load_overlay() -> Dict[str, Any]:
    path = get_capability_path()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise CapabilityError(f"Cannot read audio.cpp capability overlay {path}: {exc}") from exc
    if raw.get("schema_version") != 1:
        raise CapabilityError("Unrecognized audio.cpp capability overlay schema")
    return dict(raw)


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


@lru_cache(maxsize=1)
def load_capabilities() -> Dict[str, Dict[str, Any]]:
    raw = _load_overlay()
    catalog = load_catalog()
    families = raw.get("families") or {}
    resolved: Dict[str, Dict[str, Any]] = {}
    defaults = raw.get("defaults") or {}
    for family_id, family in catalog.families.items():
        item = _merge(defaults, families.get(family_id) or _generic_capability(family))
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
    return resolved


def get_capability(family: str) -> Dict[str, Any]:
    try:
        return deepcopy(load_capabilities()[str(family)])
    except KeyError as exc:
        raise CapabilityError(f"Unknown audio.cpp capability family: {family!r}") from exc


def public_capabilities() -> Dict[str, Any]:
    catalog = load_catalog()
    raw_sizes = _load_overlay().get("package_sizes") or {}
    packages = {}
    for package_id, package in catalog.packages.items():
        size = raw_sizes.get(package_id)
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
            "format": package.format,
            "precision": package.precision,
            "estimated_download_bytes": size + dependency_bytes if size is not None else None,
            "primary_download_bytes": size,
            "dependencies": [item["package"].id for item in dependencies],
        }
    return {
        "schema_version": 1,
        "release": catalog.release_tag,
        "sizes_checked_at": "2026-08-13",
        "families": load_capabilities(),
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

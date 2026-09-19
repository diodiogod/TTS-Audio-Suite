"""Single source of truth for Suite-supported audio.cpp runtime releases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class AudioCppRelease:
    version: str
    tag: str
    commit: str
    channel: str = "stable"
    catalog_version: str = "0.5.1"


SUPPORTED_RELEASES: Mapping[str, AudioCppRelease] = {
    "0.5.1": AudioCppRelease(
        version="0.5.1",
        tag="release-0.5.1",
        commit="238ab6a9e321c17de8e120559f57efeedaeb1345",
        channel="previous",
        catalog_version="0.5.1",
    ),
    "0.6.1": AudioCppRelease(
        version="0.6.1",
        tag="release-0.6.1",
        commit="26dcb5c4cf5aa016ae6285096a7b45f2671e5d17",
        channel="previous",
        # The Suite keeps its validated family allowlist until the runtime spec
        # delta is audited. Runtime promotion must not silently expose models.
        catalog_version="0.5.1",
    ),
    "0.8.0": AudioCppRelease(
        version="0.8.0",
        tag="v0.8.0",
        commit="4af143229384fb6da3f373dc87de145ae954609b",
        channel="stable",
        catalog_version="0.5.1",
    ),
}

STABLE_RELEASE_VERSION = "0.8.0"


def get_release(version: str = STABLE_RELEASE_VERSION) -> AudioCppRelease:
    try:
        return SUPPORTED_RELEASES[str(version)]
    except KeyError as exc:
        supported = ", ".join(sorted(SUPPORTED_RELEASES))
        raise ValueError(f"Unsupported managed audio.cpp release {version!r}; supported: {supported}") from exc


STABLE_RELEASE = get_release()
AUDIO_CPP_RELEASE_VERSION = STABLE_RELEASE.version
AUDIO_CPP_RELEASE_TAG = STABLE_RELEASE.tag
AUDIO_CPP_RELEASE_COMMIT = STABLE_RELEASE.commit


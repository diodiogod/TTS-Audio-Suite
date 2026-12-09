"""Official stable release discovery and metadata for legacy managed installs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import ssl
from typing import Mapping
from urllib.request import Request, urlopen


LATEST_RELEASE_API = "https://api.github.com/repos/0xShug0/audio.cpp/releases/latest"
RELEASE_DOWNLOAD_ROOT = "https://github.com/0xShug0/audio.cpp/releases/download"
_STABLE_TAG = re.compile(r"v(\d{1,6}\.\d{1,6}\.\d{1,6})\Z")


def stable_version(tag):
    match = _STABLE_TAG.fullmatch(tag) if isinstance(tag, str) else None
    if not match:
        raise ValueError("Audio.cpp did not publish a recognized stable release tag.")
    return match.group(1)


def official_https_open(request, *, timeout):
    # Some Windows Python builds lack GitHub's issuer in their default store.
    # Supplement it with the normal requests/certifi public CA bundle.
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    return urlopen(request, timeout=timeout, context=context)


def fetch_latest_release(*, timeout=8, opener=None):
    """Fetch metadata only, from the official repository. No binaries or model files."""
    request = Request(LATEST_RELEASE_API, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "TTS-Audio-Suite",
    })
    try:
        with (opener or official_https_open)(request, timeout=timeout) as response:
            body = response.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            raise ValueError("Audio.cpp release metadata is too large.")
        release = json.loads(body)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not check the official audio.cpp release: {exc}") from exc
    if not isinstance(release, dict) or release.get("draft") is not False or release.get("prerelease") is not False:
        raise ValueError("The official audio.cpp release is not a published stable release.")
    stable_version(release.get("tag_name"))
    if not isinstance(release.get("assets"), list):
        raise ValueError("The official audio.cpp release does not list its downloads.")
    return release


@dataclass(frozen=True)
class AudioCppRelease:
    version: str
    tag: str
    commit: str
    channel: str = "stable"


SUPPORTED_RELEASES: Mapping[str, AudioCppRelease] = {
    "0.5.1": AudioCppRelease(
        version="0.5.1",
        tag="release-0.5.1",
        commit="238ab6a9e321c17de8e120559f57efeedaeb1345",
        channel="previous",
    ),
    "0.6.1": AudioCppRelease(
        version="0.6.1",
        tag="release-0.6.1",
        commit="26dcb5c4cf5aa016ae6285096a7b45f2671e5d17",
        channel="previous",
    ),
    "0.8.0": AudioCppRelease(
        version="0.8.0",
        tag="v0.8.0",
        commit="4af143229384fb6da3f373dc87de145ae954609b",
        channel="previous",
    ),
    "0.9.7": AudioCppRelease(
        version="0.9.7",
        tag="v0.9.7",
        commit="b913f2e4cfc731eb97712af5545d80f3dbd68cad",
        channel="stable",
    ),
}

STABLE_RELEASE_VERSION = "0.9.7"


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


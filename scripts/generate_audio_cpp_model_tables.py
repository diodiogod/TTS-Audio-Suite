"""Generate both Audio.cpp model tables from the installed catalog and Suite metadata."""

import argparse
from datetime import date
from html import escape
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.audio_cpp.capabilities import public_capabilities
from utils.audio_cpp.releases import STABLE_RELEASE


START = "<!-- AUDIO_CPP_MODEL_TABLE_START -->"
END = "<!-- AUDIO_CPP_MODEL_TABLE_END -->"
GUIDE = "docs/AUDIO_CPP_MODELS.md"
SECTIONS = (
    ("tts", "TTS"),
    ("asr", "ASR"),
    ("voice_conversion", "Voice Conversion"),
)
# Editorial choices for the README; the facts are looked up on every build.
HIGHLIGHTS = (
    "kokoro_82m_q8_0",
    "pocket_tts_english_q8_0",
    "oruk_fourier_2b_safetensors",
    "vibevoice_asr_streaming_7b_q8_0",
    "seed_vc_mlx_q8_0",
)
# These catalog entries are companion files, not standalone model checkpoints.
COMPANION_PACKAGES = ("auk_qwen_", "auk_vae_", "vocos_mel_24khz")
PACKAGE_TAGS = re.compile(
    r"\b(?:GGUF|HF Safetensors|Safetensors|ONNX|"
    r"Q\d+(?:_[A-Z0-9]+)*|BF16|FP\d+|F16|F32|INT\d+|W\d+A\d+|Original-Dtype)\b",
    re.IGNORECASE,
)


def clean(value):
    return escape(" ".join(str(value).split()), quote=False).replace("|", r"\|")


def link(label, url):
    return f"[{label}](<{url}>)"


def table(headers, rows):
    lines = [headers, tuple("---" for _ in headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def download(package):
    if not package["can_download"]:
        return "Manual"
    size = package["estimated_download_bytes"]
    if not size:
        return "Unknown"
    return f"{size / 2**30:.2f} GiB" if size >= 2**30 else f"{size / 2**20:.0f} MiB"


def release_date(package, family):
    checkpoint = package["metadata"].get("original_release")
    release = checkpoint or family.get("original_release")
    if not release:
        return "Unknown"
    estimate = "~" if release["source_type"] == "hf_commit_proxy" or release["confidence"] != "high" else ""
    label = estimate + release["date"]
    scope = "" if checkpoint else " (family)"
    return link(label, release["source_url"]) + scope


def languages(package, family, *, compact):
    package_languages = package["metadata"].get("languages")
    declared = package_languages or family.get("languages", [])
    codes = list(dict.fromkeys(code for code in declared if code != "auto"))
    if not codes:
        return "Not declared"
    if codes == ["language_agnostic"]:
        return "Language-agnostic"
    scope = "" if package_languages else " (family)"
    if compact and len(codes) > 3:
        return f"{len(codes)} listed{scope}"
    if len(codes) == 1 and codes[0] == "en":
        return f"English{scope}"
    return clean(", ".join(codes)) + scope


def suite_status(family):
    return "Wired" if family["suite_support"] == "supported" else "Listed; not Suite-tested"


def features(task, family, package):
    if package["id"].startswith(COMPANION_PACKAGES):
        return "Companion component; not a standalone model"
    upstream = family["upstream_capabilities"]
    if task == "asr":
        details = family["asr_features"]
        timing = {
            "native_word": "Word timestamps",
            "native_segment": "Segment timestamps",
            "optional_forced_aligner": "Word timestamps with optional aligner",
        }.get(details["timing"])
        if not timing:
            timing = ("Word timing (upstream)" if "word_timestamps" in upstream.get("asr", [])
                      else "No timestamps" if details["timing"] == "none" else "Timing unverified")
        speaker = (
            "Native diarization" if details["diarization"] == "native"
            else "Speaker turns (upstream)" if "speaker_turns" in upstream.get("asr", [])
            else "No diarization" if details["diarization"] == "none"
            else "Diarization unverified"
        )
        return f"{timing}; {speaker}"
    if task == "voice_conversion":
        return "Converts source audio to match a target voice; target reference audio required"

    mode = package["metadata"].get("voice_mode")
    speech_tags = {tag for kind in ("tts", "clon", "vdes") for tag in upstream.get(kind, [])}
    bits = []
    if mode == "built_in" or (not mode and family["built_in_voices"]):
        bits.append("Built-in voices")
    elif not mode and "built_in_voices" in speech_tags:
        bits.append("Built-in voices (upstream)")
    if mode == "design" or (not mode and family["voice_design"]):
        bits.append("Voice design" if mode or suite_status(family) == "Wired" else "Voice design (upstream)")
    if mode == "clone" or (not mode and family["reference_audio"] != "none"):
        ref_audio = family["reference_audio"]
        bits.append({
            "required": "Reference audio required", "required_per_speaker": "Reference audio per speaker",
            "optional": "Optional voice cloning",
        }.get(ref_audio, "Voice cloning"))
        transcript = family["reference_transcript"]
        upstream_transcript = family["upstream_reference_transcript"]
        if transcript in {"required", "optional"}:
            bits.append(f"Reference transcript {transcript}")
        elif upstream_transcript in {"required", "optional"}:
            bits.append(f"Reference transcript {upstream_transcript} (upstream)")
        elif suite_status(family) == "Wired":
            bits.append("No reference transcript required")
    elif bits and family["reference_audio"] == "none":
        bits.append("No reference audio")
    if family["native_multi_speaker"]["supported"]:
        speakers = family["native_multi_speaker"]
        suffix = " (experimental)" if speakers["suite_status"] == "experimental" else " (local TTS Text / SRT)"
        maximum = speakers["max_speakers"]
        bits.append(f"Native multi-speaker{suffix}" if maximum is None else f"Up to {maximum} native speakers{suffix}")
        if speakers.get("references") == "audio_and_transcript":
            bits.append("Native dialogue requires audio + transcript per speaker")
        elif speakers.get("references") == "optional_audio_and_transcript":
            bits.append("Native dialogue: audio + transcript for cloned speakers")
    elif "multi_speaker" in speech_tags:
        bits.append("Multi-speaker (upstream)")
    if family["inline_controls"]:
        bits.append("Inline controls")
    return "; ".join(bits) or "Speech synthesis"


def representatives(family, packages):
    """Keep distinct names (checkpoints, voices, modes); collapse format/precision variants."""
    groups = {}
    for package_id in family["packages"]:
        package = packages[package_id]
        base_name = " ".join(PACKAGE_TAGS.sub("", package["display_name"]).casefold().split())
        groups.setdefault(base_name, []).append(package)

    def rank(package):
        return (
            package["id"] != family["recommended_package_id"],
            not bool(package["metadata"]),
            not package["can_download"],
            package["estimated_download_bytes"] is None,
            package["precision"] != "q8_0",
            package["id"],
        )

    return sorted((min(group, key=rank) for group in groups.values()), key=rank)


def snapshot_note(data):
    reviewed = date.fromisoformat(data["sizes_checked_at"])
    return (
        f"> **Catalog snapshot: {reviewed:%B} {reviewed.day}, {reviewed.year} · Audio.cpp {data['release']}.** "
        "This is what we’ve documented from the Audio.cpp catalog and model research so far. "
        "Your installed runtime may offer newer models or more packages. "
        "Being listed does not mean a model or feature has been tested in ComfyUI."
    )


def snapshot_count(data):
    return f"**{len(data['families'])} model families and {len(data['packages'])} selectable packages**"


def readme_table(data):
    rows = []
    for package_id in HIGHLIGHTS:
        package = data["packages"].get(package_id)
        if not package:
            continue
        family = data["families"][package["family"]]
        tasks = [(key, label) for key, label in (
            ("tts", "TTS / SRT"), ("asr", "ASR"), ("voice_conversion", "VC")
        ) if key in family["suite_tasks"]]
        if not tasks:
            continue
        notes = "; ".join(features(task, family, package) for task, _ in tasks)
        if package["metadata"].get("license"):
            notes += f"; {package['metadata']['license']}"
        if family["suite_support"] != "supported":
            notes += ". Not Suite-tested"
        rows.append((
            f"[{clean(package['display_name'])}]({GUIDE}#{tasks[0][0].replace('_', '-')})<br>`{family['id']}`",
            " · ".join(label for _, label in tasks), release_date(package, family),
            download(package), languages(package, family, compact=True), clean(notes) + ".",
        ))
    if not rows:
        raise ValueError("None of the README highlights exist in this catalog.")
    return "\n\n".join((
        snapshot_note(data),
        f"This snapshot includes {snapshot_count(data)}. Here are a few starting points:",
        table(("Model / package", "Task", "Original release", "Est. download", "Languages", "What it offers"), rows),
        f"[Browse the full Audio.cpp model tables →]({GUIDE})",
    ))


def model_guide(data):
    lines = [
        "# Audio.cpp Model Tables",
        "<!-- Generated by scripts/generate_audio_cpp_model_tables.py. Do not edit by hand. -->",
        snapshot_note(data),
        f"The snapshot contains {snapshot_count(data)}. "
        "The tables below cover the jobs wired to Suite nodes. Models can appear under more than one job.",
        "Use **family** and **package_id** in the Audio.cpp Multi-TTS Engine to select a model. "
        "Each row names one representative package; other formats or precisions can be selected in the node. "
        "Download estimates are for the listed package, including known dependencies when counted by the Suite, not the Audio.cpp program or VRAM.",
        "**Wired** means the family has a Suite integration entry, not that every package or feature was tested. "
        "**Listed** means the catalog exposes the route without Suite-specific verification. "
        "**Upstream** marks features declared by Audio.cpp but not verified in the Suite. "
        "Capabilities, dates, and languages describe the family unless checkpoint-specific facts are recorded. "
        "`~` marks an estimated date. "
        "Dates link to their evidence. Check package sources for license terms when none are shown.",
        "[Set up Audio.cpp](../README.md#optional-audiocpp-setup) · "
        "[TTS](#tts) · [ASR](#asr) · [Voice conversion](#voice-conversion)",
    ]
    families = sorted(data["families"].values(), key=lambda f: (f["display_name"].casefold(), f["id"]))
    for task, heading in SECTIONS:
        rows = []
        for family in families:
            if task not in family["suite_tasks"]:
                continue
            for package in representatives(family, data["packages"]):
                model = f"**{clean(package['display_name'])}**<br>`{family['id']}` → `{package['id']}`"
                if package["source_url"]:
                    label = "Files (gated)" if package["gated"] else "Files"
                    model += " · " + link(label, package["source_url"])
                notes = features(task, family, package)
                if package["metadata"].get("license"):
                    notes += f"; {package['metadata']['license']}"
                rows.append((
                    model, release_date(package, family), download(package),
                    languages(package, family, compact=False), clean(notes), suite_status(family),
                ))
        lines.extend((
            f"## {heading}",
            table(("Model / picker IDs", "Original release", "Est. download", "Languages", "Capabilities", "Suite status"), rows),
        ))
    lines.append(
        "To regenerate both tables, run `python scripts/generate_audio_cpp_model_tables.py` from the repo root "
        "with the verified pinned Audio.cpp runtime already installed. Add `--check` to verify without writing."
    )
    return "\n\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if either generated table is out of date.")
    args = parser.parse_args()

    data = public_capabilities()
    if data["release"] != STABLE_RELEASE.tag or not data["sizes_checked_at"]:
        parser.error(f"Use the locally installed, verified Audio.cpp {STABLE_RELEASE.tag} runtime and its matching size snapshot.")

    readme = ROOT / "README.md"
    current_readme = readme.read_text(encoding="utf-8")
    if current_readme.count(START) != 1 or current_readme.count(END) != 1:
        parser.error("README.md must have exactly one Audio.cpp table marker pair.")
    before, marked_content = current_readme.split(START)
    if END not in marked_content:
        parser.error("README.md Audio.cpp table markers are out of order.")
    _, after = marked_content.split(END)
    outputs = {
        readme: before + START + "\n\n" + readme_table(data) + "\n\n" + END + after,
        ROOT / GUIDE: model_guide(data),
    }
    changed = []
    for path, text in outputs.items():
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        changed.append(path.relative_to(ROOT).as_posix())
        if not args.check:
            path.write_text(text, encoding="utf-8")
    if args.check and changed:
        parser.exit(1, "Out of date: " + ", ".join(changed) + "\n")
    print("Updated: " + ", ".join(changed) if changed else "Audio.cpp model tables are current.")


if __name__ == "__main__":
    main()

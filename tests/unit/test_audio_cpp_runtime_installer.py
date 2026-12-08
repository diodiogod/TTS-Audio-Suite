from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import zipfile

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.audio_cpp.runtime_installer import (
    RuntimeAsset,
    RuntimeInstallError,
    RuntimeManifest,
    active_runtime_path,
    get_runtime_manifest,
    get_runtime_manifests,
    install_managed_runtime,
    runtime_install_path,
)
from utils.audio_cpp.runtime_integrity import verify_integrity


class FakeResponse(io.BytesIO):
    def __init__(self, payload):
        super().__init__(payload)
        self.status = 200
        self.headers = {"Content-Length": str(len(payload))}


def make_zip(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        for name, payload in files.items():
            bundle.writestr(name, payload)
    return stream.getvalue()


def fake_manifest(backend, payloads, required):
    assets = tuple(
        RuntimeAsset(
            filename=name,
            url=f"https://example.test/{name}",
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        for name, payload in payloads.items()
    )
    return RuntimeManifest(backend=backend, assets=assets, required_files=tuple(required))


@pytest.mark.unit
def test_pinned_windows_manifests_include_verified_cuda_runtime_asset():
    cpu = get_runtime_manifest("cpu", platform_name="win32")
    cuda = get_runtime_manifest("cuda", platform_name="win32")

    assert len(cpu.assets) == 1
    assert cpu.profile == "portable"
    assert cpu.assets[0].filename == "audio-v0.9.7-bin-windows-x64-cpu-portable.zip"
    assert len(cuda.assets) == 2
    assert cuda.release_tag == "v0.9.7"
    assert cuda.assets[1].filename == "audio-v0.9.7-cudart-windows-x64-cuda13.3.zip"
    assert cuda.assets[1].sha256 == (
        "09da3ba1498629ffd21a085ae14d66cc191f3c80faec30307a04301419da74b0"
    )
    assert "cublas64_13.dll" in cuda.required_files


@pytest.mark.unit
def test_cuda_runtime_installs_two_verified_archives_atomically(tmp_path):
    executable_zip = make_zip(
        {"audiocpp_server.exe": b"server", "audiocpp_cli.exe": b"cli"}
    )
    cuda_zip = make_zip({"cublas64_13.dll": b"cublas", "cufft64_12.dll": b"cufft"})
    payloads = {"runtime.zip": executable_zip, "cuda.zip": cuda_zip}
    manifest = fake_manifest(
        "cuda",
        payloads,
        ("audiocpp_server.exe", "audiocpp_cli.exe", "cublas64_13.dll", "cufft64_12.dll"),
    )

    def opener(request, timeout):
        return FakeResponse(payloads[Path(request.full_url).name])

    result = install_managed_runtime(
        tmp_path,
        "cuda",
        manifest=manifest,
        platform_name="win32",
        opener=opener,
    )

    assert result.path == runtime_install_path(tmp_path, "cuda", manifest)
    assert result.executable.read_bytes() == b"server"
    assert (result.path / "cublas64_13.dll").read_bytes() == b"cublas"
    assert not list(result.path.parent.glob("*.staging"))


@pytest.mark.unit
def test_runtime_hash_failure_does_not_publish_or_destroy_existing_target(tmp_path):
    archive = make_zip({"audiocpp_server.exe": b"new", "audiocpp_cli.exe": b"cli"})
    asset = RuntimeAsset(
        filename="runtime.zip",
        url="https://example.test/runtime.zip",
        size=len(archive),
        sha256="0" * 64,
    )
    manifest = RuntimeManifest(
        backend="cpu",
        assets=(asset,),
        required_files=("audiocpp_server.exe", "audiocpp_cli.exe"),
    )
    target = runtime_install_path(tmp_path, "cpu", manifest)
    target.mkdir(parents=True)
    marker = target / "old.txt"
    marker.write_bytes(b"old")

    with pytest.raises(RuntimeInstallError, match="SHA256 mismatch"):
        install_managed_runtime(
            tmp_path,
            "cpu",
            overwrite=True,
            manifest=manifest,
            platform_name="win32",
            opener=lambda request, timeout: FakeResponse(archive),
        )

    assert marker.read_bytes() == b"old"
    assert not (target / "audiocpp_server.exe").exists()


@pytest.mark.unit
def test_runtime_rejects_archive_path_traversal(tmp_path):
    archive = make_zip(
        {"../escape.dll": b"bad", "audiocpp_server.exe": b"server", "audiocpp_cli.exe": b"cli"}
    )
    manifest = fake_manifest(
        "cpu", {"runtime.zip": archive}, ("audiocpp_server.exe", "audiocpp_cli.exe")
    )

    with pytest.raises(RuntimeInstallError, match="Unsafe path"):
        install_managed_runtime(
            tmp_path,
            "cpu",
            manifest=manifest,
            platform_name="win32",
            opener=lambda request, timeout: FakeResponse(archive),
        )
    assert not (tmp_path / "escape.dll").exists()


@pytest.mark.unit
def test_automatic_old_active_marker_advances_to_current_stable(monkeypatch, tmp_path):
    _use_windows_manifests(monkeypatch)
    old = tmp_path / "release-0.6.1" / "windows-cpu-balance"
    old.mkdir(parents=True)
    (tmp_path / "active.json").write_text(
        json.dumps({"version": "0.6.1", "backend": "cpu", "profile": "balance"}),
        encoding="utf-8",
    )

    assert active_runtime_path(tmp_path, "cpu") == runtime_install_path(tmp_path, "cpu")


@pytest.mark.unit
def test_explicit_old_runtime_pin_is_preserved(monkeypatch, tmp_path):
    _use_windows_manifests(monkeypatch)
    old = tmp_path / "release-0.6.1" / "windows-cpu-balance"
    old.mkdir(parents=True)
    (tmp_path / "active.json").write_text(
        json.dumps(
            {"version": "0.6.1", "backend": "cpu", "profile": "balance", "pinned": True}
        ),
        encoding="utf-8",
    )

    assert active_runtime_path(tmp_path, "cpu") == old


@pytest.mark.unit
def test_reused_runtime_checks_contents_and_extra_executable_files(tmp_path):
    archive = make_zip({"audiocpp_server.exe": b"server", "audiocpp_cli.exe": b"cli"})
    manifest = fake_manifest("cpu", {"runtime.zip": archive}, ("audiocpp_server.exe", "audiocpp_cli.exe"))
    first = install_managed_runtime(tmp_path, "cpu", manifest=manifest, platform_name="win32",
                                    opener=lambda request, timeout: FakeResponse(archive))
    assert verify_integrity(first.path, manifest)
    reused = install_managed_runtime(tmp_path, "cpu", manifest=manifest, platform_name="win32",
                                     opener=lambda *args: pytest.fail("Verified runtime was downloaded again"))
    assert reused.already_present
    (first.path / "unexpected.dll").write_bytes(b"extra")
    assert not verify_integrity(first.path, manifest)
    (first.path / "unexpected.dll").unlink()
    first.executable.write_bytes(b"tampered")
    assert not verify_integrity(first.path, manifest)
    for invalid_metadata in ([], None, "invalid"):
        (first.path / "runtime_integrity.json").write_text(json.dumps(invalid_metadata), encoding="utf-8")
        assert not verify_integrity(first.path, manifest)


@pytest.mark.unit
def test_optional_setup_is_disabled_by_default_and_only_installer_prepares_it(monkeypatch, tmp_path):
    from utils.audio_cpp import setup, runtime_installer
    from utils.audio_cpp.settings import AudioCppSettings
    monkeypatch.setattr(setup, "load_settings", lambda **kwargs: AudioCppSettings())
    calls = []
    monkeypatch.setattr(runtime_installer, "install_managed_runtime", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.prepare_runtime() is None
    assert calls == []
    monkeypatch.setattr(setup, "load_settings", lambda **kwargs: AudioCppSettings(
        install_runtime=True, runtime_backend="cpu", runtime_root=str(tmp_path)))
    setup.prepare_runtime()
    assert calls == [((tmp_path, "cpu"), {"overwrite": False})]


def _use_windows_manifests(monkeypatch):
    from utils.audio_cpp import runtime_installer

    monkeypatch.setattr(runtime_installer, "get_runtime_manifests", lambda **kwargs: runtime_installer.WINDOWS_RUNTIME_MANIFESTS)


def _linux_fixture(extra=None):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
        for name in ("audiocpp_cli", "audiocpp_server", "libggml.so.0"):
            member = tarfile.TarInfo(f"./{name}")
            member.mode = 0o6755 if name.startswith("audiocpp_") else 0o644
            member.size = 4
            bundle.addfile(member, io.BytesIO(b"file"))
        if extra is not None:
            bundle.addfile(extra)
    archive = stream.getvalue()
    manifest = fake_manifest("cpu", {"runtime.tar.gz": archive}, ("audiocpp_cli", "audiocpp_server", "libggml.so.0"))
    return archive, replace(manifest, platform="linux", profile="portable")


@pytest.mark.unit
def test_linux_managed_profile_is_only_available_for_x86_64_cpu():
    assert not get_runtime_manifests(platform_name="linux", machine_name="aarch64")
    assert not get_runtime_manifests(platform_name="darwin", machine_name="x86_64")
    manifest = get_runtime_manifest("cpu", platform_name="linux", machine_name="x86_64")
    assert manifest.binary_name("audiocpp_server") == "audiocpp_server"
    assert manifest.assets[0].filename == "audio-v0.9.7-bin-ubuntu-x64-cpu-portable.tar.gz"
    with pytest.raises(RuntimeInstallError, match="No managed Audio.cpp runtime"):
        get_runtime_manifest("cuda", platform_name="linux", machine_name="x86_64")


@pytest.mark.unit
def test_linux_tar_installs_and_reuses_verified_runtime(tmp_path):
    archive, manifest = _linux_fixture()
    opts = dict(manifest=manifest, platform_name="linux", machine_name="x86_64")
    result = install_managed_runtime(tmp_path, "cpu", opener=lambda *args, **kwargs: FakeResponse(archive), **opts)

    assert result.path.name == "linux-cpu-portable"
    assert result.executable.name == "audiocpp_server"
    assert result.executable.read_bytes() == b"file"
    assert verify_integrity(result.path, manifest)
    if os.name != "nt":
        assert result.executable.stat().st_mode & 0o7777 == 0o755
        assert (result.path / "libggml.so.0").stat().st_mode & 0o7777 == 0o644
    reused = install_managed_runtime(tmp_path, "cpu", opener=lambda *args: pytest.fail("Unexpected download"), **opts)
    assert reused.already_present


@pytest.mark.unit
@pytest.mark.parametrize("name,kind,error", [
    ("../outside", tarfile.REGTYPE, "Unsafe path"),
    ("/absolute", tarfile.REGTYPE, "Unsafe path"),
    ("link", tarfile.SYMTYPE, "not a regular file"),
    ("hardlink", tarfile.LNKTYPE, "not a regular file"),
])
def test_linux_tar_rejects_unsafe_members(tmp_path, name, kind, error):
    member = tarfile.TarInfo(name)
    member.type = kind
    member.linkname = "audiocpp_server"
    archive, manifest = _linux_fixture(member)
    with pytest.raises(RuntimeInstallError, match=error):
        install_managed_runtime(
            tmp_path, "cpu", platform_name="linux", machine_name="x86_64",
            manifest=manifest, opener=lambda *args, **kwargs: FakeResponse(archive),
        )
    assert not runtime_install_path(tmp_path, "cpu", manifest).exists()
    assert not (tmp_path / "active.json").exists()


@pytest.mark.unit
def test_linux_setup_and_auto_routing_advertise_only_cpu(monkeypatch):
    from utils.audio_cpp import resolver, setup
    from utils.audio_cpp.settings import AudioCppSettings

    manifests = get_runtime_manifests(platform_name="linux", machine_name="x86_64")
    settings = AudioCppSettings()
    monkeypatch.setattr(setup, "get_runtime_manifests", lambda: manifests)
    monkeypatch.setattr(setup, "load_settings", lambda **kwargs: settings)
    monkeypatch.setattr(setup, "verify_integrity", lambda *args, **kwargs: False)
    monkeypatch.setattr(resolver, "get_runtime_manifests", lambda: manifests)
    monkeypatch.setattr(resolver, "_cuda_available", lambda: True)

    status = setup.setup_status()
    assert status["supported"] and status["experimental"]
    assert status["recommended_backend"] == status["selected_backend"] == "cpu"
    assert list(status["profiles"]) == ["cpu"]
    assert resolver._resolve_backend({"backend": "auto"}, settings, owned=True) == "cpu"
    assert resolver._resolve_backend({"backend": "cuda"}, settings, owned=True) == "cuda"
    with pytest.raises(ValueError, match="Choose cpu"):
        setup.save_install_preference({"install_runtime": True, "runtime_backend": "cuda"})

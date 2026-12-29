import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import folder_paths
import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.unit


def install(downloader, directory):
    if isinstance(downloader.REQUIRED_FILES, dict):
        required = downloader.REQUIRED_FILES.get(directory.name, ["config.json", "model.safetensors"])
    else:
        required = [*downloader.REQUIRED_FILES, "vocab.json", "merges.txt", "model.safetensors"]
    for filename in required:
        file = directory / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"fixture")
    return directory


@pytest.fixture(params=["tts", "asr"])
def engine(request, tmp_path, monkeypatch):
    kind = request.param
    source = ROOT / "engines" / "qwen3_tts" / f"qwen3_{kind}_downloader.py"
    spec = spec_from_file_location(source.stem, source)
    module = module_from_spec(spec)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, source.stem, module)
    spec.loader.exec_module(module)
    cls = getattr(module, f"Qwen3{kind.upper()}Downloader")

    from utils.models.extra_paths import TtsExtraPathsManager

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    monkeypatch.setattr(folder_paths, "get_full_path", lambda *args: None, raising=False)
    for root in ("preferred", "extra"):
        folder_paths.add_model_folder_path("TTS", str(tmp_path / root / "TTS"))

    manager = TtsExtraPathsManager()
    monkeypatch.setattr(module, "get_preferred_download_path", manager.get_preferred_download_path)
    monkeypatch.setattr(module, "get_all_tts_model_paths", manager.get_all_tts_model_paths,
                        raising=False)
    downloader = cls()
    name = next(iter(cls.MODELS))
    suffix = Path("asr") if kind == "asr" else Path()
    download = Mock(side_effect=lambda **kw: install(downloader, Path(kw["local_dir"])))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    return downloader, name, suffix, download


@pytest.mark.parametrize("folder", ["qwen3_tts", "Qwen3-TTS"])
@pytest.mark.parametrize("state", ["missing", "partial", "complete"])
def test_extra_lookup_and_direct_reuse(engine, tmp_path, folder, state):
    downloader, name, suffix, download = engine
    expected = install(downloader, tmp_path / "extra" / "TTS" / folder / suffix / name)
    install(downloader, tmp_path / "TTS" / "qwen3_tts" / suffix / name)
    primary = Path(downloader.base_path) / name
    if state == "complete":
        expected = install(downloader, primary)
    elif state == "partial":
        primary.mkdir()
        if not suffix.parts:
            (primary / "incomplete.txt").touch()

    assert Path(downloader.resolve_model_path(name)) == expected
    assert Path(downloader.resolve_model_path(f"local:{name}")) == expected
    assert Path(downloader.download_model(name)) == expected
    download.assert_not_called()


def test_explicit_base_isolated(engine, tmp_path):
    downloader, name, suffix, download = engine
    install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
    base = tmp_path / "explicit"
    explicit = type(downloader)(base_path=str(base))

    with pytest.raises(FileNotFoundError):
        explicit.resolve_model_path(f"local:{name}")
    assert Path(explicit.resolve_model_path(name)) == base / name
    assert Path(explicit.download_model(name)) == base / name
    download.assert_called_once()


@pytest.mark.parametrize("force", [False, True])
def test_download_destination(engine, tmp_path, force):
    downloader, name, suffix, download = engine
    expected = tmp_path / "preferred" / "TTS" / "qwen3_tts" / suffix / name
    if force:
        install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
        result = downloader.download_model(name, force=True)
    else:
        result = downloader.resolve_model_path(name)
    assert Path(result) == expected
    download.assert_called_once()
    assert Path(download.call_args.kwargs["local_dir"]) == expected
    assert download.call_args.kwargs["force_download"] is force


def test_local_and_unknown_names(engine, tmp_path):
    downloader, _, suffix, download = engine
    name = "custom-model"
    extra = install(downloader, tmp_path / "extra" / "TTS" / "Qwen3-TTS" / suffix / name)

    assert Path(downloader.resolve_model_path(f"local:{name}")) == extra
    with pytest.raises(FileNotFoundError):
        downloader.resolve_model_path("local:missing")
    if not suffix.parts:
        with pytest.raises(FileNotFoundError):
            downloader.resolve_model_path(name)
    else:
        with pytest.raises(ValueError, match='outside the permitted'):
            downloader.resolve_model_path(name)
        primary = install(downloader, Path(downloader.base_path) / name)
        assert Path(downloader.resolve_model_path(name)) == primary
    download.assert_not_called()


@pytest.mark.parametrize("engine", ["asr"], indirect=True)
def test_asr_skips_unreadable_extra_directory(engine, tmp_path, monkeypatch):
    downloader, name, suffix, download = engine
    extra = install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
    expected = install(downloader, tmp_path / "TTS" / "qwen3_tts" / suffix / name)
    real_listdir = os.listdir

    def listdir(path="."):
        if path in (str(extra), extra):
            raise PermissionError(path)
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", listdir)
    assert Path(downloader.resolve_model_path(name)) == expected
    assert Path(downloader.download_model(name)) == expected
    download.assert_not_called()


@pytest.mark.parametrize("engine", ["asr"], indirect=True)
def test_asr_legacy_follows_configured_paths(engine, tmp_path, monkeypatch):
    downloader, name, suffix, download = engine
    diffusion = tmp_path / "diffusion_models"
    legacy = install(downloader, diffusion / "Qwen3-ASR" / name)
    extra = install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
    monkeypatch.setattr(folder_paths, "get_full_path", lambda *args: str(legacy))
    explicit = type(downloader)(base_path=str(tmp_path / "explicit"))

    assert Path(downloader.resolve_model_path(name)) == extra
    assert Path(explicit.resolve_model_path(name)) == legacy
    download.assert_not_called()


@pytest.mark.parametrize("engine", ["tts"], indirect=True)
def test_tts_repairs_incomplete_primary_from_node(engine, monkeypatch):
    downloader, _, _, download = engine
    module = sys.modules[type(downloader).__module__]
    monkeypatch.setitem(sys.modules, "engines.qwen3_tts.qwen3_tts_downloader", module)
    monkeypatch.setitem(sys.modules, "base_node_module", None)
    source = ROOT / "nodes" / "engines" / "qwen3_tts_engine_node.py"
    spec = spec_from_file_location(source.stem, source)
    node = module_from_spec(spec)
    spec.loader.exec_module(node)
    monkeypatch.setattr(node, "get_all_tts_model_paths", module.get_all_tts_model_paths)
    cls = node.Qwen3TTSEngineNode
    name = "Qwen3-TTS-12Hz-0.6B-Base"
    primary = Path(downloader.base_path) / name
    primary.mkdir()
    (primary / "config.json").write_text("{}")

    selection = downloader.MODELS[name]["display"]
    assert f"local:{name}" not in cls._model_options()
    with pytest.raises(FileNotFoundError):
        downloader.resolve_model_path(f"local:{name}")
    download.assert_not_called()
    identifier, _, _ = cls._resolve_model(selection, "None (Zero-shot / Custom)")
    assert identifier == name
    assert Path(downloader.resolve_model_path(identifier)) == primary
    download.assert_called_once()
    assert download.call_args.kwargs["force_download"] is False
    assert f"local:{name}" in cls._model_options()


@pytest.mark.parametrize("engine", ["asr"], indirect=True)
def test_asr_ignores_partial_downloads(engine, tmp_path):
    downloader, name, suffix, download = engine
    primary = Path(downloader.base_path) / name
    (primary / ".cache").mkdir(parents=True)
    extra = install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
    assert Path(downloader.resolve_model_path(name)) == extra

    install(downloader, primary)
    (primary / "model.safetensors").unlink()
    (primary / "model.safetensors.index.json").write_text(
        '{"weight_map":{"a":"first.safetensors","b":"second.safetensors"}}'
    )
    (primary / "first.safetensors").write_bytes(b"shard")
    assert Path(downloader.resolve_model_path(f"local:{name}")) == extra
    (primary / "second.safetensors").write_bytes(b"shard")
    assert Path(downloader.resolve_model_path(name)) == primary
    download.assert_not_called()


@pytest.mark.parametrize("engine", ["tts"], indirect=True)
def test_local_tts_flat_layout(engine, tmp_path):
    downloader, _, _, download = engine
    name = "Qwen3-TTS-12Hz-0.6B-Base"
    (Path(downloader.base_path) / name).mkdir()
    extra = install(downloader, tmp_path / "extra" / "TTS" / name)
    assert Path(downloader.resolve_model_path(f"local:{name}")) == extra
    download.assert_not_called()


def test_worker_inherits_host_paths(engine, tmp_path, monkeypatch):
    from utils.models import extra_paths
    from utils.models.qwen3_paths import register_worker_tts_paths, worker_tts_paths

    downloader, name, suffix, download = engine
    monkeypatch.setattr(extra_paths, "_tts_paths_manager", extra_paths.TtsExtraPathsManager())
    paths = worker_tts_paths()
    extra = install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)

    # The worker imports extra_paths before receiving the initialization request.
    monkeypatch.setattr(folder_paths, "folder_names_and_paths", {})
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "worker"))
    manager = extra_paths.TtsExtraPathsManager()
    module = sys.modules[type(downloader).__module__]
    monkeypatch.setattr(module, "get_preferred_download_path", manager.get_preferred_download_path)
    monkeypatch.setattr(module, "get_all_tts_model_paths", manager.get_all_tts_model_paths)
    register_worker_tts_paths(paths)
    worker = type(downloader)()
    assert worker.base_path == downloader.base_path
    assert Path(worker.resolve_model_path(f"local:{name}")) == extra
    download.assert_not_called()

@pytest.mark.parametrize("engine", ["asr"], indirect=True)
@pytest.mark.parametrize("missing", ["preprocessor_config.json", "tokenizer_config.json", "vocab.json",
                                     "merges.txt", "chat_template.json", "model.safetensors"])
def test_asr_skips_incomplete_processor_and_weights(engine, tmp_path, missing):
    downloader, name, suffix, download = engine
    primary = install(downloader, Path(downloader.base_path) / name)
    (primary / missing).write_bytes(b"")
    extra = install(downloader, tmp_path / "extra" / "TTS" / "qwen3_tts" / suffix / name)
    assert Path(downloader.resolve_model_path(name)) == extra
    (primary / missing).unlink()
    assert Path(downloader.resolve_model_path(f"local:{name}")) == extra
    download.assert_not_called()


def test_incomplete_snapshot_is_rejected(engine):
    downloader, name, _, download = engine
    download.side_effect = None
    with pytest.raises(RuntimeError, match="incomplete"):
        downloader.resolve_model_path(name)
    download.assert_called_once()


@pytest.mark.parametrize("engine", ["asr"], indirect=True)
def test_asr_repairs_missing_tokenizer(engine):
    downloader, name, _, download = engine
    primary = install(downloader, Path(downloader.base_path) / name)
    (primary / "merges.txt").unlink()
    assert Path(downloader.resolve_model_path(name)) == primary
    download.assert_called_once()
    assert download.call_args.kwargs["force_download"] is False
    assert (primary / "merges.txt").is_file()


def test_direct_snapshot_still_filters_files(tmp_path, monkeypatch):
    from utils.downloads.unified_downloader import unified_downloader

    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path))
    api = SimpleNamespace(list_repo_files=lambda **kw: ["adapter.json", "README.md"])
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))
    download = Mock(side_effect=lambda url, path, *args, **kw: Path(path).write_text("{}"))
    monkeypatch.setattr(unified_downloader, "download_file", download)
    result = unified_downloader.download_huggingface_snapshot(
        "example/adapter", str(tmp_path), allow_patterns=["*.json"], required_files=["adapter.json"],
    )
    assert Path(result) == tmp_path
    download.assert_called_once()
    assert Path(download.call_args.args[1]) == tmp_path / "adapter.json"

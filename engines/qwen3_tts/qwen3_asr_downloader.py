"""
Qwen3-ASR Model Downloader

Handles automatic download and setup of Qwen3-ASR models.
Downloads models to organized TTS/qwen3_tts/asr/ structure.
"""

import json
import os
import sys
from typing import Optional

# Add project root to path
current_dir = os.path.dirname(__file__)
engines_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(engines_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.models.extra_paths import get_all_tts_model_paths, get_preferred_download_path
from utils.models.qwen3_paths import qwen3_search_roots
from utils.downloads.unified_downloader import unified_downloader
from utils.hf_download_logging import print_model_download_banner
import folder_paths


from utils.security.path_access import validate_model_paths

class Qwen3ASRDownloader:
    """Downloader for Qwen3-ASR models using Hugging Face snapshot downloads."""

    REQUIRED_FILES = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "chat_template.json"]

    MODELS = {
        "Qwen3-ASR-1.7B": {
            "repo_id": "Qwen/Qwen3-ASR-1.7B",
            "files": "all",
            "description": "Qwen3-ASR 1.7B - high quality ASR model"
        },
        "Qwen3-ASR-0.6B": {
            "repo_id": "Qwen/Qwen3-ASR-0.6B",
            "files": "all",
            "description": "Qwen3-ASR 0.6B - low VRAM ASR model"
        },
        "Qwen3-ForcedAligner-0.6B": {
            "repo_id": "Qwen/Qwen3-ForcedAligner-0.6B",
            "files": "all",
            "description": "Qwen3 forced aligner for timestamps"
        },
    }

    def __init__(self, base_path: Optional[str] = None):
        self._explicit_base = base_path is not None
        if base_path is None:
            try:
                # Keep Qwen3 family unified under the same TTS engine folder
                tts_base = get_preferred_download_path(model_type="TTS", engine_name="qwen3_tts")
                self.base_path = os.path.join(tts_base, "asr")
            except Exception:
                self.base_path = os.path.join(folder_paths.models_dir, "TTS", "qwen3_tts", "asr")
        else:
            self.base_path = base_path

        os.makedirs(self.base_path, exist_ok=True)

    def _find_existing_model(self, model_name: str) -> str | None:
        paths = [] if self._explicit_base else get_all_tts_model_paths("TTS")
        roots = qwen3_search_roots(self.base_path, paths, asr=True)
        for index, root in enumerate(roots):
            model_dir = os.path.join(root, model_name)
            if not os.path.isdir(model_dir):
                continue
            try:
                if self._is_model_complete(model_dir):
                    return model_dir
            except OSError:
                if index == 0:
                    raise
        return None

    @classmethod
    def _is_model_complete(cls, model_dir: str) -> bool:
        entries = set(os.listdir(model_dir))
        missing = unified_downloader.missing_model_files
        if missing(model_dir, cls.REQUIRED_FILES):
            return False
        if missing(model_dir, ["tokenizer.json"]) and missing(model_dir, ["vocab.json", "merges.txt"]):
            return False
        for weights in ("model.safetensors", "pytorch_model.bin"):
            if not missing(model_dir, [weights]):
                return True
            index = weights + ".index.json"
            if index in entries:
                # The 1.7B checkpoint splits its weights across multiple files.
                try:
                    with open(os.path.join(model_dir, index), encoding="utf-8") as stream:
                        shards = json.load(stream)["weight_map"]
                except (ValueError, KeyError, TypeError):
                    continue
                if isinstance(shards, dict) and shards and all(
                    isinstance(name, str) and name in entries for name in shards.values()
                ) and not missing(model_dir, set(shards.values())):
                    return True
        return False

    def download_model(self, model_name: str, force: bool = False) -> str:
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.MODELS.keys())}")

        if not force:
            existing = self._find_existing_model(model_name)
            if existing:
                print(f"✅ Model already downloaded: {existing}")
                return existing

        model_info = self.MODELS[model_name]
        repo_id = model_info["repo_id"]
        description = model_info["description"]

        model_dir = os.path.join(self.base_path, model_name)

        print_model_download_banner(
            model_name, repo_id, model_dir, title="Qwen3-ASR Model Download", description=description,
        )

        result = unified_downloader.download_huggingface_snapshot(
            repo_id=repo_id,
            target_dir=model_dir,
            required_files=self.REQUIRED_FILES,
            force_download=force,
            description=model_name,
            use_hub=True,
        )
        if not self._is_model_complete(result):
            raise RuntimeError(f"Incomplete Qwen3-ASR tokenizer or weights in {result}")
        return result

    @validate_model_paths
    def resolve_model_path(self, model_identifier: str) -> str:
        if not model_identifier:
            model_identifier = "Qwen3-ASR-1.7B"

        if model_identifier.startswith("local:"):
            model_name = model_identifier[6:]
            local_path = self._find_existing_model(model_name)
            if local_path:
                return local_path
            raise FileNotFoundError(f"Local Qwen3-ASR model missing or incomplete: {model_name}")

        if model_identifier in self.MODELS:
            existing = self._find_existing_model(model_identifier)
            if existing:
                return existing
        else:
            model_dir = os.path.join(self.base_path, model_identifier)
            if os.path.exists(model_dir) and os.listdir(model_dir):
                return model_dir

        # Legacy fallback: reference node used diffusion_models/Qwen3-ASR
        try:
            path = folder_paths.get_full_path("diffusion_models", f"Qwen3-ASR/{model_identifier}")
            if path:
                legacy_dir = os.path.dirname(path) if os.path.isfile(path) else path
                if self._is_model_complete(legacy_dir):
                    return legacy_dir
        except Exception:
            pass

        if model_identifier in self.MODELS:
            return self.download_model(model_identifier)

        return model_identifier

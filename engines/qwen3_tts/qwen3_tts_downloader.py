"""
Qwen3-TTS Model Downloader

Handles automatic download and setup of Qwen3-TTS models using the unified download system.
Downloads models to organized TTS/qwen3_tts/ structure.
"""

import os
import sys
from typing import Optional

# Add project root to path
current_dir = os.path.dirname(__file__)
engines_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(engines_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.downloads.unified_downloader import unified_downloader
from utils.models.qwen3_paths import qwen3_search_roots
from utils.hf_download_logging import print_model_download_banner
from utils.models.extra_paths import get_preferred_download_path, get_all_tts_model_paths
import folder_paths


from utils.security.path_access import validate_model_paths

class Qwen3TTSDownloader:
    """Downloader for Qwen3-TTS models using unified download system."""

    MODELS = {
        "Qwen3-TTS-Tokenizer-12Hz": {
            "repo_id": "Qwen/Qwen3-TTS-Tokenizer-12Hz",
            "files": "all",  # Download all files
            "description": "Qwen3-TTS Tokenizer (12Hz) - Required by all models"
        },
        "Qwen3-TTS-12Hz-0.6B-CustomVoice": {
            "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "files": "all",
            "description": "Qwen3-TTS 0.6B CustomVoice - 9 preset speakers (low VRAM ~6GB)",
            "display": "TTS - CustomVoice 0.6B (Presets)",
            "role": "tts",
            "model_type": "CustomVoice",
            "model_size": "0.6B",
        },
        "Qwen3-TTS-12Hz-0.6B-Base": {
            "repo_id": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "files": "all",
            "description": "Qwen3-TTS 0.6B Base - Zero-shot voice cloning (low VRAM ~6GB)",
            "display": "TTS - Base 0.6B (Voice Clone)",
            "role": "tts",
            "model_type": "Base",
            "model_size": "0.6B",
        },
        "Qwen3-TTS-12Hz-1.7B-CustomVoice": {
            "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "files": "all",
            "description": "Qwen3-TTS 1.7B CustomVoice - 9 preset speakers with instruction support (~12GB)",
            "display": "TTS - CustomVoice 1.7B (Presets + Instruction)",
            "role": "tts",
            "model_type": "CustomVoice",
            "model_size": "1.7B",
        },
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign": {
            "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "files": "all",
            "description": "Qwen3-TTS 1.7B VoiceDesign - Text-to-voice design (~12GB)",
            "display": "Voice Design - 1.7B VoiceDesign",
            "role": "voice_design",
            "model_type": "VoiceDesign",
            "model_size": "1.7B",
        },
        "Qwen3-TTS-12Hz-1.7B-Base": {
            "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "files": "all",
            "description": "Qwen3-TTS 1.7B Base - Zero-shot voice cloning high quality (~12GB)",
            "display": "TTS - Base 1.7B (Voice Clone)",
            "role": "tts",
            "model_type": "Base",
            "model_size": "1.7B",
        }
    }

    # Strict required file lists based on HF repos (2026-01-31).
    # Keep this tight to catch partial downloads that crash with KeyError 'default'.
    REQUIRED_FILES = {
        "Qwen3-TTS-Tokenizer-12Hz": [
            "config.json",
            "configuration.json",
            "model.safetensors",
            "preprocessor_config.json",
        ],
        "Qwen3-TTS-12Hz-0.6B-CustomVoice": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
        ],
        "Qwen3-TTS-12Hz-0.6B-Base": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
        ],
        "Qwen3-TTS-12Hz-1.7B-CustomVoice": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
        ],
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
        ],
        "Qwen3-TTS-12Hz-1.7B-Base": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
        ],
    }

    def __init__(self, base_path: Optional[str] = None):
        """
        Initialize downloader.

        Args:
            base_path: Base directory for Qwen3-TTS models (auto-detected if None)
        """
        self._explicit_base = base_path is not None
        if base_path is None:
            # Use extra_model_paths configuration for downloads (respects YAML paths)
            try:
                self.base_path = get_preferred_download_path(model_type='TTS', engine_name='qwen3_tts')
            except Exception as e:
                # Fallback to default if extra_paths fails
                self.base_path = os.path.join(folder_paths.models_dir, "TTS", "qwen3_tts")
        else:
            self.base_path = base_path

        # Ensure base directory exists
        os.makedirs(self.base_path, exist_ok=True)

    def _find_existing_model(self, model_name: str) -> str | None:
        paths = [] if self._explicit_base else get_all_tts_model_paths("TTS")
        roots = qwen3_search_roots(self.base_path, paths)
        for root in roots:
            model_dir = os.path.join(root, model_name)
            if self.is_model_complete(model_name, model_dir):
                return model_dir
        return None

    def download_model(self, model_name: str, force: bool = False) -> str:
        """
        Download a Qwen3-TTS model.

        Args:
            model_name: Model name (e.g., "Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen3-TTS-Tokenizer-12Hz")
            force: Force re-download even if files exist

        Returns:
            Path to downloaded model directory
        """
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

        # Target directory
        model_dir = os.path.join(self.base_path, model_name)

        print_model_download_banner(
            model_name, repo_id, model_dir, title="Qwen3-TTS Model Download", description=description,
        )

        return unified_downloader.download_huggingface_snapshot(
            repo_id=repo_id,
            target_dir=model_dir,
            required_files=self.REQUIRED_FILES[model_name],
            force_download=force,
            description=model_name,
            use_hub=True,
        )

    def download_all(self, force: bool = False):
        """
        Download all Qwen3-TTS models (tokenizer + 5 model variants).

        Args:
            force: Force re-download even if files exist
        """
        print("\n🚀 Downloading all Qwen3-TTS models (this will take a while)...")
        print(f"   Total models: {len(self.MODELS)}")

        for model_name in self.MODELS.keys():
            try:
                self.download_model(model_name, force=force)
            except Exception as e:
                print(f"⚠️ Failed to download {model_name}: {e}")
                continue

        print("\n✅ All Qwen3-TTS models downloaded!")

    def download_essential(self, force: bool = False):
        """
        Download essential models for quick start (tokenizer + 1.7B-CustomVoice).

        This gives users the preset voice functionality immediately.
        """
        print("\n📥 Downloading essential Qwen3-TTS models for quick start...")
        print("   - Tokenizer (required)")
        print("   - 1.7B CustomVoice (9 preset speakers)")

        essential = ["Qwen3-TTS-Tokenizer-12Hz", "Qwen3-TTS-12Hz-1.7B-CustomVoice"]

        for model_name in essential:
            try:
                self.download_model(model_name, force=force)
            except Exception as e:
                print(f"⚠️ Failed to download {model_name}: {e}")
                continue

        print(f"\n✅ Essential models ready!")

    @validate_model_paths
    def resolve_model_path(self, model_identifier: str) -> str:
        """
        Resolve model path handling "local:" prefix and auto-download.

        Args:
            model_identifier: Model identifier ("local:ModelName" or "ModelName")

        Returns:
            Resolved filesystem path to model directory

        Raises:
            FileNotFoundError: If local model not found
            RuntimeError: If auto-download fails
        """
        # Handle None or empty model identifier
        if not model_identifier:
            model_identifier = "Qwen3-TTS-12Hz-1.7B-CustomVoice"  # Default

        # Handle local: prefix - search in all configured TTS paths
        if model_identifier.startswith("local:"):
            local_name = model_identifier[6:]  # Remove "local:" prefix

            local_path = self._find_existing_model(local_name)
            if local_path:
                return local_path
            raise FileNotFoundError(f"Local Qwen3-TTS model not found: {local_name}")

        # Handle predefined models or auto-download
        return self.get_model_path(model_identifier)

    def get_model_path(self, model_name: str) -> str:
        """
        Get the path to a model (auto-downloads if missing).

        Args:
            model_name: Model name or already-resolved path

        Returns:
            Path to model directory
        """
        # If already a full path, return it as-is (handles cached resolved paths)
        if os.path.isabs(model_name) and os.path.exists(model_name):
            return model_name

        model_dir = os.path.join(self.base_path, model_name)

        # Ordinary selections may repair missing files. Only an explicit force
        # request should fetch the entire checkpoint again.
        if model_name in self.MODELS:
            return self.download_model(model_name)
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"Model not found: {model_name}")

        return model_dir

    @classmethod
    def is_model_complete(cls, model_name: str, model_dir: str) -> bool:
        """Use the same requirements for node discovery and model loading."""
        required = cls.REQUIRED_FILES.get(model_name, ["config.json"])
        return os.path.isdir(model_dir) and not unified_downloader.missing_model_files(model_dir, required)


def main():
    """CLI interface for Qwen3-TTS downloader."""
    import argparse

    parser = argparse.ArgumentParser(description="Download Qwen3-TTS models")
    parser.add_argument(
        "model",
        nargs="?",
        default="essential",
        choices=["all", "essential"] + list(Qwen3TTSDownloader.MODELS.keys()),
        help="Model to download (default: essential)"
    )
    parser.add_argument("--force", action="store_true", help="Force re-download")
    parser.add_argument("--path", type=str, help="Custom download path")

    args = parser.parse_args()

    downloader = Qwen3TTSDownloader(base_path=args.path)

    if args.model == "all":
        downloader.download_all(force=args.force)
    elif args.model == "essential":
        downloader.download_essential(force=args.force)
    else:
        downloader.download_model(args.model, force=args.force)


if __name__ == "__main__":
    main()

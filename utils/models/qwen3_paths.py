"""Qwen3 model locations shared by the downloaders and isolated runtimes."""

import os


def worker_tts_paths() -> list[str]:
    # Worker processes have a different working directory and folder registry.
    from utils.models.extra_paths import get_all_tts_model_paths

    return [os.path.abspath(path) for path in get_all_tts_model_paths("TTS")]


def register_worker_tts_paths(paths):
    import folder_paths

    # Prepend in reverse so ComfyUI keeps the host's download and lookup order.
    for path in reversed(paths):
        folder_paths.add_model_folder_path("TTS", path, is_default=True)


def qwen3_search_roots(base_path, configured_paths, *, asr=False):
    roots = {}
    if base_path is not None:
        base = os.path.normpath(base_path)
        roots[os.path.normcase(base)] = base
    for path in configured_paths:
        # The TTS node also discovers checkpoints directly under a TTS root.
        folders = ("qwen3_tts", "Qwen3-TTS") if asr else ("qwen3_tts", "Qwen3-TTS", "")
        for folder in folders:
            root = os.path.normpath(os.path.join(path, folder, "asr" if asr else ""))
            roots.setdefault(os.path.normcase(root), root)
    return list(roots.values())

"""Keep process authority in machine settings, outside saved workflows."""

import os
from pathlib import Path


PROCESS_FIELDS = {
    "binary_args", "launcher_args", "environment", "env", "runtime_root",
    "executable_path", "audio_cpp_binary", "server_binary", "managed_model_root",
    "model_roots", "model_search_roots", "temp_root", "runtime_temp_root", "log_dir",
    "model_spec_override", "load_options", "session_options", "default_request_options",
    "host", "port", "server_port", "install_runtime", "update_runtime",
}


def workflow_configuration(config, settings):
    result = dict(config)
    for key in PROCESS_FIELDS:
        if result.get(key) not in (None, "", {}, [], ()):
            raise ValueError(f"audio.cpp {key} must be configured in machine settings, not a workflow.")
        result.pop(key, None)
    # Old widgets stay in their original slots. Matching machine preferences
    # remain compatible; they can never introduce a new executable or endpoint.
    for key in ("server_url", "endpoint", "base_url", "external_server_url"):
        supplied = str(result.pop(key, "") or "").strip().rstrip("/")
        if supplied and supplied != settings.external_server_url.strip().rstrip("/"):
            raise ValueError("Configure the audio.cpp server address in machine settings; workflows cannot choose a new server.")
    supplied = str(result.pop("binary_path", "") or "").strip()
    if supplied and (not settings.executable_path or
                     os.path.normcase(str(Path(supplied).expanduser().resolve())) !=
                     os.path.normcase(str(Path(settings.executable_path).expanduser().resolve()))):
        raise ValueError("Configure the audio.cpp executable in machine settings; workflows cannot choose a program to run.")
    result.pop("auto_download_runtime", None)  # Legacy flag never authorizes installation.
    return result


def permitted_model_path(value, settings):
    from utils.security.path_access import contained_path, data_roots
    roots = data_roots() + [Path(path) for path in settings.model_roots]
    if settings.managed_model_root:
        roots.append(Path(settings.managed_model_root))
    return Path(contained_path(value, roots))

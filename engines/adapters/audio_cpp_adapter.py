"""Adapter between the suite's TTS processors and an audio.cpp session."""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from utils.audio.audio_hash import generate_stable_audio_component
from utils.audio.cache import get_audio_cache
from utils.audio.processing import AudioProcessingUtils
from utils.audio_cpp.client import AudioCppHTTPError
from utils.audio_cpp.dialogue import (
    DIALOGUE_STATUSES,
    REFERENCE_OPTIONS,
    build_reference_options,
    format_dialogue,
    reference_transcript,
)
from utils.voice.reference import effective_voice_audio


_CACHE_SAMPLE_RATES: Dict[str, int] = {}
_CACHE_SAMPLE_RATES_LOCK = threading.Lock()
_REJECTED_REFERENCE_FIELD = re.compile(
    r"\b(?:unknown|unsupported) (?:[\w.-]+ )?request (?:option|field)\s*:\s*"
    r"""["'\x60]?(?:[\w.-]+\.)?(voice_ref|reference_text)(?![\w-]|\.[\w-])""", re.IGNORECASE,
)


def _get_session(config: Mapping[str, Any]):
    """Import lazily so the node can still be discovered before optional setup."""
    from utils.audio_cpp.session import get_audio_cpp_session

    return get_audio_cpp_session(dict(config))


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


class AudioCppEngineAdapter:
    """Build generic ``/v1/tasks/run`` requests and retain their real sample rate."""

    _COMMON_REQUEST_FIELDS = (
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "max_tokens",
        "max_steps",
        "num_inference_steps",
        "guidance_scale",
        "speaking_rate",
    )

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = dict(config or {})
        self.audio_cache = get_audio_cache()
        self._last_sample_rate: Optional[int] = None
        self._reference_files: Dict[str, str] = {}
        self._reference_lock = threading.RLock()

    @property
    def sample_rate(self) -> Optional[int]:
        return self._last_sample_rate

    def update_config(self, new_config: Optional[Dict[str, Any]]) -> None:
        self.config = dict(new_config or {})

    def _materialize_reference(self, voice_ref: Any) -> Tuple[Optional[str], str, str, Optional[str]]:
        """Return path, transcript, stable hash, and the path that must be removed."""
        reference_text = reference_transcript(voice_ref)
        if not isinstance(voice_ref, Mapping):
            return None, reference_text, "default_voice", None

        audio = effective_voice_audio(voice_ref)
        if audio is None:
            return None, reference_text, "default_voice", None

        if isinstance(audio, (str, os.PathLike)):
            path = os.path.abspath(os.path.expanduser(os.fspath(audio)))
            if not os.path.isfile(path):
                raise FileNotFoundError(f"audio.cpp reference audio not found: {path}")
            component = generate_stable_audio_component(audio_file_path=path)
            return path, reference_text, component, None

        if isinstance(audio, Mapping):
            waveform = audio.get("waveform")
            sample_rate = audio.get("sample_rate")
            audio_dict = dict(audio)
        elif torch.is_tensor(audio):
            waveform = audio
            sample_rate = voice_ref.get("sample_rate")
            audio_dict = {"waveform": waveform, "sample_rate": sample_rate}
        else:
            raise TypeError(f"Unsupported audio.cpp voice reference type: {type(audio).__name__}")

        if not torch.is_tensor(waveform):
            raise TypeError("audio.cpp reference audio must contain a waveform tensor")
        if sample_rate is None or int(sample_rate) <= 0:
            raise ValueError("audio.cpp reference audio must contain a positive sample_rate")

        audio_dict["sample_rate"] = int(sample_rate)
        component = generate_stable_audio_component(reference_audio=audio_dict)
        if component not in {"ref_audio_error", "ref_audio_error_not_tensor"}:
            with self._reference_lock:
                cached_path = self._reference_files.get(component)
                if cached_path and os.path.isfile(cached_path):
                    return cached_path, reference_text, component, None
                temp_path = os.path.abspath(
                    AudioProcessingUtils.save_audio_to_temp_file(waveform, int(sample_rate))
                )
                self._reference_files[component] = temp_path
                return temp_path, reference_text, component, None

        # Hash failures must not make unrelated references share one file.
        temp_path = os.path.abspath(
            AudioProcessingUtils.save_audio_to_temp_file(waveform, int(sample_rate))
        )
        return temp_path, reference_text, component, temp_path

    def close(self) -> None:
        with self._reference_lock:
            paths = list(self._reference_files.values())
            self._reference_files.clear()
        for path in paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _advanced_options(self) -> Dict[str, Any]:
        value = self.config.get(
            "advanced_options",
            self.config.get("request_options", self.config.get("advanced_json", {})),
        )
        if value in (None, ""):
            return {}
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid audio.cpp advanced JSON: {exc.msg}") from exc
        if not isinstance(value, Mapping):
            raise ValueError("audio.cpp advanced options must be a JSON object")
        return dict(value)

    def _resolved_task(self, session: Any) -> str:
        requested = str(self.config.get("task", self.config.get("requested_task", "auto"))).lower()
        for source in (session, getattr(session, "config", None)):
            if source is None:
                continue
            value = source.get("task") if isinstance(source, Mapping) else getattr(source, "task", None)
            if str(value).lower() in {"tts", "clon", "vdes"}:
                return str(value).lower()

        if requested in {"tts", "clon", "vdes"}:
            return requested
        if str(self.config.get("connection_mode", "auto")).lower() == "external_server":
            return "auto"
        try:
            from utils.audio_cpp.catalog import resolve_task

            return str(
                resolve_task(
                    self.config.get("family", ""),
                    self.config.get("package_id", ""),
                    requested="auto",
                )
            ).lower()
        except (ImportError, KeyError, TypeError, ValueError):
            return "tts"

    def _build_request(
        self,
        text: str,
        voice_path: Optional[str],
        reference_text: str,
        seed: int,
        advanced: Dict[str, Any],
        task: str,
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {"text": text, "seed": str(int(seed)), "options": advanced}
        del task  # The persistent session owns its one configured model/task.

        language = str(self.config.get("language", "")).strip()
        if language and language.lower() not in {"auto", "none"}:
            request["language"] = language
        voice_id = str(self.config.get("voice_id", self.config.get("voice", ""))).strip()
        if voice_id:
            request["voice_id"] = voice_id
        if voice_path:
            request["voice_ref"] = voice_path
        if reference_text:
            request["reference_text"] = reference_text
        instruct = str(self.config.get("instruct", "")).strip()
        if instruct:
            request["instruct"] = instruct

        for key in self._COMMON_REQUEST_FIELDS:
            value = self.config.get(key)
            if value is not None and value != "":
                request[key] = value
        return request

    def _cache_key(
        self,
        text: str,
        audio_component: str,
        reference_text: str,
        seed: int,
        task: str,
        advanced: Dict[str, Any],
        character_name: Optional[str],
        session: Any,
    ) -> str:
        session_config = getattr(session, "config", {})
        if not isinstance(session_config, Mapping):
            session_config = {}
        session_family = getattr(session, "family", None) or session_config.get(
            "family", self.config.get("family", "")
        )
        session_model_id = getattr(session, "model_id", None) or session_config.get(
            "model_id", self.config.get("model_id", "")
        )
        # Owned servers use a random loopback port on every restart; that port is
        # transport state, not model identity. External endpoints are stable and
        # must participate in the cache key.
        if bool(getattr(session, "owned", False)):
            session_endpoint = ""
        else:
            session_endpoint = getattr(session, "endpoint", None) or self.config.get(
                "server_url", self.config.get("external_server_url", "")
            )
        extra_identity = {
            "options": advanced,
            "speaking_rate": self.config.get("speaking_rate"),
            "connection_mode": self.config.get("connection_mode", "auto"),
            "server_url": session_endpoint,
            "binary_path": session_config.get("binary_path", self.config.get("binary_path", "")),
            "backend": session_config.get("backend", self.config.get("backend", "")),
            "device": session_config.get("device", self.config.get("device", "")),
            "load_options": session_config.get("load_options", self.config.get("load_options", {})),
            "session_options": session_config.get(
                "session_options", self.config.get("session_options", {})
            ),
            "default_request_options": session_config.get(
                "default_request_options", self.config.get("default_request_options", {})
            ),
        }
        return self.audio_cache.generate_cache_key(
            "audio_cpp",
            text=text,
            audio_component=audio_component,
            reference_text=reference_text,
            family=session_family,
            package_id=session_config.get("package_id", self.config.get("package_id", "")),
            model_path=session_config.get("model_path", self.config.get("model_path", "")),
            model_id=session_model_id,
            task=task,
            language=self.config.get("language", ""),
            voice_id=self.config.get("voice_id", self.config.get("voice", "")),
            instruct=self.config.get("instruct", ""),
            temperature=self.config.get("temperature"),
            top_p=self.config.get("top_p"),
            top_k=self.config.get("top_k"),
            repetition_penalty=self.config.get("repetition_penalty"),
            max_tokens=self.config.get("max_tokens"),
            max_steps=self.config.get("max_steps"),
            num_inference_steps=self.config.get("num_inference_steps"),
            guidance_scale=self.config.get("guidance_scale"),
            seed=int(seed),
            request_options=_canonical_json(extra_identity),
            character=character_name or "narrator",
        )

    @staticmethod
    def _normalize_result(result: Any) -> Tuple[torch.Tensor, int]:
        waveform = result.get("waveform") if isinstance(result, Mapping) else getattr(result, "waveform", None)
        sample_rate = result.get("sample_rate") if isinstance(result, Mapping) else getattr(result, "sample_rate", None)

        if waveform is None:
            named = result.get("named_audio", {}) if isinstance(result, Mapping) else getattr(result, "named_audio", {})
            values = list(named.values()) if isinstance(named, Mapping) else list(named or [])
            if len(values) == 1:
                item = values[0]
                waveform = item.get("waveform") if isinstance(item, Mapping) else getattr(item, "waveform", None)
                sample_rate = sample_rate or (item.get("sample_rate") if isinstance(item, Mapping) else getattr(item, "sample_rate", None))

        if waveform is None:
            raise RuntimeError("audio.cpp returned no primary audio output")
        if not torch.is_tensor(waveform):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
        waveform = waveform.detach().to(device="cpu", dtype=torch.float32)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 3 and waveform.shape[0] == 1:
            waveform = waveform.squeeze(0)
        if waveform.dim() != 2:
            raise ValueError(f"audio.cpp waveform must be [channels, samples], got {tuple(waveform.shape)}")
        if sample_rate is None or int(sample_rate) <= 0:
            raise ValueError("audio.cpp returned an invalid sample rate")
        return waveform.contiguous(), int(sample_rate)

    def generate_single(
        self,
        text: str,
        voice_ref: Optional[Dict[str, Any]] = None,
        seed: int = 0,
        enable_audio_cache: bool = True,
        character_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, int]:
        stripped = str(text or "").strip()
        if not stripped:
            if self._last_sample_rate is None:
                raise ValueError("audio.cpp cannot determine a sample rate for empty text")
            return torch.zeros(1, 0, dtype=torch.float32), self._last_sample_rate

        session = _get_session(self.config)
        family = getattr(session, "family", None) or self.config.get("family")
        label = character_name or "narrator"
        transcript_policy = "unknown"
        # A manually overridden checkpoint or a remote server may not match
        # the locally selected catalog package; let its runtime decide.
        if session.owned and not self.config.get("model_path"):
            from utils.audio_cpp.capabilities import get_reference_transcript_policy, validate_voice_reference_support

            validate_voice_reference_support(
                family, session.config.get("package_id") or self.config.get("package_id", ""),
                voice_ref, label,
            )
            transcript_policy = get_reference_transcript_policy(family)
        if family == "vibevoice":
            # A custom turn has exactly one reference, but the backend still
            # parses a dialogue script and requires a matching speaker label.
            unlabelled = re.sub(r"(?im)^[ \t]*Speaker[ \t]+\d+[ \t]*:[ \t]*", "", stripped)
            stripped = "Speaker 1: " + " ".join(unlabelled.split())
        elif family == "moss_ttsd" and not re.match(r"\[S\d+\]", stripped):
            stripped = format_dialogue(family, [(1, stripped)])
        task = self._resolved_task(session)
        advanced = self._advanced_options()
        cleanup_path: Optional[str] = None
        try:
            voice_path, reference_text, audio_component, cleanup_path = self._materialize_reference(voice_ref)
            explicit_transcripts = [value for key, value in advanced.items()
                                    if str(key).rsplit(".", 1)[-1] == "reference_text"]
            if explicit_transcripts or transcript_policy == "unsupported" or (
                transcript_policy == "unknown" and getattr(session, "rejects_reference_text", False)
            ):
                # This is only the Suite-supplied field. Never strip Advanced JSON.
                reference_text = ""
            requires_transcript = (
                (transcript_policy == "required" and (voice_path or task == "clon"))
                or (transcript_policy == "required_with_audio" and voice_path)
            )
            if requires_transcript and not (reference_text or any(str(text or "").strip() for text in explicit_transcripts)):
                raise ValueError(
                    f"Audio.cpp {family} requires the transcript matching the reference recording for '{label}'. "
                    "Connect a character voice with its transcript."
                )
            if family == "moss_ttsd" and voice_path and reference_text:
                advanced.setdefault("reference_text", format_dialogue(family, [(1, reference_text)]))
                reference_text = ""

            def cache_key_for(transcript):
                return self._cache_key(
                    stripped, audio_component, transcript, seed, task, advanced, character_name, session,
                ) if enable_audio_cache else None

            request = self._build_request(stripped, voice_path, reference_text, seed, advanced, task)
            # A retry is safe only for the automatically attached transcript,
            # with the same reference audio still present.
            audio_only_cache_key = None
            if transcript_policy == "unknown" and voice_path and reference_text:
                audio_only_cache_key = lambda: cache_key_for("")
            return self._run_generation(
                session, request, cache_key_for(reference_text), label, audio_only_cache_key=audio_only_cache_key,
            )
        finally:
            if cleanup_path:
                try:
                    os.remove(cleanup_path)
                except FileNotFoundError:
                    pass

    def _run_generation(self, session, request, cache_key, label, *, audio_only_cache_key=None):
        if cache_key is not None:
            cached = self.audio_cache.get_cached_audio(cache_key)
            with _CACHE_SAMPLE_RATES_LOCK:
                cached_rate = _CACHE_SAMPLE_RATES.get(cache_key)
            if cached is not None and cached_rate is not None:
                print(f"💾 CACHE HIT for {label}: '{request['text'][:30]}...'")
                self._last_sample_rate = cached_rate
                return cached[0].clone(), cached_rate

        try:
            result = session.run(request)
        except AudioCppHTTPError as exc:
            rejected = _REJECTED_REFERENCE_FIELD.search(str(exc))
            field = rejected[1].lower() if rejected else None
            if field == "reference_text" and audio_only_cache_key is not None and exc.path == "/v1/tasks/run":
                audio_only_request = dict(request)
                audio_only_request.pop("reference_text")
                session.rejects_reference_text = True
                print(f"audio.cpp: {session.family} rejected the reference transcript; retrying with the same reference audio.")
                return self._run_generation(session, audio_only_request, audio_only_cache_key(), label)
            if field and (field in request or any(str(key).rsplit(".", 1)[-1] == field for key in request.get("options", {}))):
                if field == "reference_text":
                    help_text = (
                        "The transcript was rejected, not the recording. Check the transcript setting for this model and task. "
                        "For audio-only cloning, remove the transcript and keep the reference audio connected."
                    )
                else:
                    from utils.audio_cpp.capabilities import VOICE_REFERENCE_HELP

                    help_text = VOICE_REFERENCE_HELP
                raise RuntimeError(
                    f"Audio.cpp rejected the voice-reference field '{field}' for '{label}'. "
                    f"{help_text}\n\nOriginal server error: {exc}"
                ) from exc
            raise
        waveform, sample_rate = self._normalize_result(result)
        self._last_sample_rate = sample_rate
        if cache_key is not None:
            self.audio_cache.cache_audio(cache_key, waveform, waveform.shape[-1] / sample_rate)
            with _CACHE_SAMPLE_RATES_LOCK:
                _CACHE_SAMPLE_RATES[cache_key] = sample_rate
        return waveform, sample_rate

    def generate_dialogue(self, text, voice_refs, seed=0, enable_audio_cache=True):
        from utils.audio_cpp.capabilities import get_capability

        family = self.config.get("family", "")
        native = get_capability(family)["native_multi_speaker"]
        if family not in REFERENCE_OPTIONS or native["suite_status"] not in DIALOGUE_STATUSES:
            raise ValueError(f"Native Audio.cpp dialogue is not integrated for {family}.")
        maximum = native["max_speakers"]
        if not voice_refs:
            raise ValueError(f"Native Audio.cpp {family} requires at least one speaker.")
        if maximum is not None and len(voice_refs) > maximum:
            raise ValueError(f"Native Audio.cpp {family} supports one to {maximum} speakers.")
        session = _get_session(self.config)
        if not session.owned:
            raise ValueError("Native Audio.cpp dialogue requires a local server to read the speaker WAVs. Use Custom Character Switching for external servers.")

        options = self._advanced_options()
        for key in REFERENCE_OPTIONS[family]:
            options.pop(key, None)
        references, hashes, cleanup = [], [], []
        try:
            for voice_ref in voice_refs:
                path, transcript, component, temporary = self._materialize_reference(voice_ref)
                if temporary:
                    cleanup.append(temporary)
                references.append((path, transcript))
                hashes.append(component)

            reference_options = build_reference_options(family, references)
            label = "native VibeVoice dialogue" if family == "vibevoice" else f"native {family} dialogue"
            task = self._resolved_task(session)
            transcripts = "" if family == "vibevoice" else json.dumps(
                [transcript if path else "" for path, transcript in references]
            )
            cache_key = self._cache_key(
                text, json.dumps(hashes), transcripts, seed, task, options, label, session
            ) if enable_audio_cache else None
            request = self._build_request(text, None, "", seed, {**options, **reference_options}, task)
            request.pop("voice_id", None)
            return self._run_generation(session, request, cache_key, label)
        finally:
            for path in cleanup:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass


# Short alias for callers that do not use the older ``EngineAdapter`` suffix.
AudioCppAdapter = AudioCppEngineAdapter
